"""A held slab can be corrected as a rigid placement and must still pass the audit."""
from types import MethodType, SimpleNamespace

import numpy as np
import pytest
import torch
import trimesh

from obj_retarget.humanfit.body import DIGITS, HandAnatomy, digit_joint
from obj_retarget.humanfit.handseq import wrist_realign as rw
from obj_retarget.humanfit.handseq.forearm import project
from obj_retarget.humanfit.handseq.solver import Spec
from obj_retarget.humanfit.handseq.spec import compile_line
from obj_retarget.humanfit.objects import Geometry
from obj_retarget.humanfit.regions import Regions


def held_slab():
    mesh = trimesh.creation.box(extents=[.25, .06, .02])
    regions = Regions(mesh.vertices, mesh.faces, 1.)
    surface_normal = np.stack([p['normal'] for p in regions.planes])
    top, bottom = (int(np.argmax(surface_normal @ [0., 0., sign])) + 1 for sign in (1, -1))
    parts = ['thumb.pad.2', 'index.pad.2']
    span = [0, 2]
    contacts = f'{parts[0]} @ F{top} <-> {parts[1]} @ F{bottom}'
    segment = compile_line(dict(span=span, contact=contacts, motion='hold'))
    wrist = np.array([0., .06, 0.])
    xy = np.array([[-.003, .015], [.003, .015], [.002, .025]])
    v = np.concatenate([np.c_[xy, np.full(3, z)] for z in (.011, -.011)])
    j = np.repeat(wrist[None], 21, axis=0)
    for name, d in zip(('thumb','index'), (1.,-1.)):
        for k,(y,z) in enumerate(zip((.046,.034,.019),(.018,.016,.014))):
            j[1+digit_joint(name,k)] = [0., y, d*z]
        j[16 + DIGITS.index(name)] = [0., .016, d*.012]
    tag = [1+digit_joint('thumb',2),1+digit_joint('index',2)]
    hand = SimpleNamespace(device='cpu', side='left', vertices=np.arange(len(v)), segment=np.repeat(tag,3),
        rest_vertices=v, rest_faces=np.arange(6).reshape(2,3), rest_normals=np.tile([0.,0.,1.], (6,1)),
        palm_normal=np.array([0.,0.,1.]), capsules={'pairs':torch.tensor([[0,1]]), 'radius':torch.tensor([.003])})
    hand.inside = MethodType(HandAnatomy.inside, hand)

    def place(rows, rotation, position, scale):
        def transform(points):
            return torch.as_tensor((points - wrist)*scale,dtype=position.dtype) @ rotation.transpose(1,2) + position[:,None]
        return transform(v), transform(j)

    hand.place = place
    n = span[1] + 1
    K = np.broadcast_to(np.array([[500.,0.,320.],[0.,500.,240.],[0.,0.,1.]]), (n,3,3))
    P = np.broadcast_to(np.column_stack([np.eye(3),[0.,0.,.6]]),(n,3,4))
    scene = SimpleNamespace(hand=hand,geo=Geometry(mesh.vertices,mesh.faces),device='cpu',s=1.,T=n,
                            frames=np.arange(n),K=K,pose=P,bench=SimpleNamespace(regions=regions))
    state = dict(p=np.tile(wrist,(n,1)), R=np.tile(np.eye(3),(n,1,1)), rows=np.zeros((n,15,3)),
                 v=np.tile(v,(n,1,1)), j=np.tile(j,(n,1,1)))
    solver = SimpleNamespace(
        result=lambda:{k:x.copy() for k,x in state.items()}, anchors={}, relations=[],
        contacts=[dict(c,segment=0,id=f'c{i}',source='agent',active=torch.ones(n,dtype=torch.bool))
                  for i,c in enumerate(segment['contacts'])], ev=dict(has=np.ones(n,bool)))
    goal = wrist + np.array([.018,0.,0.])
    observed = dict(wrist_uv=project(goal+P[:, :, 3],K), wrist_visible=np.ones(n,bool),
                    line_visible=np.zeros(n,bool), tolerance_px=np.full(n,2.))
    return scene, solver, Spec([segment]), observed, state, goal


@pytest.mark.parametrize('drop_grasp', [False, True])
def test_visible_wrist_never_overrules_the_native_grasp_audit(monkeypatch, drop_grasp):
    scene, solver, spec, observed, before, goal = held_slab()
    target = goal.copy()
    if drop_grasp:
        # Same image ray, a different depth. The required opposite contacts
        # lie outside their gap tolerances.
        target = (goal + scene.pose[0,:,3]) * 1.022 - scene.pose[0,:,3]

    def proposal(search):
        delta = (target-before['p'][0]) @ search.basis * 1000.
        return [np.r_[delta, [0.,0.,0.]]]

    monkeypatch.setattr(rw.HoldSearch, 'proposals', proposal)
    pose, receipt = rw.realign(scene,solver,spec,observed)
    assert receipt['windows'][0]['exact_audits'] == 1
    if drop_grasp:
        assert pose is None and receipt['status']=='no_verified_rigid_correction'
    else:
        assert receipt['status']=='adopted' and set(pose)=={'R','p'}
        np.testing.assert_allclose(pose['p'],np.broadcast_to(goal,before['p'].shape),atol=1e-7)
        np.testing.assert_array_equal(pose['R'],before['R'])
        np.testing.assert_array_equal(solver.result()['rows'],before['rows'])
