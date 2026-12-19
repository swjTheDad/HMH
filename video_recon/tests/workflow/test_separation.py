import os
"""Exact separation, and physically legal motions that must remain unchanged."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import trimesh

from obj_retarget.humanfit.objects import Geometry
from obj_retarget.humanfit.separation import bone_points, distance, repair


def test_exact_mesh_distance_has_outward_gradient_and_body_unit_scaling():
    mesh = trimesh.creation.box(extents=[.2, .3, .004])
    geometry = Geometry(mesh.vertices, mesh.faces)
    for scale in (1., .2):
        p = torch.tensor([[[0., 0., -.0015], [0., 0., .0015], [0., 0., .01]]], requires_grad=True)
        d = distance(geometry, p, scale)
        d.sum().backward()
        np.testing.assert_allclose(d.detach(), [[-.0005, -.0005, .008]], atol=1e-7)
        np.testing.assert_allclose(p.grad, [[[0., 0., -1.], [0., 0., 1.], [0., 0., 1.]]], atol=1e-5)


def test_dense_bones_detect_material_missed_between_sparse_samples():
    mesh = trimesh.creation.box(extents=[.2, .2, .003])
    mesh.apply_translation([0., 0., .0025])
    geometry = Geometry(mesh.vertices, mesh.faces)
    joints = torch.zeros(1, 21, 3)
    joints[:, :, 2] = -.019
    joints[:, 0, 2] = .017
    sparse = geometry.distance(bone_points(joints, samples=6).numpy())
    dense = geometry.distance(bone_points(joints).numpy())
    assert sparse.min() > 0 and dense.min() < -.0005


@pytest.fixture(scope='module')
def body():
    from obj_retarget.humanfit.body import Body
    model = Path(os.environ.get('HMH_SMPLX_MODEL', str(Path(os.environ.get('HMH_DATA_ROOT', 'data')) / 'models/smplx/SMPLX_MALE.pkl')))
    if not model.is_file():
        pytest.skip('SMPL-X model not installed')
    clip = SimpleNamespace(smplx_model=str(model), gender='male', n=5, betas=np.zeros(10), expression=np.zeros((5, 10)),
                           scale=1., rotvec=np.zeros((5, 53, 3)))
    return Body(clip, 'cpu')


def legal_motion(body, mode):
    from obj_retarget.humanfit.handtrack import ContactPlan, patches, regions_for
    n = body.n
    rv = np.zeros((n, 53, 3), np.float32)
    hand = body.hands['right']
    if mode != 'opening':
        from obj_retarget.humanfit.body import DIGITS, digit_joint
        components = torch.zeros(n, 15, 3)
        for digit in DIGITS:
            components[:, digit_joint(digit, 0), 0] = np.deg2rad(-30. if digit == 'thumb' else -20.)
        rv[:, 37:52] = hand.rotations(components).numpy()
    translation = np.tile([0., 0., 3.], (n, 1)).astype(np.float32)
    if mode in ('slide', 'opening'):
        translation[:, 0] += np.linspace(-.06, .06, n)
    with torch.no_grad():
        vertices, joints = body(torch.eye(3).expand(n, 3, 3), body.tensor(rv), body.tensor(translation), torch.arange(n))
    clip = SimpleNamespace(n=n, valid=np.ones(n, bool), object_pose=np.tile(np.eye(4), (n, 1, 1)),
                           mesh_colors=None, contact=None)
    if mode == 'opening':
        center = vertices[2, hand.vertices].mean(0).numpy()
        bars = []
        for axis in (1, 2):
            for sign in (-1, 1):
                extents = [.01, .6, .6]
                extents[axis] = .15
                bar = trimesh.creation.box(extents=extents)
                p = center.copy(); p[axis] += sign * .225
                bar.apply_translation(p); bars.append(bar)
        mesh = trimesh.util.concatenate(bars)
        contacts = []
    else:
        sample = patches(hand)['palm'].sample(vertices[2, hand.vertices]).numpy()
        # A broad, single face beneath the palm permits sliding without opposing contacts.
        top = vertices[:, hand.vertices, 1].min().item() - .0005
        mesh = trimesh.creation.box(extents=[1., .04, 1.])
        mesh.apply_translation([sample[:, 0].mean(), top - .02, sample[:, 2].mean()])
        contacts = [dict(id='surface', part='palm', region='B1-B10', mode='surface')]
    clip.object_vertices, clip.object_faces = mesh.vertices, mesh.faces
    target = dict(coverage=np.ones(n, bool), holding=np.ones(n, bool), weight=np.ones(n),
                  contact_active=np.ones((n, len(contacts)), bool), contacts_json=json.dumps(dict(contacts=contacts, anchors={})))
    targets = dict(right=target, left=dict(coverage=np.zeros(n, bool), holding=np.zeros(n, bool)))
    final = dict(rotvec=rv, translation=translation, size=1., vertices=vertices.numpy(), joints=joints.numpy())
    geometry = Geometry(mesh.vertices, mesh.faces)
    assert geometry.distance(vertices[:, hand.vertices].numpy()).min() >= -1e-6
    if contacts:
        plan = ContactPlan(hand, regions_for(clip, 1.), contacts)
        _, detail = plan.evaluate(vertices[:, hand.vertices], target['contact_active'], 1.)
        assert float(detail['surface']['gap_mm'].max()) < 3.
    return clip, geometry, final, targets


@pytest.mark.parametrize('mode', ['slide', 'unilateral', 'opening'])
def test_legal_motions_are_preserved_without_inventing_attachment_or_opposition(body, mode):
    clip, geometry, final, targets = legal_motion(body, mode)
    result, proposals = repair(clip, body, geometry, final, targets)
    assert proposals == []
    for key in final:
        np.testing.assert_array_equal(result[key], final[key])
    if mode == 'slide':
        assert np.linalg.norm(result['translation'][-1] - result['translation'][0]) > .1
