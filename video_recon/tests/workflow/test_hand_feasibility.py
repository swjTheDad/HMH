"""The delivery gate uses the existing rulers, including missing and inactive data."""
from types import MethodType, SimpleNamespace

import numpy as np
import pytest
import torch
import trimesh

from obj_retarget.humanfit.audit import TOLERANCES, inside_one
from obj_retarget.humanfit.body import HandAnatomy
from obj_retarget.humanfit.hand_feasibility import classify, evaluate, limits
from obj_retarget.humanfit.handtrack import CONTACT, ContactPlan, PATCH_SAMPLES
from obj_retarget.humanfit.objects import Geometry
from obj_retarget.humanfit.regions import Regions


def scene(scale=1.):
    mesh = trimesh.creation.box(extents=[.04, .04, .5])
    v = np.array([[-.005, -.02, -.005], [.005, -.02, -.005], [.005, -.02, .005], [-.005, -.02, .005]])
    hand = SimpleNamespace(side='right', device='cpu', vertices=np.arange(4), segment=np.zeros(4, int),
                           rest_vertices=v, rest_faces=np.array([[0, 1, 2], [0, 2, 3]]),
                           rest_normals=np.tile([0., -1., 0.], (4, 1)), palm_normal=np.array([0., -1., 0.]),
                           capsules={'pairs':torch.tensor([[0, 1]]), 'radius':torch.tensor([.006])})
    hand.inside = MethodType(HandAnatomy.inside, hand)
    regions = Regions(mesh.vertices * scale, mesh.faces, scale)
    geometry = Geometry(mesh.vertices * scale, mesh.faces)
    return hand, regions, geometry


def state(scale=1.):
    hand, regions, geometry = scene(scale)
    vertices = np.repeat(hand.rest_vertices[None], 3, axis=0)
    vertices[:, :, 1] += np.array([-.002, .007, -.008])[:, None]
    joints = np.zeros((3, 21, 3)); joints[:, :, 1] = -.06
    joints[:, :, 0] = np.linspace(0, .015, 21)
    contacts = [dict(id='touch',part='palm',region='B1-B10',mode='surface')]
    plan = ContactPlan(hand, regions, contacts)
    return evaluate(hand, geometry, plan, vertices * scale, joints * scale, np.ones((3,1),bool), scale)


def test_measurement_matches_audit_and_has_locations():
    out = state()
    m = out['measurements']
    np.testing.assert_allclose(m['gap_mm'][:,0], [2,7,8], atol=1e-4)
    np.testing.assert_allclose(m['skin_mm'], [0,7,0], atol=1e-4)
    assert out['status'].tolist() == ['pass','fail','fail']
    assert out['raw_fail'].tolist() == [False, True, True]
    skin = next(c for c in out['conflicts'][1] if c['check']=='skin_mm')
    assert skin['part']=='palm' and skin['vertex']>=0 and len(skin['point'])==3
    touch = next(c for c in out['conflicts'][2] if c['check']=='gap_mm')
    assert touch['contact']['id']=='touch' and touch['contact']['region']=='B1-B10'


def test_solver_tensors_are_audited_without_retaining_gradients():
    hand, regions, geometry = scene()
    device='cuda' if torch.cuda.is_available() else 'cpu'
    plan=ContactPlan(hand,regions,[dict(id='touch',part='palm',region='B1-B10',mode='surface')])
    v=torch.tensor(hand.rest_vertices[None],device=device,dtype=torch.float32,requires_grad=True)
    j=torch.full((1,21,3),-.06,device=device,requires_grad=True)
    r=torch.eye(3,device=device)[None].requires_grad_()
    out=evaluate(hand,geometry,plan,v,j,torch.ones(1,1,dtype=torch.bool,device=device),1.,
                 target_position=j[:,0],wrist_rotation=r,target_rotation=r,
                 valid=torch.ones(1,dtype=torch.bool,device=device),frame_ids=torch.arange(1,device=device))
    assert out['status'][0]=='pass' and out['measurements']['wrist_mm'][0]==0
    assert v.grad is None and j.grad is None and r.grad is None


def test_scene_scale_is_applied_once():
    a,b=state(),state(.37)
    for key in ['gap_mm','skin_mm','flesh_mm','crossing']:
        np.testing.assert_allclose(a['measurements'][key],b['measurements'][key],atol=2e-4,equal_nan=True)
    np.testing.assert_array_equal(a['status'],b['status'])


def test_inside_details_preserve_scalar_audit_and_identify_crossing():
    hand, _, geometry = scene()
    joints=np.zeros((21,3));joints[:,1]=-.06
    # A tip on the opposite side of a box makes its chain traverse the solid.
    joints[16,1]=.06
    plain=inside_one(hand,joints,geometry,1.)
    depth,count,detail=inside_one(hand,joints,geometry,1.,details=True)
    np.testing.assert_allclose([depth,count],plain,equal_nan=True)
    assert count>=1 and detail['crossing_digits'][0]
    assert detail['crossing_points'].shape==(5,3)
    assert detail['flesh_applicable']
    far=joints+np.array([3.,0.,0.])
    depth,count,detail=inside_one(hand,far,geometry,1.,details=True)
    assert np.isnan(depth) and not detail['flesh_applicable'] and count==0


def test_strict_thresholds_uncertainty_and_missing_are_separate():
    m=state()['measurements']
    m['skin_mm'][:]=0
    m['gap_mm'][:,0]=[CONTACT.gap_mm, CONTACT.gap_mm+.2, CONTACT.gap_mm-.2]
    out=classify(m,uncertainty={'gap_mm':.25})
    assert out['status'].tolist()==['uncertain']*3
    assert out['raw_fail'].tolist()==[False,True,False]
    exact=classify(m)
    assert exact['status'].tolist()==['uncertain','fail','pass']
    m['gap_mm'][2,0]=np.nan
    assert classify(m)['status'][2]=='uncertain'
    m['skin_mm'][2]=TOLERANCES['penetration_mm']+1
    assert classify(m)['status'][2]=='fail'  # Known conflict wins over another missing check.
    m['valid'][2]=False
    assert classify(m)['status'][2]=='uncertain' and not classify(m)['raw_fail'][2]


def test_inactive_and_free_contacts_and_opposition_do_not_reject():
    m=state()['measurements']
    m['skin_mm'][:]=0
    m['active'][:]=False
    m['gap_mm'][:]=np.nan
    m['oppose'][:]=1
    assert (classify(m)['status']=='pass').all()
    m['active'][:]=True
    m['contacts'][0]['mode']='free'
    assert (classify(m)['status']=='pass').all()


def test_attach_uses_original_anchors_and_is_not_surface_sliding():
    hand,regions,geo=scene()
    c=dict(id='a',part='palm',region='B1-B10',mode='surface')
    plan=ContactPlan(hand,regions,[c])
    v=torch.tensor(hand.rest_vertices[None],dtype=torch.float32)
    _,d=plan.evaluate(v,np.ones((1,1),bool),1.)
    anchors=d['a']['points'][0].numpy()
    assert anchors.shape==(PATCH_SAMPLES,3)
    plan=ContactPlan(hand,regions,[dict(c,mode='attach')],{'a':anchors})
    moved=hand.rest_vertices[None]+np.array([0.,0.,.012])
    j=np.zeros((1,21,3));j[:,:,1]=-.06
    out=evaluate(hand,geo,plan,moved,j,np.ones((1,1),bool),1.)
    assert out['measurements']['gap_mm'][0,0]<1e-4
    assert out['measurements']['attach_mm'][0,0]>11.9
    assert out['masks']['attach_mm'][0,0] and out['status'][0]=='fail'


def test_wrist_target_and_isolated_failure_are_not_smoothed_away():
    m=state()['measurements']
    m['skin_mm'][:]=0;m['gap_mm'][:]=1
    m['wrist_applicable'][:]=True
    m['wrist_mm'][:]=[0.,limits()['wrist_mm']+1.,0.]
    m['wrist_deg'][:]=180.  # Stored diagnostic; audit.findings has no rotation-only failure.
    out=classify(m)
    assert out['raw_fail'].tolist()==[False,True,False]
    assert out['status'].tolist()==['pass','fail','pass']


@pytest.mark.parametrize('bounds',[{'skin_mm':-1},{'skin_mm':np.nan},{'not_a_metric':1}])
def test_invalid_uncertainty_is_rejected(bounds):
    with pytest.raises(ValueError):
        classify(state()['measurements'],uncertainty=bounds)
