"""Source geometry checks for fitted body shape and supported rigid objects."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from obj_retarget.humanfit.held_pose import HeldPose, active_spans
from obj_retarget.humanfit.body import Body
from obj_retarget.frontend.runtime import load_runtime


def test_grasp_controls_do_not_escape_support_or_cuts():
    states = dict(unsupported_holds=[[0, 6]], static_intervals=[[2,2]], cuts=[5])
    priors = dict(relations=[dict(kind='patch', intervals=[[3,3]])])
    grasp = np.array([False, True, True, True, True, True, False])
    spans = active_spans(7, states, priors, grasp)
    assert spans == [[1,1], [4,4], [5,5]]
    with pytest.raises(ValueError,match='Conflicting environment support'):
        active_spans(7,dict(states,supported_holds=[[1,2]]),priors,grasp)
    pose = np.tile(np.eye(4), (7,1,1))
    pose[:,2,3] = 2
    verts = np.array([[-.2,0,0],[.2,0,0],[0,.2,0]])
    K = np.tile([[50.,0,20],[0,50.,20],[0,0,1.]], (7,1,1))
    mask = np.zeros((7,40,40),bool)
    mask[:,15:24,15:24] = True
    clip = SimpleNamespace(object_pose=pose, object_vertices=verts, K=K, object_mask=mask,
                           people=np.zeros_like(mask), fps=30.)
    obj = HeldPose(clip, spans, 1., 3., 5., 'cpu')
    with torch.no_grad():
        obj.d_obj_z.fill_(1)
        obj.d_obj_rot[:,0] = .4
    after = obj.candidate(pose)
    assert np.array_equal(after[[0,2,3,6]], pose[[0,2,3,6]])
    assert np.all(after[[1,4,5],2,3] > pose[[1,4,5],2,3])
    prior, contour = obj.terms(*obj.state(), 2.)
    (prior+contour).backward()
    assert torch.isfinite(obj.d_obj_z.grad).all() and obj.d_obj_rot.grad.norm() > 0


def test_shape_changes_limbs_and_keeps_reference_head():
    from pathlib import Path
    config = load_runtime()['human']
    if not Path(config['smplx_model']).is_file():
        pytest.skip('a licensed SMPL-X body is required for this model-level check')
    rv = np.zeros((2,53,3))
    rv[1,3,1] = .4
    clip = SimpleNamespace(n=2, smplx_model=config['smplx_model'], gender=config['gender'], betas=np.zeros(10),
                           rotvec=rv, expression=np.zeros((2,10)), scale=1.)
    body = Body(clip, 'cpu')
    beta = torch.full((10,), .15, requires_grad=True)
    ids = torch.arange(2)
    _, joints = body(torch.eye(3).expand(2,3,3), body.tensor(rv), torch.ones(2,3), ids, 1., beta)
    assert torch.allclose(joints[:,15], torch.ones(2,3), atol=1e-6)
    (joints[:,20] - joints[:,18]).norm().backward()
    assert beta.grad.norm() > 0


def test_independent_body_scale_holds_out_frames():
    from obj_retarget.asset_fit.held_scale import profile
    pts = np.array([[1.,2.,3.],[0.,0.,2.],[0.,1.,2.]])
    targets = pts * 1.2
    targets[-1,0] += .04
    factor, residual = profile(pts, targets, np.full(3,.02), np.array([True, True, False]))
    assert factor == pytest.approx(1.2)
    assert residual[-1] == pytest.approx(2.)
