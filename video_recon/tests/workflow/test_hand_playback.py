import os
"""Nonlinear playback cannot be certified by its endpoint chords."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import trimesh
from scipy.spatial.transform import Rotation

from obj_retarget.humanfit.hand_path import articulated_path, bone_path
from obj_retarget.humanfit.objects import Geometry


class Circular:
    n = 2
    interpolation = 'analytic_circular'
    speed = np.full((1, 21), np.pi)

    def at(self, edges, fractions):
        t = np.asarray(edges) + np.asarray(fractions)
        angle = np.pi * (t - .5)
        p = np.column_stack([np.cos(angle), np.sin(angle), np.zeros(len(t))])
        return np.repeat(p[:, None], 21, axis=1)


def test_swept_arc_finds_collision_outside_linear_joint_chord():
    mesh = trimesh.creation.box(extents=[.05] * 3)
    mesh.apply_translation([1., 0., 0.])
    geo = Geometry(mesh.vertices, mesh.faces)
    playback = Circular()
    endpoints = playback.at([0, 1], [0., 0.])
    assert bone_path(endpoints, geo, 1.)['certified']
    result = articulated_path(playback, geo, 1.)
    assert result['status'].tolist() == ['fail', 'fail']
    assert result['interpolation'] == playback.interpolation
    assert any(c['frames'] == [0, 1] and c['time_fraction'] == .5 for c in result['failures'])


def test_swept_arc_clear_gaps_and_insufficient_budget():
    mesh = trimesh.creation.box(extents=[.05] * 3)
    mesh.apply_translation([0., 0., 0.])
    geo = Geometry(mesh.vertices, mesh.faces)
    p = Circular()
    assert articulated_path(p, geo, 1.)['certified']
    sparse = articulated_path(p, geo, 1., frame_ids=[2, 4])
    assert sparse['status'].tolist() == ['unknown', 'unknown'] and sparse['gaps'] == [(2, 4)]
    budget = articulated_path(p, geo, 1., max_depth=0)
    assert not budget['certified'] and budget['unresolved']
    missing = articulated_path(p, geo, 1., valid=[True, False])
    assert not missing['certified']


@pytest.fixture(scope='module')
def body():
    from obj_retarget.humanfit.body import Body
    model = Path(os.environ.get('HMH_SMPLX_MODEL', str(Path(os.environ.get('HMH_DATA_ROOT', 'data')) / 'models/smplx/SMPLX_MALE.pkl')))
    if not model.is_file():
        pytest.skip('SMPL-X model not installed')
    clip = SimpleNamespace(smplx_model=str(model), gender='male', n=3, betas=np.zeros(10),
                           expression=np.zeros((3, 10)), scale=.37, rotvec=np.zeros((3, 53, 3)))
    return Body(clip, 'cpu')


def test_exported_smplx_playback_matches_fk_and_bounds_all_motion(body):
    from obj_retarget.humanfit.body import DIGITS, FINGER_BASE, TIPS, WRISTS
    from obj_retarget.humanfit.hand_playback import BodyPlayback
    from pytorch3d.transforms import axis_angle_to_matrix
    rng = np.random.default_rng(18)
    rv = rng.normal(0, .18, (3, 53, 3)).astype(np.float32)
    trans = np.tile([0., 0., 2.], (3, 1)).astype(np.float32)
    trans[:, 0] = [.0, .05, .09]
    with torch.no_grad():
        v, j = body(axis_angle_to_matrix(body.tensor(rv[:, 0])), body.tensor(rv), body.tensor(trans), torch.arange(3))
    motion = dict(rotvec=rv, expression=np.zeros((3, 10)), shape=np.zeros((3, 10)), global_scale=body.scale,
                  camera_root_translation=trans, reference_head_center_local=body.center.numpy())
    cam = np.tile(np.eye(4), (3, 1, 1)); obj = cam.copy()
    cam[:, :3, :3] = Rotation.from_rotvec(rng.normal(0, .3, (3, 3))).as_matrix()
    cam[:, :3, 3] = rng.normal(0, .1, (3, 3))
    obj[:, :3, :3] = Rotation.from_rotvec(rng.normal(0, .3, (3, 3))).as_matrix()
    obj[:, :3, 3] = [.1, .3, 2.]
    for side in ('left', 'right'):
        playback = BodyPlayback(body, motion, obj, cam, side)
        ids = [WRISTS[side]] + list(range(FINGER_BASE[side], FINGER_BASE[side] + 15))
        expected = np.concatenate([j.numpy()[:, ids], v.numpy()[:, [TIPS[side][d] for d in DIGITS]]], 1)
        expected = np.einsum('nji,nvj->nvi', obj[:, :3, :3], expected - obj[:, None, :3, 3])
        np.testing.assert_allclose(playback.at(np.arange(3), np.zeros(3)), expected, atol=2e-6)
        edges = np.repeat([0, 1], 13)
        t = np.tile(np.linspace(.01, .99, 13), 2)
        measured = np.linalg.norm(playback.at(edges, t + 1e-5) - playback.at(edges, t), axis=-1) / 1e-5
        assert np.all(measured <= playback.speed[edges] + 1e-5)
        pose = body.tensor(rv).requires_grad_()
        sample = playback.at_torch([0, 1], [.25, .7], pose)
        np.testing.assert_allclose(sample.detach().numpy(), playback.at([0, 1], [.25, .7]), atol=2e-6)
        sample.square().sum().backward()
        assert torch.isfinite(pose.grad).all() and float(pose.grad.abs().sum()) > 0


def wrist_problem(body, elbow_deg=0.):
    from obj_retarget.humanfit.body import WRISTS, ELBOWS
    from pytorch3d.transforms import axis_angle_to_matrix
    _, rest = body.rest()
    axis = rest[WRISTS['right']] - rest[ELBOWS['right']]
    axis /= np.linalg.norm(axis)
    rv = np.zeros((3, 53, 3), np.float32)
    rv[1, WRISTS['right']] = axis * np.deg2rad(60.)
    rv[1, ELBOWS['right']] = axis * np.deg2rad(elbow_deg)
    translation = np.tile([0., 0., 2.], (3, 1)).astype(np.float32)
    with torch.no_grad():
        v, j = body(axis_angle_to_matrix(body.tensor(rv[:, 0])), body.tensor(rv), body.tensor(translation), torch.arange(3))
    mesh = trimesh.creation.box(extents=[.1] * 3); mesh.apply_translation([4., 4., 4.])
    geometry = Geometry(mesh.vertices, mesh.faces)
    clip = SimpleNamespace(n=3, valid=np.ones(3, bool), betas=np.zeros(10), expression=np.zeros((3, 10)),
                           object_pose=np.tile(np.eye(4), (3, 1, 1)), c2w=np.tile(np.eye(4), (3, 1, 1)),
                           object_vertices=mesh.vertices, object_faces=mesh.faces, mesh_colors=None, contact=None)
    targets = {side: dict(coverage=np.ones(3, bool), holding=np.zeros(3, bool),
                         contacts_json='{"contacts": [], "anchors": {}}', contact_active=np.zeros((3, 0), bool))
               for side in ('left', 'right')}
    final = dict(rotvec=rv, translation=translation, size=1., vertices=v.numpy(), joints=j.numpy())
    return clip, geometry, final, targets


def test_wrist_compensation_keeps_grip_and_all_healthy_frames(body):
    from obj_retarget.humanfit.wrist_repair import repair
    from obj_retarget.humanfit.body import WRISTS
    from pytorch3d.transforms import axis_angle_to_matrix
    clip, geometry, final, targets = wrist_problem(body)
    rv = final['rotvec']
    result, proposals = repair(clip, body, geometry, final, targets)
    assert len(proposals) == 1 and proposals[0]['accepted']
    assert proposals[0]['after']['checks']['wrist']['failed_frames'] == []
    np.testing.assert_array_equal(result['rotvec'][[0, 2]], rv[[0, 2]])
    # Surface-derived extra landmarks can move with wrist pose correctives;
    # the articulated skeleton and the global hand transform must stay fixed.
    np.testing.assert_allclose(result['joints'][:, :55], final['joints'][:, :55], atol=2e-6)
    root = axis_angle_to_matrix(body.tensor(rv[:, 0]))
    old_R = body.rotation(root, body.tensor(rv), WRISTS['right'])
    new_R = body.rotation(root, body.tensor(result['rotvec']), WRISTS['right'])
    torch.testing.assert_close(old_R, new_R, atol=2e-6, rtol=1e-6)
    healthy, reports = repair(clip, body, geometry, result, targets)
    assert reports == []
    np.testing.assert_array_equal(healthy['rotvec'], result['rotvec'])


def test_infeasible_optimizer_cannot_trade_wrist_limit_for_forearm_limit(body, monkeypatch):
    from obj_retarget.humanfit import wrist_repair
    clip, geometry, final, targets = wrist_problem(body, elbow_deg=80.)

    def infeasible(fun, initial, **kwargs):
        angles = np.zeros_like(initial)
        angles[1] = np.deg2rad(20.)
        return SimpleNamespace(x=angles, success=False)

    monkeypatch.setattr(wrist_repair, 'minimize', infeasible)
    result, proposals = wrist_repair.repair(clip, body, geometry, final, targets)
    assert proposals[0]['after']['checks']['wrist']['failed_frames'] == []
    assert not proposals[0]['accepted'] and 'forearm_range' in proposals[0]['rejected_by']
    np.testing.assert_array_equal(result['rotvec'], final['rotvec'])


def test_a_path_certified_again_only_where_the_motion_changed_is_the_whole_clips(body):
    """hand_path.changed_path: a motion edited on frames a..b, certified on a-2..b+2 and spliced into the path of the
    motion before the edit, gives every frame the status and every edge the failures and unresolved cells that
    certifying the whole edited clip gives."""
    from obj_retarget.humanfit.body import WRISTS
    from obj_retarget.humanfit.hand_path import changed_path
    from obj_retarget.humanfit.hand_playback import BodyPlayback
    n = 12
    rng = np.random.default_rng(3)
    rv = (rng.normal(0, .05, (1, 53, 3)) + np.cumsum(rng.normal(0, .015, (n, 53, 3)), 0)).astype(np.float32)
    trans = np.tile([0., 0., 2.], (n, 1)).astype(np.float32)
    cam = np.tile(np.eye(4), (n, 1, 1)); obj = cam.copy()

    def playback_of(rotvec, side):
        motion = dict(rotvec=rotvec, expression=np.zeros((n, 10)), shape=np.zeros((n, 10)), global_scale=body.scale,
                      camera_root_translation=trans, reference_head_center_local=np.repeat(body.center.numpy()[:1], n, 0))
        return BodyPlayback(body, motion, obj, cam, side)
    valid = np.ones(n, bool); valid[10] = False
    cell = lambda c: (tuple(c['frames']), c['part'], c['bone'], c.get('time_fraction'), c.get('bone_fraction'), c.get('reason'))
    seen = set()
    for side in ('left', 'right'):
        before = playback_of(rv, side)
        wrist = before.at(np.arange(n), np.zeros(n))[:, 0]
        box = trimesh.creation.box(extents=[.02 * body.scale] * 3)          # a small block in the hand's way on some frames
        box.apply_translation(before.at(np.arange(n), np.zeros(n))[4, 9])
        geo = Geometry(np.asarray(box.vertices), np.asarray(box.faces))
        path = articulated_path(before, geo, body.scale, valid=valid, max_depth=8)
        for a, b in ((3, 5), (0, 1), (7, 9)):
            edited = rv.copy()
            edited[a:b + 1, WRISTS[side]] += rng.normal(0, .25, (b - a + 1, 3)).astype(np.float32)
            after = playback_of(edited, side)
            whole = articulated_path(after, geo, body.scale, valid=valid, max_depth=8)
            local = changed_path(path, after, geo, body.scale, valid, a, b, max_depth=8)
            assert np.array_equal(local['status'], whole['status']) and local['certified'] == whole['certified']
            for key in ('failures', 'unresolved'):
                assert sorted(map(cell, local[key])) == sorted(map(cell, whole[key]))
            seen.update(whole['status'])
        assert wrist.shape == (n, 3)
    assert {'fail', 'unknown'} <= seen                # the comparison saw collisions and frames it could not certify
