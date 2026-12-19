"""Unit tests for universal hand mechanics (wrench closure), per-hand cache isolation,
candidate ranking/refinement, ray-depth wrap-around ordering, and HandTrack buffer release."""
from types import SimpleNamespace

import numpy as np
import torch
import trimesh

from obj_retarget.contact_audit import native
from obj_retarget.contact_audit.compare import compare
from obj_retarget.humanfit import local
from obj_retarget.humanfit.handseq import mechanics, reuse, solver as S
from obj_retarget.video_task.contract import bound
from obj_retarget.workflow.io import write


def test_wrench_loss_distinguishes_supported_pinch_and_unsupported_side_touch():
    """A flat palm underneath or a two-sided opposing squeeze balances gravity, whereas a single
    vertical side touch with no opposing normal force cannot."""
    dtype = torch.float64
    target = dict(
        mask=torch.ones(1, dtype=dtype),
        w_req=torch.tensor([[0., 0., 1., 0., 0., 0.]], dtype=dtype),
        centre=torch.zeros(3, dtype=dtype),
        length=0.2,
    )
    mm = 1e-3

    # 1. Palm underneath at z = -0.05 pushing +Z (outward object normal -Z, palmar skin normal +Z)
    pts_under = [torch.tensor([[-0.03, 0., -0.05]], dtype=dtype), torch.tensor([[0.03, 0., -0.05]], dtype=dtype)]
    skin_under = [torch.tensor([[0., 0., 1.]], dtype=dtype)] * 2
    obj_under = [torch.tensor([[0., 0., -1.]], dtype=dtype)] * 2
    gaps_zero = [torch.zeros(1, dtype=dtype)] * 2
    active = [torch.ones(1, dtype=dtype)] * 2
    loss_under = mechanics.wrench_loss(pts_under, skin_under, obj_under, gaps_zero, active, target, mm, mu=0.6, steps=20)
    assert float(loss_under[0]) < 2e-2

    # 2. Single-sided vertical touch at x = -0.05 pushing +X only (outward normal -X, no opposing normal force)
    pts_one = [torch.tensor([[-0.05, -0.01, 0.]], dtype=dtype), torch.tensor([[-0.05, 0.01, 0.]], dtype=dtype)]
    skin_one = [torch.tensor([[1., 0., 0.]], dtype=dtype)] * 2
    obj_one = [torch.tensor([[-1., 0., 0.]], dtype=dtype)] * 2
    loss_one = mechanics.wrench_loss(pts_one, skin_one, obj_one, gaps_zero, active, target, mm, mu=0.6, steps=20)
    assert float(loss_one[0]) > 0.25

    # 3. Opposing two-sided squeeze (+X on left face, -X on right face) supporting +Z via friction cones
    pts_two = [torch.tensor([[-0.05, 0., 0.]], dtype=dtype), torch.tensor([[0.05, 0., 0.]], dtype=dtype)]
    skin_two = [torch.tensor([[1., 0., 0.]], dtype=dtype), torch.tensor([[-1., 0., 0.]], dtype=dtype)]
    obj_two = [torch.tensor([[-1., 0., 0.]], dtype=dtype), torch.tensor([[1., 0., 0.]], dtype=dtype)]
    loss_two = mechanics.wrench_loss(pts_two, skin_two, obj_two, gaps_zero, active, target, mm, mu=0.6, steps=20)
    assert float(loss_two[0]) < 5e-2 and float(loss_two[0]) < float(loss_one[0]) * 0.15


def test_wrench_loss_envelope_gradients_match_finite_differences():
    """Danskin envelope gradients wrt contact positions and palmar normals match central finite differences."""
    dtype = torch.float64
    target = dict(
        mask=torch.ones(1, dtype=dtype),
        w_req=torch.tensor([[0.1, 0., 1., 0.05, -0.04, 0.]], dtype=dtype),
        centre=torch.zeros(3, dtype=dtype),
        length=0.25,
    )
    pts = torch.tensor([[[-0.06, 0.01, -0.02]], [[0.04, -0.02, 0.01]]], dtype=dtype, requires_grad=True)
    raw_skin = torch.tensor([[[1.0, 0.2, 0.4]], [[-0.8, 0.1, 0.3]]], dtype=dtype, requires_grad=True)
    obj_n = [torch.tensor([[-1., 0., 0.]], dtype=dtype), torch.tensor([[1., 0., 0.]], dtype=dtype)]
    gaps = [torch.tensor([0.006], dtype=dtype), torch.tensor([0.005], dtype=dtype)]
    active = [torch.ones(1, dtype=dtype), torch.ones(1, dtype=dtype)]

    def eval_fn(p, rs):
        sn = rs / rs.norm(dim=-1, keepdim=True)
        return mechanics.wrench_loss([p[0], p[1]], [sn[0], sn[1]], obj_n, gaps, active,
                                     target, 1e-3, mu=0.5, steps=30, reg=5e-2).sum()

    val = eval_fn(pts, raw_skin)
    val.backward()
    eps = 1e-5
    with torch.no_grad():
        p0, s0 = pts.detach().clone(), raw_skin.detach().clone()
        fd_p, fd_s = torch.zeros_like(p0), torch.zeros_like(s0)
        for idx in np.ndindex(p0.shape):
            p_plus, p_minus = p0.clone(), p0.clone()
            p_plus[idx] += eps
            p_minus[idx] -= eps
            fd_p[idx] = (eval_fn(p_plus, s0) - eval_fn(p_minus, s0)) / (2 * eps)
        for idx in np.ndindex(s0.shape):
            s_plus, s_minus = s0.clone(), s0.clone()
            s_plus[idx] += eps
            s_minus[idx] -= eps
            fd_s[idx] = (eval_fn(p0, s_plus) - eval_fn(p0, s_minus)) / (2 * eps)
    np.testing.assert_allclose(pts.grad.numpy(), fd_p.numpy(), rtol=5e-2, atol=1e-2)
    np.testing.assert_allclose(raw_skin.grad.numpy(), fd_s.numpy(), rtol=5e-2, atol=1e-2)


def test_per_hand_cache_key_ignores_opposite_hand_grip_choices():
    base = {'grip_choices': {'left:4:12': 1, 'right:4:12': 0}, 'w_wrench': 2.0}
    changed_right = {'grip_choices': {'left:4:12': 1, 'right:4:12': 3}, 'w_wrench': 2.0}
    changed_left = {'grip_choices': {'left:4:12': 2, 'right:4:12': 0}, 'w_wrench': 2.0}
    assert reuse.filter_options(base, 'left') == reuse.filter_options(changed_right, 'left')
    assert reuse.filter_options(base, 'left') != reuse.filter_options(changed_left, 'left')


def test_candidate_rank_orders_failing_ties_by_geometry_and_refine_keeps_improvement():
    bad = dict(verdict='fail', assessment=dict(frames=list(range(10)), checks={
        'geometry': dict(status=['fail'] * 10, conflicts=[
            dict(frame=f, reasons=['bone_crossing']) for f in range(8)
        ])}))
    better = dict(verdict='fail', assessment=dict(frames=list(range(10)), checks={
        'geometry': dict(status=['pass'] * 8 + ['fail'] * 2, conflicts=[
            dict(frame=8, reasons=['contact_gap']), dict(frame=9, reasons=['contact_gap'])
        ])}))
    assert S.candidate_rank(better, score=50.) < S.candidate_rank(bad, score=1.)


def test_ray_depth_order_handles_cylindrical_wrap_around_grasps():
    """When fingers wrap behind a thin pole while dorsal knuckles sit in front of the pole along
    shared camera rays, the front-most surface seen by the camera is the hand, not the object."""
    cyl = trimesh.creation.cylinder(radius=0.02, height=0.4, sections=24)
    # Orient cylinder vertically along Y (trimesh default cylinder axis is Z)
    cyl.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1., 0., 0.]))
    from obj_retarget.humanfit.objects import Geometry
    surface = Geometry(cyl.vertices, cyl.faces)
    pose = np.eye(4)
    pose[2, 3] = 1.0  # vertical pole centered at z = 1.0m (front at z=0.98, back at z=1.02)

    xs = np.linspace(-0.012, 0.012, 4)
    ys = np.linspace(-0.03, 0.03, 3)
    gxy = np.stack(np.meshgrid(xs, ys), -1).reshape(-1, 2)
    front_dorsal = np.c_[gxy, np.full(len(gxy), -0.028)]
    back_fingers = np.vstack([
        np.c_[gxy, np.full(len(gxy), 0.028)],
        np.c_[gxy, np.full(len(gxy), 0.034)],
        np.c_[gxy, np.full(len(gxy), 0.040)],
    ])
    hand_local = np.vstack([front_dorsal, back_fingers])
    order = native.ray_depth_order(hand_local, pose, surface, 1.0, 3.0)
    assert order == 'hand_in_front'


def test_non_object_source_target_checks_false_contact_without_false_facing_contradiction(tmp_path):
    img = tmp_path / 'frame.jpg'
    img.write_bytes(b'img')
    manifest = tmp_path / 'manifest.json'
    write(manifest, dict(source_sha256='src-1', frame_count=2, images=[dict(**bound(img), frames=[0, 1])]))
    ann = tmp_path / 'ann.json'
    write(ann, dict(
        schema='contact-source-annotation/v1', packet=bound(manifest),
        annotator=dict(instance='blind', fresh_context=True, saw_delivery=False),
        review=dict(actually_viewed=True, reviewer='blind', notes='hand touches thigh', images=[bound(img)]),
        regions={'unknown': 'none'},
        events=[dict(id='e1', side='left', span=[0, 1], state='contact', target='self', type='touch',
                     visibility='clear', facing='palm', occlusion_order='hand_in_front', region='unknown',
                     body_parts=['palm'], fingers={d: 'curled' for d in ('thumb', 'index', 'middle', 'ring', 'pinky')},
                     source_frames=[0, 1], unknowns=[], notes='resting on own leg away from object')],
    ))
    claims_clean = [dict(side='left', span=[f, f], contact=False, facing='back', occlusion_order='object_in_front',
                         fingers={d: 'open' for d in ('thumb', 'index', 'middle', 'ring', 'pinky')}) for f in (0, 1)]
    rep_ok = compare(ann, dict(schema='contact-delivery-snapshot/v1', source_sha256='src-1', frame_count=2,
                               inputs=[], layers={'smplx': claims_clean}, region_masks={}), tmp_path / 'ok')
    assert rep_ok['findings'] == []

    claims_false_touch = [dict(c, contact=True) for c in claims_clean]
    rep_bad = compare(ann, dict(schema='contact-delivery-snapshot/v1', source_sha256='src-1', frame_count=2,
                                inputs=[], layers={'smplx': claims_false_touch}, region_masks={}), tmp_path / 'bad')
    assert [f['field'] for f in rep_bad['findings']] == ['contact']


def test_handtrack_non_holding_buffer_frames_release_cleanly():
    clip = SimpleNamespace(n=6, valid=np.ones(6, bool),
                           hands=dict(left=np.array(['approach', 'approach', 'hold', 'hold', 'release', 'free'], dtype=object)))
    active = np.zeros((6, 1), bool)
    active[2:4, 0] = True
    targets = dict(left=dict(coverage=np.array([True, True, True, True, False, False]),
                             holding=np.array([False, False, True, True, False, False]),
                             contact_active=active))
    assert local.free_frames(clip, targets, 'left', np.arange(6)).tolist() == [True, True, False, False, False, True]


def test_w_face_with_fractional_touch_share_and_strip_spread():
    """Regression test: w_face > 0 combined with touch_share < 1 and :strip spread evaluates cleanly."""
    from pathlib import Path
    from obj_retarget.humanfit.body import Body
    from obj_retarget.humanfit.objects import Geometry
    from obj_retarget.humanfit.handseq.spec import compile_line
    from scipy.spatial.transform import Rotation
    import pytest
    model = Path(os.environ.get('HMH_SMPLX_MODEL', str(Path(os.environ.get('HMH_DATA_ROOT', 'data')) / 'models/smplx/SMPLX_MALE.pkl')))
    if not model.is_file():
        pytest.skip('SMPL-X model not installed')
    T = 8
    c = SimpleNamespace(smplx_model=str(model), gender='male', n=T, betas=np.zeros(10), expression=np.zeros((T, 10)),
                        scale=1., rotvec=np.zeros((T, 53, 3)))
    hand = Body(c, 'cpu').hands['right']
    box = trimesh.creation.box(extents=[.06, .06, .06])
    pose = np.repeat(np.c_[np.eye(3), [0., 0., .5]][None], T, 0)
    K = np.repeat(np.array([[500., 0, 320], [0, 500, 240], [0, 0, 1.]])[None], T, 0)
    R = np.repeat(Rotation.from_euler('x', 90, degrees=True).as_matrix()[None], T, 0)
    p = np.c_[np.linspace(-.02, .02, T), np.full(T, -.05), np.zeros(T)]
    rows = np.zeros((T, 15, 3))
    with torch.no_grad():
        _, j = hand.place(*(torch.as_tensor(a, dtype=torch.float32) for a in (rows, R, p)), 1.)
    cam = j.numpy()[:, S.OPENPOSE] + pose[:, None, :, 3]
    uv = (cam @ K[0].T)[..., :2] / (cam @ K[0].T)[..., 2:]
    readings = [[dict(rows=rows[t], R_cam=R[t], uv=uv[t], model='exact')] for t in range(T)]
    sc = S.Scene(hand, 1., Geometry(box.vertices, box.faces), pose, K, readings, name='synthetic')
    o = dict(S.O, w_face=0.5, touch_share=0.25, place_steps=2, close_steps=2, carry=False, calibrate=False, apart_hands=0., w_cross=0.)
    sp = S.Spec([compile_line(dict(span=[2, 5], contact='palm:strip @ *', motion='surface'))], '2..5')
    sv, _, rec = S.solve(sc, spec=sp, o=o)
    with torch.no_grad():
        terms = sv.terms('close')
    assert torch.isfinite(terms['contact']).all() and 'close' in rec


def test_seeded_updates_shape_prior_on_frames_without_readings():
    init = dict(R=np.repeat(np.eye(3)[None], 4, 0), p=np.zeros((4, 3)), rows=np.zeros((4, 15, 3)))
    curled = np.ones((4, 15, 3)) * 0.4
    has = np.array([True, False, False, True])
    out = S.seeded(init, dict(rows=curled), has=has)
    np.testing.assert_allclose(out['rows_start'], curled)
    np.testing.assert_allclose(out['rows'][[0, 3]], 0.0)
    np.testing.assert_allclose(out['rows'][[1, 2]], 0.4)


def test_child_handoff_preserves_mtime_when_unchanged(tmp_path):
    import os
    from obj_retarget.video_task import session as VS
    write(tmp_path / 'input.json', dict(video=dict(path='/tmp/v.mp4'), asset=dict()))
    write(tmp_path / 'session.json', dict(stages={}, frozen_stats=[]))
    target = tmp_path / 'bench' / 'handoff.json'
    VS.child_handoff(tmp_path, target)
    old_ns = target.stat().st_mtime_ns - 5_000_000_000
    os.utime(target, ns=(old_ns, old_ns))
    VS.child_handoff(tmp_path, target)
    assert target.stat().st_mtime_ns == old_ns
