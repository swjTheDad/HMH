"""Synthetic HandTrack interchange, sliding contact, final-skin fit and legacy compatibility."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import trimesh

from obj_retarget.humanfit.handtrack import (CONTACT, PATCH_SAMPLES, HandTrack, ContactPlan, HandPatches, patch_gap,
                                            contact_energy, oppose_energy, penetration_energy, patches,
                                            compose_rows, rows_energy, load_tracks, RegionSurface)


def track(n=7, side='right', solved=True, contacts=None):
    contacts = copy.deepcopy(contacts or [])
    a = dict(frame_ids=np.arange(n, dtype=np.int64), valid=np.ones(n, bool),
             rotation=np.repeat(np.eye(3, dtype=np.float32)[None], n, 0), position=np.zeros((n, 3), np.float32),
             rows=np.zeros((n, 15, 3), np.float32), contact_active=np.ones((n, len(contacts)), bool),
             sigma_position_mm=np.full(n, 5., np.float32), sigma_rotation_deg=np.full(n, 10., np.float32),
             sigma_rows_deg=np.full((n, 15), 10., np.float32))
    return HandTrack(a, dict(version='handtrack-v1', side=side, solved=solved, scale_s=1., object_scale=1.,
                            object_mesh='/synthetic/mesh.obj', contacts=contacts, anchors={}, spec='contact on a box', solver=dict(name='synthetic')))


def test_loader_roundtrip_and_independent_coverage(tmp_path):
    t = track()
    t.arrays['valid'][2] = False
    t.save(tmp_path / 'hand.npz')
    out = HandTrack.load(tmp_path / 'hand.npz', n=7, scale_s=1., object_mesh='/synthetic/mesh.obj')
    for k, a in t.arrays.items():
        np.testing.assert_array_equal(out.arrays[k], a)
    assert out.meta == t.meta and len(load_tracks(tmp_path)) == 1
    t.save(tmp_path / 'overlap.npz')
    with pytest.raises(ValueError, match='overlapping'):
        load_tracks(tmp_path)


def test_atomic_plan_tracks_cannot_mix_and_verify_object_motion(tmp_path):
    from obj_retarget.video_task.contract import bound
    motion = tmp_path / 'motion.npz'
    np.savez(motion, poses=np.eye(4))
    for name in ('original', 'alternative'):
        folder = tmp_path / name
        folder.mkdir()
        for side in ('left', 'right'):
            track(side=side).save(folder / f'{side}.npz')
        (folder / 'handseq_plan.json').write_text(json.dumps(dict(object=bound(motion),
            paths=[bound(p) for p in folder.iterdir()])))
    a, b = tmp_path / 'original', tmp_path / 'alternative'
    assert len(load_tracks(a, object_motion=motion)) == 2
    with pytest.raises(ValueError, match='one complete'):
        load_tracks([a / 'left.npz', b / 'right.npz'])
    np.savez(motion, poses=np.eye(4) * 2)
    with pytest.raises(ValueError, match='selected object motion'):
        load_tracks(a, object_motion=motion)


def test_schedule_preserves_changed_contact_boundaries():
    from obj_retarget.humanfit.pipeline import schedule
    tr = track(7, contacts=[dict(id='p', part='palm', region='F1', mode='surface')])
    tr.arrays['contact_active'][:3] = False
    clip = toy_clip(7)
    clip.hands['right'][5:] = 'free'
    _, targets = schedule(clip, toy_body(), [], [], .3, hand_tracks=[tr])
    assert targets['right']['holding'].all()  # Old covered but undeclared frames still need an audit.
    tr.meta['spec'] = json.dumps([dict(span=[0, 2], motion='free')])
    _, targets = schedule(clip, toy_body(), [], [], .3, hand_tracks=[tr])
    assert targets['right']['holding'].tolist() == [False, False, False, True, True, True, True]


@pytest.mark.parametrize('field,value,match', [
    ('side', 'camera-left', 'anatomical'), ('scale_s', 0., 'scene units'), ('solved', 'true', 'boolean'),
    ('version', 'unknown', 'version'), ('object_mesh', 'relative.obj', 'absolute'),
])
def test_loader_rejects_bad_metadata(field, value, match):
    t = track(); t.meta[field] = value
    with pytest.raises(ValueError, match=match):
        t.validate()


@pytest.mark.parametrize('key,change,match', [
    ('frame_ids', lambda a: a * 2, 'contiguous'), ('frame_ids', lambda a: a.astype(np.int32), 'int64'),
    ('rows', lambda a: a[:, :14], 'shape'), ('position', lambda a: a * np.nan, 'nonfinite'),
    ('rotation', lambda a: -a, r'SO\(3\)'), ('sigma_rows_deg', lambda a: a * 0, 'positive'),
    ('contact_active', lambda a: np.zeros((len(a), 1), bool), 'shape'),
])
def test_loader_rejects_bad_arrays(key, change, match):
    t = track(); t.arrays[key] = change(t.arrays[key])
    with pytest.raises(ValueError, match=match):
        t.validate()


def test_loader_checks_units_frames_names_anchors_and_oppose():
    t = track()
    for options in (dict(scale_s=2.), dict(object_scale=2.), dict(object_mesh='/other.obj'), dict(n=3), dict(side='left')):
        with pytest.raises(ValueError):
            t.validate(**options)
    c = dict(id='a', part='middle.pad.1-2', region='B1-B10', mode='attach')
    t = track(contacts=[c])
    with pytest.raises(ValueError, match='anchors'):
        t.validate()
    t.meta['anchors']['a'] = np.zeros((PATCH_SAMPLES, 3)).tolist()
    t.validate()
    t.meta['contacts'][0]['part'] = 'middle.pad.3'
    with pytest.raises(ValueError, match='expected palm'):
        t.validate()
    t = track(contacts=[dict(id='o', relation='oppose', a='missing', b='other')])
    with pytest.raises(ValueError, match='reference'):
        t.validate()
    c['mode'] = 'surface'
    t = track(contacts=[c, dict(c, id='b'), dict(id='o', relation='oppose', a='a', b='b')])
    t.arrays['contact_active'][:, 0] = False
    with pytest.raises(ValueError, match='both referenced'):
        t.validate()


def toy_clip(n):
    from obj_retarget.humanfit.clip import Clip
    c = Clip()
    c.n, c.fps, c.valid = n, 30., np.ones(n, bool)
    c.hands = {s: np.array(['hold'] * n, dtype=object) for s in ('left', 'right')}
    return c


def toy_body():
    same = lambda x: torch.as_tensor(x, dtype=torch.float32)
    return SimpleNamespace(device='cpu', hands={s: SimpleNamespace(relaxed=lambda: torch.zeros(15, 3), components=same, rotations=same)
                                               for s in ('left', 'right')})


def test_schedule_per_frame_targets_no_resolve_and_saved_metadata(tmp_path):
    from obj_retarget.humanfit.pipeline import schedule, save_schedule, load_schedule
    n = 7
    tr = track(n)
    tr.arrays['position'][:, 2] = np.linspace(0, .1, n)
    tr.arrays['rows'][:, :, 0] = np.linspace(0, .5, n)[:, None]
    def forbidden(*args):
        raise AssertionError('solved input must not run Track')
    c = toy_clip(n); c.hands['right'][:] = 'free'  # target coverage does not imply holding
    fingers, targets = schedule(c, toy_body(), [], [], .3, forbidden, [tr])
    assert np.allclose(fingers['right'], tr.arrays['rows'])
    np.testing.assert_allclose(targets['right']['position'], tr.arrays['position'])
    assert targets['right']['coverage'].all() and not targets['right']['holding'].any()
    assert (targets['right']['confidence_position'] == .04).all()
    assert not targets['right']['stay'].any()
    save_schedule(tmp_path / 'schedule.npz', fingers, targets)
    f, t = load_schedule(tmp_path / 'schedule.npz')
    for side in targets:
        for k in targets[side]:
            np.testing.assert_array_equal(t[side][k], targets[side][k])
    assert np.allclose(f['right'], fingers['right'])


def test_unsolved_runs_only_valid_coverage_and_holes_use_old_path():
    from obj_retarget.humanfit.pipeline import schedule
    from obj_retarget.humanfit.handtrack_schedule import uncovered_clip
    tr = track(solved=False)
    tr.arrays['valid'][3] = False
    tr.arrays['rows'][:] = .2
    c = toy_clip(7)
    legacy = uncovered_clip(c, [tr])
    assert legacy.segments('right') == [(3, 3)]
    grip = dict(side='right', holding=[3, 3], span=[3, 3], fingers=np.full((15, 3), .7), position=np.zeros(3), rotation=np.eye(3))
    seen = []
    def refine(side, frames, grips, rows, position, rotation, phase):
        seen.append((frames, phase))
        return rows, position, rotation
    f, g = schedule(c, toy_body(), [grip], [], .3, refine, [tr])
    assert np.allclose(f['right'][3], .7)
    assert np.allclose(f['right'][tr.arrays['valid']], .2)
    tracked = [frames for frames, p in seen if 'coverage' in p]
    assert [x.tolist() for x in tracked] == [[0, 1, 2], [4, 5, 6]]
    assert not g['right']['coverage'][3]


def test_boundary_blends_existing_windows_without_aperture_on_covered_frames():
    from obj_retarget.humanfit.pipeline import schedule
    c = toy_clip(9)
    c.hands['right'][:] = ['free', 'approach', 'approach', 'hold', 'hold', 'hold', 'release', 'release', 'free']
    t = track(3); t.arrays['frame_ids'] += 3; t.arrays['rows'][:, :, 0] = .5
    f, g = schedule(c, toy_body(), [], [], .3, hand_tracks=[t])
    assert np.allclose(f['right'][3:6], t.arrays['rows'])
    assert 0 < f['right'][1, 0, 0] < f['right'][2, 0, 0] < .5
    assert .5 > f['right'][6, 0, 0] > f['right'][7, 0, 0] > 0
    assert not g['right']['coverage'][[1, 2, 6, 7]].any()


def test_a_patch_touches_where_its_nearest_quarter_does():
    from obj_retarget.humanfit.handtrack import CONTACT, contact_energy, patch_gap
    near = torch.zeros(1, 32, 3)                                    # a palm across a pole: a quarter of it on the surface,
    points = near.clone(); points[0, 8:, 1] = .012                   # the rest 12 mm off on either side
    assert float(patch_gap(points, near)) < 1e-6
    assert float(contact_energy(points, near, 'surface', 1.)) < 1e-6
    assert float(((points - near) / (CONTACT.gap_mm / 1000)).square().sum(-1).mean()) > 10   # every sample flush would press it in
    assert float(contact_energy(points, near, 'attach', 1., anchors=near)) > 10              # attach: every sample keeps its anchor
    lifted = points.clone(); lifted[0, :, 1] += .006                 # the whole patch 6 mm off: no touch
    assert float(patch_gap(lifted, near)) > .005 and float(contact_energy(lifted, near, 'surface', 1.)) > 3


def test_uncovered_edges_ease_the_fingers_into_the_free_hand():
    from obj_retarget.humanfit.handtrack_schedule import EDGE
    from obj_retarget.humanfit.pipeline import schedule
    n = 2 * EDGE + 6
    c = toy_clip(n)
    c.hands['right'][:] = 'free'                                   # the track covers free frames: no near window at its edges
    t = track(3); t.arrays['frame_ids'] += EDGE + 1; t.arrays['rows'][:, :, 0] = .5
    f, g = schedule(c, toy_body(), [], [], .3, hand_tracks=[t])
    lo, hi = EDGE + 1, EDGE + 3
    assert np.allclose(f['right'][lo:hi + 1], t.arrays['rows'])
    before, after = f['right'][lo - EDGE:lo, 0, 0], f['right'][hi + 1:hi + 1 + EDGE, 0, 0]
    assert np.all(np.diff(before) > 0) and 0 < before[0] and before[-1] < .5      # easing in toward the edge
    assert np.all(np.diff(after) < 0) and 0 < after[-1] and after[0] < .5
    assert np.allclose(f['right'][:lo - EDGE], 0) and np.allclose(f['right'][hi + 1 + EDGE:], 0)
    weight = g['right']['weight']                                 # the wrist target eases out over the same frames
    assert np.all(np.diff(weight[lo - EDGE:lo]) > 0) and np.all(np.diff(weight[hi + 1:hi + 1 + EDGE]) < 0)
    assert not weight[:lo - EDGE].any() and not weight[hi + 1 + EDGE:].any() and weight[lo - 1] < 1


def test_a_free_hand_after_its_track_keeps_its_own_motion_while_the_offset_fades():
    from obj_retarget.humanfit.handtrack_schedule import EDGE
    from obj_retarget.humanfit.pipeline import schedule
    from obj_retarget.humanfit.body import WRISTS
    from scipy.spatial.transform import Rotation
    n = EDGE + 6
    c = toy_clip(n)
    c.hands['right'][:] = 'free'
    c.object_pose = np.repeat(np.eye(4)[None], n, 0)
    c.object_pose[:, :3, 3] = [.1, 0., 1.]                           # a still object, off the camera's origin
    joints = np.zeros((n, 22, 3))
    joints[:, WRISTS['right']] = np.stack([.05 * np.arange(n), np.zeros(n), np.ones(n)], 1)   # the hand moves away 5 cm a frame
    turns = Rotation.from_rotvec(np.stack([np.zeros(n), .05 * np.arange(n), np.zeros(n)], 1)).as_matrix()   # and turns
    start = dict(joints=joints, wrists=dict(left=np.repeat(np.eye(3)[None], n, 0), right=turns))
    hi = 3
    t = track(hi + 1)
    edge_offset = np.array([0., .02, 0.])                            # the track had the wrist 2 cm off the start
    t.arrays['position'][:] = c.to_object(hi, joints[hi, WRISTS['right']] + edge_offset)
    edge_turn = Rotation.from_rotvec([.3, 0., 0.]).as_matrix()       # and turned 17 deg in the hand's own frame
    t.arrays['rotation'][:] = (c.object_pose[hi, :3, :3].T @ turns[hi] @ edge_turn).astype(np.float32)
    f, g = schedule(c, toy_body(), [], [], .3, hand_tracks=[t], start=start)
    for k in range(1, EDGE + 1):
        frame = hi + k
        u = 1 - k / (EDGE + 1); w = u * u * (3 - 2 * u)
        wrist = c.to_camera(frame, g['right']['position'][frame])
        np.testing.assert_allclose(wrist, joints[frame, WRISTS['right']] + w * edge_offset, atol=1e-5)
        hand = c.object_pose[frame, :3, :3] @ g['right']['rotation'][frame]
        local = Rotation.from_matrix(turns[frame].T @ hand).as_rotvec()
        np.testing.assert_allclose(local, [.3 * w, 0., 0.], atol=1e-4)
    assert not g['right']['weight'][hi + EDGE + 1:].any()


def flat_hand():
    # A small patch on a box face, translated tangentially along its length.
    v = np.array([[-.005, -.02, -.005], [.005, -.02, -.005], [.005, -.02, .005], [-.005, -.02, .005]])
    return SimpleNamespace(side='right', rest_vertices=v, rest_faces=np.array([[0, 1, 2], [0, 2, 3]]),
                           rest_normals=np.tile([0., -1., 0.], (4, 1)), palm_normal=np.array([0., -1., 0.]), segment=np.zeros(4, int))


def box_regions():
    from obj_retarget.humanfit.regions import Regions
    mesh = trimesh.creation.box(extents=[.04, .04, .5])
    return Regions(mesh.vertices, mesh.faces, 1.)


def test_surface_slide_has_no_tangent_penalty_attach_detects_accumulated_slip():
    hand, r = flat_hand(), box_regions()
    c = dict(id='p', part='palm', region='B1-B10', mode='surface')
    plan = ContactPlan(hand, r, [c])
    v = np.repeat(hand.rest_vertices[None], 11, 0)
    v[:, :, 2] += np.linspace(0, .1, len(v))[:, None]
    x = torch.tensor(v, dtype=torch.float32, requires_grad=True)
    active = np.ones((len(v), 1), bool)
    energy, detail = plan.evaluate(x, active, 1.)
    assert energy.max() < 1e-8
    energy.sum().backward()
    assert x.grad.abs().max() < 1e-3
    a = patches(hand)['palm'].sample(v[0])
    attach = ContactPlan(hand, r, [dict(c, mode='attach')], dict(p=a.tolist()))
    e, d = attach.evaluate(x, active, 1.)
    assert float(d['p']['slip_mm'][-1]) == pytest.approx(100., abs=.01)
    assert e[-1] > 1000 and e[0] < 1e-8
    # Final skin must be evaluated anew, rather than trusting the target hand model.
    displaced = x.detach() + torch.tensor([0., -.006, 0.])
    assert float(plan.evaluate(displaced, active, 1.)[0].mean()) == pytest.approx(4., rel=1e-4)
    assert plan.evaluate(displaced, np.zeros_like(active), 1.)[0].sum() == 0


def test_region_band_clipping_does_not_attract_to_discrete_samples():
    from obj_retarget.humanfit.regions import Regions
    pole = trimesh.creation.cylinder(radius=.02, height=.8, sections=32)
    regions = Regions(pole.vertices, pole.faces, 1.)
    region = RegionSurface(regions, 'B3-B6')
    points = np.array([[.02, 0., -.1], [.02, 0., 0.]])
    y, _ = region.nearest(points)
    assert np.allclose(points, y, atol=1e-8)
    y, _ = region.nearest(np.array([[.02, 0., .35]]))
    assert y[0, 2] <= .08 + 1e-8  # upper band edge, not the uncut triangle


def test_area_sample_count_cached_and_area_weighted():
    h = flat_hand()
    p = patches(h)['palm']
    assert p is patches(h)['palm'] and len(p.triangles) == PATCH_SAMPLES
    assert np.allclose(p.barycentric.sum(1), 1)
    # Two disjoint skin triangles have an area ratio of one to nine.
    h.rest_vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 1], [10, 0, 0], [13, 0, 0], [10, 0, 3.]])
    h.rest_faces = np.array([[0, 1, 2], [3, 4, 5]])
    h.rest_normals = np.tile([0., -1., 0.], (6, 1)); h.segment = np.zeros(6, int)
    p = HandPatches(h)['palm']
    assert (p.sample(h.rest_vertices)[:, 0] > 5).sum() >= 27


def test_oppose_orientation_and_gradient_and_free_penetration():
    a = torch.tensor([[-.02, 0., 0.]], requires_grad=True)
    b = torch.tensor([[.02, 0., 0.]])
    left, right = torch.tensor([[-1., 0., 0.]]), torch.tensor([[1., 0., 0.]])
    assert oppose_energy(a, b, left, right) == 0
    bad = oppose_energy(a, b, right, left)
    assert bad > 3
    tilted = torch.tensor([[.2, .98, 0.]])
    e = oppose_energy(a, b, tilted, right)
    e.sum().backward()
    assert a.grad.isfinite().all() and a.grad.abs().sum() > 0
    x = torch.zeros(1, PATCH_SAMPLES, 3)
    assert contact_energy(x, None, 'free', 1.) == 0


def test_oppose_ignores_offsets_along_both_surfaces():
    r = .0125                                   # a pole along z: the palm at angle 0, a finger pad 150 deg round it
    ring = lambda deg, z: (torch.tensor([[r * np.cos(np.radians(deg)), r * np.sin(np.radians(deg)), z]]),
                           torch.tensor([[np.cos(np.radians(deg)), np.sin(np.radians(deg)), 0.]]))
    (ya, na), (yb, nb) = ring(0, 0.), ring(150, .07)            # 7 cm further along the pole
    assert oppose_energy(ya, yb, na, nb) == 0
    (yb, nb) = ring(20, .07)                                    # on the palm's side of the pole: no squeeze
    assert oppose_energy(ya, yb, na, nb) > .02
    up, down = torch.tensor([[0., 0., 1.]]), torch.tensor([[0., 0., -1.]])
    top, bottom = torch.tensor([[0., 0., .1]]), torch.tensor([[.15, .05, -.1]])   # opposite faces of a box, 16 cm apart
    assert oppose_energy(top, bottom, up, down) == 0
    side = torch.tensor([[.05, 0., .1]], requires_grad=True)                         # side by side on one face
    e = oppose_energy(top, side, up, up)
    e.sum().backward()
    assert e > .1 and side.grad.isfinite().all()
    assert penetration_energy(torch.tensor([[-.005]]), 1.) > 0
    assert penetration_energy(torch.tensor([[-.0005]]), 1.) == 0
    assert penetration_energy(torch.ones(1, 1), 1., torch.tensor([[.008]])) > 0


def test_rows_are_right_local_so3_and_uncertainties_control_cost():
    from pytorch3d.transforms import axis_angle_to_matrix
    q = torch.zeros(2, 15, 3); q[:, :, 0] = .8
    d = torch.zeros_like(q); d[:, :, 1] = .1; d.requires_grad_()
    actual = compose_rows(q, d)
    expected = axis_angle_to_matrix(q) @ axis_angle_to_matrix(d)
    assert torch.allclose(axis_angle_to_matrix(actual), expected, atol=1e-6)
    sigma = torch.ones(2, 15) * 10
    sigma[1] *= 2
    e = rows_energy(d, sigma)
    assert float(e[0] / e[1]) == pytest.approx(4.)
    actual.square().sum().backward()
    assert d.grad.isfinite().all()


@pytest.fixture(scope='module')
def anatomy():
    from obj_retarget.humanfit.body import Body
    model = Path(os.environ.get('HMH_SMPLX_MODEL', str(Path(os.environ.get('HMH_DATA_ROOT', 'data')) / 'models/smplx/SMPLX_MALE.pkl')))
    if not model.is_file():
        pytest.skip('SMPL-X model not installed')
    c = SimpleNamespace(smplx_model=str(model), gender='male', n=5, betas=np.zeros(10), expression=np.zeros((5, 10)),
                        scale=1., rotvec=np.zeros((5, 53, 3)))
    return Body(c, 'cpu')


def test_real_anatomy_all_contract_patches_share_full_skin_samples(anatomy):
    for side, h in anatomy.hands.items():
        for name in ['palm'] + [f'{d}.{kind}.{k}' for d in ('thumb', 'index', 'middle', 'ring', 'pinky')
                                for kind in ('pad', 'side', 'back') for k in range(3)]:
            p = patches(h)[name]
            assert p.sample(h.rest_vertices).shape == (PATCH_SAMPLES, 3)
        assert patches(h)['middle.pad.1-2'].sample(h.rest_vertices).shape == (PATCH_SAMPLES, 3)


def test_track_initial_guess_keeps_sliding_surface_without_slip_or_stay(anatomy):
    from obj_retarget.humanfit.objects import Geometry
    from obj_retarget.humanfit.track import Track, DEFAULTS
    from obj_retarget.humanfit.body import WRISTS, ELBOWS
    hand, n = anatomy.hands['right'], 5
    box = trimesh.creation.box(extents=[1., .04, 1.])
    geometry = Geometry(box.vertices, box.faces)
    clip = toy_clip(n)
    clip.object_vertices, clip.object_faces = geometry.vertices, geometry.faces
    clip.object_pose = np.repeat(np.eye(4)[None], n, 0)
    clip.K = np.repeat(np.array([[500., 0, 320], [0, 500, 240], [0, 0, 1.]])[None], n, 0)
    clip.keypoints, clip.keypoint_scores = np.zeros((n, 17, 2)), np.zeros((n, 17))
    position = np.zeros((n, 3))
    position[:, 1] = .02 - patches(hand)['palm'].sample(hand.rest_vertices)[:, 1].mean() + .003
    position[:, 2] = np.linspace(0, .1, n)
    rotation = np.repeat(np.eye(3)[None], n, 0)
    rows = np.zeros((n, 15, 3))
    joints = np.zeros((n, 127, 3))
    joints[:, WRISTS['right']] = position
    joints[:, ELBOWS['right']] = position + [.25, 0, 0]
    phase = dict(hold=np.ones(n, bool), approach=np.zeros(n), release=np.zeros(n), regrip=np.zeros(n, bool),
                 coverage=np.ones(n, bool), stay=np.ones(n), digits=np.full(n, 5),
                 contacts_json=json.dumps(dict(contacts=[dict(id='p', part='palm', mode='surface', region='B1-B10')], anchors={})),
                 contact_active=np.ones((n, 1), bool), sigma_position_mm=np.full(n, 5.), sigma_rotation_deg=np.full(n, 10.),
                 sigma_rows_deg=np.full((n, 15), 10.))
    weights = dict.fromkeys(DEFAULTS['weights'], 0.); weights.update(handtrack=1., handtrack_target=1.)
    p = Track(clip, anatomy, geometry, 'right', np.arange(n), [], rows, position, rotation, 1., dict(joints=joints), phase,
              options=dict(iterations=8, voxel_mm=5., weights=weights))
    before, terms = p.terms()
    assert terms['slip'] == 0 and terms.get('stay', 0) == 0 and terms['contact'] == 0 and terms['touch'] == 0
    r, t, R, result = p.run()
    assert np.isfinite(r).all() and np.isfinite(t).all()
    assert np.linalg.norm(t[-1] - t[0]) == pytest.approx(.1, abs=.003)
    assert result['terms']['handtrack'] < float(terms['handtrack'])


def fit_fixture(body):
    from obj_retarget.humanfit.pipeline import schedule
    from obj_retarget.humanfit.body import WRISTS
    from obj_retarget.humanfit.objects import Geometry
    n = body.n
    c = toy_clip(n)
    c.rotvec = np.zeros((n, 53, 3)); c.root_translation = np.tile([0., 0., 3.], (n, 1))
    c.root_translation[:, 2] += np.linspace(0, .1, n)
    c.size = (32, 32)
    c.K = np.repeat(np.array([[30., 0, 16], [0, 30., 16], [0, 0, 1.]])[None], n, 0)
    c.people = np.ones((n, 32, 32), bool); c.object_mask = np.zeros_like(c.people)
    c.keypoints = np.full((n, 17, 2), 16.); c.keypoint_scores = np.zeros((n, 17))
    c.depth = None
    c.feet = {s: np.array(['airborne'] * n, dtype=object) for s in ('left', 'right')}
    c.floor_point = np.tile([0., 2., 0.], (n, 1)); c.floor_normal = np.tile([0., -1., 0.], (n, 1))
    c.up, c.support_point, c.support_normal, c.support_axes, c.support_half = c.floor_normal, c.floor_point, c.floor_normal, None, None
    c.object_pose = np.repeat(np.eye(4)[None], n, 0)
    rv, root, ids = body.tensor(c.rotvec), torch.eye(3, device=body.device).expand(n, 3, 3), torch.arange(n, device=body.device)
    with torch.no_grad():
        v, j = body(root, rv, body.tensor(c.root_translation), ids)
    patch = patches(body.hands['right'])['middle.pad.2'].sample(v[0, body.hands['right'].vertices]).cpu().numpy()
    mesh = trimesh.creation.box(extents=[1., .04, 1.])
    mesh.apply_translation([patch[:, 0].mean(), patch[:, 1].mean() - .02 - .006, patch[:, 2].mean()])
    c.object_vertices, c.object_faces = mesh.vertices, mesh.faces
    tr = track(n, contacts=[dict(id='p', part='middle.pad.2', region='B1-B10', mode='surface')])
    tr.arrays['position'][:] = j[:, WRISTS['right']].cpu().numpy()
    tr.arrays['valid'][0] = False
    fingers, targets = schedule(c, body, [], [], .3, hand_tracks=[tr])
    # Test the target/final-skin link without unrelated free-hand finger changes.
    fingers['right'][:] = 0.
    geometry = Geometry(mesh.vertices, mesh.faces)
    return c, fingers, targets, geometry


def test_fit_uses_final_skin_finger_residual_and_surface_motion(anatomy):
    from obj_retarget.humanfit.fit import Problem, DEFAULTS
    from obj_retarget.humanfit.body import ROTVEC_BASE
    c, f, g, geometry = fit_fixture(anatomy)
    weights = dict.fromkeys(DEFAULTS['weights'], 0.); weights.update(handtrack=1., handtrack_rows=1.)
    p = Problem(c, anatomy, geometry.body_grid(.05, .01, 'cpu'), f, 'fit', grips=g,
                options=dict(iterations=2, place_iterations=0, surface_points=30, cover_points=10, weights=weights))
    total, terms = p.terms()
    assert torch.isfinite(total)
    total.backward()
    assert p.d_fingers['right'].grad.isfinite().all()
    assert p.d_fingers['right'].grad[0].abs().sum() == 0  # invalid target keeps the old path
    assert p.d_fingers['right'].grad[1:].abs().sum() > 0
    assert 'left' not in p.d_fingers
    # Only covered fingers can change, even with nonzero residual storage elsewhere.
    with torch.no_grad():
        p.d_fingers['right'][:] = .01
    rv = p.state()[1]
    base = ROTVEC_BASE['right']
    assert torch.equal(rv[0, base:base + 15], p.rv0[0, base:base + 15])
    assert not torch.equal(rv[1, base:base + 15], p.rv0[1, base:base + 15])
    out = p.solve(log=lambda text: None)
    assert np.isfinite(out['total'])
    final = p.result()
    assert np.isfinite(final['vertices']).all()
    # No stay/slip term is manufactured by a moving surface target.
    assert 'stay' not in out['terms'] and 'slip' not in out['terms']


def test_fit_without_a_person_floor_has_no_floor_terms(anatomy):
    """A scene without the floor the person stands on (only the upper body over a table): no floor, penetration or
    balance; with one under the feet, both pull."""
    from obj_retarget.humanfit.fit import Problem
    c, f, g, geometry = fit_fixture(anatomy)
    n = c.n
    with torch.no_grad():
        _, j = anatomy(torch.eye(3, device=anatomy.device).expand(n, 3, 3), anatomy.tensor(c.rotvec), anatomy.tensor(c.root_translation),
                       torch.arange(n, device=anatomy.device))
    j = j.cpu().numpy()
    up = j[:, 0] - j[:, [60, 61, 62, 63, 64, 65]].mean(1)                  # from the feet to the pelvis
    c.floor_normal = up / np.linalg.norm(up, axis=1, keepdims=True)
    c.floor_point = j[:, 0]                                             # through the pelvis: the feet below it
    c.feet = {s: np.array(['unknown'] * n, dtype=object) for s in ('left', 'right')}
    options = dict(iterations=2, place_iterations=0, surface_points=30, cover_points=10)
    problem = lambda: Problem(c, anatomy, geometry.body_grid(.05, .01, 'cpu'), f, 'fit', grips=g, options=options)
    on = problem().terms()[1]
    assert on['penetration'] > 0 and on['floor'] > 0
    c.floor_point = c.floor_normal = None
    off = problem().terms()[1]
    assert off['penetration'] == 0 and off['floor'] == 0 and off['balance'] == 0
    assert np.isfinite(float(off['slide'])) and torch.isfinite(sum(off.values()))


def test_patch_audit_anchors_export_preserve_modes_and_final_skin(anatomy, tmp_path):
    from obj_retarget.humanfit.handtrack_audit import evaluate, adapt_tips
    from obj_retarget.humanfit import anchors
    from obj_retarget.humanfit.body import WRISTS
    c, f, g, geometry = fit_fixture(anatomy)
    n = c.n
    with torch.no_grad():
        v, j = anatomy(torch.eye(3).expand(n, 3, 3), anatomy.tensor(c.rotvec), anatomy.tensor(c.root_translation), torch.arange(n))
    motion = dict(vertices_camera=v.numpy(), joints_camera=j.numpy(), global_scale=1., frame_ids=np.arange(n), fps=30.)
    rows, exported = evaluate(c, anatomy, motion, g, 1.)
    assert np.allclose(rows['right_track_surface_mm'][1:], rows['right_track_surface_mm'][1], atol=1e-3)
    assert np.isnan(rows['right_track_attach_mm']).all()
    held = anchors.grip_anchors(c, anatomy, geometry, [], g, 1.)
    adapt_tips(held, exported, c, motion, 1.)
    anchors.save(tmp_path / 'anchors.npz', held, .5, anatomy)
    anchors.export(tmp_path, tmp_path / 'anchors.npz', motion, np.repeat(np.eye(4)[None], n, 0), c.object_pose)
    with np.load(tmp_path / 'contact_targets.npz', allow_pickle=False) as z:
        assert 'middle.pad.2' in str(z['right_patch_contacts_json'])
        assert 'surface' in str(z['right_patch_contacts_json'])
        assert z['right_patch_adapter_note'].dtype.kind == 'U'
        np.testing.assert_allclose(z['right_patch_targets_obj'], held['right']['patch_targets'] / .5)
        assert z['right_patch_coverage'].tolist() == [False, True, True, True, True]


def test_tip_adapter_projects_a_patch_center_back_to_its_surface():
    from obj_retarget.humanfit.anchors import TIP_IDS
    from obj_retarget.humanfit.handtrack_audit import adapt_tips

    box = trimesh.creation.box(extents=[.1, .1, .2])
    clip = SimpleNamespace(object_vertices=box.vertices, object_faces=box.faces, object_pose=np.eye(4)[None])
    anchors = np.zeros((1, 5, 3))
    weights = np.zeros((1, 5))
    held = {'right': dict(anchors=anchors, weights=weights, tips=anchors.copy(), grip=np.zeros(1, int))}
    samples = np.repeat(np.array([[.05, .02, 0], [.02, .05, 0]]), PATCH_SAMPLES // 2, axis=0)
    assert trimesh.proximity.closest_point(box, samples.mean(axis=0, keepdims=True))[1][0] > .001
    contact = dict(mode='surface', part='middle.pad.2', region='B1-B10')
    patch = dict(patch_coverage=np.ones(1, bool), patch_active=np.ones((1, 1), bool),
                 patch_contacts_json=json.dumps(dict(contacts=[contact])), patch_targets=samples[None, None],
                 patch_gap_mm=np.ones((1, 1)))
    vertices = np.zeros((1, max(TIP_IDS['right']) + 1, 3))
    vertices[0, TIP_IDS['right'][2]] = [.05, .035, 0]
    adapt_tips(held, {'right': patch}, clip, dict(vertices_camera=vertices), 1.)

    assert weights[0, 2] > 0
    assert trimesh.proximity.closest_point(box, anchors[0, 2:3])[1][0] < 1e-7
    np.testing.assert_array_equal(held['right']['patch_targets'][0, 0], samples)


def test_fit_grips_only_visits_uncovered_intervals(monkeypatch):
    from obj_retarget.humanfit import pipeline
    from obj_retarget.humanfit.handtrack_schedule import uncovered_clip
    c = toy_clip(7)
    c.hands['left'][:] = 'free'
    tr = track(3); tr.arrays['frame_ids'] += 2
    seen = []
    def interval(clip, body, geometry, side, span, keys, size, joints, options, log):
        seen.append((side, span))
        return [], []
    monkeypatch.setattr(pipeline, 'interval_grips', interval)
    pipeline.fit_grips(uncovered_clip(c, [tr]), None, None, [], 1., None, {})
    assert seen == [('right', (0, 1)), ('right', (5, 6))]


def test_audit_attach_keeps_start_anchors_through_sliding(anatomy):
    from obj_retarget.humanfit.handtrack_audit import evaluate
    c, f, g, geometry = fit_fixture(anatomy)
    n = c.n
    with torch.no_grad():
        v, j = anatomy(torch.eye(3).expand(n, 3, 3), anatomy.tensor(c.rotvec), anatomy.tensor(c.root_translation), torch.arange(n))
    meta = json.loads(str(g['right']['contacts_json']))
    contact = meta['contacts'][0]; contact['mode'] = 'attach'
    anchor = patches(anatomy.hands['right'])[contact['part']].sample(v[1, anatomy.hands['right'].vertices]).numpy()
    meta['anchors'][contact['id']] = anchor.tolist()
    g['right']['contacts_json'] = np.asarray(json.dumps(meta))
    rows, exports = evaluate(c, anatomy, dict(vertices_camera=v.numpy()), g, 1.)
    assert rows['right_track_attach_mm'][1] == pytest.approx(0., abs=.001)
    assert rows['right_track_attach_mm'][-1] == pytest.approx(75., abs=.001)
    np.testing.assert_allclose(exports['right']['patch_targets'][1], exports['right']['patch_targets'][-1])


def test_hand_boards_with_only_track_coverage(monkeypatch, tmp_path):
    from obj_retarget.humanfit import boards
    seen = []
    def row(scene, frame, side, key, rows):
        seen.append((side, frame))
        return np.zeros((2, 4, 3), np.uint8)
    monkeypatch.setattr(boards, 'hand_row', row)
    out = boards.hands(SimpleNamespace(), [], [], dict(right_track_coverage=np.ones(5, bool)), tmp_path / 'hands.jpg')
    assert Path(out).is_file() and seen == [('right', 0), ('right', 2), ('right', 4)]


def test_loader_rejects_region_typo_before_geometry_is_available():
    t = track(contacts=[dict(id='p', part='palm', mode='surface', region='unknown')])
    with pytest.raises(ValueError, match='region name'):
        t.validate()


def test_free_relations_do_not_dilute_other_contacts():
    h, r = flat_hand(), box_regions()
    c = dict(id='p', part='palm', region='B1-B10', mode='surface')
    points = torch.tensor(h.rest_vertices[None] + [0, -.006, 0], dtype=torch.float32)
    alone = ContactPlan(h, r, [c]).evaluate(points, np.ones((1, 1), bool), 1.)[0]
    free = dict(id='f', part='palm', mode='free')
    both = ContactPlan(h, r, [c, free]).evaluate(points, np.ones((1, 2), bool), 1.)[0]
    assert torch.equal(alone, both)


def test_boundary_uses_refined_unsolved_endpoint():
    from obj_retarget.humanfit.pipeline import schedule
    c = toy_clip(5)
    c.hands['right'][:] = ['approach', 'hold', 'hold', 'hold', 'release']
    t = track(3, solved=False); t.arrays['frame_ids'] += 1
    def refine(side, frames, grips, rows, pos, rot, phase):
        rows = rows.copy(); rows[:, :, 0] = .5
        return rows, pos + .1, rot
    f, g = schedule(c, toy_body(), [], [], .3, refine, [t])
    assert f['right'][0, 0, 0] == pytest.approx(.25)
    assert f['right'][-1, 0, 0] == pytest.approx(.25)
    np.testing.assert_allclose(g['right']['position'][0], .05)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_contact_plan_batches_regions_and_preserves_reference_gradient(monkeypatch):
    hand, regions = flat_hand(), box_regions()
    contacts = [dict(id='a', part='palm', region='B1-B10', mode='surface'),
                dict(id='b', part='palm', region='B1-B10', mode='attach'),
                dict(id='c', part='palm', region='B3-B6', mode='surface'),
                dict(id='o', relation='oppose', a='a', b='c')]
    anchors = dict(b=patches(hand)['palm'].sample(hand.rest_vertices).tolist())
    plan = ContactPlan(hand, regions, contacts, anchors)
    v = torch.tensor(np.repeat(hand.rest_vertices[None], 5, 0), dtype=torch.float64, device='cuda')
    v += torch.tensor([.001, -.004, .02], device='cuda')
    v.requires_grad_()
    active = np.ones((5, len(contacts)), bool)
    active[0] = False
    calls = []
    original = RegionSurface.nearest
    def measured(self, x):
        calls.append(x.shape)
        assert x.is_cuda and not x.requires_grad
        return original(self, x)
    monkeypatch.setattr(RegionSurface, 'nearest', measured)
    energy, detail = plan.evaluate(v, active, 1.)
    grad = torch.autograd.grad(energy.sum(), v)[0]
    assert sorted(shape[1] for shape in calls) == [1, 2]
    def reference(self, x):
        y, n = original(self, x.cpu().numpy())
        return (torch.as_tensor(y, dtype=x.dtype, device=x.device),
                torch.as_tensor(np.array(n), dtype=x.dtype, device=x.device))
    monkeypatch.setattr(RegionSurface, 'nearest', reference)
    expected, old_detail = plan.evaluate(v, active, 1.)
    expected_grad = torch.autograd.grad(expected.sum(), v)[0]
    torch.testing.assert_close(energy, expected, atol=1e-8, rtol=1e-8)
    torch.testing.assert_close(grad, expected_grad, atol=1e-7, rtol=1e-8)
    for name in ('a', 'b', 'c'):
        for field in ('nearest', 'normal', 'contact'):
            torch.testing.assert_close(detail[name][field], old_detail[name][field], atol=1e-6, rtol=0)


def correction_prior(hand, n, covered=None, solved=None, sigma=None, seconds=None, **options):
    from obj_retarget.humanfit.handtrack_fingers import FingerCorrections
    from obj_retarget.humanfit.fit import options_with
    return FingerCorrections(hand, np.ones(n, bool) if covered is None else covered,
                             np.zeros(n, bool) if solved is None else solved,
                             hand.axes.new_full((n, 15), 6.) if sigma is None else sigma,
                             np.arange(n) / 30 if seconds is None else seconds, options_with(options))


def test_composed_finger_limit_penalty_matches_audit_axes_and_slack(anatomy):
    from obj_retarget.humanfit.audit import finger_limits, TOLERANCES
    from obj_retarget.humanfit.body import FINGER_ORDER
    for hand in anatomy.hands.values():
        prior = correction_prior(hand, 5)
        c = hand.limits[..., 1][None].repeat(5, 1, 1) + torch.linspace(0., .6, 5)[:, None, None]
        c[:2] = hand.limits[..., 0][None] - torch.tensor([.15, .6])[:, None, None]
        rows = hand.rotations(c).requires_grad_()
        _, excess = finger_limits(rows.detach().numpy(), hand.axes.numpy(), hand.limits.numpy())
        slack = np.repeat([TOLERANCES['thumb_limit_deg' if d == 'thumb' else 'finger_limit_deg'] - 2
                           for d in FINGER_ORDER], 3)[:, None]
        expected = np.maximum(excess - slack, 0) ** 2
        term = prior.terms(rows, torch.zeros_like(rows))['handtrack_limits']
        assert float(term) == pytest.approx(expected.sum((1, 2)).mean(), rel=1e-5)
        term.backward()
        assert rows.grad.isfinite().all() and rows.grad.abs().sum() > 0


def test_correction_cap_uses_joint_sigma_and_solved_coverage(anatomy):
    hand = anatomy.hands['right']
    sigma = torch.tensor([[6.] * 15, [12.] * 15, [6.] * 15, [6.] * 15])
    prior = correction_prior(hand, 4, covered=[1, 1, 1, 0], solved=[1, 1, 0, 1], sigma=sigma)
    raw = torch.full((4, 15, 3), 3., requires_grad=True)
    delta = prior.delta(raw)
    assert torch.all(delta[:2].norm(dim=-1) <= torch.deg2rad(sigma[:2]) * 3 + 1e-6)
    torch.testing.assert_close(delta[2], raw[2])
    assert delta[3].abs().sum() == 0
    zeros = torch.zeros_like(raw, requires_grad=True)
    prior.delta(zeros).sum().backward()
    assert zeros.grad.isfinite().all() and torch.equal(zeros.grad[:3], torch.ones_like(zeros.grad[:3]))
    assert zeros.grad[3].abs().sum() == 0
    target = hand.relaxed()[None].repeat(4, 1, 1)
    assert torch.equal(prior.rows(target, raw)[3], target[3])


def test_correction_acceleration_uses_time_and_does_not_smooth_targets(anatomy):
    hand = anatomy.hands['right']
    seconds = np.array([0., .01, .025, .045, .07, .1, .13])
    prior = correction_prior(hand, len(seconds), seconds=seconds)
    raw = torch.zeros(len(seconds), 15, 3)
    raw[:, 2, 0] = torch.tensor(.5 * np.deg2rad(900.) * seconds ** 2)
    moving_target = hand.rotations(torch.randn_like(raw) * .1)
    assert float(prior.terms(prior.rows(moving_target, raw), raw)['handtrack_smooth']) == pytest.approx(1., rel=1e-5)
    raw[:, 2, 0] = torch.tensor(.1 + .3 * seconds)
    assert prior.terms(moving_target, raw)['handtrack_smooth'] < 1e-8
    assert prior.terms(moving_target, torch.zeros_like(raw))['handtrack_smooth'] == 0
    # A constant-acceleration trajectory sampled more densely keeps the same cost.
    dense = np.linspace(0., .13, 27)
    dense_prior = correction_prior(hand, len(dense), seconds=dense)
    d = torch.zeros(len(dense), 15, 3)
    d[:, 2, 0] = torch.tensor(.5 * np.deg2rad(900.) * dense ** 2)
    assert float(dense_prior.terms(torch.zeros_like(d), d)['handtrack_smooth']) == pytest.approx(1., rel=1e-4)


def test_correction_smoothness_splits_holes_and_handles_short_coverage(anatomy):
    hand = anatomy.hands['right']
    covered = np.array([1, 1, 1, 0, 1, 1, 1], bool)
    prior = correction_prior(hand, len(covered), covered=covered)
    raw = torch.zeros(len(covered), 15, 3)
    raw[3] = 9.; raw[4:] = .2
    raw.requires_grad_()
    term = prior.terms(torch.zeros_like(raw), raw)['handtrack_smooth']
    assert term == 0
    term.backward()
    assert raw.grad.isfinite().all() and raw.grad[3].abs().sum() == 0
    for count in (1, 2):
        short = correction_prior(hand, count)
        d = torch.ones(count, 15, 3, requires_grad=True)
        loss = short.terms(torch.zeros_like(d), d)['handtrack_smooth']
        assert loss == 0
        loss.backward()
        assert d.grad.isfinite().all()


def test_correction_timing_reads_source_pts_when_video_exists(monkeypatch):
    from obj_retarget.humanfit.handtrack_fingers import correction_seconds
    from obj_retarget.humanfit import audit
    c = SimpleNamespace(n=4, fps=25.)
    np.testing.assert_allclose(correction_seconds(c), np.arange(4) / 25)
    c.video = '/synthetic/source.mp4'
    seconds = np.array([1., 1.03, 1.07, 1.09])
    monkeypatch.setattr(audit, 'source_seconds', lambda clip, motion: seconds)
    np.testing.assert_array_equal(correction_seconds(c), seconds)


@pytest.fixture(scope='module')
def finger_fit_body(anatomy):
    from obj_retarget.humanfit.body import Body
    n = 9
    c = SimpleNamespace(smplx_model=str(Path(os.environ.get('HMH_SMPLX_MODEL', str(Path(os.environ.get('HMH_DATA_ROOT', 'data')) / 'models/smplx/SMPLX_MALE.pkl')))),
                        gender='male', n=n, betas=np.zeros(10), expression=np.zeros((n, 10)),
                        scale=1., rotvec=np.zeros((n, 53, 3)))
    return Body(c, 'cuda' if torch.cuda.is_available() else 'cpu')


def contact_pull_fit(body, alternating, guarded):
    from obj_retarget.humanfit.fit import Problem, DEFAULTS
    from obj_retarget.humanfit.body import ROTVEC_BASE, digit_joint
    from obj_retarget.humanfit.objects import Geometry
    c, fingers, goals, _ = fit_fixture(body)
    hand, joint, n = body.hands['right'], digit_joint('index', 2), body.n
    c.root_translation[:] = [0., 0., 3.]
    components = torch.zeros(n, 15, 3, device=body.device)
    components[:, joint, 0] = hand.limits[joint, 0, 1] - np.deg2rad(2.)
    target = hand.rotations(components)
    fingers['right'] = target.cpu().numpy()
    # Conflicting attach anchors demand an anatomically impossible curl. The
    # background box stays clear so collision cannot conceal the missing limit.
    box = trimesh.creation.box(extents=[.08, .08, .08]); box.apply_translation([2., 2., 2.])
    c.object_vertices, c.object_faces = box.vertices, box.faces
    geometry = Geometry(box.vertices, box.faces)
    anchors = {}
    for name, change in [('a', 45.), ('b', -45.)]:
        wanted = components.clone(); wanted[:, joint, 0] += np.deg2rad(change)
        rv = body.tensor(c.rotvec).clone(); base = ROTVEC_BASE['right']
        rv[:, base:base + 15] = hand.rotations(wanted)
        with torch.no_grad():
            v, _ = body(torch.eye(3, device=body.device).expand(n, 3, 3), rv, body.tensor(c.root_translation),
                        torch.arange(n, device=body.device))
        anchors[name] = patches(hand)['index.pad.2'].sample(v[0, hand.vertices]).cpu().tolist()
    g = goals['right']
    g['coverage'][:] = True; g['solved'][:] = True
    g['sigma_rows_deg'][:] = .2; g['sigma_rows_deg'][:, joint] = 40.
    contacts = [dict(id=name, part='index.pad.2', region='B1-B10', mode='attach') for name in ('a', 'b')]
    g['contacts_json'] = np.asarray(json.dumps(dict(contacts=contacts, anchors=anchors)))
    g['contact_active'] = np.zeros((n, 2), bool)
    g['contact_active'][np.arange(n), np.arange(n) % 2 if alternating else np.zeros(n, int)] = True
    weights = dict.fromkeys(DEFAULTS['weights'], 0.)
    weights.update(handtrack=100., handtrack_rows=1.)
    if guarded:
        weights.update({k: DEFAULTS['weights'][k] for k in ('handtrack_limits', 'handtrack_smooth')})
    p = Problem(c, body, geometry.body_grid(.05, .01, body.device), fingers, 'fit', grips=goals,
                options=dict(iterations=180, lr=.02, place_iterations=0, surface_points=30, cover_points=10,
                             handtrack_correction_sigma=3. if guarded else 0., weights=weights))
    for variable in (p.d_root, p.d_pose, p.d_translation):
        variable.requires_grad_(False)
    report = p.solve(log=lambda _: None)
    rows = p.state()[1][:, base:base + 15].detach().cpu().numpy()
    return rows, report, p


@pytest.mark.parametrize('alternating', [False, True])
def test_fit_contact_pull_respects_finger_limits_and_suppresses_flicker(finger_fit_body, alternating):
    from obj_retarget.humanfit.audit import finger_limits, angular_steps
    from scipy.spatial.transform import Rotation
    hand = finger_fit_body.hands['right']
    old, _, _ = contact_pull_fit(finger_fit_body, alternating, guarded=False)
    rows, report, p = contact_pull_fit(finger_fit_body, alternating, guarded=True)
    def measures(r):
        _, excess = finger_limits(r, hand.axes.cpu().numpy(), hand.limits.cpu().numpy())
        matrices = Rotation.from_rotvec(r.reshape(-1, 3)).as_matrix().reshape(len(r), 15, 3, 3)
        step, speed = angular_steps(matrices, np.arange(len(r)) / 30, np.ones(len(r), bool))
        return excess, np.nanmax(step), np.nanmax(speed)
    old_excess, old_step, old_speed = measures(old)
    excess, step, speed = measures(rows)
    assert old_excess[:, :12].max() > 20  # the unregularized contact really does violate anatomy
    assert excess[:, :12].max() <= 10 and excess[:, 12:].max() <= 20
    assert step < 10 and speed < 300
    if alternating:
        assert old_speed > 600 and step < old_step / 4
    assert 'handtrack_limits' in report['terms'] and 'handtrack_smooth' in report['terms']
    assert np.isfinite(report['total'])
    print(dict(alternating=alternating, before_excess_deg=float(old_excess.max()), after_excess_deg=float(excess.max()),
               before_speed_deg_s=float(old_speed), after_speed_deg_s=float(speed), terms=report['terms']))


def test_supplied_finger_track_pointwise_priors(anatomy):
    import os
    path = os.environ.get('HANDTRACK_FINGER_TRACK')
    if not path:
        pytest.skip('provide a real HandTrack explicitly for the pointwise check')
    from obj_retarget.humanfit.audit import finger_limits, TOLERANCES
    from obj_retarget.humanfit.body import FINGER_ORDER
    tr = HandTrack.load(path)
    a, hand = tr.arrays, anatomy.hands[tr.side]
    rows, sigma = torch.tensor(a['rows']), torch.tensor(a['sigma_rows_deg'])
    # These are independent pose samples; the supplied spacing is not a claim
    # about source time or a speed audit. Source-time behavior is tested separately.
    prior = correction_prior(hand, len(rows), covered=a['valid'], solved=np.full(len(rows), tr.meta['solved']),
                             sigma=sigma, seconds=np.arange(len(rows), dtype=float))
    actual = prior.rows(rows, torch.zeros_like(rows))
    from pytorch3d.transforms import axis_angle_to_matrix
    torch.testing.assert_close(axis_angle_to_matrix(actual), axis_angle_to_matrix(rows), atol=1e-6, rtol=0)
    _, excess = finger_limits(actual[a['valid']].numpy(), hand.axes.numpy(), hand.limits.numpy())
    slack = np.repeat([TOLERANCES['thumb_limit_deg' if d == 'thumb' else 'finger_limit_deg'] - 2
                       for d in FINGER_ORDER], 3)[:, None]
    expected = (np.maximum(excess - slack, 0) ** 2).sum((1, 2)).mean()
    loss = prior.terms(actual, torch.zeros_like(rows))['handtrack_limits']
    assert float(loss) == pytest.approx(expected, rel=1e-4, abs=1e-7)
    if tr.meta['solved']:
        bounded = prior.delta(torch.ones_like(rows))
        assert torch.all(bounded.norm(dim=-1) <= torch.deg2rad(sigma) * 3 + 1e-6)


def test_the_hand_model_is_the_bodys_own_skin_with_the_fingers_correctives(anatomy):
    """Bent fingers at a straight wrist: the hand-only model with the fingers' pose correctives (body.FINGER_CORRECTIVES)
    lies on SMPL-X's skin; without them up to millimetres off."""
    from obj_retarget.humanfit.body import WRISTS, ROTVEC_BASE
    side, n = 'right', anatomy.n
    hand = anatomy.hands[side]
    components = torch.zeros(n, 15, 3)
    components[..., 0] = torch.linspace(.2, 1.2, n)[:, None]                 # every joint flexed, more each frame
    components[:, :, 1] = .1
    rows = hand.rotations(components)
    rv = torch.zeros(n, 53, 3); rv[:, ROTVEC_BASE[side]:ROTVEC_BASE[side] + 15] = rows
    with torch.no_grad():
        out = anatomy.local(rv, torch.arange(n))
        w = WRISTS[side]
        body = out.vertices[:, torch.as_tensor(hand.vertices)] - out.joints[:, w:w + 1]
        bare = hand.pose_dirs
        try:
            hand.pose_dirs = hand.finger_pose_dirs
            v, _ = hand.skin(rows)
            hand.pose_dirs = None
            v_lbs, _ = hand.skin(rows)
        finally:
            hand.pose_dirs = bare
    gap, gap_lbs = (v - body).norm(dim=-1) * 1000, (v_lbs - body).norm(dim=-1) * 1000
    assert float(torch.quantile(gap, .95)) < 1. and float(gap.max()) < 2.
    assert float(gap_lbs.max()) > 3.                                          # what the correctives add


def test_a_touch_by_area_asks_a_large_patch_for_few_samples_and_a_small_one_for_more(anatomy):
    """touch_area_cm2: a patch touches where that much of its skin does, whatever its size (real grasps touch with a
    few cm2: a quarter of a palm is more than a pole leaves it); off (0), the share as before."""
    import dataclasses
    from obj_retarget.humanfit.handtrack import touch_k
    p = patches(anatomy.hands['right'])
    palm, tip = p['palm'], p['index.pad.2']
    assert palm.area_cm2 > 2 * tip.area_cm2 > 0
    share = dataclasses.replace(CONTACT, touch_area_cm2=0.)
    assert touch_k(palm, config=share) == touch_k(tip, config=share) == 8      # the quarter of 32
    area = dataclasses.replace(CONTACT, touch_area_cm2=.75)
    k_palm, k_tip = touch_k(palm, config=area), touch_k(tip, config=area)
    assert 1 <= k_palm < k_tip <= PATCH_SAMPLES
    assert abs(k_palm * palm.area_cm2 / PATCH_SAMPLES - .75) < palm.area_cm2 / PATCH_SAMPLES   # about 0.75 cm2 of skin each
    d = torch.arange(32.)[None]                                                # sample distances 0..31
    assert float(patch_gap(d[..., None] * torch.tensor([1., 0, 0]), torch.zeros(1, 32, 3), k=k_palm)) == k_palm - 1


def _plate_grid():
    from obj_retarget.humanfit.objects import Geometry
    plate = trimesh.creation.box(extents=[.4, .4, .02])                    # a thin part: 2 cm thick, top at z = .01
    return Geometry(plate.vertices, plate.faces).grid([-.25, -.25, -.1], [.25, .25, .1], .002, 'cpu')


def _hand_above(z):
    """21 OpenPose joints of a flat hand lying at height z (metres, scale 1): wrist, then each digit's four points."""
    joints = np.zeros((21, 3)); joints[:, 2] = z
    for i in range(5):
        for k in range(4):
            joints[1 + 4 * i + k] = [-.04 + .02 * i, .02 + .02 * (k + 1), z]
    return joints


def test_a_finger_through_a_thin_part_costs_though_its_skin_is_clear_on_both_sides():
    from obj_retarget.humanfit.handtrack import CHAINS_OPENPOSE, crossing_energy
    grid = _plate_grid()
    clear = _hand_above(.03)
    through = clear.copy()
    through[5:9, 2] = np.linspace(.03, -.03, 4)                            # the index finger down through the plate
    J = torch.tensor(np.stack([clear, through]), dtype=torch.float32)
    e = crossing_energy(grid, J, 1., CHAINS_OPENPOSE, sweep=False)
    assert float(e[0]) == 0. and float(e[1]) > 10.


def test_a_bone_that_crosses_a_thin_part_between_two_frames_costs_with_the_sweep():
    from obj_retarget.humanfit.handtrack import CHAINS_OPENPOSE, crossing_energy
    grid = _plate_grid()
    J = torch.tensor(np.stack([_hand_above(.015), _hand_above(-.015)]), dtype=torch.float32)   # 5 mm clear above, then below
    still = crossing_energy(grid, J, 1., CHAINS_OPENPOSE, sweep=False)
    swept = crossing_energy(grid, J, 1., CHAINS_OPENPOSE)
    assert float(still.sum()) == 0. and float(swept[0]) > 10. and float(swept[1]) == 0.


def test_the_deepest_skin_point_counts_past_what_skin_gives_though_most_of_the_skin_is_clear():
    import dataclasses
    from obj_retarget.humanfit.handtrack import CONTACT, penetration_energy
    d = torch.full((2, 778), .01)
    d[0, 0] = -.008                                                        # one vertex 8 mm in, 777 clear
    d[1, 0] = -.003                                                        # 3 mm: skin pressed on a surface
    e = penetration_energy(d, 1., config=dataclasses.replace(CONTACT, worst=True))
    assert float(e[0]) >= 9. and float(e[1]) < .1
    assert float(penetration_energy(d, 1.)[0]) < 1.                        # off by default: the mean alone, as before
