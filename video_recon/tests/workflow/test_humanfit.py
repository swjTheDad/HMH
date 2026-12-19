import os
"""humanfit: object distance grids, the finger/grip schedule, audit stretches, and (with the SMPL-X
model on this host) the hand anatomy against the full body and the AnyHand key conventions."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import trimesh

MODEL = Path(os.environ.get('HMH_SMPLX_MODEL', str(Path(os.environ.get('HMH_DATA_ROOT', 'data')) / 'models/smplx/SMPLX_MALE.pkl')))


def test_distance_grid_is_exact_inside_and_pulls_from_outside():
    from obj_retarget.humanfit.objects import Geometry
    box = trimesh.creation.box(extents=[.04, .04, .4])
    geo = Geometry(box.vertices, box.faces)
    grid = geo.body_grid(.05, .004, 'cpu')
    rng = np.random.default_rng(0)
    points = rng.uniform(geo.lo - .04, geo.hi + .04, (300, 3))
    exact = geo.distance(points)
    approx = grid(torch.tensor(points, dtype=torch.float32)).numpy()
    assert np.abs(approx - exact).max() < .004                 # trilinear on a 4 mm grid
    far = torch.tensor([[0., 0., 1.]], requires_grad=True)     # beyond the grid: still pulls toward the object
    value = grid(far)
    value.sum().backward()
    assert float(value) > .7 and far.grad[0, 2] > .9


def toy_clip(n, right):
    from obj_retarget.humanfit.clip import HOLD
    hands = {'left': np.array(['free'] * n, dtype=object), 'right': right}
    return SimpleNamespace(n=n, valid=np.ones(n, bool), hands=hands, holding=lambda side: np.isin(hands[side], HOLD), fps=30.)


def toy_body():
    relaxed = torch.zeros(15, 3)
    same = lambda x: torch.as_tensor(x, dtype=torch.float32)
    return SimpleNamespace(device='cpu', hands={s: SimpleNamespace(relaxed=lambda: relaxed, components=same, rotations=same)
                                                for s in ('left', 'right')})


def test_schedule_holds_the_grip_and_blends_approach_and_release():
    from obj_retarget.humanfit.pipeline import schedule
    n = 30
    states = np.array(['free'] * 5 + ['approach'] * 5 + ['hold'] * 10 + ['release'] * 5 + ['free'] * 5, dtype=object)
    clip, body = toy_clip(n, states), toy_body()
    grip = dict(side='right', interval=[10, 19], holding=[10, 19], span=[14.5, 14.5], keys=[], key_frames=[], fingers=np.ones((15, 3)),
                position=np.array([1., 2, 3]), rotation=np.eye(3))
    fingers, targets = schedule(clip, body, [grip], [], .3)
    right = targets['right']
    assert np.allclose(fingers['right'][10:20], 1.) and np.allclose(fingers['right'][:2], 0.) and np.allclose(fingers['right'][28:], 0.)
    flex = fingers['right'][:, 0, 0]
    assert 0 < flex[2] < flex[3] < flex[4] < flex[5] and flex[24] > flex[25] > flex[26] > flex[27] > 0   # settling into the free hand
    assert 0 < fingers['right'][7, 0, 0] < 1 and fingers['right'][6, 0, 0] < fingers['right'][8, 0, 0]   # closing on approach
    assert fingers['right'][21, 0, 0] > fingers['right'][23, 0, 0]                                       # opening on release
    assert np.all(right['weight'][10:20] == 1.) and np.all(right['weight'][:5] == 0.) and 0 < right['weight'][9] < .3
    assert np.allclose(right['position'][5:25], [1, 2, 3]) and not targets['left']['weight'].any()


def test_a_hand_that_lets_go_and_takes_hold_again_goes_evenly_from_one_grip_to_the_next():
    from scipy.spatial.transform import Rotation
    from obj_retarget.humanfit.pipeline import schedule
    n = 40
    states = np.array(['free'] * 5 + ['approach'] * 3 + ['hold'] * 10 + ['release'] * 4 + ['approach'] * 2 + ['hold'] * 10
                      + ['release'] * 3 + ['free'] * 3, dtype=object)
    clip, body = toy_clip(n, states), toy_body()
    turned = Rotation.from_euler('z', 90, degrees=True).as_matrix()
    grip = lambda a, b, p, R: dict(side='right', interval=[a, b], holding=[a, b], span=[(a + b) / 2] * 2, keys=[], key_frames=[],
                                   fingers=np.ones((15, 3)), position=np.array(p, float), rotation=R)
    fingers, targets = schedule(clip, body, [grip(8, 17, [1., 0, 0], np.eye(3)), grip(24, 33, [0., 6, 0], turned)], [], .3)
    right = targets['right']
    assert np.allclose(right['position'][8:18], [1, 0, 0]) and np.allclose(right['position'][24:34], [0, 6, 0])
    y = right['position'][17:25, 1]                                # from the one grip to the other, a step at a time
    assert np.all(np.diff(y) > 0) and np.diff(y).max() < 2.
    turn = np.degrees((Rotation.from_matrix(right['rotation'][18:25]) * Rotation.from_matrix(right['rotation'][17:24]).inv()).magnitude())
    assert turn.max() < 35. and right['weight'][17] == 1. and right['weight'][24] == 1.


def test_touch_frames_close_the_fingers_into_the_grip_and_open_them_after_it():
    from obj_retarget.humanfit.pipeline import schedule
    n, phases = 30, []
    keep = lambda side, window, group, rows, position, rotation, phase: (phases.append(phase), (rows, position, rotation))[1]
    for states, touch in ((['free'] * 5 + ['approach'] * 5 + ['touch'] * 3 + ['hold'] * 7 + ['release'] * 5 + ['free'] * 5, [10, 11, 12]),
                          (['free'] * 5 + ['approach'] * 5 + ['hold'] * 7 + ['touch'] * 3 + ['release'] * 5 + ['free'] * 5, [17, 18, 19])):
        clip, body = toy_clip(n, np.array(states, dtype=object)), toy_body()
        grip = dict(side='right', holding=[10, 19], span=[15, 15], keys=[], key_frames=[], fingers=np.ones((15, 3)),
                    position=np.array([1., 2, 3]), rotation=np.eye(3), min_digits=3)
        fingers, targets = schedule(clip, body, [grip], [], .3, refine=keep)
        flexion, digits, closing = fingers['right'][:, 0, 0], targets['right']['digits'], phases[-1]['closing']
        assert np.allclose(closing[np.array(touch) - 5], [.25, .5, .75] if touch[0] == 10 else [.75, .5, .25])
        if touch[0] == 10:      # comes open (the aperture), closes while it touches, grasps at the hold
            assert flexion[9] <= .35 + 1e-6 and .35 < flexion[10] < flexion[11] < flexion[12] < flexion[13] == 1.
            assert np.allclose(digits[10:14], [1, 2, 2, 3])
        else:                   # opens while it still touches, then leaves
            assert flexion[16] == 1. > flexion[17] > flexion[18] > flexion[19] > .35
            assert np.allclose(digits[16:20], [3, 2, 2, 1])
        assert np.all(targets['right']['weight'][10:20] == 1.) and np.allclose(targets['right']['position'][5:25], [1, 2, 3])


def test_a_touch_key_keeps_its_hand_and_the_grasp_holds_until_its_edge():
    from scipy.spatial.transform import Rotation
    from obj_retarget.humanfit.pipeline import schedule
    n, phases = 32, []
    keep = lambda side, window, group, rows, position, rotation, phase: (phases.append(phase), (rows, position, rotation))[1]
    states = np.array(['free'] * 5 + ['approach'] * 5 + ['hold'] * 10 + ['touch'] * 6 + ['release'] * 4 + ['free'] * 2, dtype=object)
    clip, body = toy_clip(n, states), toy_body()
    turn = Rotation.from_rotvec([0, 0, .5]).as_matrix()
    grips = [dict(side='right', holding=[10, 25], span=[14, 14], keys=['right_000014'], key_frames=[14], fingers=np.ones((15, 3)),
                  position=np.zeros(3), rotation=np.eye(3), min_digits=3),
             dict(side='right', holding=[10, 25], span=[23, 23], keys=['right_000023'], key_frames=[23], fingers=np.full((15, 3), 2.),
                  position=np.array([5., 0, 0]), rotation=turn, min_digits=3)]
    fingers, targets = schedule(clip, body, grips, [], .3, refine=keep)
    right, phase = targets['right'], phases[-1]
    assert np.allclose(right['position'][10:20], 0) and np.allclose(fingers['right'][10:20], 1.)   # the grasp holds to its edge
    assert np.allclose(right['position'][23:26], [5, 0, 0]) and np.allclose(fingers['right'][23], 2.)    # the touch key's hand
    assert np.allclose(right['rotation'][23], turn) and 0 < right['position'][21, 0] < 5
    assert np.allclose(right['position'][26:30], [5, 0, 0])                    # it leaves from where the interval ends
    assert not phase['regrip'][10 - 5:20 - 5].any() and phase['regrip'][20 - 5:23 - 5].all()


def test_a_grip_that_holds_still_keeps_its_skin_where_it_touches_over_its_frames():
    from obj_retarget.humanfit.grasp import CONTACT_SAMPLES
    from obj_retarget.humanfit.pipeline import schedule
    n, phases = 32, []
    keep = lambda side, window, group, rows, position, rotation, phase: (phases.append(phase), (rows, position, rotation))[1]
    states = np.array(['free'] * 5 + ['approach'] * 5 + ['hold'] * 10 + ['touch'] * 6 + ['release'] * 4 + ['free'] * 2, dtype=object)
    clip, body = toy_clip(n, states), toy_body()
    points = np.arange(12.).reshape(4, 3)
    grips = [dict(side='right', holding=[10, 25], span=[14, 14], keys=['right_000014'], key_frames=[14], fingers=np.ones((15, 3)),
                  position=np.zeros(3), rotation=np.eye(3), min_digits=3, still=[10, 19], contact_ids=[3, 5, 7, 9], contact_points=points),
             dict(side='right', holding=[10, 25], span=[23, 23], keys=['right_000023'], key_frames=[23], fingers=np.ones((15, 3)),
                  position=np.zeros(3), rotation=np.eye(3), min_digits=3)]
    _, targets = schedule(clip, body, grips, [], .3, refine=keep)
    right, phase = targets['right'], phases[-1]
    assert np.all(right['stay'][10:20] == 1) and not right['stay'][:10].any() and not right['stay'][20:].any()   # not while touching
    assert right['stay_ids'].shape == (n, CONTACT_SAMPLES) and set(right['stay_ids'][12]) == {3, 5, 7, 9}
    assert np.allclose(right['stay_points'][12, :4], points) and np.allclose(phase['stay'], right['stay'][5:30])


def test_a_grasp_is_one_group_and_slide_or_touch_frames_split_its_keys():
    from scipy.spatial.transform import Rotation
    from obj_retarget.humanfit.pipeline import grasps, hold_groups
    n = 40
    states = np.array(['touch'] * 3 + ['hold'] * 10 + ['slide'] * 5 + ['hold'] * 10 + ['touch'] * 4 + ['free'] * 8, dtype=object)
    clip = SimpleNamespace(n=n, hands=dict(right=states), object_pose=np.repeat(np.eye(4)[None], n, 0))
    key = lambda f, deg: dict(name=f'right_{f:06d}', frame=f, rotation=Rotation.from_rotvec([0, 0, np.radians(deg)]).as_matrix())
    keys = [key(1, 0), key(5, 0), key(10, 70), key(15, 0), key(16, 60), key(20, 0), key(30, 0)]
    assert grasps(clip, 'right', (0, 31)) == [(3, 12), (18, 27)]
    groups = hold_groups(clip, 'right', (0, 31), keys, 30., None, np.inf)
    assert [([k['frame'] for k in g], still) for g, still in groups] == [
        ([1], None), ([5, 10], (3, 12)), ([15], None), ([16], None), ([20], (18, 27)), ([30], None)]   # 70 deg apart, one grasp
    pushing = SimpleNamespace(n=10, hands=dict(right=np.array(['touch'] * 10, dtype=object)))
    assert grasps(pushing, 'right', (0, 9)) == [(0, 9)]


def test_the_key_hand_that_serves_every_key_holds_the_grasp():
    from obj_retarget.humanfit.grasp import REACH_SHARE, choose
    image, turn, weight = torch.tensor([[.2, 3.], [.6, .7]]), torch.tensor([[.1, 1.], [.3, .3]]), torch.tensor([.9, .5])
    assert choose(image, turn, weight, torch.zeros(2))[0] == 1                 # the most confident key's hand misses the other
    assert choose(image, turn, weight, torch.tensor([0., 2 * REACH_SHARE]))[0] == 0    # ... unless the other is out of reach


def test_a_grasp_key_apart_from_the_held_grip_is_reported_with_what_tells_its_cause():
    from obj_retarget.humanfit.audit import grip_conflicts
    agree = [dict(key='right_000090', frame=90, shift_cm=12.2, along_ray=.99, turn_deg=19., image=.4),
             dict(key='right_000070', frame=70, shift_cm=8., along_ray=.3, turn_deg=10., image=2.5),
             dict(key='right_000060', frame=60, shift_cm=2., along_ray=.5, turn_deg=5., image=.3)]
    found = {f['id']: f for f in grip_conflicts([dict(side='right', metrics=dict(chosen='right_000056', key_agree=agree))])}
    assert set(found) == {'grip_conflict:right:90', 'grip_conflict:right:70'} and found['grip_conflict:right:90']['tier'] == 'evidence'
    assert 'off in depth' in found['grip_conflict:right:90']['route'] and 'slide' in found['grip_conflict:right:70']['route']


def test_grips_move_between_keys_and_free_hands_follow_their_keys():
    from scipy.spatial.transform import Rotation
    from obj_retarget.humanfit.pipeline import schedule
    n = 40
    states = np.array(['free'] * 10 + ['hold'] * 20 + ['free'] * 10, dtype=object)
    clip, body = toy_clip(n, states), toy_body()
    turn = Rotation.from_rotvec([0, 0, np.pi / 2]).as_matrix()
    grips = [dict(side='right', holding=[10, 29], span=[12, 14], keys=['right_000012', 'right_000014'], key_frames=[12, 14],
                  fingers=np.zeros((15, 3)), position=np.zeros(3), rotation=np.eye(3)),
             dict(side='right', holding=[10, 29], span=[24, 24], keys=['right_000024'], key_frames=[24], fingers=np.ones((15, 3)),
                  position=np.array([10., 0, 0]), rotation=turn)]
    keys = [dict(side='right', frame=f, rows=np.full((15, 3), v)) for f, v in ((2, 2.), (36, 4.))]
    fingers, targets = schedule(clip, body, grips, keys, .3)
    right = targets['right']
    assert np.allclose(right['position'][10:15], 0) and np.allclose(right['position'][24:30], [10, 0, 0])   # still over a grip's keys
    assert np.allclose(right['position'][19], [5, 0, 0]) and np.allclose(fingers['right'][19], .5)
    angle = Rotation.from_matrix(right['rotation'][19]).magnitude()
    assert abs(angle - np.pi / 4) < 1e-6                                    # halfway turn between the keys
    assert np.allclose(fingers['right'][:3], 2.) and np.allclose(fingers['right'][36:], 4.)
    assert np.allclose(fingers['right'][2:11, 0, 0], 2 - 2 * np.arange(9) / 8)  # too close for FINGER_SPEED: even ramps from a
    assert np.allclose(fingers['right'][29:37, 0, 0], 1 + 3 * np.arange(8) / 7)  # free key into the grip, and out of it to the next


def test_fingers_turn_at_most_their_speed_off_the_object_and_spread_what_they_cannot():
    from obj_retarget.humanfit.pipeline import limited
    same = lambda x: np.array(x, dtype=float)
    rows = np.zeros((12, 15, 3)); rows[6:] = 1.                       # a one-frame snap after the hand lets go (frame 2)
    kept = np.zeros(12, bool); kept[:3] = True
    assert np.allclose(limited(rows, kept, np.rad2deg(.25), same, same)[:, 0, 0], [0] * 6 + [.25, .5, .75, 1, 1, 1])
    rows = np.zeros((6, 15, 3)); rows[3:] = 2.                         # kept frames 0 and 4 too far apart for the speed
    kept = np.array([1, 0, 0, 0, 1, 0], bool)
    assert np.allclose(limited(rows, kept, np.rad2deg(.25), same, same)[:, 0, 0], [0, .5, 1, 1.5, 2, 2])


def test_a_contact_estimate_lowers_the_digits_only_by_those_seen_off_the_object():
    from obj_retarget.humanfit.grasp import estimate, required_digits
    seen = dict(contact=['index'], free=[])                         # the other digits hidden: they may touch
    pinch = dict(contact=['thumb', 'index'], free=['middle', 'ring', 'pinky', 'palm'])
    assert estimate([seen, dict(contact=[], free=[])]) == (['index'], [])
    assert required_digits(3, estimate([seen])[1]) == 3
    assert required_digits(3, estimate([pinch, pinch, seen])[1]) == 2


def test_only_pixels_off_the_person_hide_the_person():
    from obj_retarget.humanfit.fit import occluders
    depth, people = np.array([[1., 2.], [0., 3.]]), np.array([[True, False], [False, True]])
    assert np.array_equal(occluders(depth, people), [[0., 2.], [0., 0.]])


def test_regression_compares_contact_first(tmp_path):
    import json
    from obj_retarget.humanfit import regress
    n = 10
    def run(name, digits, crossing, findings, odd=0):
        folder = tmp_path / name / 'case'; folder.mkdir(parents=True)
        (folder / 'audit.json').write_text(json.dumps(dict(findings=[dict(id=f, check=f.split(':')[0]) for f in findings])))
        rows = dict(keypoint_px=np.full(n, 3.), iou=np.full(n, .8))
        for side in ('left', 'right'):
            rows.update({f'{side}_digits': np.where(np.arange(n) >= 5, digits, np.nan) if side == 'right' else np.full(n, np.nan),
                         f'{side}_digits_needed': np.full(n, 3.), f'{side}_crossing': np.r_[np.zeros(n - crossing), np.ones(crossing)],
                         f'{side}_penetration_mm': np.zeros(n), f'{side}_grip_cm': np.zeros(n), f'{side}_swallow_mm': np.zeros(n),
                         f'{side}_odd_deg': np.r_[np.zeros(n - odd), np.full(odd, 130.)], f'{side}_odd_key_deg': np.zeros(n)})
        np.savez(folder / 'rows.npz', **rows)
        np.savez(folder / 'motion.npz', rotvec=np.zeros((n, 53, 3)), human_valid=np.ones(n, bool))
        (tmp_path / name / 'metrics.json').write_text(json.dumps(dict(case=regress.metrics(folder))))
    run('old', 3., 0, ['keypoints:1-3']); run('new', 2., 2, ['contact:right:5-9'], odd=2)
    lines = regress.compare(tmp_path / 'new', tmp_path / 'old')
    assert "added ['contact:right:5-9']" in lines and "removed ['keypoints:1-3']" in lines
    assert '!right short_frames 0 -> 5' in lines and '!right crossing_frames 0 -> 2' in lines
    assert '!right odd_frames 0 -> 2' in lines        # a grip of the wrong type (a pole along the fingers) shows


def test_a_pole_has_an_axis_where_the_hand_holds_it_and_a_box_face_has_none():
    from obj_retarget.humanfit.grasp import part_axis
    pole = trimesh.creation.cylinder(radius=.015, height=1.2, sections=32).sample(20000, return_index=False)
    axis = part_axis(pole, np.array([.015, 0., .1]), .05, 2.)
    assert axis is not None and abs(axis[2]) > .99
    box = trimesh.creation.box(extents=[.4, .3, .2]).sample(20000, return_index=False)
    assert part_axis(box, np.array([0., 0., .1]), .05, 2.) is None


def test_a_rejected_anyhand_reading_gives_no_key(tmp_path, monkeypatch):
    import json
    from obj_retarget import active_vision
    from obj_retarget.humanfit import hands
    from obj_retarget.video_task import session as S
    items = [dict(side='left', frame=3, image='left.png', prediction='left.npz'), dict(side='right', frame=5, image='right.png', prediction='right.npz')]
    (tmp_path / 'anyhand.json').write_text(json.dumps(dict(items=items)))
    record = dict(path=str(tmp_path / 'anyhand.json'), readings=[dict(name='left_000003', decision='reject', notes='misread'),
                                                                 dict(name='right_000005', decision='pass', notes='right')])
    monkeypatch.setattr(S, 'load', lambda session: dict(stages=dict(anyhand=dict(status='complete'))))
    monkeypatch.setattr(S, 'result', lambda session, stage: record if stage == 'anyhand' else dict(session='active'))
    monkeypatch.setattr(active_vision, 'knowledge', lambda active: dict(anchors=[]))
    monkeypatch.setattr(hands, 'reference_crops', lambda active: {str(Path(i['image']).resolve()): [0, 0, 1, 1] for i in items})
    monkeypatch.setattr(hands, 'anyhand_key', lambda item, crop, clip: dict(name=f"{item['side']}_{item['frame']:06d}", side=item['side'], frame=item['frame']))
    keys = hands.from_session('session', SimpleNamespace(n=10))
    assert [k['name'] for k in keys] == ['right_000005']


def test_findings_are_lasting_stretches():
    from obj_retarget.humanfit.audit import findings, TOLERANCES
    n = 40
    rows = dict(frames=np.arange(n), keypoint_px=np.full(n, 3.), iou=np.full(n, .7), slide_cm=np.zeros(n),
                object_cm=np.zeros(n), acceleration_cm=np.zeros(n))
    for side in ('left', 'right'):
        for key in ('grip_cm', 'penetration_mm', 'digits', 'tips', 'tips_needed', 'stay_mm', 'reach', 'local_depth_cm', 'held_depth_cm',
                    'key_deg', 'key_finger_deg', 'key_digit', 'key_error'):
            rows[f'{side}_{key}'] = np.full(n, np.nan)
        rows[f'{side}_foot_cm'] = np.zeros(n); rows[f'{side}_planted'] = np.zeros(n, bool)
        rows[f'{side}_bend_deg'] = np.full(n, 90.); rows[f'{side}_odd_deg'] = np.zeros(n); rows[f'{side}_odd_key_deg'] = np.zeros(n)
    rows['keypoint_px'][10:14] = 20.; rows['keypoint_px'][16:18] = 20.      # one stretch, joined across a short gap
    rows['keypoint_px'][30] = 30.                                           # a single frame is noise
    rows['right_digits'][20:30] = np.r_[[5] * 6, [1] * 4]                    # a holding hand barely touching ...
    rows['right_tips'][20:30] = np.r_[[4] * 6, [1] * 4]; rows['right_tips_needed'][20:30] = 2.   # ... leaves its anchors
    rows['left_digits'][0:8] = 1.; rows['left_tips'][0:8] = 3.; rows['left_tips_needed'][0:8] = 2.   # its fingertips on them: shown
    rows['left_stay_mm'][0:8] = 6.; rows['right_stay_mm'][20:30] = np.r_[[4.] * 6, [14.] * 4]       # the grasp's skin off it
    rows['hand_depth_baseline_cm'] = np.full(n, -5.)
    rows['right_held_depth_cm'][20:30] = np.r_[[30.] * 5, [0.] * 5]          # too short for the depth check
    rows['left_held_depth_cm'][0:12] = -18.                                   # within tolerance of the baseline (-5)
    rows['left_key_deg'][[5, 33]] = [10., 60.]                               # a key frame stands alone
    rows['left_odd_deg'][34:38] = 150.                                       # one finger unlike its neighbours
    rows['right_odd_deg'][34:38] = 150.; rows['right_odd_key_deg'][30:40] = 130.  # ... which a key shows: no finding
    rows['left_wrist_range_deg'] = np.zeros(n); rows['left_wrist_range_deg'][2:7] = 25.   # a wrist bent past its range
    rows['right_wrist_range_deg'] = np.full(n, 10.)                                         # within the allowance
    found = {f['id']: f for f in findings(rows, np.ones(n, bool))}
    assert set(found) == {'keypoints:10-17', 'contact:right:26-29', 'stay:right:26-29', 'key_turn:left:33', 'odd_finger:left:34-37',
                          'wrist_range:left:2-6'}
    assert found['wrist_range:left:2-6']['tier'] == 'hand' and 'grip_conflict' in found['wrist_range:left:2-6']['route']
    assert found['keypoints:10-17']['worst'] == 20. and found['contact:right:26-29']['worst'] == 1.
    assert found['contact:right:26-29']['tier'] == 'contact' and found['odd_finger:left:34-37']['tier'] == 'hand'
    assert 'touch in the semantics' in found['contact:right:26-29']['route']           # the hold ends there
    assert found['keypoints:10-17']['tier'] == 'body' and found['key_turn:left:33']['tier'] == 'evidence'
    assert TOLERANCES['depth_frames'] > 5
    rows['pulled_px'] = np.zeros(n); rows['pulled_px'][20:26] = 4.; rows['pulled_px'][32:35] = 6.   # held off the image
    assert {f['id'] for f in findings(rows, np.ones(n, bool)) if f['check'] == 'pulled'} == {'pulled:20-25'}
    rows['left_penetration_mm'][0:5] = 7.; rows['right_penetration_mm'][0:5] = 12.   # skin gives on a grip; deeper is wrong
    found = {f['id']: f for f in findings(rows, np.ones(n, bool))}
    assert found['hand_penetration:left:0-4']['tier'] == 'soft' and found['hand_penetration:right:0-4']['tier'] == 'contact'


@pytest.fixture(scope='module')
def body():
    if not MODEL.is_file():
        pytest.skip('SMPL-X model not on this host')
    from obj_retarget.humanfit.body import Body
    clip = SimpleNamespace(smplx_model=str(MODEL), gender='male', n=2, betas=np.zeros(10), expression=np.zeros((2, 10)),
                           scale=.4, rotvec=np.zeros((2, 53, 3)))
    return Body(clip, 'cpu')


def test_hand_only_skinning_matches_the_body_and_flexion_closes_the_hand(body):
    from pytorch3d.transforms import axis_angle_to_matrix
    from obj_retarget.humanfit.body import DIGITS, ROTVEC_BASE, WRISTS, digit_joint
    torch.manual_seed(0)
    for side in ('left', 'right'):
        hand = body.hands[side]
        components = torch.rand(1, 15, 3) * .8; components[..., 1:] *= .2
        rows = hand.rotations(components)
        rotvec = torch.zeros(1, 53, 3); rotvec[0, 1:22] = torch.randn(21, 3) * .2
        rotvec[:, ROTVEC_BASE[side]:ROTVEC_BASE[side] + 15] = rows
        root = axis_angle_to_matrix(torch.tensor([[.3, -.2, .1]]))
        with torch.no_grad():
            v, j = body(root, rotvec, torch.tensor([[.1, .2, 2.]]), torch.tensor([0]))
            R = body.rotation(root, rotvec, WRISTS[side])
            hv, hj = hand.place(rows, R, j[:, WRISTS[side]], body.scale)
        assert float((hv[0] - v[0, hand.vertices]).norm(dim=-1).max()) / body.scale < .01   # metres: pose correctives only
        # positive flexion of a finger's base moves its tip toward the palm (-y at rest)
        flex = torch.zeros(1, 15, 3); flex[0, digit_joint('middle', 0), 0] = .8
        tip = 16 + DIGITS.index('middle')                                     # joints: wrist, 15 finger joints, 5 tips
        rest_tip = hand.skin(torch.zeros(1, 15, 3))[1][0, tip]
        bent_tip = hand.skin(hand.rotations(flex))[1][0, tip]
        assert float(bent_tip[1] - rest_tip[1]) < -.02
        assert {'palm', 'index3', 'thumb3'} <= set(hand.region_names)


def test_optional_finger_correctives_reduce_full_skin_disagreement(body):
    from obj_retarget.humanfit.body import ROTVEC_BASE, WRISTS
    for side in ('left', 'right'):
        hand = body.hands[side]
        components = torch.zeros(1, 15, 3); components[..., 0] = .6
        rows = hand.rotations(components)
        rotvec = torch.zeros(1, 53, 3)
        rotvec[:, ROTVEC_BASE[side]:ROTVEC_BASE[side] + 15] = rows
        root = torch.eye(3)[None]
        previous = hand.pose_dirs
        try:
            with torch.no_grad():
                v, j = body(root, rotvec, torch.zeros(1, 3), torch.tensor([0]))
                rotation = body.rotation(root, rotvec, WRISTS[side])
                hand.pose_dirs = None
                old = hand.place(rows, rotation, j[:, WRISTS[side]], body.scale)[0]
                hand.pose_dirs = hand.finger_pose_dirs
                corrected = hand.place(rows, rotation, j[:, WRISTS[side]], body.scale)[0]
                target = v[:, hand.vertices]
                old_error = torch.quantile((old - target).norm(dim=-1), .95)
                new_error = torch.quantile((corrected - target).norm(dim=-1), .95)
            assert new_error < old_error * .2
        finally:
            hand.pose_dirs = previous


def test_wrists_forearms_and_fingers_cost_only_past_their_range(body):
    from obj_retarget.humanfit.body import WRISTS
    from obj_retarget.humanfit.fit import tilt, wrist_cost
    hand, deg = body.hands['right'], np.deg2rad
    flexion = hand.wrist_axes[0]                                         # toward the palm
    excess = lambda angle, axis=flexion: hand.wrist_excess(deg(angle) * axis).numpy()
    assert np.allclose(excess(60), 0, atol=1e-6) and np.allclose(excess(90), [deg(15), 0, 0], atol=1e-5)
    assert np.allclose(excess(-80), [deg(10), 0, 0], atol=1e-5) and np.allclose(excess(40, hand.wrist_axes[1]), [0, deg(10), 0], atol=1e-5)
    from pytorch3d.transforms import axis_angle_to_matrix
    root, rotvec = torch.eye(3).repeat(3, 1, 1), torch.zeros(3, 53, 3)
    rotvec[1, WRISTS['right']] = deg(90) * flexion                      # 15 deg past: (15 / 5)^2
    rotvec[2, 19, 0] = deg(100)                                          # the right forearm turned 10 deg past at the elbow
    assert np.allclose(wrist_cost(body, root, rotvec, 5.).numpy(), [0, 9, 4], atol=1e-3)
    # held to a grip, the wrist is measured with the grip's turn against the forearm (here at rest), by the grip's weight
    goal = axis_angle_to_matrix(deg(90) * flexion[None].repeat(3, 1))
    cost = wrist_cost(body, root, torch.zeros(3, 53, 3), 5., {'right': (goal, torch.tensor([0., 1., .5]))})
    assert np.allclose(cost.numpy(), [0, 9, 4.5], atol=1e-3)
    # what the arm alone could not remove is allowed: only the excess beyond it costs
    allowance = {'left': torch.zeros(3, 3), 'right': torch.tensor([[0., 0, 0]] * 3) + torch.tensor([deg(10), 0, 0])}
    cost = wrist_cost(body, root, torch.zeros(3, 53, 3), 5., {'right': (goal, torch.ones(3))}, allowance)
    assert np.allclose(cost.numpy(), [1, 1, 1], atol=1e-3)                   # (15 - 10) / 5, squared
    # only the arm gives way: no pull on the trunk above the collar
    rotvec = torch.zeros(3, 53, 3, requires_grad=True)
    wrist_cost(body, root, rotvec, 5., {'right': (goal, torch.ones(3))}).sum().backward()
    assert float(rotvec.grad[:, [3, 6, 9]].abs().sum()) == 0 and float(rotvec.grad[:, [14, 17, 19]].abs().sum()) > 0
    rows = hand.rotations(hand.limits[..., 1] + .3)                     # every finger joint past its range
    assert torch.allclose(hand.components(hand.within(rows)), hand.limits[..., 1], atol=1e-6)
    assert np.allclose(np.rad2deg(tilt(torch.tensor([[0., 1, 0]]), torch.tensor([[1., 1, 0]])).numpy()), 45, atol=1e-3)


def test_anyhand_keys_follow_its_conventions(body, tmp_path):
    """AnyHand gives a left hand as the mirrored right hand: our left hand with the converted rows and turn
    must land on its camera joints; an off-centre crop turns the key toward the ray through the crop."""
    from pytorch3d.transforms import axis_angle_to_matrix
    from scipy.spatial.transform import Rotation
    from obj_retarget.humanfit.hands import MIRROR, anyhand_key, openpose_of_skin, toward
    torch.manual_seed(1)
    op = openpose_of_skin()
    hand = body.hands['right']
    components = torch.rand(15, 3) * .6; components[:, 1:] *= .2
    rows = hand.rotations(components)
    G = Rotation.from_rotvec([.4, -1., .3]).as_matrix()
    right = hand.skin(rows[None])[1][0].numpy()[op]
    size, f = (640., 360.), 300.
    for side, centre in (('right', (320., 180.)), ('left', (320., 180.)), ('right', (560., 60.))):
        camera = (right - right[0]) @ G.T + [0, 0, 2.]
        if side == 'left':
            camera = camera @ MIRROR
        q = np.concatenate([G[None], axis_angle_to_matrix(rows).numpy()]).astype(np.float32)
        path = tmp_path / f'{side}_{int(centre[0])}.npz'
        np.savez(path, mano_rotation_matrices_canonical=q, joints_input_camera=camera,
                 projection_K=np.array([[f, 0, centre[0]], [0, f, centre[1]], [0, 0, 1]]), input_image_size=np.array(size),
                 box_center=np.array(centre))
        clip = SimpleNamespace(size=size, frame_size=size, n=1, K=np.array([[[f, 0, 320.], [0, f, 180.], [0, 0, 1]]]))
        key = anyhand_key(dict(side=side, frame=0, prediction=str(path)), (0, 0, *size), clip)
        ours = body.hands[side].skin(torch.tensor(key['rows'], dtype=torch.float32)[None])[1][0].numpy()[op]
        expected = camera - camera[0]
        if centre == (320., 180.):
            assert np.abs((ours - ours[0]) @ key['rotation'].T - expected).max() < .006   # metres: the hands' small asymmetry
            assert np.allclose(key['keypoints'], camera[:, :2] / camera[:, 2:] * f + centre, atol=1e-6)
        else:
            assert np.allclose(key['rotation'], toward([240. / f, -120. / f, 1.]) @ G, atol=1e-6)


def test_tracking_lifts_an_interpolated_hand_out_of_the_object_and_keeps_the_grips(body):
    """A hand resting on a box at two grips; between them the schedule sinks it 5 mm into the box.
    Tracking brings it out and leaves the grips' own frames as they were."""
    from scipy.spatial.transform import Rotation
    from obj_retarget.humanfit.objects import Geometry
    from obj_retarget.humanfit.track import Track
    from obj_retarget.humanfit.body import WRISTS, ELBOWS
    n, s = 11, body.scale
    box = trimesh.creation.box(extents=[.4 * s, .4 * s, .2 * s])               # top face at z = .1 s
    geo = Geometry(box.vertices, box.faces)
    hand = body.hands['right']
    R = Rotation.from_rotvec([np.pi, 0, 0]).as_matrix()
    rows = np.repeat(hand.relaxed().cpu().numpy()[None], n, 0)
    with torch.no_grad():
        v, _ = hand.place(torch.tensor(rows[:1]), torch.tensor(R[None], dtype=torch.float32), torch.zeros(1, 3), s)
    lowest = float(v[0, :, 2].min())
    rest = np.array([0., 0., .1 * s - lowest + .002 * s])                     # its lowest point 2 mm above the top
    position = np.repeat(rest[None], n, 0); position[1:-1, 2] -= .007 * s       # 5 mm into the box in between
    rotation = np.repeat(R[None], n, 0)
    K = np.array([[500., 0, 320], [0, 500., 240], [0, 0, 1]])
    clip = SimpleNamespace(object_pose=np.repeat(np.eye(4)[None], n, 0), K=np.repeat(K[None], n, 0),
                           keypoints=np.zeros((n, 17, 2)), keypoint_scores=np.zeros((n, 17)),
                           to_object=lambda f, p: np.asarray(p))
    joints = np.zeros((n, 127, 3)); joints[:, ELBOWS['right']] = rest + [0, -.25 * s, .1 * s]; joints[:, WRISTS['right']] = rest
    grips = [dict(span=[0, 0], key_frames=[0], fingers=rows[0], rotation=R, position=position[0]),
             dict(span=[n - 1, n - 1], key_frames=[n - 1], fingers=rows[-1], rotation=R, position=position[-1])]
    start = dict(joints=joints)
    phase = dict(hold=np.ones(n, bool), approach=np.zeros(n), release=np.zeros(n), regrip=np.r_[False, [True] * (n - 2), False])
    track = Track(clip, body, geo, 'right', np.arange(n), grips, rows, position, rotation, s, start, phase)
    r, t, Rt, report = track.run()
    assert report['penetration_mm_before'] > 4 and report['penetration_mm'] < 1.5
    assert np.allclose(t[[0, -1]], position[[0, -1]]) and np.allclose(Rt[[0, -1]], rotation[[0, -1]], atol=1e-6)


def test_tracking_keeps_its_start_when_its_solve_pushes_the_hand_into_the_object(body, monkeypatch):
    """A continued track whose solve leaves the hand deeper in the object than its start (beyond skin) hands on the
    start, and says so (one clip: 1.0 -> 19.9 mm, fingers through a thin edge)."""
    from scipy.spatial.transform import Rotation
    from obj_retarget.humanfit.objects import Geometry
    from obj_retarget.humanfit.track import Track
    from obj_retarget.humanfit.body import WRISTS, ELBOWS
    n, s = 7, body.scale
    box = trimesh.creation.box(extents=[.4 * s, .4 * s, .2 * s])
    geo = Geometry(box.vertices, box.faces)
    hand = body.hands['right']
    R = Rotation.from_rotvec([np.pi, 0, 0]).as_matrix()
    rows = np.repeat(hand.relaxed().cpu().numpy()[None], n, 0)
    position = np.repeat(np.array([[0., 0., .2 * s]]), n, 0)
    position[1:-1, 0] += np.linspace(0, .02 * s, n - 2)
    rotation = np.repeat(R[None], n, 0)
    K = np.array([[500., 0, 320], [0, 500., 240], [0, 0, 1]])
    clip = SimpleNamespace(object_pose=np.repeat(np.eye(4)[None], n, 0), K=np.repeat(K[None], n, 0),
                           keypoints=np.zeros((n, 17, 2)), keypoint_scores=np.zeros((n, 17)), to_object=lambda f, p: np.asarray(p))
    joints = np.zeros((n, 127, 3)); joints[:, WRISTS['right']] = position; joints[:, ELBOWS['right']] = position + [0, -.25 * s, .1 * s]
    grips = [dict(span=[0, 0], key_frames=[0], fingers=rows[0], rotation=R, position=position[0]),
             dict(span=[n - 1, n - 1], key_frames=[n - 1], fingers=rows[-1], rotation=R, position=position[-1])]
    phase = dict(hold=np.ones(n, bool), approach=np.zeros(n), release=np.zeros(n), regrip=np.r_[False, [True] * (n - 2), False])
    track = Track(clip, body, geo, 'right', np.arange(n), grips, rows, position, rotation, s, dict(joints=joints), phase)
    depths = iter([torch.full((n,), 1.0), torch.full((n,), 19.9)])
    monkeypatch.setattr(track, 'penetration_mm', lambda *a: next(depths))
    with torch.no_grad():
        track.d_pos.add_(.01)                          # whatever the solve does, its result is deeper by the measure
    r, t, Rt, report = track.run()
    assert 'kept_start' in report and report['penetration_mm'] == 19.9
    assert np.allclose(t, position, atol=1e-5) and np.allclose(Rt, rotation, atol=1e-5) and np.allclose(r, rows, atol=1e-4)


def test_tracking_keeps_a_holding_hand_touching_between_its_grips(body):
    """A hand held 1 cm above a box: its grips' regions touch nothing, so only a hold that needs a digit on the object
    brings it down onto the box; without that it stays where it was."""
    from scipy.spatial.transform import Rotation
    from obj_retarget.humanfit.objects import Geometry
    from obj_retarget.humanfit.track import Track
    from obj_retarget.humanfit.body import WRISTS, ELBOWS
    n, s = 9, body.scale
    box = trimesh.creation.box(extents=[.4 * s, .4 * s, .2 * s])               # top face at z = .1 s
    geo = Geometry(box.vertices, box.faces)
    hand = body.hands['right']
    R = Rotation.from_rotvec([np.pi, 0, 0]).as_matrix()
    rows = np.repeat(hand.relaxed().cpu().numpy()[None], n, 0)
    f32 = lambda x: torch.tensor(np.asarray(x)[None], dtype=torch.float32)
    place = lambda r, Rh, t: hand.place(f32(r), f32(Rh), f32(t), s)[0][0]
    with torch.no_grad():
        lowest = float(place(rows[0], R, np.zeros(3))[:, 2].min())
    above = np.array([0., 0., .1 * s - lowest + .01 * s])                    # its lowest point 1 cm above the top
    position, rotation = np.repeat(above[None], n, 0), np.repeat(R[None], n, 0)
    K = np.array([[500., 0, 320], [0, 500., 240], [0, 0, 1]])
    clip = SimpleNamespace(object_pose=np.repeat(np.eye(4)[None], n, 0), K=np.repeat(K[None], n, 0),
                           keypoints=np.zeros((n, 17, 2)), keypoint_scores=np.zeros((n, 17)),
                           to_object=lambda f, p: np.asarray(p))
    joints = np.zeros((n, 127, 3)); joints[:, ELBOWS['right']] = above + [.25 * s, 0, .1 * s]; joints[:, WRISTS['right']] = above
    grips = [dict(span=[0, 0], key_frames=[], fingers=rows[0], rotation=R, position=above),        # no anchored frames
             dict(span=[n - 1, n - 1], key_frames=[], fingers=rows[-1], rotation=R, position=above)]
    gaps = []
    for digits in (0, 1):
        phase = dict(hold=np.ones(n, bool), approach=np.zeros(n), release=np.zeros(n), regrip=np.r_[False, [True] * (n - 2), False],
                     digits=np.full(n, digits))
        r, t, Rt, _ = Track(clip, body, geo, 'right', np.arange(n), grips, rows, position, rotation, s, dict(joints=joints), phase).run()
        with torch.no_grad():                                                   # the hand's lowest point over the top (mm)
            gaps.append([(float(place(r[f], Rt[f], t[f])[:, 2].min()) - .1 * s) / s * 1000 for f in range(n)])
    assert min(gaps[0]) > 8 and max(gaps[1]) < 4


def test_tracking_holds_the_regions_each_grip_touches_with_its_own_fingers(body):
    """A grip keeps its fingers as axis-angle rows: the regions Track holds on the object are the ones that hand
    touches. A pointing index finger rests its tip on a box (read as finger angles instead, it would point away)."""
    from scipy.spatial.transform import Rotation
    from obj_retarget.humanfit.objects import Geometry
    from obj_retarget.humanfit.track import Track, DEFAULTS
    from obj_retarget.humanfit.body import WRISTS, ELBOWS, digit_joint
    n, s = 3, body.scale
    box = trimesh.creation.box(extents=[.4 * s, .4 * s, .2 * s])               # top face at z = .1 s
    geo = Geometry(box.vertices, box.faces)
    hand = body.hands['right']
    components = torch.zeros(15, 3)
    for k in range(3):components[digit_joint('index', k), 0] = np.deg2rad(30.)
    fingers = hand.rotations(components).cpu().numpy()
    R = Rotation.from_rotvec([np.pi / 2, 0, 0]).as_matrix()
    f32 = lambda x: torch.tensor(np.asarray(x)[None], dtype=torch.float32)
    with torch.no_grad():
        lowest = float(hand.place(f32(fingers), f32(R), torch.zeros(1, 3), s)[0][0, :, 2].min())
    position = np.array([0., 0., .1 * s - lowest - .001 * s])                 # its lowest point 1 mm into the top
    K = np.array([[500., 0, 320], [0, 500., 240], [0, 0, 1]])
    clip = SimpleNamespace(object_pose=np.repeat(np.eye(4)[None], n, 0), K=np.repeat(K[None], n, 0),
                           keypoints=np.zeros((n, 17, 2)), keypoint_scores=np.zeros((n, 17)),
                           to_object=lambda f, p: np.asarray(p))
    joints = np.zeros((n, 127, 3)); joints[:, ELBOWS['right']] = position + [.25 * s, 0, .1 * s]; joints[:, WRISTS['right']] = position
    grips = [dict(span=[f, f], key_frames=[], fingers=fingers, rotation=R, position=position) for f in (0, n - 1)]
    phase = dict(hold=np.ones(n, bool), approach=np.zeros(n), release=np.zeros(n), regrip=np.zeros(n, bool))
    track = Track(clip, body, geo, 'right', np.arange(n), grips, np.repeat(fingers[None], n, 0), np.repeat(position[None], n, 0),
                  np.repeat(R[None], n, 0), s, dict(joints=joints), phase)
    touching = lambda rows: (track.region_distance(track.grid(hand.place(f32(rows), f32(R), f32(position), s)[0]))[0] / s
                             < DEFAULTS['contact_mm'] / 1000).cpu().numpy()
    with torch.no_grad():
        held, misread = touching(fingers), touching(hand.rotations(torch.as_tensor(fingers)).numpy())
    assert held[hand.region_names.index('index3')] and not np.array_equal(held, misread)
    assert np.array_equal(track.contact_w[0].cpu().numpy() > 0, held)


def test_a_finger_that_meets_nothing_stops_nearest_the_object_not_at_its_joint_limit(body):
    from obj_retarget.humanfit.grasp import DEFAULTS, Grip
    hand = body.hands['right']
    grip = Grip.__new__(Grip)                                  # only what closing the fingers reads
    grip.o, grip.hand, grip.s, grip.device, grip.limits, grip.target = dict(DEFAULTS), hand, 1., 'cpu', hand.limits.clone(), None
    wrist, palm = hand.rest_j[0], hand.palm_center - hand.rest_j[0]          # the wrist frame; the palm faces -y
    beyond = 1.3 * (hand.rest_v[hand.tips['middle']] - wrist)                  # past the middle fingertip, along the fingers
    start, R0 = torch.zeros(1, 51), torch.eye(3)[None]
    fingers = list(range(12))                                  # index, middle, pinky, ring (the thumb points elsewhere)
    open_, limit = hand.limits[fingers, 0, 0].clamp(min=0.), hand.limits[fingers, 0, 1]
    grip.grid = lambda v: (v - beyond).norm(dim=-1) - .005
    flexion = grip.close(start, R0, nearest=True)[0, :45].view(15, 3)[fingers, 0]
    assert (flexion < np.radians(10.)).all()                   # curling takes them away: they stay open
    ranked = grip.close(start, R0)[0, :45].view(15, 3)[fingers, 0]
    assert torch.allclose(ranked, limit)                       # for ranking they curl on to the limit
    grip.grid = lambda v: v[..., 1] - (palm[1] - .03)          # a floor 3 cm under the palm: the fingers stop on it
    flexion = grip.close(start, R0, nearest=True)[0, :45].view(15, 3)[fingers, 0]
    assert (flexion <= limit + 1e-6).all() and (flexion > open_).any() and not torch.allclose(flexion, limit)
    assert torch.allclose(grip.close(start, R0)[0, :45].view(15, 3)[fingers, 0], flexion)   # met: the same either way


def test_the_nose_and_eyes_count_only_while_the_face_turns_toward_the_camera():
    from obj_retarget.humanfit.fit import face_shown
    turns = torch.tensor([0., 90., 105., 110., 150., 180.])
    joints = torch.zeros(len(turns), 60, 3)
    joints[:, 58] = torch.tensor([.07, 0., 2.]); joints[:, 59] = torch.tensor([-.07, 0., 2.])     # ears, 2 m ahead
    a = torch.deg2rad(turns)                                    # 0: the face toward the camera (-z), 180: away
    joints[:, 55] = torch.tensor([0., 0., 2.]) + .1 * torch.stack([torch.sin(a), torch.zeros_like(a), -torch.cos(a)], 1)
    assert torch.allclose(face_shown(joints, 100., 120.), torch.tensor([1., 1., .75, .5, 0., 0.]), atol=1e-4)


def test_approach_starts_from_the_turn_the_free_hand_shows():
    from scipy.spatial.transform import Rotation
    from obj_retarget.humanfit.track import Track
    n = 12
    clip = SimpleNamespace(holding=lambda side: np.arange(n) >= 8)
    turn = lambda deg: Rotation.from_euler('z', deg, degrees=True).as_matrix()
    start = dict(wrists={'right': np.repeat(turn(90)[None], n, 0)})                   # the scale pass
    dense = [dict(side='right', frame=2, rotation=turn(30), confidence=.3),
             dict(side='right', frame=9, rotation=turn(60), confidence=.3)]           # frame 9 holds: not the free hand
    out = Track.free_turns(SimpleNamespace(span=np.arange(n)), clip, 'right', start, [], dense, np.repeat(np.eye(4)[None], n, 0), reach=3)
    assert np.allclose(out[[0, 5]], turn(30)) and np.allclose(out[[6, 11]], turn(90))
    assert Track.free_turns(SimpleNamespace(span=np.arange(n)), clip, 'right', {}, [], dense, None) is None


def test_dense_boxes_follow_the_forearm_and_clean_drops_a_flipped_hand():
    from scipy.spatial.transform import Rotation
    from obj_retarget.humanfit.dense import boxes, clean
    n = 12
    keypoints = np.zeros((n, 17, 2)); scores = np.ones((n, 17))
    keypoints[:, 7] = [100., 100.]; keypoints[:, 9] = [100., 150.]              # left elbow above the wrist (observation px)
    scores[3, 9] = .1                                                           # a wrist not seen: no box
    clip = SimpleNamespace(n=n, keypoints=keypoints, keypoint_scores=scores, size=(640, 360), frame_size=(1280, 720))
    found = boxes(clip, 'left')
    assert found[3] is None
    (x0, y0, x1, y1), weight = found[0]
    assert np.allclose([(x0 + x1) / 2, (y0 + y1) / 2], [200, 345], atol=1) and 0 < weight <= .3   # 0.45 forearms past the wrist
    turn = lambda deg: Rotation.from_rotvec([0, 0, np.radians(deg)]).as_matrix()
    dense = [dict(side='left', frame=f, rotation=turn(5 * (f % 2) + (170 if f == 6 else 0))) for f in range(n)]
    kept = {k['frame'] for k in clean(dense)}
    assert 6 not in kept and {5, 7} <= kept


def test_one_hand_read_as_both_hands_is_left_out_and_two_hands_side_by_side_are_kept():
    """Where the hidden hand's box falls on the seen hand, the reader reads that hand twice: both readings are left out
    (neither side can be told from them). Two hands next to each other on one handle are two hands and stay."""
    from obj_retarget.humanfit.dense import clean, read_twice
    hand = np.array([[0., 0.], [10, -20], [20, -30], [30, -32], [40, -30]] + [[x, y] for x in (15, 25, 35) for y in (-40, -50)])
    def key(side, f, at, points=hand, box=None):
        return dict(side=side, frame=f, rotation=np.eye(3), keypoints=points + at,
                    box=box if box is not None else [at[0] - 30, at[1] - 70, at[0] + 70, at[1] + 30])
    dense = []
    for f in range(14):
        left = np.array([100., 100.])
        right = left + ([2., 1.] if f in (4, 5) else [32., 0.] if f in (8, 9) else [120., 0.])   # 4-5: one hand twice;
        points = hand[::-1] if f == 5 else hand                                                 # 5: joints mislabelled
        box = [left[0] - 25, left[1] - 65, left[0] + 60, left[1] + 20] if f == 11 else None     # 11: boxes on each other
        dense += [key('left', f, left), key('right', f, right, points, box)]                    # 8-9: side by side
    assert read_twice(dense) == [4, 5, 11]
    kept = {(k['side'], k['frame']) for k in clean(dense)}
    assert not any(f in (4, 5, 11) for _, f in kept)
    assert {('left', 8), ('right', 8), ('left', 9), ('right', 9), ('left', 3), ('right', 6)} <= kept
    assert read_twice([dict(side='left', frame=0), dict(side='right', frame=0)]) == []   # readings without keypoints


def test_grasp_quality_needs_enclosing_contacts_and_support_needs_something_under_the_weight():
    from obj_retarget.humanfit.stability import cones, epsilon, support
    angles = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    ring = np.c_[np.cos(angles), np.sin(angles), np.zeros(8)] * .015          # contacts all round a 3 cm pole
    rings = np.concatenate([ring + [0, 0, z] for z in (-.03, 0., .03)])
    normals = rings.copy(); normals[:, 2] = 0.
    around = cones(rings, normals, np.zeros(3), .6, 8, .1)
    one_side = cones(rings[rings[:, 0] > .005], normals[rings[:, 0] > .005], np.zeros(3), .6, 8, .1)
    assert epsilon(around) > 0. and epsilon(one_side) == 0.
    up = np.array([0., 0., 1.])
    weight = np.r_[-up, np.zeros(3)]
    feet = np.array([[x, y, -.1] for x in (-.05, .05) for y in (-.05, .05)])  # resting on four corners under the centre
    assert support(cones(feet, np.repeat(-up[None], 4, 0), np.zeros(3), .5, 8, .1), weight) < 1e-6
    side = cones(np.array([[.05, 0., 0.]]), np.array([[1., 0., 0.]]), np.zeros(3), .5, 8, .1)    # a push from the side only
    assert support(side, weight) > .5 and support(np.zeros((0, 6)), weight) == 1.


def test_support_gap_is_zero_over_the_feet_and_the_distance_to_their_hull_beside_them():
    from obj_retarget.humanfit.balance import support_gap
    feet = torch.tensor([[[0., 0.], [.25, 0.], [.25, .1], [.3, .3], [.55, .3], [.55, .4]]]).repeat(4, 1, 1)
    on = torch.ones(4, 6, dtype=torch.bool)
    on[2, 3:] = False                                                        # one foot lifted
    on[3] = False                                                            # in the air
    point = torch.tensor([[.3, .15], [-.1, 0.], [.3, .15], [0., 0.]])
    gap = support_gap(point, feet, on)
    assert gap[0] == 0. and abs(float(gap[1]) - .1) < 1e-6                  # between the feet; 10 cm behind the heel
    assert abs(float(gap[2]) - .05 * 2 ** .5) < 1e-6 and torch.isnan(gap[3])  # off the standing foot's toe; no support


def test_a_pivot_holds_only_where_the_ankle_stays():
    from obj_retarget.humanfit.feet import plan
    n = 40
    states = {'left': np.array(['pivot'] * n, dtype=object), 'right': np.array(['fixed'] * n, dtype=object)}
    keypoints = np.zeros((n, 17, 2)); keypoints[:, :, 1] = 150.
    keypoints[10:22, 15, 0] = np.linspace(0, 100, 12); keypoints[22:, 15, 0] = 100.   # the left ankle takes a step
    people = np.zeros((n, 200, 200), bool); people[:, 20:180, 30:70] = True
    pivots = plan(states, keypoints, np.ones((n, 17)), people, np.ones(n, bool))['left']['pivots']
    assert pivots[0][0] == 0 and pivots[0][1] < 12 and pivots[-1][0] > 20 and pivots[-1][1] == n - 1
    assert not any(a <= 15 <= b for a, b in pivots)


def test_consistent_sides_undo_a_detector_swapping_the_legs_for_a_few_frames():
    from obj_retarget.humanfit.keypoints import consistent_sides
    n = 20
    k = np.zeros((n, 17, 2)); sc = np.full((n, 17), .9)
    stance, swing = np.zeros(n), np.linspace(60, -60, n)               # right foot planted, left foot stepping past it
    k[:, 14, 0], k[:, 16, 0] = stance, stance; k[:, 14, 1], k[:, 16, 1] = 50., 100.
    k[:, 13, 0], k[:, 15, 0] = swing, swing; k[:, 13, 1], k[:, 15, 1] = 50., 95.
    raw = k.copy()
    raw[6:11, [13, 15, 14, 16]] = k[6:11, [14, 16, 13, 15]]           # the detector names them the other way
    fixed, _ = consistent_sides(raw, sc)
    assert np.allclose(fixed, k)


def test_a_key_the_hand_cannot_hold_is_set_aside_only_for_a_broken_hand():
    from obj_retarget.humanfit.pipeline import decide
    odd, curl = {'odd': 'a finger curled unlike its neighbours'}, {'curl': "a digit 64 deg off the key's curl"}
    assert decide(odd, {}, 1.) == 'set aside' and decide({'digits': '2 digits'}, {}, 0.) == 'set aside'
    assert decide({'contact': 'the digits seen touching stay 30 mm off the surface'}, {}, 0.) == 'set aside'
    assert decide(curl, {}, 1.) == 'kept'                       # a noisy curl: followed still, and shown
    assert decide(odd, {'odd': 'also odd'}, 0.) is None          # no better without it
    assert decide(odd, {}, 9.) is None and decide({}, {}, 0.) is None


def test_rays_from_a_camera_meet_the_near_face_first():
    from obj_retarget.humanfit.objects import Geometry
    box = trimesh.creation.box((.2, .2, .2))
    hit = Geometry(box.vertices, box.faces).hits([0., 0., -1.], [[0., 0., 1.], [0., 1., 0.]])
    assert abs(hit[0] - .9) < 1e-5 and np.isinf(hit[1])


def test_a_key_hand_verdict_is_the_audits():
    from obj_retarget.humanfit.touchup import verdict
    gaps = dict(thumb=.5, index=3., middle=.2, ring=9., pinky=12., palm=1.)
    assert verdict(3., 2., [], gaps)['call'] == 'ok'                       # skin gives a few millimetres
    soft = verdict(7., 2., [], gaps)
    assert soft['call'] == 'soft' and soft['touching'] == 4 and soft['barely'] == ['index 3.0 mm']
    assert verdict(3., 2., ['middle'], gaps)['call'] == 'fix'               # a finger through the object, however shallow
    assert verdict(12., 2., [], gaps)['call'] == 'fix' and verdict(3., 11., [], gaps)['call'] == 'fix'


def test_a_converted_hand_that_lost_a_contact_of_the_hand_it_came_from_is_to_fix():
    """The person's hand from a reviewed bench hand: a part the bench hand touched and the converted hand does not (one
    key's palm and thumb 36/20 mm off after the conversion, called ok) makes it 'fix', naming the part."""
    from obj_retarget.humanfit.touchup import kept_contact, verdict
    gaps = dict(thumb=19.9, index=1., middle=.8, ring=9., pinky=12., palm=36.)
    met = dict(gaps_mm=gaps, verdict=verdict(1., 1., [], gaps))
    assert met['verdict']['call'] == 'ok'
    out = kept_contact(met, ['thumb', 'palm', 'index'])
    assert out['verdict']['call'] == 'fix' and set(out['lost']) == {'thumb', 'palm'} and 'palm (36.0 mm off)' in out['verdict']['why'][0]
    assert kept_contact(met, ['index', 'middle'])['verdict']['call'] == 'ok' and kept_contact(met, [])['lost'] == {}


def test_a_solve_that_goes_deeper_into_the_object_than_skin_gives_is_deeper():
    from obj_retarget.humanfit.track import deeper
    assert deeper(1.03, 19.86) and deeper(8., 14.)
    assert not deeper(1., 5.) and not deeper(8., 12.) and not deeper(3., 1.)


def test_hands_are_compared_contact_first():
    from obj_retarget.humanfit.touchup import holds, verdict

    def hand(through=(), inside=1., flesh=1., **gaps):
        gaps = dict(dict(thumb=1., index=1., middle=1., ring=9., pinky=9., palm=1.), **gaps)
        return dict(gaps_mm=gaps, inside_mm=inside, flesh_mm=flesh, through=list(through), verdict=verdict(inside, flesh, list(through), gaps))
    clean = hand()
    assert holds(clean) < holds(hand(through=['ring'], ring=0.))              # through the object: last, however it touches
    assert holds(clean) < holds(hand(middle=8.))                              # a part off the surface
    assert holds(hand(inside=7.)) < holds(hand(middle=8.))                    # skin gives: touching comes first
    assert holds(clean) < holds(hand(inside=7.)) and holds(hand(inside=.5)) < holds(clean)
    assert holds(hand(ring=1.), free=('ring',))[:3] == holds(clean, free=('ring',))[:3]   # a digit seen free does not count


def test_a_joint_is_past_its_range_where_the_audit_flags_it():
    from obj_retarget.humanfit.body import digit_joint
    from obj_retarget.humanfit.touchup import KeyHand
    hand = KeyHand.__new__(KeyHand)
    hand.device = 'cpu'
    excess = torch.zeros(15, 3)
    excess[digit_joint('thumb', 0), 2] = np.deg2rad(15.)              # within the thumb's 20 deg: its axes are rough
    excess[digit_joint('pinky', 1), 0] = np.deg2rad(12.)              # past a finger's 10
    excess[digit_joint('ring', 2), 1] = np.deg2rad(8.)
    hand.excess = lambda delta=None: excess
    assert hand.past_range() == ['pinky']


def test_a_digit_is_fixed_contact_first_and_without_ranges_as_before():
    from obj_retarget.humanfit.touchup import SETTINGS, KeyHand
    hand = KeyHand.__new__(KeyHand)
    tag = lambda d: int(d[0, 0])                                              # which option a delta is
    mark = lambda d, k: torch.where(torch.arange(45).view(15, 3) == 0, float(k), d)
    calls = []
    hand.delta, hand.free = torch.zeros(15, 3), []
    hand.wrong = lambda digit, parts, d: True
    hand.touches = lambda digit, d: True
    hand.depths = lambda digit, d: (0., 0.)
    hand.tolerances = lambda: (1., 1.)
    hand.reseat = lambda digit, touch, d: calls.append('reseat') or mark(d, 2)
    hand.polish = lambda digit, parts, d, ranged=True: mark(d, (1 if tag(d) == 0 else 3) if ranged else 4)
    hand.crosses = lambda digit, d: tag(d) in (0, 1, 3)                       # in its range but through the object
    hand.rank = lambda digit, parts, d: {0: (2, 9.), 1: (0, 0.), 2: (1, 2.), 3: (0, 0.), 4: (1, 9.)}[tag(d)]
    hand.o = dict(SETTINGS)
    hand.fix(['index'], [])
    assert tag(hand.delta) == 2 and calls == ['reseat']                       # out and back: clear of the object
    hand.delta, calls[:] = torch.zeros(15, 3), []
    hand.o = dict(SETTINGS, before=True)
    hand.fix(['index'], [])
    assert tag(hand.delta) == 4 and calls == []                               # the touch-up before ranges


def test_an_arm_is_placed_on_its_grip_before_the_fit_and_nothing_else_moves(body):
    from pytorch3d.transforms import axis_angle_to_matrix
    from scipy.spatial.transform import Rotation
    from obj_retarget.humanfit.body import WRISTS
    from obj_retarget.humanfit.fit import ARMS, options_with, place_arms
    rotvec = torch.zeros(2, 53, 3); rotvec[:, 16, 2], rotvec[:, 17, 2] = -1.2, 1.2      # arms down
    root, translation, ids = axis_angle_to_matrix(torch.zeros(2, 3)), torch.tensor([[0., 0., 3.]] * 2), torch.arange(2)
    with torch.no_grad():
        _, joints = body(root, rotvec, translation, ids)
        R = body.rotation(root, rotvec, WRISTS['right'])
    goal = joints[:, WRISTS['right']] + torch.tensor([.05, .03, -.04]) * body.scale        # 7 cm away, turned 30 degrees
    turned = R @ torch.tensor(Rotation.from_rotvec([0, .3, .45]).as_matrix(), dtype=torch.float32)
    targets = dict(right=(goal, turned, torch.tensor([1., 0.])), left=(goal, turned, torch.zeros(2)))
    offsets, report = place_arms(body, root, rotvec, translation, ids, 1., targets, options_with({}))
    assert report['before']['wrist_cm']['max'] > 6 and report['after']['wrist_cm']['max'] < .3
    assert report['before']['turn_deg']['max'] > 25 and report['after']['turn_deg']['max'] < 2
    moved = offsets.norm(dim=-1) > 0
    assert set(np.flatnonzero(moved[0].numpy()) + 1) <= set(ARMS['right']) and not moved[1].any()   # that arm, that frame


def test_each_holding_frame_belongs_to_the_grip_whose_stops_cover_it():
    from obj_retarget.humanfit.anchors import owners
    grips = [dict(side='right', holding=[10, 30], span=[14, 14], stops=[14, 19]), dict(side='right', holding=[10, 30], span=[25, 25]),
             dict(side='left', holding=[0, 5], span=[2, 2], strap='handle')]
    weight = np.zeros(40); weight[10:31] = 1
    owner = owners(grips, dict(right=dict(weight=weight), left=dict(weight=np.ones(40))), 40)
    assert np.all(owner['right'][10:20] == 0) and np.all(owner['right'][20:25] == -1) and np.all(owner['right'][25:31] == 1)
    assert np.all(owner['right'][:10] == -1) and np.all(owner['left'] == -1)            # a strap holds by its length


def test_fingertips_are_anchored_where_their_grip_touches_and_leaving_them_is_lost_contact(body):
    from scipy.spatial.transform import Rotation
    from obj_retarget.humanfit.objects import Geometry
    from obj_retarget.humanfit.anchors import TIP_IDS, grip_anchors, rows
    n, s = 6, body.scale
    box = trimesh.creation.box(extents=[.4 * s, .4 * s, .2 * s])                     # top face at z = .1 s
    geo = Geometry(box.vertices, box.faces)
    hand = body.hands['right']
    R = Rotation.from_rotvec([np.pi / 2, 0, 0]).as_matrix()                            # palm down, resting on its fingertips
    fingers = hand.relaxed().cpu().numpy()
    with torch.no_grad():
        _, j = hand.place(torch.tensor(fingers[None]), torch.tensor(R[None], dtype=torch.float32), torch.zeros(1, 3), s)
    tips = j[0, 16:].numpy()
    position = np.array([0., 0., .1 * s - tips[:, 2].min() + .002 * s])                # the lowest tip 2 mm above the top
    grips = [dict(side='right', holding=[0, n - 1], span=[2, 2], fingers=fingers, rotation=R, position=position, min_digits=3)]
    targets = dict(right=dict(weight=np.ones(n), digits=np.full(n, 3.)), left=dict(weight=np.zeros(n), digits=np.full(n, np.nan)))
    clip = SimpleNamespace(n=n, object_pose=np.repeat(np.eye(4)[None], n, 0), hands=dict(right=np.array(['hold'] * n, dtype=object),
                                                                                     left=np.array(['free'] * n, dtype=object)))
    held = grip_anchors(clip, body, geo, grips, targets, 1.)
    anchored = held['right']['weights'][0] > 0
    assert anchored.all() and np.allclose(held['right']['anchors'][0, :, 2], .1 * s, atol=1e-6)    # all five, on the top face
    V = np.zeros((n, 10475, 3)); V[:, TIP_IDS['right']] = tips + position
    V[4:, TIP_IDS['right'], 0] += .02 * s                                             # the hand slides 2 cm off them
    out = rows(clip, dict(vertices_camera=V), held, targets, s)
    assert np.all(out['right_tips'][:4] == anchored.sum()) and np.all(out['right_tips'][4:] == 0)
    assert np.allclose(out['right_tips_moved_mm'][:4], 0, atol=1e-3) and np.allclose(out['right_tips_moved_mm'][4:], 20, atol=.1)
    assert np.all(out['right_tips_needed'] == 2) and np.isnan(out['left_tips']).all()


def hand_joints(curl_deg=0.):
    """OpenPose joints of a toy hand: five digits along +y from the wrist, each bent by curl_deg at every joint."""
    joints = np.zeros((21, 3))
    for i in range(5):
        p, d = np.array([.02 * (i - 2), .03, 0.]), np.array([0., 1., 0.])
        joints[1 + 4 * i] = p
        for k in range(3):
            a = np.radians(curl_deg) * (k + 1)
            d = np.array([0., np.cos(a), np.sin(a)])
            p = p + .025 * d
            joints[2 + 4 * i + k] = p
    return joints


def test_a_hold_is_a_grasp_run_and_a_key_outside_one_holds_alone():
    from obj_retarget.humanfit.holds import find
    states = {'right': np.array(['free'] * 5 + ['hold'] * 10 + ['slide'] * 3 + ['touch'] * 2 + ['free'] * 5, dtype=object),
              'left': np.array(['free'] * 25, dtype=object)}
    keys = [dict(name='right_000007', side='right', frame=7), dict(name='right_000012', side='right', frame=12),
            dict(name='right_000018', side='right', frame=18)]
    found = find(states, keys)
    assert [(h['frames'], h['keys']) for h in found] == [([5, 14], ['right_000007', 'right_000012']), ([18, 18], ['right_000018'])]


def test_readings_are_borrowed_most_confident_first_and_only_when_they_differ():
    from obj_retarget.humanfit.holds import borrow
    poses = np.repeat(np.eye(4)[None], 30, 0)
    reading = lambda f, confidence, curl: dict(name=f'dense_right_{f:06d}', side='right', frame=f, confidence=confidence,
                                               rotation=np.eye(3), joints=hand_joints(curl))
    readings = [reading(10, .9, 0.), reading(11, .8, 2.), reading(12, .7, 30.), reading(13, .6, 31.), reading(40, .95, 30.)]
    hold = dict(side='right', frames=[5, 20])
    taken = borrow(poses, hold, [], readings)
    assert [r['frame'] for r in taken] == [10, 12]                    # f11 like f10, f13 like f12, f40 outside the hold
    key = dict(reading(8, .5, 30.), name='right_000008')
    assert [r['frame'] for r in borrow(poses, hold, [key], readings)] == [10]   # the most confident even like a key


def test_candidates_rank_sound_first_then_by_how_they_hold_where_the_image_cannot_tell():
    from obj_retarget.humanfit.holds import rank
    row = lambda image, grasp, verdict='ok', through=(), touching=6: dict(image=image, grasp=grasp, verdict=verdict, through=list(through),
                                                                         touching=touching)
    rows = [row(.41, 5.), row(.48, 25.7), row(.66, 35.1), row(.30, 40., through=['ring']), row(.20, 50., touching=2), row(1.2, 60.)]
    assert rank(rows) == [2, 1, 0, 5, 4, 3]       # within .3 of the best image: by grasp (steps of 10); unsound last
    assert rank([row(.63, 5.6), row(.86, 6.5)]) == [0, 1]        # grasps alike: the image decides


def test_the_wrist_bend_comes_from_the_hands_turn_and_the_forearms_direction(body):
    from pytorch3d.transforms import axis_angle_to_matrix
    deg = np.deg2rad
    for side in ('left', 'right'):
        hand = body.hands[side]
        flexion, deviation, forearm = hand.wrist_axes                      # rest axes; the forearm points elbow to wrist
        for angle, axis, want in ((60., flexion, [60., 0.]), (-50., flexion, [-50., 0.]), (20., deviation, [0., 20.])):
            R = axis_angle_to_matrix((deg(angle) * axis)[None])[0]         # the wrist bent so, the forearm at rest
            assert np.allclose(np.rad2deg(hand.wrist_bend(R, forearm).numpy()), want, atol=1e-3)
        R = axis_angle_to_matrix((deg(40.) * deviation)[None])[0]          # 10 deg past the deviation's range
        assert np.allclose(np.rad2deg(hand.wrist_bend_excess(R, forearm).numpy()), [0., 10.], atol=1e-3)
        twist = axis_angle_to_matrix((deg(70.) * forearm)[None])[0]       # the forearm's own turn changes nothing
        assert np.allclose(hand.wrist_bend(twist @ R, twist @ forearm).numpy(), hand.wrist_bend(R, forearm).numpy(), atol=1e-5)


def test_the_size_search_keeps_the_start_whose_evidence_ends_lowest():
    from obj_retarget.humanfit.fit import size_search

    class Pass:                                     # a pass that ends near its start; the evidence is best at 0.78
        def __init__(self, start, options):
            self.start, self.o = start, dict(weights=dict(size=1.))

        def solve(self, log=None):
            size = self.start + .3 * (.78 - self.start)
            prior = (np.log(size / self.start) / .08) ** 2
            return dict(total=100 * (size - .78) ** 2 + prior, terms=dict(size=prior), size=size)
    best, rows = size_search(lambda size, options: Pass(size, options), log=lambda *a: None)
    assert best == .8 and len(rows) == 6 and min(r['evidence'] for r in rows) == rows[1]['evidence']


def test_a_body_spilling_past_the_person_is_a_body_finding_and_findings_come_tier_by_tier():
    from obj_retarget.humanfit.audit import findings, summary
    n = 20
    rows = dict(frames=np.arange(n), keypoint_px=np.full(n, 3.), iou=np.full(n, .78), spill=np.full(n, .05),
                slide_cm=np.zeros(n), object_cm=np.zeros(n), acceleration_cm=np.zeros(n))
    for side in ('left', 'right'):
        for key in ('grip_cm', 'penetration_mm', 'digits', 'tips', 'tips_needed', 'stay_mm', 'reach', 'local_depth_cm', 'held_depth_cm',
                    'key_deg', 'key_finger_deg', 'key_digit', 'key_error'):
            rows[f'{side}_{key}'] = np.full(n, np.nan)
        rows[f'{side}_foot_cm'] = np.zeros(n); rows[f'{side}_planted'] = np.zeros(n, bool)
        rows[f'{side}_bend_deg'] = np.full(n, 90.); rows[f'{side}_odd_deg'] = np.zeros(n); rows[f'{side}_odd_key_deg'] = np.zeros(n)
    rows['hand_depth_baseline_cm'] = np.full(n, -5.)
    rows['spill'][4:10] = .18                                   # the outline past the person, IoU as before
    rows['left_penetration_mm'][12:16] = 12.                    # a contact finding, later in the clip
    found = findings(rows, np.ones(n, bool))
    spill = next(f for f in found if f['check'] == 'spill')
    assert spill['id'] == 'spill:4-9' and spill['tier'] == 'body'
    ordered = summary(rows, found)['findings']
    assert [f['check'] for f in ordered][:2] == ['hand_penetration', 'spill']


def test_exported_targets_weigh_as_much_as_the_fitted_hand_keeps_them(tmp_path):
    from obj_retarget.humanfit.anchors import export, TIP_IDS, FAR_MM, TOUCH_MM
    from obj_retarget.humanfit.body import HANDS
    n, scale = 3, .5                                            # scene units per body metre
    tips = np.zeros((n, 5, 3)); tips[:, :, 0] = np.arange(5) * .01
    held = {'object_scale': 1., 'tip_vertex_ids': np.array([TIP_IDS[s] for s in HANDS])}
    for side in HANDS:
        held.update({f'{side}_anchors': tips, f'{side}_tips': tips, f'{side}_weights': np.ones((n, 5)),
                     f'{side}_grip': np.zeros(n, int), f'{side}_skin_ids': np.arange(3), f'{side}_skin_faces': np.zeros((1, 3), int)})
    np.savez(tmp_path / 'anchors.npz', **held)
    V = np.zeros((n, 10475, 3))
    for side in HANDS:
        V[:, TIP_IDS[side]] = tips
    moved_mm = [0., 21., 40.]                                   # the fitted fingertips, from where the grip has them
    for f, mm in enumerate(moved_mm):
        V[f, TIP_IDS['right'], 1] += mm / 1000 * scale
    motion = dict(vertices_camera=V, joints_camera=np.zeros((n, 127, 3)), frame_ids=np.arange(n), fps=np.array(30.),
                  global_scale=np.array(scale))
    pose = np.tile(np.eye(4), (n, 1, 1))
    export(tmp_path, tmp_path / 'anchors.npz', motion, pose, pose)
    w = np.load(tmp_path / 'contact_targets.npz')['right_weights']
    assert np.allclose(w[0], 1) and np.allclose(w[1], (FAR_MM - 21) / (FAR_MM - TOUCH_MM)) and np.allclose(w[2], 0)
    assert np.allclose(np.load(tmp_path / 'contact_targets.npz')['left_weights'], 1)
    export(tmp_path, tmp_path / 'anchors.npz', motion, pose)                                   # without the object: as recorded
    assert np.allclose(np.load(tmp_path / 'contact_targets.npz')['right_weights'], 1)


def test_a_claw_on_a_pole_is_seated_and_closed_into_a_wrap(body):
    """A right hand half-curled 3 cm above a pole that runs across its palm (a reading's fist round nothing): conformed,
    it rests on the pole and its fingers wrap it, no deeper than the tolerance; a digit set free is left as it was."""
    from obj_retarget.humanfit.conform import conform_grip
    from obj_retarget.humanfit.objects import Geometry
    from obj_retarget.humanfit.body import digit_joint
    s, hand = body.scale, body.hands['right']
    knuckle, palm = hand.rest_joints[1 + digit_joint('middle', 0)], hand.palm_center.numpy()
    centre = (.3 * knuckle + .7 * palm) * s
    centre[1] = (palm[1] - .03) * s                                                 # 3 cm below the palm (it faces -y)
    pole = trimesh.creation.cylinder(radius=.0125 * s, height=.4 * s)                 # along z: across the palm at rest
    pole.apply_translation([centre[0], centre[1], 0.])
    claw = torch.zeros(15, 3); claw[:, 0] = .6
    grip = dict(side='right', rotation=np.eye(3), position=np.zeros(3), fingers=hand.rotations(claw).numpy(), holding=[0, 1],
                named=['thumb', 'index', 'middle', 'ring', 'pinky', 'palm'], free=[])
    clip = SimpleNamespace(object_pose=np.repeat(np.eye(4)[None], 2, 0), K=np.repeat(np.diag([500., 500., 1.])[None], 2, 0),
                           keypoints=np.zeros((2, 17, 2)), keypoint_scores=np.zeros((2, 17)))
    one = dict(shifts_cm=(0.,), turns_deg=(0.,), rolls_deg=(0.,))
    out, report = conform_grip(clip, body, Geometry(pole.vertices, pole.faces), grip, s, one)
    assert report['before']['segments'] <= 2 and report['before']['inside_mm'] > 5
    assert report['after']['segments'] >= 10 and report['after']['palm'] == 1 and report['after']['thumb'] == 1
    assert report['after']['inside_mm'] <= 2. and report['moved_mm'] > 10
    assert len(out['contact_ids']) and out['metrics']['conform']['after']['segments'] == report['after']['segments']
    loose = dict(grip, free=['pinky'])
    out, report = conform_grip(clip, body, Geometry(pole.vertices, pole.faces), loose, s, one)
    rows = [digit_joint('pinky', k) for k in range(3)]
    flexion = lambda f: hand.components(torch.as_tensor(np.asarray(f, np.float32)))[rows, 0]
    assert 'pinky' not in report['digits'] and report['after']['inside_mm'] <= 2.
    assert bool((flexion(out['fingers']) <= flexion(grip['fingers']) + 1e-4).all())        # made way, not closed onto it


def test_held_points_come_from_grasps_not_touches():
    """The body-only pass writes held points where a hand grasps or lies on the object: a touch's palm can be a
    finger's length off the surface, and the object stage's held term would pull the object to it."""
    from types import SimpleNamespace
    from obj_retarget.humanfit.clip import Clip
    clip = SimpleNamespace(hands=dict(right=np.array(['free', 'touch', 'hold', 'contact', 'slide', 'release'], dtype=object)),
                           valid=np.array([True, True, True, True, True, False]))
    assert Clip.grasping(clip, 'right').tolist() == [False, False, True, True, True, False]
    assert Clip.holding(clip, 'right').tolist() == [False, True, True, True, True, False]


def test_scene_world_without_a_person_floor(tmp_path):
    """No floor under the person: the clip gets no floor, the scene's up, and the goal support as what the object rests on."""
    from obj_retarget.humanfit.clip import scene_world
    from obj_retarget.workflow.io import write
    plane = dict(point_world=[0, 0, .8], normal_world=[0, 0, 1], confidence=.5)
    write(tmp_path / 'scene.json', dict(ground=None, surfaces=dict(table=plane), obstacles=[], support_boxes=[], up_world=[0, 0, 1],
                                        goal_support='table', person_support=None))
    scene = scene_world(tmp_path / 'scene.json')
    assert scene['floor'] is None and np.allclose(scene['up'], [0, 0, 1]) and np.allclose(scene['support']['point'], [0, 0, .8])
    assert scene['support']['axes'] is None                                          # how far the top reaches: not said
    box = dict(plane, point_world=[0, 0, 0], rotation_world=np.eye(3).tolist(), half_size_world=[2, 3, .01])
    write(tmp_path / 'old.json', dict(ground=box, obstacles=[]))                     # an older scene: the floor box
    scene = scene_world(tmp_path / 'old.json')
    assert np.allclose(scene['up'], [0, 0, 1]) and np.allclose(scene['support']['point'], scene['floor'][0])
    assert np.allclose(scene['support']['axes'], [[1, 0, 0], [0, 1, 0]]) and np.allclose(scene['support']['half'], [2, 3])


def test_frames_human3r_did_not_read_are_recovered_from_carried_starts():
    """Where the person is seen but Human3R read nothing (the head out of frame), the fit starts from the frames it read:
    slerped and interpolated between two of them, the nearest past the ends; unseen frames stay out."""
    from obj_retarget.humanfit.clip import carried, recoverable
    n = 8
    started = np.array([0, 1, 1, 0, 0, 1, 0, 0], bool)
    people = np.zeros((n, 4, 4), bool); people[:, 1, 1] = True; people[7] = False
    scores = np.full((n, 17), .9); scores[6] = .1
    recovered = recoverable(people, scores, started)
    assert recovered.tolist() == [True, False, False, True, True, False, False, False]
    assert not recoverable(people, scores, np.zeros(n, bool)).any()          # nothing read: nothing to carry from
    rotvec = np.zeros((n, 53, 3)); rotvec[1:3, 0] = [0, 0, .2]; rotvec[5, 0] = [0, 0, .8]
    translation = np.zeros((n, 3)); translation[1:3] = [0, 0, 1]; translation[5] = [0, 0, 4]
    r, t, e = carried(rotvec, translation, np.zeros((n, 10)), started, recovered)
    assert np.allclose(r[0], rotvec[1]) and np.allclose(t[0], translation[1])
    assert np.allclose(t[3:5], [[0, 0, 2], [0, 0, 3]]) and np.allclose(r[3:5, 0], [[0, 0, .4], [0, 0, .6]])
    assert np.allclose(r[[1, 2, 5]], rotvec[[1, 2, 5]]) and np.allclose(t[6:], 0)


def support_clip(height, tilt_deg=0., half=(.5, .5), axes=True):
    """One frame: a 0.1 box with its centre at `height` over a support through the origin tilted about x (camera frame)."""
    from scipy.spatial.transform import Rotation
    from obj_retarget.humanfit.clip import Clip
    c = Clip()
    c.n, c.valid, c.straps, c.strap_lines = 1, np.ones(1, bool), [], {}
    R = Rotation.from_euler('x', tilt_deg, degrees=True).as_matrix()
    c.up = np.array([[0., 0., 1.]])
    c.support_point, c.support_normal = np.zeros((1, 3)), (R @ [0, 0, 1.])[None]
    c.support_axes = np.stack([R @ [1, 0, 0.], R @ [0, 1, 0.]])[None] if axes else None
    c.support_half = np.asarray(half)
    pose = np.eye(4); pose[:3, :3] = R; pose[:3, 3] = R @ [0, 0, height]
    c.object_pose = pose[None]
    return c


def test_the_object_rests_on_the_finite_top_and_weighs_down_the_scenes_up():
    """Support only from vertices on the top (either side, over its extent) and gravity along the scene's up: an object
    under the top or beside it is not held by it; on a frictionless slope it slides."""
    import trimesh
    from types import SimpleNamespace
    from obj_retarget.humanfit import stability
    from obj_retarget.humanfit.objects import Geometry
    box = trimesh.creation.box(extents=[.1, .1, .1])
    geometry = Geometry(box.vertices, box.faces)
    body = SimpleNamespace(hands={'left': SimpleNamespace(vertices=np.arange(3))})
    motion = dict(vertices_camera=np.full((1, 3, 3), 50.))                    # the hand far from the object
    evaluate = lambda c, mu=.5: stability.evaluate(c, body, geometry, motion, {'left': np.ones(1, bool)}, 1., dict(floor_mu=mu))
    on = evaluate(support_clip(.05))
    assert on['support_contacts'][0] > 0 and on['support_residual'][0] < 1e-6        # standing on the top
    below = evaluate(support_clip(-1.))
    assert below['support_contacts'][0] == 0 and below['support_residual'][0] > .99   # under it: nothing holds it
    beside = support_clip(.05); beside.object_pose[0, :3, 3] += [2., 0, 0]
    assert evaluate(beside)['support_contacts'][0] == 0                               # off the top's edge
    slope = evaluate(support_clip(.05, tilt_deg=30.), mu=0.)
    assert abs(slope['support_residual'][0] - .5) < .02                               # sin 30: the weight along the slope
    unknown = evaluate(support_clip(.05, axes=False))
    assert np.isnan(unknown['support_residual'][0])                                   # how far the top reaches: unknown


def test_feet_are_planted_only_where_they_can_stand():
    """An unknown foot standing still counts as planted on a floor, not without one; an ankle outside the image is not seen."""
    from obj_retarget.humanfit.feet import plan
    n = 12
    people = np.zeros((n, 20, 20), bool); people[:, 5:15, 5:15] = True
    states = {s: np.array(['unknown'] * n, dtype=object) for s in ('left', 'right')}
    keypoints = np.full((n, 17, 2), 10.); scores = np.full((n, 17), .9)
    on = plan(states, keypoints, scores, people, np.ones(n, bool))
    assert on['left']['planted'].all() and on['left']['runs']
    off = plan(states, keypoints, scores, people, np.ones(n, bool), floor=False)
    assert not off['left']['planted'].any() and not off['left']['runs']
    keypoints[:, 15:17, 1] = 30.                                                       # both ankles below the image
    assert not plan(states, keypoints, scores, people, np.ones(n, bool))['left']['planted'].any()


def test_legs_nothing_shows_start_standing_along_gravity():
    """No knee or ankle seen: each thigh along the scene's down (whatever the pelvis's turn), knees and ankles straight;
    a frame showing a knee keeps its legs."""
    from scipy.spatial.transform import Rotation
    from obj_retarget.humanfit.clip import legs_seen, standing
    n = 3
    rotvec = np.zeros((n, 53, 3)); rotvec[:, 4] = [1., 0, 0]; rotvec[:, 1] = [0, 0, .7]           # bent knees, a hip out
    upright = Rotation.from_euler('x', 180, degrees=True)                                       # body y up -> camera -y
    rotvec[:, 0] = upright.as_rotvec()
    rotvec[1, 0] = (Rotation.from_euler('x', 30, degrees=True) * upright).as_rotvec()           # a pelvis leaning
    up = np.tile([0., -1., 0.], (n, 1))                                                           # camera y down
    scores = np.zeros((n, 17)); scores[2, 13] = .9                                                # frame 2 shows a knee
    keypoints = np.full((n, 17, 2), 10.)
    people = np.zeros((n, 40, 40), bool); people[:, 5:15, 5:15] = True
    seen = legs_seen(keypoints, scores, people)
    assert seen.tolist() == [False, False, True]
    keypoints[2, 13] = [30., 30.]                                     # off the person: a sure keypoint (a mask missed the leg)
    assert legs_seen(keypoints, scores, people)[2]
    scores[2, 13] = .35                                                # ... a guess under a table, not on the person
    assert not legs_seen(keypoints, scores, people)[2]
    scores[2, 13] = .9
    carried, completed = standing(rotvec, up, seen)
    assert completed.tolist() == [True, True, False]
    assert np.allclose(carried[:2, [1, 2, 4, 5]], rotvec[2, [1, 2, 4, 5]])        # one frame shows them: its legs, no guess
    out, completed = standing(rotvec, up, [False] * n)                             # none does: standing
    assert completed.all()
    assert np.allclose(standing(np.zeros((1, 53, 3)), up[:1], [False])[0][0, 1], [np.pi, 0, 0])      # upside down: turned
    for f in (0, 1):
        thigh = Rotation.from_rotvec(out[f, 0]).apply(Rotation.from_rotvec(out[f, 1]).apply([0, -1., 0]))
        assert np.allclose(thigh, [0, 1, 0], atol=1e-9)                                           # down: camera +y
        assert np.allclose(out[f, [4, 5, 7, 8, 10, 11]], 0)


def test_a_broad_base_rests_on_a_small_top_with_no_vertex_over_it():
    """A face lying on the support counts though no vertex is over the top (surface samples, not vertices alone)."""
    import trimesh
    from types import SimpleNamespace
    from obj_retarget.humanfit import stability, strap
    from obj_retarget.humanfit.objects import Geometry
    box = trimesh.creation.box(extents=[2., 2., 1.])
    geometry = Geometry(box.vertices, box.faces)
    c = support_clip(.5, half=(.25, .25))                           # its base at the top's height, the top .5 wide
    assert not c.resting(0, geometry.vertices, .01).any()          # no vertex over the top
    assert c.resting(0, stability.surface_samples(geometry), .01).any()
    assert not strap.hanging(c, geometry, 1., 1.)[0]


def test_legs_a_clip_shows_are_carried_where_they_are_hidden():
    """Legs seen in enough frames (seated, say) carry to the frames that hide them: the nearest shown frame's legs, not
    standing."""
    from obj_retarget.humanfit.clip import LEGS, standing
    n = 7
    rotvec = np.zeros((n, 53, 3)); rotvec[:, 4] = [1.57, 0, 0]; rotvec[:, 1] = [-1.57, 0, 0]      # seated: knees and hips bent
    rotvec[3, LEGS] = 0.                                                                          # a guess in the hidden frame
    seen = np.array([1, 1, 1, 0, 1, 1, 1], bool)
    out, completed = standing(rotvec, np.tile([0., -1., 0.], (n, 1)), seen)
    assert completed.tolist() == [False] * 3 + [True] + [False] * 3
    assert np.allclose(out[3, LEGS], rotvec[2, LEGS])                                             # seated, as shown


def test_a_broad_base_rests_on_a_narrow_top():
    """A top far narrower than the base, no vertex or sample over it: the grid over the top finds the base on it."""
    import trimesh
    from obj_retarget.humanfit import stability, strap
    from obj_retarget.humanfit.objects import Geometry
    box = trimesh.creation.box(extents=[2., 2., 1.])
    geometry = Geometry(box.vertices, box.faces)
    c = support_clip(.5, half=(.01, .01))
    assert len(c.support_contacts(0, geometry, stability.surface_samples(geometry), .01)) > 0
    assert not strap.hanging(c, geometry, 1., 1.)[0]
    lifted = support_clip(.8, half=(.01, .01))                                                     # 30 cm above it
    assert len(lifted.support_contacts(0, geometry, stability.surface_samples(geometry), .01)) == 0


def test_a_face_beside_the_top_is_no_support():
    """An object below the top (its upper face against the top's underside plane) is not held up by it."""
    import trimesh
    from obj_retarget.humanfit import stability, strap
    from obj_retarget.humanfit.objects import Geometry
    box = trimesh.creation.box(extents=[2., 2., 1.])
    geometry = Geometry(box.vertices, box.faces)
    below = support_clip(-.5, half=(.01, .01))                      # its top face at the support's height, the box under it
    assert len(below.support_contacts(0, geometry, stability.surface_samples(geometry), .01)) == 0
    assert strap.hanging(below, geometry, 1., 1.)[0]
