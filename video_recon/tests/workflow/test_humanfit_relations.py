"""Relations, keyframes and phases of the keys bench (docs/HUMANFIT.md): the object's named places, a key carried to
another frame, a hold decided in phases."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh


def test_a_box_has_six_named_faces_with_their_edges_and_bands_along_its_length():
    from obj_retarget.humanfit.regions import Regions
    box = trimesh.creation.box(extents=(.70, .19, .125))
    r = Regions(box.vertices, box.faces, scale=1.)
    d = r.describe()
    assert len(d['faces']) == 6
    assert d['faces']['F1']['area_cm2'] == pytest.approx(70 * 19, rel=.02)       # the two largest sides first
    assert d['faces']['F2']['area_cm2'] == pytest.approx(70 * 19, rel=.02)
    assert sorted(d['faces']['F1']['neighbours']) == ['F3', 'F4', 'F5', 'F6']       # not its opposite side
    assert 'F1/F2' not in d['edges'] and 'F1/F3' in d['edges']
    assert d['bands']['length_cm'] == pytest.approx(70, rel=.01)
    edge = r.mask('F1/F3')
    assert edge.any() and not (edge & ~(r.mask('F1') | r.mask('F3'))).any()
    near_end = r.mask('F1&B10')
    assert near_end.any() and (near_end <= r.mask('F1')).all()
    assert (r.points[near_end] @ r.axis).min() > (r.points[r.mask('F1')] @ r.axis).mean()
    with pytest.raises(ValueError, match='F1..F6'):
        r.mask('F9')
    with pytest.raises(ValueError, match='share no edge'):
        r.mask('F1/F2')


def test_a_pole_has_bands_and_no_faces():
    from obj_retarget.humanfit.regions import Regions
    pole = trimesh.creation.cylinder(radius=.015, height=1., sections=48)
    r = Regions(pole.vertices, pole.faces, scale=1.)
    assert r.planes == [] and 'no flat faces' in r.names()
    top = r.mask('B10')
    assert top.any() and abs(float((r.points[top] @ r.axis).mean()) - .45) < .03


def test_a_key_carried_to_another_frame_keeps_its_hand_on_the_object():
    from scipy.spatial.transform import Rotation
    from obj_retarget.humanfit.keys import carried_key
    rng = np.random.default_rng(0)
    pose = lambda: np.vstack([np.c_[Rotation.random(random_state=rng).as_matrix(), rng.normal(size=3)], [0, 0, 0, 1]])
    P0, P1 = pose(), pose()
    key = dict(name='left_000060', side='left', frame=60, rotation=Rotation.random(random_state=rng).as_matrix(), keypoints=np.zeros((21, 2)))
    out = carried_key(key, P0, P1, 81, 'left_000081b')
    assert out['frame'] == 81 and out['name'] == 'left_000081b' and out['image'] is None
    assert np.allclose(P1[:3, :3].T @ out['rotation'], P0[:3, :3].T @ key['rotation'])       # the same turn on the object


def write_bench(tmp_path, holds):
    from obj_retarget.humanfit.holds import save_key
    for name in {p['name'] for h in holds for p in (h.get('phases') or [])} | {h['choice'] for h in holds if h.get('choice')}:
        (tmp_path / name).mkdir(exist_ok=True)
        save_key(dict(name=name, side='left', frame=60, rotation=np.eye(3), keypoints=np.zeros((21, 2))), tmp_path / name / 'key.json')
        (tmp_path / name / 'state.json').write_text(json.dumps(dict(key=name)))
    (tmp_path / 'holds.json').write_text(json.dumps(dict(holds=holds)))


def test_a_hold_decided_in_phases_gives_each_part_of_it_its_own_hand(tmp_path):
    from obj_retarget.humanfit.grasp import Grip
    from obj_retarget.humanfit.pipeline import decided_phases
    holds = [dict(id='left_000055_000109', side='left', frames=[55, 109], choice='left_000060', decision=dict(op='choose'),
                  phases=[dict(name='left_000060', frames=[55, 80]), dict(name='left_000095', frames=[90, 109])]),
             dict(id='right_000055_000109', side='right', frames=[55, 109], choice='right_000060', decision=None)]
    write_bench(tmp_path, holds)
    assert decided_phases(str(tmp_path), 'left', (53, 112)) == [(55, 80), (90, 109)]
    assert decided_phases(str(tmp_path), 'right', (53, 112)) == [] and decided_phases(str(tmp_path), 'left', (0, 40)) == []
    grip = lambda a, b: SimpleNamespace(o=dict(key_hands=str(tmp_path)), side='left', interval=(a, b))
    key, state, how = Grip.hold_choice(grip(53, 85))
    assert key['name'] == 'left_000060' and 'phase f55-80' in how
    key, state, how = Grip.hold_choice(grip(86, 112))
    assert key['name'] == 'left_000095' and 'phase f90-109' in how


def test_phases_are_checked_before_they_are_kept(tmp_path):
    from obj_retarget.humanfit.holds import choose
    holds = [dict(id='left_000055_000109', side='left', frames=[55, 109], choice='left_000060', decision=None,
                  phases=[dict(name='left_000060', frames=[55, 80]), dict(name='left_000095', frames=[90, 109])])]
    write_bench(tmp_path, holds)
    with pytest.raises(ValueError, match='outside'):
        choose(tmp_path, 'left_000055_000109', 'left_000060', 'x', [('left_000060', 40, 80)])
    with pytest.raises(ValueError, match='in order and apart'):
        choose(tmp_path, 'left_000055_000109', 'left_000060', 'x', [('left_000060', 55, 90), ('left_000095', 85, 109)])
    with pytest.raises(ValueError, match='no bench entry'):
        choose(tmp_path, 'left_000055_000109', 'left_000060', 'x', [('left_000060', 55, 80), ('nobody', 90, 109)])
    hold = choose(tmp_path, 'left_000055_000109', 'left_000060', 'thumb on F2 where the hand took hold', [('left_000060', 55, 80), ('left_000095', 90, 109)])
    assert hold['choice'] == 'left_000060' and [p['frames'] for p in hold['phases']] == [[55, 80], [90, 109]]
    assert json.loads((tmp_path / 'holds.json').read_text())['holds'][0]['decision']['why'] == 'thumb on F2 where the hand took hold'


def test_a_hold_is_not_chosen_by_a_board_older_than_its_candidates(tmp_path):
    import os
    from obj_retarget.humanfit.holds import choose
    board = tmp_path / 'holds' / 'left.jpg'
    board.parent.mkdir()
    holds = [dict(id='left_000055_000109', side='left', frames=[55, 109], choice='left_000060', decision=None,
                  board=str(board), candidates=[dict(name='left_000060'), dict(name='left_000095')])]
    write_bench(tmp_path, holds)
    board.write_bytes(b'jpg')
    old = board.stat().st_mtime
    os.utime(board, (old - 100, old - 100))                     # drawn before the hands were last edited
    with pytest.raises(ValueError, match='edited after'):
        choose(tmp_path, 'left_000055_000109', 'left_000060', 'x')
    os.utime(board, (old + 100, old + 100))                     # redrawn (humanfit holds)
    assert choose(tmp_path, 'left_000055_000109', 'left_000060', 'x')['choice'] == 'left_000060'


def test_the_palm_has_its_hidden_share_like_the_digits():
    from obj_retarget.humanfit.carry import hidden
    from obj_retarget.humanfit.body import DIGITS
    owner = np.array(['palm'] * 4 + [g for g in DIGITS for _ in range(2)], dtype=object)
    vertices = np.random.default_rng(0).normal(size=(len(owner), 3)) + [0, 0, 5]
    far = SimpleNamespace(hits=lambda origin, rays: np.full(len(rays), np.inf))             # nothing in front of the hand
    shares = hidden(SimpleNamespace(poses=[np.eye(4)], geo=far, s=1.), vertices, owner, 0)
    assert set(shares) == set(DIGITS) | {'palm'} and max(shares.values()) == 0


def test_the_mesh_names_hold_on_a_collision_proxy_without_its_bumps():
    from obj_retarget.humanfit.handtrack import RegionSurface
    from obj_retarget.humanfit.regions import Regions
    box = trimesh.creation.box(extents=(.70, .19, .125))
    for _ in range(5):
        box = box.subdivide()
    rng = np.random.default_rng(0)                     # a generated box: its sides dented and bulged by a few mm
    bumpy = trimesh.Trimesh(box.vertices + box.vertex_normals * rng.uniform(-.003, .003, (len(box.vertices), 1)), box.faces)
    r = Regions(bumpy.vertices, bumpy.faces, scale=1.)
    hull = bumpy.convex_hull                           # a proxy: one convex part
    p = r.on(hull.vertices, hull.faces)
    assert p.names() == r.names() and p.axis @ r.axis == pytest.approx(1.)
    for name in ('F1', 'F3', 'B10', 'F1&B2'):
        assert np.linalg.norm(p.points_of(name)[0].mean(0) - r.points_of(name)[0].mean(0)) < .01      # the same place
    spread = lambda n: float(np.degrees(np.arccos(np.clip(n @ (n.mean(0) / np.linalg.norm(n.mean(0))), -1, 1))).mean())
    assert spread(p.points_of('F1')[1]) < spread(r.points_of('F1')[1]) / 2                        # its side flat
    RegionSurface(p, 'F1&B2-B3')                       # the proxy's own triangles, named by the mesh
