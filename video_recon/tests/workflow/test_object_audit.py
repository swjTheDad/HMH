"""Trajectory audit: lean, depth and statics angles, static poses and the completion gate.
Synthetic depth rows stand in for rendered source measurements; no GPU or Blender."""
import json
from pathlib import Path

import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

from obj_retarget.object_refinement import audit as A
from obj_retarget.object_refinement import work
from obj_retarget.object_refinement.storage import complete, sha
from obj_retarget.workflow.io import read, write

AXIS, LENGTH = 2, .4


def posed(lean_deg, depth=1., twist=0.):
    """Camera pose of a box standing along camera -y, leaning `lean_deg` about camera x."""
    R = Rotation.from_euler('x', 90 + lean_deg, degrees=True).as_matrix() @ Rotation.from_euler('z', twist, degrees=True).as_matrix()
    P = np.eye(4); P[:3, :3] = R; P[:3, 3] = [0, 0, depth]
    return P


def test_profile_error_ignores_distance_and_measures_the_lean():
    t = np.linspace(.9, 1.1, 30); w = np.ones(30)
    assert A.profile_error(dict(surface_target=t, surface_model=1.3 * t, surface_weight=w)) == pytest.approx(0, abs=1e-12)
    tilted = A.profile_error(dict(surface_target=t, surface_model=t * np.exp(np.linspace(-.1, .1, 30)), surface_weight=w))
    assert tilted == pytest.approx(.1 / np.sqrt(3), rel=.1)
    assert A.profile_error(dict(surface_target=t[:5], surface_model=t[:5], surface_weight=w[:5])) is None


@pytest.mark.parametrize('reflect', [False, True])
def test_mirrored_lean_reflects_the_long_axis_and_joins_at_no_lean(reflect):
    mesh = trimesh.creation.box(extents=[.1, .02, LENGTH]); centre = np.zeros(3)
    reflections, turns = A.symmetries(mesh.vertices)
    assert len(reflections) == 4 and len(turns) == 4  # a box: three plane reflections, the point one, three half turns
    D = next(D for D in reflections if D[AXIS, AXIS] > 0) if reflect else None
    P = posed(25, twist=30); M = A.mirrored(P, AXIS, centre, D)
    assert A.lean(M, AXIS, centre) == pytest.approx(-A.lean(P, AXIS, centre), abs=1e-6)
    assert np.allclose(M[:3, 3], P[:3, 3])  # the centre stays
    assert np.allclose(M[:3, :3].T @ M[:3, :3], np.eye(3)) and np.linalg.det(M[:3, :3]) == pytest.approx(1)
    flat = posed(0, twist=30)
    assert np.allclose(A.mirrored(flat, AXIS, centre, D), flat, atol=1e-9)  # no lean: the pose itself
    if reflect:  # of the mirror image's equivalent poses, the one nearest the smallest turn: no half-turn sweep
        near = A.mirrored(P, AXIS, centre, D, turns, full=1e-9); smallest = A.mirrored(P, AXIS, centre)
        assert np.degrees(Rotation.from_matrix(near[:3, :3].T @ smallest[:3, :3]).magnitude()) <= 90
    if reflect:  # the mirror image of the whole object: the same outline from the camera, seen orthographically
        v = mesh.vertices; a = v @ P[:3, :3].T + P[:3, 3]; b = v @ M[:3, :3].T + M[:3, 3]
        assert np.allclose(np.sort(a[:, :2], 0), np.sort(b[:, :2], 0), atol=1e-6)


def test_stretches_and_widen():
    flags = np.zeros(40, bool); flags[[10, 11, 12, 15, 30]] = True
    assert A.stretches(flags, 4, 3) == [[10, 15]]
    angles = np.r_[np.zeros(5), np.linspace(0, 20, 5), np.full(20, 20.), np.linspace(20, 0, 5), np.zeros(5)]
    shot = np.zeros(40, int); blocked = np.zeros(40, bool)
    assert A.widen(15, 25, angles, 5., shot, blocked, 30) == (6, 33)
    assert A.widen(10, 31, angles, 5., shot, blocked, 3) == (7, 33)  # out of reach: the least lean in reach
    crossing = np.r_[np.full(10, -20.), np.full(10, 20.)]
    assert A.widen(12, 15, crossing, 5., np.zeros(20, int), np.zeros(20, bool), 30) == (10, 19)  # stops before the crossing


@pytest.fixture
def session(tmp_path, monkeypatch):
    """A 40-frame session: static 0-9 standing upright, frames 22-33 leaning the wrong way (+20 deg)
    against the observed depth, with a shared-size pose leaning on a wall for frame 5."""
    n = 40; mesh = trimesh.creation.box(extents=[.1, .02, LENGTH]); mesh_path = tmp_path / 'mesh.obj'; mesh.export(mesh_path)
    # posed(+x) leans the top toward the camera (audit lean -x); the observed depth fits that one
    leans = np.r_[np.zeros(10), np.linspace(0, 20, 8), np.linspace(20, -20, 4), np.full(12, -20.), np.linspace(-20, 0, 3), [0, 0, 0]]
    poses = np.array([posed(x) for x in leans]); cameras = np.repeat(np.eye(4)[None], n, 0)
    motion = dict(poses_camera=poses, poses_world=poses, camera_to_world=cameras, intrinsics=np.repeat(np.diag([500., 500, 1])[None], n, 0),
                  scale=np.array(1.), frame_ids=np.arange(n), fps=np.array(30.))
    run = tmp_path / 'runs' / 'base'; run.mkdir(parents=True); np.savez(run / 'object_motion.npz', **motion)
    write(run / 'report.json', dict(physical_failed_frames=[])); write(run / 'environment_audit.json', dict(failed_frames=[]))
    complete(run, dict(status='candidate_needs_visual_review'), ['object_motion.npz', 'report.json', 'environment_audit.json'])
    obs = tmp_path / 'obs.npz'; np.savez(obs, masks=np.ones((n, 8, 8), np.uint8))
    floor_y = .5 * LENGTH  # the box's lower end touches the plane y = +0.2 (camera y down)
    scene = tmp_path / 'scene.json'
    write(scene, dict(objects=[dict(name='floor', position=[0, floor_y + .05, 1], quaternion_wxyz=[1, 0, 0, 0], half=[2, .05, 2]),
                               dict(name='wall', position=[0, 0, 1.25], quaternion_wxyz=[1, 0, 0, 0], half=[2, 2, .05])]))
    from obj_retarget.shared_object_scale import statics
    boxes = [dict(name=o['name'], role=None, R=np.eye(3), centre=np.asarray(o['position'], float), half=np.asarray(o['half'], float))
             for o in read(scene)['objects']]
    monkeypatch.setattr(statics, 'scene_boxes', lambda _: (boxes, np.array([0., -1, 0])))
    leaning = posed(10, depth=1.); leaning[1, 3] -= .5 * LENGTH * (1 - np.cos(np.radians(10)))  # on the floor
    static_poses = tmp_path / 'static_poses.json'
    write(static_poses, dict(poses=[dict(frame=5, sample='v_f5', pose_world=leaning.tolist())]))
    states = tmp_path / 'states.json'; write(states, dict(static_intervals=[[0, 9]], cuts=[]))
    tracker = tmp_path / 'tracker.npz'; np.savez(tracker, **motion)  # the tracker kept to the run's branch
    paths = dict(mesh=str(mesh_path), observations=str(obs), states=str(states), scene=str(scene), video='',
                 static_poses=str(static_poses), motion=str(tracker), environment_priors=str(tmp_path / 'priors.json'))
    from obj_retarget.object_refinement import session as S
    monkeypatch.setattr(S, 'inputs', lambda root: (dict(frozen=dict(observations=dict(sha256='o'), mesh=dict(sha256='m'))), paths))

    class Rows:  # the observed depth profile always fits the backward (negative) lean
        def __init__(self, obs, renderer, root, identity, count, vertices, scene=None):
            self.vertices = vertices

        def evaluate(self, poses, frames=None):
            out = []
            for f in (range(len(poses)) if frames is None else frames):
                lean = A.lean(poses[f], AXIS, np.zeros(3))
                err = .01 + .004 * max(lean, 0)
                t = np.linspace(.9, 1.1, 20)
                out.append(dict(surface_target=t, surface_model=t * np.exp(err * np.sqrt(3) * np.linspace(-1, 1, 20)),
                                surface_weight=np.ones(20), iou=np.array(.7), depth_error=np.array(.02)))
            return out
    import obj_retarget.object_refinement.source as source, obj_retarget.render as render
    monkeypatch.setattr(source, 'Source', Rows)

    class Renderer:
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
    monkeypatch.setattr(render, 'Renderer', Renderer)
    monkeypatch.setattr(A, 'depth_board', lambda path, *a, **k: str(path))
    monkeypatch.setattr(A, 'static_board', lambda path, *a, **k: str(path))
    solved = []

    def solve(root, request):  # the candidate: the mirrored seed itself, as a run of the session
        out = Path(root) / 'runs' / request['id']
        if out.exists():  # an identical request is a cache hit, as in the real solve
            return dict(run=str(out), motion=str(out / 'object_motion.npz'))
        out.mkdir(parents=True)
        with np.load(request['motion']) as z:
            np.savez(out / 'object_motion.npz', **dict(z))
        write(out / 'report.json', dict(physical_failed_frames=[])); write(out / 'environment_audit.json', dict(failed_frames=[]))
        complete(out, dict(status='candidate_needs_visual_review'), ['object_motion.npz', 'report.json', 'environment_audit.json'])
        solved.append(request)
        return dict(run=str(out), motion=str(out / 'object_motion.npz'))
    monkeypatch.setattr(S, 'solve', solve)
    return tmp_path, run, solved


def test_audit_finds_the_wrong_lean_solves_its_mirror_and_compares_static_poses(session):
    root, run, solved = session
    result = A.audit(root, run)
    record = read(result['audit'])
    lean = next(f for f in record['findings'] if f['angle'] == 'lean')
    a, b = lean['interval']
    assert a <= 22 and b >= 33 and a >= 18 and b <= 37  # widened to where the lean crosses the image plane
    assert lean['numbers']['mirror_profile'] < .6 * lean['numbers']['profile']
    assert lean['candidate']['profile'] < .02 and lean['candidate']['lean_deg'] < 0
    assert solved and solved[0]['intervals'] == [[a, b]] and solved[0]['hold'] == A.CANDIDATE_HOLD
    assert result['candidates'][0]['compare_request']['run'] == lean['candidate']['run']
    statics = next(f for f in record['findings'] if f['id'] == 'statics:shared:0-9')
    assert statics['numbers']['turn_deg'] == pytest.approx(10, abs=.5)
    assert not any(f['angle'] == 'depth' for f in record['findings'])  # the mirror explains the bad depth
    assert result['status'] == 'findings' and A.latest(root, run)['status'] == 'findings'
    limits = root / 'limits.json'; write(limits, {f['id']: 'synthetic reason with evidence' for f in record['findings']})
    again = A.audit(root, run, limits)
    assert again['status'] == 'clean_with_limitations' and A.latest(root, run)['status'] == 'clean_with_limitations'
    write(limits, {'lean:0-1': 'no such finding'})
    with pytest.raises(ValueError, match='no current finding'):
        A.audit(root, run, limits, candidates=False)


def test_a_turn_onto_another_symmetric_pose_is_found_and_turned_back(session, monkeypatch):
    root, run, solved = session
    from obj_retarget.workflow import object_environment
    seated = []

    class Priors:  # seating the turned frames on what they touch: recorded, the pose kept
        def __init__(self, *a, **k): pass
        def project_pose(self, frame, pose):
            seated.append(frame); return pose
    monkeypatch.setattr(object_environment, 'EnvironmentPriors', Priors)
    with np.load(run / 'object_motion.npz') as z:
        motion = dict(z)
    about = lambda deg: np.diag([1., 1, 1, 1]) if deg == 0 else np.block([[Rotation.from_euler('z', deg, degrees=True).as_matrix(), np.zeros((3, 1))],
                                                                           [np.zeros((1, 3)), np.ones((1, 1))]])
    spun = motion['poses_camera'].copy()  # a half turn about the long axis over frames 26-29, then kept
    for f, deg in zip(range(26, 40), [36, 72, 108, 144] + [180] * 10):
        spun[f] = spun[f] @ about(deg)
    other = root / 'runs' / 'spun'; other.mkdir()
    np.savez(other / 'object_motion.npz', **dict(motion, poses_camera=spun, poses_world=spun))
    write(other / 'report.json', dict(physical_failed_frames=[])); write(other / 'environment_audit.json', dict(failed_frames=[]))
    complete(other, dict(status='candidate_needs_visual_review'), ['object_motion.npz', 'report.json', 'environment_audit.json'])
    record = read(A.audit(root, other)['audit'])
    branch = next(f for f in record['findings'] if f['angle'] == 'branch')
    assert branch['id'] == 'branch:25-30' and branch['numbers']['frame'] == 28 and np.allclose(branch['numbers']['turn'], np.diag([-1, -1, 1]))
    request = next(r for r in solved if r['id'] == 'audit_branch_25_30')
    assert request['intervals'] == [[25, 30]] and branch['candidate']['turned'] == [28, 39]  # the side without the static frames
    with np.load(request['motion']) as c:
        assert np.allclose(c['poses_camera'][30:], motion['poses_camera'][30:]) and np.allclose(c['poses_camera'][:28], spun[:28])
    assert branch['candidate']['changes'] == 0 and seated == list(range(28, 40))
    assert not any(f['angle'] == 'branch' for f in read(A.audit(root, run, candidates=False)['audit'])['findings'])
    # the tracker's own jumps between equivalent poses do not count
    k, left = A.branches(motion['poses_world'][:, :3, :3], np.r_[motion['poses_world'][:20, :3, :3], motion['poses_world'][20:, :3, :3] @ np.diag([-1., -1, 1])],
                         A.symmetries(trimesh.creation.box(extents=[.1, .02, LENGTH]).vertices)[1])
    assert len(set(k.tolist())) == 1


def test_a_nearly_symmetric_mesh_keeps_its_half_turn():
    """A bag whose handle bends to one side: turned half round about the handle it is nearly the same mesh (as the
    tracker sees it), upside down it is not."""
    bag = trimesh.creation.box(extents=[.4, .15, .3])
    for _ in range(4):
        bag = bag.subdivide()
    v = bag.vertices.copy(); v[:, 0] *= 1 - 2.5 * v[:, 2]                 # narrower at the top
    handle = trimesh.creation.box(extents=[.2, .02, .02]); handle.apply_translation([0, .03, .17])
    turns = A.symmetries(np.concatenate([v, handle.vertices]))[1]
    assert any(np.allclose(T, np.diag([-1., -1, 1])) for T in turns) and not any(np.allclose(T, np.diag([1., -1, -1])) for T in turns)


def test_compose_takes_each_candidates_frames_and_solves_their_windows_together(tmp_path, monkeypatch):
    from obj_retarget.object_refinement import compose as C, session as S
    n = 30; base_poses = np.array([posed(0, depth=1. + .01 * f) for f in range(n)])
    motion = dict(poses_camera=base_poses, poses_world=base_poses, camera_to_world=np.repeat(np.eye(4)[None], n, 0),
                  intrinsics=np.repeat(np.diag([500., 500, 1])[None], n, 0), scale=np.array(1.), frame_ids=np.arange(n), fps=np.array(30.))
    def run(name, frames=(), lean=0.):
        poses = base_poses.copy()
        for f in frames:
            poses[f] = posed(lean, depth=1. + .01 * f)
        folder = tmp_path / 'runs' / name; folder.mkdir(parents=True)
        np.savez(folder / 'object_motion.npz', **dict(motion, poses_camera=poses, poses_world=poses))
        complete(folder, dict(status='candidate_needs_visual_review'), ['object_motion.npz'])
        return str(folder), poses
    base, _ = run('base'); one, first = run('one', range(4, 9), 5.); two, second = run('two', range(15, 21), -5.)
    clash, _ = run('clash', range(8, 12), 3.)
    requests = []
    monkeypatch.setattr(S, 'solve', lambda root, request: (requests.append(request), dict(run='solved', status='candidate_needs_visual_review'))[1])
    out = C.compose(tmp_path, dict(id='compose_held', run=base, candidates=[one, two], held_points='held.npz'))
    (r,) = requests
    assert r['intervals'] == [[4, 8], [15, 20]] and r['held_points'] == 'held.npz' and r['hold'] > 0 and out['windows'] == r['intervals']
    with np.load(r['motion']) as seed:
        assert np.allclose(seed['poses_camera'][4:9], first[4:9]) and np.allclose(seed['poses_camera'][15:21], second[15:21])
        assert np.allclose(seed['poses_camera'][:4], base_poses[:4]) and np.allclose(seed['poses_world'], seed['poses_camera'])
    with pytest.raises(ValueError, match='both change frames 8-8'):
        C.compose(tmp_path, dict(id='compose_clash', run=base, candidates=[one, clash]))
    with pytest.raises(ValueError, match='changes no frame .* leave it out'):
        C.compose(tmp_path, dict(run=base, candidates=[one, base]))
    requests.clear()
    C.compose(tmp_path, dict(run=base, candidates=[one, two]))                  # no id: one of its own
    assert requests[0]['id'].startswith('compose_')


def test_compose_gives_a_halo_frame_to_the_nearest_window_and_refuses_overlapping_windows(tmp_path, monkeypatch):
    from obj_retarget.object_refinement import compose as C, session as S
    n = 30; base_poses = np.array([posed(0, depth=1. + .01 * f) for f in range(n)])
    motion = dict(poses_camera=base_poses, poses_world=base_poses, camera_to_world=np.repeat(np.eye(4)[None], n, 0),
                  intrinsics=np.repeat(np.diag([500., 500, 1])[None], n, 0), scale=np.array(1.), frame_ids=np.arange(n), fps=np.array(30.))
    def run(name, frames=(), lean=0., intervals=None):
        poses = base_poses.copy()
        for f in frames:
            poses[f] = posed(lean, depth=1. + .01 * f)
        folder = tmp_path / 'runs' / name; folder.mkdir(parents=True)
        np.savez(folder / 'object_motion.npz', **dict(motion, poses_camera=poses, poses_world=poses))
        if intervals:
            write(folder / 'request.json', dict(id=name, intervals=intervals))
        complete(folder, dict(status='candidate_needs_visual_review'), ['object_motion.npz'])
        return str(folder), poses
    base, _ = run('base')
    left, first = run('left', range(4, 13), 5., [[4, 8]])         # window 4-8, its correction easing out to 12
    right, second = run('right', range(10, 21), -5., [[14, 20]])  # window 14-20, easing in from 10 (55-63)
    inside, _ = run('inside', range(6, 16), 3., [[7, 15]])        # a window over both: one of them, not both
    requests = []
    monkeypatch.setattr(S, 'solve', lambda root, request: (requests.append(request), dict(run='solved'))[1])
    C.compose(tmp_path, dict(run=base, candidates=[left, right]))
    with np.load(requests[0]['motion']) as seed:
        poses = seed['poses_camera']
    assert np.allclose(poses[4:11], first[4:11]) and np.allclose(poses[12:21], second[12:21])   # 10: left 2 away, right 4
    assert requests[0]['intervals'] == [[4, 20]]
    with pytest.raises(ValueError, match='both change frames 7-8'):
        C.compose(tmp_path, dict(run=base, candidates=[left, inside]))


def test_the_audit_composes_only_candidates_of_disjoint_windows():
    from obj_retarget.object_refinement.audit import summary
    finding = lambda a, b, run: dict(id=f'branch:{a}-{b}', interval=[a, b], candidate=dict(run=run))
    record = dict(status='findings', run='best', limitations=[], boards=[],
                  findings=[finding(64, 93, 'mirror'), finding(61, 74, 'branch61'), finding(100, 110, 'branch100')])
    out = summary(record, Path('audit'))
    assert out['compose_request'] == dict(run='best', candidates=['mirror', 'branch100'])
    assert out['conflicts'] == [['branch:64-93', 'branch:61-74']] and 'choose one' in out['next']


def test_the_audit_composes_only_candidates_that_moved():
    from obj_retarget.object_refinement.audit import summary
    finding = lambda a, candidate: dict(id=f'lean:{a}-{a + 5}', interval=[a, a + 5], candidate=candidate)
    record = dict(status='findings', run='best', held=dict(path='held.npz'), limitations=[], boards=[],
                  findings=[finding(0, dict(run='a', moved=True)), finding(10, dict(run='b', moved=False)),
                            finding(20, dict(run='c')), finding(30, None)])
    out = summary(record, Path('audit'))
    assert [c['compare_request']['run'] for c in out['candidates']] == ['a', 'c']     # b is the run itself
    assert out['compose_request'] == dict(run='best', candidates=['a', 'c'])          # the body-only hands move no object


def test_a_still_run_does_not_change_branch_when_the_tracker_does():
    """A person walks in front of a standing object: the tracker turns half round on it, the run keeps still."""
    turns = A.symmetries(trimesh.creation.box(extents=[.1, .02, LENGTH]).vertices)[1]
    still = np.repeat(np.eye(3)[None], 30, 0)
    drift = np.array([Rotation.from_euler('z', np.clip((f - 10) * 18, 0, 180), degrees=True).as_matrix() for f in range(30)])
    k, left = A.branches(still, drift, turns)
    shot = np.zeros(30, int)
    assert len(A.switches(k, left, shot, 30.)) == 1 and A.switches(k, left, shot, 30., still) == []


def test_a_held_revision_keeps_its_inside_and_frees_its_seams():
    from obj_retarget.object_refinement.session import hold_tether, static_tether, HOLD_MARGIN
    from obj_retarget.object_units import frames
    world = np.array([posed(x) for x in range(20)]); seed = posed(-5)
    reference, weights = hold_tether(world, *static_tether(world, {(0, 3): seed}), [[8, 16]], 8.)
    margin = frames(HOLD_MARGIN, 30.)
    assert margin == 2 and frames(HOLD_MARGIN, 60.) == 4                 # a time, the same at every frame rate
    inside = np.arange(8 + margin, 16 - margin + 1)
    assert np.allclose(weights[inside], 8. / np.sqrt(len(inside))) and np.allclose(reference[inside], world[inside])
    assert not weights[[7, 8, 9, 15, 16, 17]].any() and np.allclose(reference[0], seed) and weights[0] > 0  # the tether stays
    reference, weights = hold_tether(world, None, None, [[2, 4]], 8.)  # too short to have an inside
    assert not weights.any()


def test_static_poses_seed_the_static_interval_and_add_its_contacts(tmp_path):
    from obj_retarget.object_refinement.session import static_seeds, with_static_contacts
    mesh = tmp_path / 'mesh.obj'; trimesh.creation.box(extents=[.1, .02, .4]).export(mesh)
    record = dict(schema='object-static-poses/v1', units='motion_world', mesh_sha256=sha(mesh),
                  poses=[dict(frame=5, sample='v_f5', pose_world=np.eye(4).tolist(),
                              contacts=[dict(scene_box='wall', vertices=[0, 1], band=.004, gap=0.,
                                             surface=dict(normal=[0, 0, -1], point=[0, 0, 1]))]),
                         dict(frame=30, sample='v_f30', pose_world=np.eye(4).tolist(), contacts=[])])
    path = tmp_path / 'static_poses.json'; write(path, record)
    motion = tmp_path / 'seed.npz'; np.savez(motion, camera_to_world=np.repeat(np.eye(4)[None], 40, 0),
                                             poses_camera=np.repeat(np.eye(4)[None], 40, 0))
    paths = dict(static_poses=str(path), mesh=str(mesh), motion=str(motion))
    rows = static_seeds(paths, dict(static_intervals=[[0, 9], [20, 25]]), 40)
    assert [r['interval'] for r in rows] == [[0, 9]]  # frame 30 lies in no static interval: unused
    v = trimesh.load(mesh, force='mesh', process=False).vertices
    images = {tuple(np.round(x, 6)) for T in A.symmetries(v)[1] for x in v[[0, 1]] @ T.T}  # the contact on every alike pose
    assert np.allclose(rows[0]['turn'], np.eye(3)) and {tuple(np.round(x, 6)) for x in v[rows[0]['contacts'][0]['vertices']]} == images
    spec = with_static_contacts(dict(groups={'g': [3]}, relations=[dict(name='floor')]), rows)
    added = spec['relations'][-1]
    assert spec['groups']['g'] == [3] and spec['groups'][added['group']] == rows[0]['contacts'][0]['vertices']
    assert added['kind'] == 'gap' and added['intervals'] == [[0, 9]] and added['maximum'] == .004 and added['minimum'] == 0
    write(path, dict(record, mesh_sha256='another mesh'))
    with pytest.raises(ValueError, match='another mesh'):
        static_seeds(paths, dict(static_intervals=[[0, 9]]), 40)


def test_a_static_pose_takes_the_symmetric_branch_of_the_tracker(tmp_path):
    from obj_retarget.object_refinement.session import static_seeds
    box = trimesh.creation.box(extents=[.1, .02, .4]); mesh = tmp_path / 'mesh.obj'; box.export(mesh)
    v = trimesh.load(mesh, force='mesh', process=False).vertices
    record = dict(schema='object-static-poses/v1', units='motion_world', mesh_sha256=sha(mesh),
                  poses=[dict(frame=5, sample='v_f5', pose_world=np.eye(4).tolist(),
                              contacts=[dict(scene_box='floor', vertices=[0, 1], band=.004, gap=0.,
                                             surface=dict(normal=[0, 1, 0], point=[0, .2, 0]))])])
    path = tmp_path / 'static_poses.json'; write(path, record)
    half = np.diag([-1., -1., 1., 1.])  # the tracker sees the box a half turn about its long axis away: the same outline
    near = np.eye(4); near[:3, :3] = Rotation.from_euler('x', 4, degrees=True).as_matrix(); near = near @ half  # 4° off it
    motion = tmp_path / 'seed.npz'; np.savez(motion, camera_to_world=np.repeat(np.eye(4)[None], 20, 0),
                                             poses_camera=np.repeat(near[None], 20, 0))
    paths = dict(static_poses=str(path), mesh=str(mesh), motion=str(motion))
    states = dict(static_intervals=[[0, 9]], static_pose_support=[2, 5, 8, 15])
    row, = static_seeds(paths, states, 20)
    assert np.allclose(row['turn'], half[:3, :3]) and np.allclose(np.asarray(row['pose_world'])[:3, :3], half[:3, :3])
    moved = v[row['contacts'][0]['vertices']]  # the contact holds the vertices now where its vertices were
    assert all(np.isclose(moved @ half[:3, :3].T, x).all(1).any() for x in v[[0, 1]])
    # a solve takes the pose on its own motion's branch (the print, not the tracker, says which is right); the
    # contact is one feature of the shape on every alike pose, so it holds either way
    other, = static_seeds(paths, states, 20, np.repeat(np.eye(4)[None], 20, 0))
    assert np.allclose(other['turn'], np.eye(3)) and np.allclose(np.asarray(other['pose_world']), np.eye(4))
    assert other['contacts'] == row['contacts']


def test_a_reviewed_static_pose_keeps_its_turn_and_its_own_contacts(tmp_path):
    """A pose a review chose from the object's structure (a landmark solution published as it is): the mesh's alike
    turns do not re-branch it toward the tracker, nor spread its contact over them (Codex R14-6)."""
    from obj_retarget.object_refinement.session import static_seeds
    box = trimesh.creation.box(extents=[.1, .02, .4]); mesh = tmp_path / 'mesh.obj'; box.export(mesh)
    record = dict(schema='object-static-poses/v1', units='motion_world', mesh_sha256=sha(mesh),
                  poses=[dict(frame=5, sample='v_f5', pose_world=np.eye(4).tolist(), orientation='reviewed',
                              contacts=[dict(scene_box='floor', vertices=[0, 1], band=.004, gap=0.,
                                             surface=dict(normal=[0, 1, 0], point=[0, .2, 0]))])])
    path = tmp_path / 'static_poses.json'; write(path, record)
    half = np.diag([-1., -1., 1., 1.])
    motion = tmp_path / 'seed.npz'; np.savez(motion, camera_to_world=np.repeat(np.eye(4)[None], 20, 0),
                                             poses_camera=np.repeat(half[None], 20, 0))      # the tracker: the other branch
    row, = static_seeds(dict(static_poses=str(path), mesh=str(mesh), motion=str(motion)), dict(static_intervals=[[0, 9]]), 20)
    assert np.allclose(row['turn'], np.eye(3)) and np.allclose(np.asarray(row['pose_world']), np.eye(4))
    assert row['contacts'][0]['vertices'] == [0, 1]


def test_a_box_modelled_off_its_axes_keeps_its_half_turns():
    """one clip's box mesh lies 8° off the file's axes about its long axis: its half turns are about its own edges."""
    tilt = Rotation.from_euler('z', 8, degrees=True).as_matrix()
    v = trimesh.creation.box(extents=[.54, .43, 2.]).subdivide().vertices @ tilt.T
    reflections, turns = A.symmetries(v)
    assert len(turns) == 4 and len(reflections) == 4
    end_over_end = tilt @ np.diag([1., -1, -1]) @ tilt.T
    assert any(np.allclose(T, end_over_end, atol=1e-6) for T in turns)
    for T in turns:                                                       # each maps the box onto itself
        assert np.allclose(np.sort(np.round(v @ T.T, 6), 0), np.sort(np.round(v, 6), 0), atol=1e-5)


def test_completion_needs_a_passing_audit_of_the_selected_best(tmp_path, monkeypatch):
    from obj_retarget.object_refinement import session as S
    raw = tmp_path / 'raw.npz'; np.savez(raw, poses_camera=np.zeros(3))
    monkeypatch.setattr(S, 'inputs', lambda root: (dict(summary=dict(frames=10)), dict(motion=str(raw))))
    run = tmp_path / 'runs' / 'base'; run.mkdir(parents=True); np.savez(run / 'object_motion.npz', poses_camera=np.zeros(3))
    write(run / 'report.json', dict(rejections=[])); write(run / 'environment_audit.json', dict(failed_frames=[]))
    complete(run, dict(status='needs_visual_review'), ['object_motion.npz', 'report.json', 'environment_audit.json'])
    image = run / 'board.jpg'; image.write_bytes(b'synthetic')
    packet = run / 'packet.json'
    write(packet, dict(run=str(run), motion_sha256=sha(run / 'object_motion.npz'), best_motion=work.binding(raw),
                       members=[dict(path=str(image), sha256=sha(image), frames=[2, 4, 6])]))
    work.select(tmp_path, dict(packet=str(packet), packet_sha256=sha(packet), actually_viewed=True, reviewer='test',
                               viewed_images=[str(image)], decision='adopt', reason='fixture', preservation_check='fixture'))
    step = work.next_step(tmp_path)
    assert step['next'] == 'audit the selected best' and step['audit_request']['run'] == str(run)
    write(tmp_path / 'audits' / 'x' / 'audit.json', dict(run=str(run), motion=dict(sha256=sha(run / 'object_motion.npz')),
                                                        status='findings', findings=[dict(id='lean:2-6')]))
    assert 'audit findings' in work.next_step(tmp_path)['next']
    write(tmp_path / 'audits' / 'y' / 'audit.json', dict(run=str(run), motion=dict(sha256=sha(run / 'object_motion.npz')),
                                                        status='clean', findings=[]))
    import os; os.utime(tmp_path / 'audits' / 'y' / 'audit.json', ns=(2 * 10 ** 18, 2 * 10 ** 18))  # the newer audit
    step = work.next_step(tmp_path)
    assert step['audit']['status'] == 'clean' and step['next'].startswith('Inspect the complete selected trajectory')
    assert step['complete'] is False  # still needs the timeline review


def test_preview_keeps_contact_endpoints_and_windows_keep_slack_on_one_sided_bounds():
    from obj_retarget.object_refinement.review import selected_frames
    report = dict(static=[dict(interval=[0, 20])], review_windows=[], source_limited_frames=[])
    physics = dict(relations=[dict(kind='gap', intervals=[[40, 60], [128, 141]]), dict(kind='barrier', intervals=[[0, 199]])])
    measurements = dict(after=[dict(frame=f, iou=.7) for f in range(200)])
    frames = selected_frames(report, measurements, physics, 200, limit=6)
    assert {0, 20, 21, 40, 60, 128, 141, 199} <= set(frames)

    from obj_retarget.object_refinement.solver import Constraints
    class Priors:
        tolerance = .001; vertices = np.zeros((4, 3)); sampled = np.arange(4); boxes = []
        relations = [dict(kind='barrier', hard=True, minimum=-.001, maximum=None, active=np.ones(3, bool), ids=np.arange(4),
                          surface=dict(normal=[0, 0, 1], point=[0, 0, 0]), normal=np.array([0, 0, 1.]))]
    world = np.repeat(np.eye(4)[None], 3, 0)
    assert Constraints(Priors(), world).rows[0][3]['minimum'] == -.001
    assert Constraints(Priors(), world, interior_fraction=.2).rows[0][3]['minimum'] == pytest.approx(0)


def test_alignment_catches_a_static_pose_that_gave_way(session, monkeypatch):
    root, run, _ = session
    import obj_retarget.object_refinement.source as source
    Base = source.Source

    class Low(Base):  # the static frames' outline is far off the mask
        def evaluate(self, poses, frames=None):
            frames = list(range(len(poses))) if frames is None else list(frames)
            rows = super().evaluate(poses, frames)
            return [dict(r, iou=np.array(.4 if f < 10 else .7)) for f, r in zip(frames, rows)]
    monkeypatch.setattr(source, 'Source', Low)
    record = read(A.audit(root, run, candidates=False)['audit'])
    found = {f['id']: f for f in record['findings']}
    assert found['alignment:0-9']['numbers'] == dict(iou=.4, typical_iou=.7, seed_iou=.4, static=True)
    assert found['alignment:0-9']['severity'] == 'high'
    assert 'seed:0-9' not in found                      # one cause, one finding: the stretch is already reported


def test_a_run_that_fits_worse_than_its_seed_is_a_finding_even_when_every_frame_is_alike(session, monkeypatch):
    """The video's typical frame is no measure when the whole video is off: against the raw seed it shows."""
    root, run, _ = session
    import obj_retarget.object_refinement.source as source
    Base = source.Source
    with np.load(run / 'object_motion.npz') as z:
        motion = dict(z)

    def fitted(name, shift, run_iou, seed_iou):
        moved = motion['poses_camera'].copy(); moved[:, 0, 3] += shift      # the run: every frame a little off the seed
        other = root / 'runs' / name; other.mkdir()
        np.savez(other / 'object_motion.npz', **dict(motion, poses_camera=moved, poses_world=moved))
        write(other / 'report.json', dict(physical_failed_frames=[])); write(other / 'environment_audit.json', dict(failed_frames=[]))
        complete(other, dict(status='candidate_needs_visual_review'), ['object_motion.npz', 'report.json', 'environment_audit.json'])

        class Fit(Base):                                                   # the seed's poses fit seed_iou, the run's run_iou
            def evaluate(self, poses, frames=None):
                frames = list(range(len(poses))) if frames is None else list(frames)
                rows = super().evaluate(poses, frames)
                return [dict(r, iou=np.array(seed_iou if np.allclose(poses[f], motion['poses_camera'][f]) else run_iou))
                        for f, r in zip(frames, rows)]
        monkeypatch.setattr(source, 'Source', Fit)
        record = read(A.audit(root, other, candidates=False)['audit'])
        return record, {f['id']: f for f in record['findings']}
    record, found = fitted('worse', .010, .45, .7)                         # uniformly worse than the seed
    assert not any(f['angle'] == 'alignment' for f in record['findings'])  # no frame stands out of the video's own
    (lean,) = [f for f in record['findings'] if f['angle'] == 'lean']      # the frames a lean finding explains are its own
    seed = found[f"seed:0-{lean['interval'][0] - 1}"]
    assert seed['numbers']['iou'] == .45 and seed['numbers']['seed_iou'] == .7
    assert seed['severity'] == 'high' and record['status'] == 'findings'   # it holds a static interval
    assert record['checks']['seed'] == dict(status='ran', frames=40) and record['frames']['seed_iou'][0] == .7
    record, found = fitted('poor', .011, .3, .3)                           # the seed as poor as the run
    assert not any(f['angle'] == 'seed' for f in record['findings'])
    assert found['alignment:overall']['numbers'] == dict(iou=.3, seed_iou=.3)
    record, found = fitted('alike', .012, .7, .7)                          # as good as the seed: nothing to explain
    assert not any(f['angle'] in ('seed', 'alignment') for f in record['findings'])


def test_the_audit_says_which_checks_ran_and_clean_needs_them_all(session, monkeypatch):
    root, run, _ = session
    record = read(A.audit(root, run, candidates=False)['audit'])
    checks = record['checks']
    assert {'lean', 'depth', 'alignment', 'seed', 'parts', 'physical', 'occlusion', 'branch', 'held', 'statics', 'support', 'slide'} <= set(checks)
    assert checks['lean']['status'] == checks['depth']['status'] == checks['statics']['status'] == 'ran'
    assert checks['held'] == dict(status='not_applicable', reason='no held points were given')
    assert checks['occlusion']['status'] == 'not_applicable'              # nobody hides the object: nothing to look at
    assert checks['support']['status'] == 'skipped'                       # the priors cannot be read: it should have run
    coverage = next(f for f in record['findings'] if f['id'] == 'coverage')
    assert set(coverage['numbers']['skipped']) == {'support', 'physical'} and 'support' in coverage['message']
    import obj_retarget.object_refinement.source as source
    Base = source.Source

    class Blind(Base):                                                     # no depth sample on the object in any frame
        def evaluate(self, poses, frames=None):
            return [dict(r, surface_target=np.zeros(0), surface_model=np.zeros(0), surface_weight=np.zeros(0))
                    for r in super().evaluate(poses, frames)]
    monkeypatch.setattr(source, 'Source', Blind)
    with np.load(run / 'object_motion.npz') as z:
        motion = dict(z)
    still = root / 'runs' / 'still'; still.mkdir()                        # another motion file: another audit
    np.savez(still / 'object_motion.npz', **dict(motion, frame_ids=motion['frame_ids'].copy()), note=np.array('still'))
    write(still / 'report.json', dict(physical_failed_frames=[])); write(still / 'environment_audit.json', dict(failed_frames=[]))
    complete(still, dict(status='candidate_needs_visual_review'), ['object_motion.npz', 'report.json', 'environment_audit.json'])
    result = A.audit(root, still, candidates=False)
    record = read(result['audit'])
    assert record['checks']['depth'] == dict(status='skipped', reason=A.NO_DEPTH) and record['checks']['lean']['status'] == 'skipped'
    coverage = next(f for f in record['findings'] if f['id'] == 'coverage')
    assert {'lean', 'depth', 'support', 'physical'} == set(coverage['numbers']['skipped'])
    assert result['status'] == 'findings'                                  # not clean: checks that should have run did not
    limits = root / 'coverage_limits.json'
    write(limits, {f['id']: 'looked at the side views instead: synthetic reason' for f in record['findings']})
    assert A.audit(root, still, limits, candidates=False)['status'] == 'clean_with_limitations'


def test_one_static_interval_is_one_finding_with_its_samples_inside(session):
    root, run, _ = session
    poses = read(root / 'static_poses.json')['poses']
    second = dict(poses[0], frame=7, sample='v_f7')
    write(root / 'static_poses.json', dict(poses=poses + [second]))
    record = read(A.audit(root, run, candidates=False)['audit'])
    shared = [f for f in record['findings'] if f['id'].startswith('statics:shared')]
    assert len(shared) == 1 and [d['sample'] for d in shared[0]['samples']] == ['v_f5', 'v_f7']
    assert len({d['board'] for d in shared[0]['samples']}) == 2             # a board each, none written over another
    ids = [f['id'] for f in record['findings']]
    assert len(ids) == len(set(ids)) and len(record['boards']) == len(set(record['boards']))
    assert [f['id'] for f in A.unique([dict(id='x'), dict(id='x'), dict(id='y'), dict(id='x')])] == ['x', 'x#2', 'y', 'x#3']


@pytest.mark.parametrize('up', [np.array([0., -1, 0]), None])
def test_static_poses_of_the_shared_size_stage_with_the_faces_they_touch(tmp_path, monkeypatch, up):
    from obj_retarget.asset_fit.static_poses import static_poses
    from obj_retarget.shared_object_scale import statics
    asset = tmp_path / 'asset'; (asset / 'object').mkdir(parents=True); (asset / 'fit').mkdir()
    mesh = trimesh.creation.box(extents=[.1, .02, .4]); mesh.export(asset / 'object' / 'mesh_centered.obj')
    video = tmp_path / 'v.mp4'; video.write_bytes(b'synthetic video')
    task = tmp_path / 'task.json'; write(task, dict(sources=[dict(id='v01', video=str(video))]))
    write(asset / 'fit' / 'calibration.json', dict(task=str(task)))
    pose = posed(10); pose[1, 3] -= .2 * (1 - np.cos(np.radians(10)))  # leaning back, its lower end on the floor
    result = tmp_path / 'result.json'
    write(result, dict(samples=[dict(id='v01_f5', video='e1', frame=5, source_scale=1., pose_source=pose.tolist())]))
    export = tmp_path / 'shared_scale.json'
    write(export, dict(videos=[dict(video='e1', registration=dict(video_sha256=sha(video)))], result=dict(path=str(result))))
    write(asset / 'object' / 'asset.json', dict(mesh_sha256=sha(asset / 'object' / 'mesh_centered.obj'),
                                                shared=dict(export=dict(path=str(export), sha256=sha(export)))))
    posed_v = mesh.vertices @ pose[:3, :3].T + pose[:3, 3]  # the floor just under its lowest point, the wall just behind its top
    boxes = [dict(name='floor', role=None, R=np.eye(3), centre=np.array([0, posed_v[:, 1].max() + .05 + .0005, 1.]), half=np.array([2, .05, 2])),
             dict(name='wall', role=None, R=np.eye(3), centre=np.array([0, 0, posed_v[:, 2].max() + .05 + .0002]), half=np.array([2, 2, .05]))]
    monkeypatch.setattr(statics, 'scene_boxes', lambda _: (boxes, up))
    motion = tmp_path / 'seed.npz'; np.savez(motion, frame_ids=np.arange(3, 20), scale=np.array(1.))
    (tmp_path / 'scene.json').write_text('{}')  # read through the patched scene_boxes
    path = static_poses(asset, 'v01', motion, tmp_path / 'scene.json', tmp_path / 'static_poses.json')
    record = read(path)
    (row,) = record['poses']
    assert row['frame'] == 2 and row['source_frame'] == 5  # timeline index of source frame 5
    contacts = {c['scene_box']: c for c in row['contacts']}
    assert set(contacts) == {'floor', 'wall'}
    v = mesh.vertices @ pose[:3, :3].T + pose[:3, 3]
    assert v[contacts['wall']['vertices'], 2].min() > v[:, 2].max() - .01  # the far end touches the wall
    assert np.allclose(contacts['wall']['surface']['normal'], [0, 0, -1]) and contacts['wall']['band'] >= .004
    write(export, dict(videos=[dict(video='e1', registration=dict(video_sha256='another video'))], result=dict(path=str(result))))
    write(asset / 'object' / 'asset.json', dict(mesh_sha256='x', shared=dict(export=dict(path=str(export), sha256=sha(export)))))
    assert static_poses(asset, 'v01', motion, tmp_path / 'scene.json', tmp_path / 'none.json') is None


def test_occlusion_order_flags_a_model_in_front_of_the_person_hiding_it(session, monkeypatch):
    root, run, _ = session
    import obj_retarget.object_refinement.source as source
    Base = source.Source

    class Hidden(Base):  # a hand hides the grip in frames 12-21; the model sits 30 % of its depth in front of it
        def evaluate(self, poses, frames=None):
            frames = list(range(len(poses))) if frames is None else list(frames)
            rows = super().evaluate(poses, frames)
            return [dict(r, occluded=np.array(50 if 12 <= f <= 21 else 0), occluded_front=np.array(.3 if 12 <= f <= 21 else 0.))
                    for f, r in zip(frames, rows)]
    monkeypatch.setattr(source, 'Source', Hidden)
    record = read(A.audit(root, run, candidates=False)['audit'])
    found = {f['id']: f for f in record['findings']}
    assert found['occlusion:12-21']['numbers']['in_front'] == pytest.approx(.3, abs=.02)


def test_an_edit_nearby_does_not_give_untouched_frames_a_new_jump():
    """the anomaly flags compare a frame with its neighbourhood: smoothing the frames after an edit lowers the
    threshold of the untouched frames before it, which must not count as a new jump there."""
    from obj_retarget.workflow.object_continuity import anomaly_flags, new_anomalies, DEFAULTS
    n = 60
    parent = np.tile(np.eye(4), (n, 1, 1))
    parent[:, 0, 3] = np.cumsum(np.random.default_rng(3).normal(0, .01, n))   # a noisy track, a bump at 33
    parent[33, 0, 3] += .03
    edited = parent.copy()
    edited[37:, 0, 3] = np.linspace(parent[37, 0, 3], parent[-1, 0, 3], n - 37)   # the frames from 37 made smooth
    raw = anomaly_flags(edited, 1., DEFAULTS) & ~anomaly_flags(parent, 1., DEFAULTS)
    assert raw[:36].any()                                        # the old comparison blamed an untouched frame
    new = new_anomalies(edited, parent, 1., DEFAULTS)
    assert not new[:36].any() and set(np.flatnonzero(new)) <= set(np.flatnonzero(raw))


def test_a_static_pose_made_at_another_scale_is_refused(tmp_path):
    from obj_retarget.object_refinement.session import static_seeds
    box = trimesh.creation.box(extents=[.1, .02, .4]); mesh = tmp_path / 'mesh.obj'; box.export(mesh)
    record = dict(schema='object-static-poses/v1', units='motion_world', mesh_sha256=sha(mesh), scale=1.,
                  poses=[dict(frame=5, sample='v_f5', pose_world=np.eye(4).tolist(), contacts=[])])
    path = tmp_path / 'static_poses.json'; write(path, record)
    motion = tmp_path / 'seed.npz'; np.savez(motion, camera_to_world=np.repeat(np.eye(4)[None], 20, 0),
                                             poses_camera=np.repeat(np.eye(4)[None], 20, 0), scale=np.asarray(1.2))
    with pytest.raises(ValueError, match='scale'):
        static_seeds(dict(static_poses=str(path), mesh=str(mesh), motion=str(motion)), dict(static_intervals=[[0, 9]]), 20)


def test_several_samples_of_one_still_interval_give_one_static_pose(tmp_path):
    """A published solution gives the same pose to several samples of one still interval: one static pose; two that
    disagree are a conflict."""
    from obj_retarget.object_refinement.session import static_seeds
    box = trimesh.creation.box(extents=[.3, .2, .4]); mesh = tmp_path / 'mesh.obj'; box.export(mesh)
    pose = dict(sample='a', pose_world=np.eye(4).tolist(), contacts=[], orientation='reviewed')
    other = np.eye(4); other[0, 3] = .5
    record = dict(schema='object-static-poses/v1', units='motion_world', mesh_sha256=sha(mesh), scale=1.,
                  poses=[dict(pose, frame=3), dict(pose, frame=6, sample='b'), dict(pose, frame=8, sample='c')])
    path = tmp_path / 'static_poses.json'; write(path, record)
    motion = tmp_path / 'seed.npz'; np.savez(motion, camera_to_world=np.repeat(np.eye(4)[None], 20, 0),
                                             poses_camera=np.repeat(np.eye(4)[None], 20, 0), scale=np.asarray(1.))
    paths = dict(static_poses=str(path), mesh=str(mesh), motion=str(motion))
    rows = static_seeds(paths, dict(static_intervals=[[0, 9]]), 20)
    assert len(rows) == 1 and rows[0]['frame'] == 3 and [m['frame'] for m in rows[0]['merged']] == [6, 8]
    record['poses'][1]['pose_world'] = other.tolist(); write(path, record)
    with pytest.raises(ValueError, match='Two different static poses'):
        static_seeds(paths, dict(static_intervals=[[0, 9]]), 20)
    # fitted apart, two samples differ by their fit: a degree and a few millimetres is one pose
    from scipy.spatial.transform import Rotation
    near = np.eye(4); near[:3, :3] = Rotation.from_euler('z', 1.4, degrees=True).as_matrix(); near[:3, 3] = [.004, 0, 0]
    record['poses'][1]['pose_world'] = near.tolist(); write(path, record)
    rows = static_seeds(paths, dict(static_intervals=[[0, 9]]), 20)
    assert len(rows) == 1 and 0 < rows[0]['merged'][0]['apart'] < .05
    # a half turn the box's shape cannot tell from the first: alike poses, one pose; a quarter turn is another pose
    half = np.eye(4); half[:3, :3] = Rotation.from_euler('z', 180, degrees=True).as_matrix()
    record['poses'][1]['pose_world'] = half.tolist(); write(path, record)
    assert len(static_seeds(paths, dict(static_intervals=[[0, 9]]), 20)) == 1
    quarter = np.eye(4); quarter[:3, :3] = Rotation.from_euler('z', 90, degrees=True).as_matrix()
    record['poses'][1]['pose_world'] = quarter.tolist(); write(path, record)
    with pytest.raises(ValueError, match='of its size apart'):
        static_seeds(paths, dict(static_intervals=[[0, 9]]), 20)


def test_a_static_interval_that_is_not_physical_is_one_finding_with_its_other_angles_inside(session, monkeypatch):
    """One cause, one finding: frames that break a declared relation are named with it, and what the statics and support
    angles see of the same static interval sits inside that finding instead of beside it."""
    root, run, _ = session
    from obj_retarget.workflow import object_environment as env
    empty = {'objects': [], 'coordinates': {'up_axis': [0., -1., 0.]}}
    monkeypatch.setattr(env, 'load_scene', lambda _: empty)
    monkeypatch.setattr('obj_retarget.scene.load_scene', lambda _: empty)
    evidence = root / 'source.png'; evidence.write_bytes(b'synthetic source evidence')
    floor = dict(normal=[0, -1, 0], point=[0, .5 * LENGTH - .03, 0])           # 3 cm above where the box's lower end is
    write(root / 'priors.json', dict(
        schema='object-environment-priors/v1', units='motion_world', actually_viewed=True, reviewer='synthetic-test',
        evidence=[dict(path=str(evidence), sha256=env.sha256(evidence))], scene=str(root / 'scene.json'),
        scene_sha256=env.sha256(root / 'scene.json'),
        relations=[dict(name='floor_barrier', kind='barrier', basis='synthetic', intervals=[[0, 9]], group='all', surface=floor)]))
    record = read(A.audit(root, run, candidates=False)['audit'])
    found = {f['id']: f for f in record['findings']}
    physical = found['physical:0-9']
    assert physical['numbers']['relations'][0]['name'] == 'floor_barrier' and physical['numbers']['relations'][0]['worst_pct'] > 5
    assert 'floor_barrier' in physical['message'] and record['checks']['physical'] == dict(status='ran', frames=40, unphysical=10)
    folded = {part['id'] for part in physical['parts']}
    assert 'statics:shared:0-9' in folded and folded <= {'statics:0-9', 'statics:shared:0-9', 'support:0-9'}
    assert not folded & set(found)                                          # inside it, not beside it
    assert next(part for part in physical['parts'] if part['id'] == 'statics:shared:0-9')['samples'][0]['sample'] == 'v_f5'
