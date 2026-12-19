"""A near-symmetric object's alike poses: found on the surface, told apart by the asset's colours over the video."""
import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

from obj_retarget.object_refinement import audit as A
from obj_retarget.workflow import fp_alike as F


def degrees(R):
    return np.degrees(Rotation.from_matrix(R).magnitude())


def test_a_nearly_square_cross_section_has_quarter_turns_and_other_boxes_keep_theirs():
    box = trimesh.creation.box(extents=[.7, .675, 1.])
    turns = A.alike_turns(box.vertices, box.faces)
    assert len(turns) == 8 and sorted(round(degrees(T)) for T in turns).count(90) == 2   # the square's group
    for T in turns:
        assert np.allclose(T.T @ T, np.eye(3)) and np.linalg.det(T) == pytest.approx(1)
    flat = trimesh.creation.box(extents=[.1, .02, 1.])
    assert len(A.alike_turns(flat.vertices, flat.faces)) == 4 == len(A.symmetries(flat.vertices)[1])
    long = trimesh.creation.box(extents=[.54, .43, 2.])                   # 5.5 % of its length apart: no quarter turns
    assert len(A.alike_turns(long.vertices, long.faces)) == 4


def test_a_flat_bar_has_no_quarter_turns_though_its_surface_barely_moves_against_its_length():
    bar = trimesh.creation.box(extents=[.04, .01, 2.])     # a quarter turn moves the surface 0.75 % of the length
    assert len(A.alike_turns(bar.vertices, bar.faces)) == 4   # its half turns only: the outline changes fourfold


def test_the_surface_finds_half_turns_that_crowded_vertices_hide_while_constraints_keep_the_strict_set():
    box = trimesh.creation.box(extents=[.5, .3, 1.])
    for _ in range(4):                                     # one side's vertices crowd, as a simplified mesh's do
        box = box.subdivide(face_index=np.flatnonzero(box.triangles_center[:, 0] > .2))
    strict = A.symmetries(box.vertices)[1]
    assert len(strict) < 4                                 # the strict set (static poses, shared contacts) unchanged
    alike = A.alike_turns(box.vertices, box.faces)
    assert len(alike) == 4 and all(any(np.allclose(T, X, atol=1e-6) for X in alike) for T in strict)   # a superset


@pytest.mark.parametrize('evidence,expected', [
    ({(10, 50): (1, .5)}, [1] * 60),                       # many frames: the whole track turns
    ({(10, 11): (1, .5)}, [0] * 60),                       # one frame is not enough to leave the tracker's branch
    ({(0, 60): (1, .5), (30, 34): (2, .6)}, [1] * 60),     # a few frames of another alike pose do not flip the track
    ({(0, 30): (1, .5), (30, 60): (2, .5)}, [1] * 30 + [2] * 30),   # a sustained change does
])
def test_runs_take_a_branch_on_enough_evidence_and_do_not_flip_the_object(evidence, expected):
    score = np.zeros((60, 3))
    for (a, b), (k, v) in evidence.items():
        score[a:b, k] = v
    assert F.runs(score, np.ones(60)).tolist() == expected


def test_a_trickle_of_indistinguishable_frames_never_adds_up_to_a_change():
    for n in (60, 600):                                    # however many frames carry a gap below the noise
        score = np.zeros((n, 3)); score[:, 1] = .012
        assert F.runs(score, np.ones(n)).tolist() == [0] * n


def test_the_trackers_own_fast_turns_are_never_charged():
    """A near-symmetric object turned fast: with no colour evidence the track keeps the tracker's poses, however far
    they move between frames (an alike turn must not explain real motion away)."""
    assert F.runs(np.zeros((60, 3)), np.zeros(60)).tolist() == [0] * 60


def coloured_box():
    box = trimesh.creation.box(extents=[.7, .675, 1.]).subdivide().subdivide().subdivide()
    c = box.triangles_center
    rgb = np.full((len(box.faces), 3), 228, np.uint8)
    rgb[(c[:, 2] > .49) & (c[:, 1] > 0)] = [150, 110, 70]      # a brown patch on one end
    rgb[(c[:, 0] > .34) & (c[:, 2] < -.2)] = [60, 90, 200]     # blue on one side
    rgb[(c[:, 1] < -.33) & (c[:, 0] > 0)] = [200, 60, 70]      # red on another
    return box, rgb


def splat(points, colours, pose, K, size):
    w, h = size
    cam = points @ pose[:3, :3].T + pose[:3, 3]; uvw = cam @ K.T
    u, v = np.rint(uvw[:, 0] / uvw[:, 2]).astype(int), np.rint(uvw[:, 1] / uvw[:, 2]).astype(int)
    ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    order = np.argsort(-cam[ok, 2])                             # far first: the near ones overwrite
    depth = np.zeros((h, w)); rgb = np.zeros((h, w, 3), np.uint8)
    depth[v[ok][order], u[ok][order]] = cam[ok, 2][order]
    rgb[v[ok][order], u[ok][order]] = colours[ok][order]
    return rgb, depth


def scene(n=12, uniform=False):
    box, rgb = coloured_box()
    if uniform:
        rgb[:] = 228
    points, face = trimesh.sample.sample_surface(box, 150000, seed=3)
    K = np.array([[200., 0, 80], [0, 200, 60], [0, 0, 1]])
    truth = np.array([np.r_[np.c_[Rotation.from_euler('xyz', [25 + 2 * f, -35 + 3 * f, 10], degrees=True).as_matrix(),
                                  [0, 0, 3.]], [[0, 0, 0, 1]]] for f in range(n)])
    frames = [splat(points, rgb[face], P, K, (160, 120)) for P in truth]
    obs = dict(rgb=np.array([f[0] for f in frames]), depth=np.array([f[1] for f in frames]),
               masks=np.array([(f[1] > 0).astype(np.uint8) for f in frames]), K=np.repeat(K[None], n, 0))
    depth_of = lambda P, K: splat(points, rgb[face], P, K, (160, 120))[1]
    return box, rgb, truth, obs, depth_of


def test_settle_turns_a_tracker_that_holds_an_alike_pose_back_to_the_coloured_one():
    box, rgb, truth, obs, depth_of = scene()
    turns = A.alike_turns(box.vertices, box.faces)
    wrong = next(T for T in turns if round(degrees(T)) == 90)
    tracked = truth.copy(); tracked[:, :3, :3] = truth[:, :3, :3] @ wrong
    kept, proposal = F.settle(obs, tracked, box.vertices, box.faces, rgb, depth_of, least=50, apply=False)
    assert proposal['changed'] and not proposal['applied'] and np.allclose(kept, tracked)   # proposed only
    out, report = F.settle(obs, tracked, box.vertices, box.faces, rgb, depth_of, least=50)
    assert report['applied'] and len(report['runs']) == 1 and report['runs'][0]['gained_over_tracker'] > F.START
    assert max(degrees(a[:3, :3].T @ b[:3, :3]) for a, b in zip(out, truth)) < 1e-3
    assert np.allclose(out[:, :3, 3], truth[:, :3, 3])


def test_settle_keeps_the_tracker_where_the_colours_cannot_tell():
    box, rgb, truth, obs, depth_of = scene(uniform=True)
    out, report = F.settle(obs, truth, box.vertices, box.faces, np.full_like(rgb, 228), depth_of, least=50)
    assert not report['changed'] and np.allclose(out, truth)


def test_the_board_draws_every_alike_pose_at_the_frames_that_argue(tmp_path):
    box, rgb, truth, obs, depth_of = scene(n=6)
    turns = A.alike_turns(box.vertices, box.faces)
    tracked = truth.copy(); tracked[:, :3, :3] = truth[:, :3, :3] @ turns[2]
    _, report = F.settle(obs, tracked, box.vertices, box.faces, rgb, depth_of, least=50, apply=False,
                         board=tmp_path / 'alike.jpg')
    import cv2
    image = cv2.imread(report['board'])
    assert image is not None and image.shape[1] > 9 * 100 and image.shape[0] > 150   # a source and 8 poses per row
