"""Observed depth resolves the tilt of a thin part that its contours leave open."""
import numpy as np
from scipy.spatial.transform import Rotation


def rod_problem(tilt_deg=8.):
    K = np.array([[500., 0, 320], [0, 500., 240], [0, 0, 1]])
    base = np.array([.0, .5, 3.])
    true_direction = np.array([0, -1., -.5]) / np.linalg.norm([0, -1., -.5])
    normal = np.cross(base, true_direction); normal /= np.linalg.norm(normal)   # the rod's viewing plane
    start_direction = Rotation.from_rotvec(normal * np.deg2rad(tilt_deg)).apply(true_direction)

    def pose(direction):
        R = Rotation.align_vectors([direction], [[0, 0, 1.]])[0].as_matrix()
        T = np.eye(4); T[:3, :3] = R; T[:3, 3] = base
        return T
    true, start = pose(true_direction), pose(start_direction)
    s = np.linspace(0, 1, 11)
    local = np.c_[np.zeros_like(s), np.zeros_like(s), s]
    project = lambda T, p: (lambda q: q[:, :2] / q[:, 2:])((p @ T[:3, :3].T + T[:3, 3]) @ K.T)
    pixels = project(true, local)
    segments = np.repeat(pixels[[0, -1]][None], len(s), 0)          # the rod's image line ...
    segments[0] = pixels[[0, 0]]                                     # ... and its pinned base
    lines = np.r_[False, np.ones(len(s) - 1, bool)]
    depth = (local @ true[:3, :3].T + true[:3, 3])[:, 2]
    correspondences = dict(frame=np.zeros(len(s), int), local=local, pixels=pixels, weight=np.ones(len(s)),
                           K=K[None], segments=segments, lines=lines,
                           surface_frame=np.zeros(len(s) - 2, int), surface_local=local[2:],
                           surface_target=depth[2:], surface_weight=np.ones(len(s) - 2))
    return true, start, correspondences


def angle(a, b):
    return np.rad2deg(np.arccos(np.clip(a[:3, 2] @ b[:3, 2], -1, 1)))


def test_depth_samples_pick_the_true_tilt_inside_the_viewing_plane():
    from obj_retarget.object_refinement.solver import solve_step
    true, start, correspondences = rod_problem()
    run = lambda options: solve_step(start[None], np.eye(4)[None], correspondences, 1., 30., np.zeros(1, int),
                                     np.zeros((0, 3), int), np.zeros((0, 4), int), None,
                                     dict(options, rotation_step_deg=12., translation_step=.2, inner_evaluations=60,
                                          prior=0., pixel_sigma=1.))[0][0]
    assert angle(start, true) > 7.9
    assert angle(run(dict(surface_depth=1., depth_mode='absolute')), true) < 1.     # depth decides the tilt
    assert angle(run(dict(surface_depth=1., depth_mode='relative')), true) < 1.5    # its profile alone too
    assert angle(run(dict(surface_depth=0.)), true) > 7.          # contours alone do not


def test_relative_depth_ignores_a_frame_wide_offset_of_the_depth_map():
    from obj_retarget.object_refinement.solver import solve_step
    true, start, correspondences = rod_problem()
    shifted = dict(correspondences, surface_target=correspondences['surface_target']*1.2)   # map 20 % too far
    run = lambda options: solve_step(start[None], np.eye(4)[None], shifted, 1., 30., np.zeros(1, int),
                                     np.zeros((0, 3), int), np.zeros((0, 4), int), None,
                                     dict(options, rotation_step_deg=12., translation_step=.2, inner_evaluations=60,
                                          prior=0., pixel_sigma=1., surface_depth=1.))[0][0]
    relative, absolute = run(dict(depth_mode='relative')), run(dict(depth_mode='absolute'))
    assert angle(relative, true) < 1.5                              # the tilt still comes from the profile
    assert angle(absolute, true) > angle(relative, true) + 1.       # the offset pulls the absolute fit


def test_depth_cost_is_quadratic_near_zero_and_linear_far_out():
    from obj_retarget.object_refinement.source import depth_cost
    target, weight = np.ones(1), np.ones(1)
    cost = lambda r, **kw: depth_cost(target * np.exp(.03 * r), target, weight, .03, **kw)   # r = log ratio / sigma
    assert np.isclose(cost(.1), .01, rtol=.01)
    assert np.isclose(cost(20) - cost(10), 20, rtol=.05)          # slope 2 per unit of r far out
    ten = np.ones(10)
    offset = depth_cost(ten * 1.2, ten, ten, .03, relative=True)  # one offset for the whole frame
    assert offset < 1e-9 and depth_cost(ten * 1.2, ten, ten, .03) > 10
