"""Held points in the object solve: the residual is the robust excess over each point's gap in its sigmas, nothing
inside the gap, and the outer score counts it only when held points are given."""
import numpy as np
import trimesh


def held_for(points, gap, sigma, weight=1.):
    from obj_retarget.fields import ObjectField
    box = trimesh.creation.box(extents=[1., 1., 1.])
    field = ObjectField(np.asarray(box.vertices), np.asarray(box.faces))
    m = len(points)
    return dict(frame=np.zeros(m, int), point=np.asarray(points, float), gap=np.full(m, gap), sigma=np.full(m, sigma),
                weight=np.full(m, weight), distance=field.distance)


def test_held_residual_is_the_excess_over_the_gap():
    from obj_retarget.object_refinement.solver import held_residual, surface_residual
    pose = np.eye(4)[None]
    held = held_for([[.5 + .05, 0, 0], [.5 + .3, 0, 0]], gap=.1, sigma=.1)      # .05 and .3 from the box's face
    r = held_residual(pose, held)
    assert r[0] == 0. and np.isclose(r[1], surface_residual(np.array([2.]))[0], atol=1e-3)
    moved = pose.copy(); moved[0, 0, 3] = .2                                    # the object comes closer to the far point
    assert held_residual(moved, held)[1] < r[1]


def test_score_counts_held_points_only_when_given():
    from obj_retarget.object_refinement.solver import DEFAULTS, score
    rows = [dict(iou=.8)]
    world = np.eye(4)[None]
    held = held_for([[.5 + .3, 0, 0]], gap=.1, sigma=.1)
    plain = score(world, rows, np.ones(1), 1., 30., np.zeros((0, 3), int), np.zeros((0, 4), int), DEFAULTS)
    with_held = score(world, rows, np.ones(1), 1., 30., np.zeros((0, 3), int), np.zeros((0, 4), int), DEFAULTS, held)
    assert plain['held'] == 0. and with_held['held'] > 0. and with_held['total'] > plain['total']
