"""Explicit viewed span/axis initialization against a fixed support plane."""
import numpy as np


def initialize(physics, frame, K, spec):
    """Construct one rigid hypothesis; no fitting, geometry or camera changes.

    The task supplies two ordered local material landmarks, their viewed image
    positions, an orthogonal local axis and its viewed positive image direction.
    A named fixed plane and explicit support groups resolve the depth branch.
    The normal native source/contact fit and full audit still decide acceptance.
    """
    points = np.asarray(spec['local_points'], float)
    axis = np.array(spec['local_axis'], float, copy=True)
    sample = spec['samples'][str(frame)]
    pixels = np.asarray(sample['span_pixels'], float)
    line = np.asarray(sample['axis_line'], float)
    direction = np.asarray(sample['axis_direction'], float)
    if (points.shape != (2, 3) or pixels.shape != (2, 2) or line.shape != (2, 2)
            or axis.shape != (3,) or direction.shape != (2,)
            or not all(np.isfinite(v).all() for v in (points, pixels, line, axis, direction))):
        raise ValueError('Support initialization needs explicit finite span and axis observations')
    if np.any(points < physics.vertices.min(0)-1e-8) or np.any(points > physics.vertices.max(0)+1e-8):
        raise ValueError('Support landmarks must be inside the fixed scaled mesh bounds')
    local_span = points[1]-points[0]
    if min(np.linalg.norm(local_span), np.linalg.norm(axis), np.linalg.norm(direction)) < 1e-8:
        raise ValueError('Distinct support landmarks and a positive axis direction are required')
    if np.linalg.norm(pixels[1]-pixels[0]) < 1.:
        raise ValueError('The viewed support endpoints must be distinct')
    local_span /= np.linalg.norm(local_span)
    axis /= np.linalg.norm(axis)
    if abs(local_span @ axis) > 1e-5:
        raise ValueError('The explicitly supplied span and axis must be orthogonal')
    basis = np.column_stack([local_span, axis, np.cross(local_span, axis)])
    relation = next((r for r in physics.relations if r['name'] == spec['relation']), None)
    if relation is None or not relation['active'][frame]:
        raise ValueError('Choose a named frozen support plane')
    groups = spec['groups']
    if not groups or any(g not in physics.groups for g in groups):
        raise ValueError('Choose explicit mesh groups for the support extent')
    ids = np.unique(np.concatenate([physics.groups[g] for g in groups]))
    normal = relation['normal']
    surface = np.asarray(relation['surface']['point'])
    camera = physics.cameras[frame]
    origin = camera[:3, 3]
    rays = np.c_[pixels, np.ones(2)] @ np.linalg.inv(K).T @ camera[:3, :3].T
    denominator = rays @ normal
    image_plane = np.cross(np.r_[line[0], 1.], np.r_[line[1], 1.])
    axis_plane = camera[:3, :3] @ (K.T @ image_plane)
    if np.linalg.norm(axis_plane) < 1e-8 or np.any(abs(denominator) < 1e-8):
        raise ValueError('Degenerate line or support rays at the plane horizon')
    axis_plane /= np.linalg.norm(axis_plane)
    centre = points.mean(0)
    height = 0.
    for _ in range(6):
        depth = ((surface+normal*height-origin) @ normal) / denominator
        if np.any(depth <= 0):
            raise ValueError('Viewed support span must lie in front of its source camera')
        world_points = origin+rays*depth[:, None]
        world_span = world_points[1]-world_points[0]
        world_span /= np.linalg.norm(world_span)
        world_axis = np.cross(world_span, axis_plane)
        if np.linalg.norm(world_axis) < 1e-8:
            raise ValueError('Viewed span and axis do not resolve an orientation')
        world_axis /= np.linalg.norm(world_axis)
        midpoint = world_points.mean(0)
        probe = np.stack([midpoint, midpoint+world_axis*.05])
        probe = (probe-origin) @ camera[:3, :3]
        uv = probe @ K.T
        if np.any(uv[:, 2] <= 0):
            raise ValueError('Axis initialization crosses the source camera')
        uv = uv[:, :2]/uv[:, 2:]
        if (uv[1]-uv[0]) @ direction < 0:
            world_axis = -world_axis
        rotation = np.column_stack([world_span, world_axis,
                                    np.cross(world_span, world_axis)]) @ basis.T
        required = -np.min((physics.vertices[ids]-centre) @ rotation.T @ normal)
        if abs(required-height) < 1e-10:
            break
        height = float(required)
    world = np.eye(4)
    world[:3, :3] = rotation
    world[:3, 3] = midpoint-rotation @ centre
    pose = physics.project_pose(frame, np.linalg.inv(camera) @ world)
    return pose, dict(kind='viewed_support_span_axis', frame=frame,
        relation=spec['relation'], groups=groups, local_points=points.tolist(),
        span_pixels=pixels.tolist(), axis_line=line.tolist(), axis_direction=direction.tolist(),
        support_centre_height=height,
        measured_span=float(np.linalg.norm(world_points[1]-world_points[0])),
        fixed_local_span=float(np.linalg.norm(points[1]-points[0])),
        physical=physics.measure(frame, pose, full=True), accepted=False)
