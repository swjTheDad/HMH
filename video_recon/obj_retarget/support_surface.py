"""Finite load-bearing top faces, distinct from solid-box collision distances.

Height is signed only over the face's footprint. Outside it, distance to the
finite face is positive: an overhanging part below a tabletop is not penetration.
The up-facing box axis is selected by gravity, independent of slab thickness.
"""
import numpy as np

TOUCH = .005  # contact / footprint margin, as a fraction of canonical mesh extent at its scale
BAND = .01   # unchanged static contact band and maximum penetration fraction


def top_surface(box, up):
    R, half = np.asarray(box['R']), np.asarray(box['half'])
    axis = int(np.argmax(np.abs(R.T @ up)))
    normal = R[:, axis] * np.sign(R[:, axis] @ up)
    u, v = (axis + 1) % 3, (axis + 2) % 3
    return dict(normal=normal.tolist(), point=(box['centre'] + normal * half[axis]).tolist(),
                tangent_u=R[:, u].tolist(), bounds_uv=[-half[u], -half[v], half[u], half[v]])


def finite_top(points, box, up, margin=0.):
    """NumPy (signed heights, footprint mask, finite-face distances)."""
    R, half = np.asarray(box['R']), np.asarray(box['half'])
    axis = int(np.argmax(np.abs(R.T @ up)))
    local = (np.asarray(points) - box['centre']) @ R
    heights = local[..., axis] * np.sign(R[:, axis] @ up) - half[axis]
    lateral = np.maximum(np.abs(local) - half - margin, 0.)
    lateral[..., axis] = 0.
    over = (lateral == 0).all(-1)
    distance = np.where(over, heights, np.linalg.norm(np.concatenate([lateral, heights[..., None]], -1), axis=-1))
    return heights, over, distance


def bearing_over_top(vertices, faces, indices, box, up, margin=0.):
    """Whether the selected mesh vertices, edges or triangles project onto the finite top."""
    if not len(indices):
        return None
    rotation = np.asarray(box['R'])
    vertical = np.argmax(np.abs(rotation.T @ up))
    lateral = np.arange(3) != vertical
    uv = (np.asarray(vertices) - box['centre']) @ rotation[:, lateral]
    half = np.asarray(box['half'])[lateral] + margin
    if np.any((np.abs(uv[indices]) <= half).all(axis=1)):
        return True
    # A wide face can cover a narrow support without any of its vertices being above it.
    selected = np.zeros(len(vertices), bool)
    selected[indices] = True
    faces = np.asarray(faces, int).reshape(-1, 3)
    faces = faces[selected[faces].sum(axis=1) >= 2]
    if not len(faces):
        return False
    inside = selected[faces]
    first = faces[np.arange(len(faces)), inside.argmax(axis=1)]
    # A face with two selected endpoints contributes their segment.
    triangles = uv[np.where(inside, faces, first[:, None])]
    intersects_box_axes = ((triangles.min(axis=1) <= half) & (triangles.max(axis=1) >= -half)).all(axis=1)
    triangles = triangles[intersects_box_axes]
    if not len(triangles):
        return False
    # The remaining separating axes are the normals to each triangle's projected edges.
    edges = triangles - np.roll(triangles, 1, axis=1)
    axes = np.stack((-edges[..., 1], edges[..., 0]), axis=-1)
    projection = np.einsum('fvi,fei->fve', triangles, axes)
    radius = np.abs(axes) @ half
    separated = (projection.min(axis=1) > radius) | (projection.max(axis=1) < -radius)
    return bool(np.any(~separated.any(axis=1)))


def finite_top_torch(points, centre, R, half, up, margin=0., local=None):
    """Torch equivalent, broadcasting boxes (..., 3) over points (..., N, 3)."""
    import torch
    local = (points - centre[..., None, :]) @ R if local is None else local
    gravity = (R.transpose(-1, -2) @ up[..., None])[..., 0]
    axis = gravity.abs().argmax(-1, keepdim=True)
    sign = gravity.gather(-1, axis).sign()
    height = local.gather(-1, axis[..., None, :].expand(*local.shape[:-1], 1))[..., 0]
    height = height * sign - half.gather(-1, axis)
    lateral = (local.abs() - half[..., None, :] - (margin[..., None] if torch.is_tensor(margin) else margin)).clamp_min(0)
    lateral = lateral * (1 - torch.nn.functional.one_hot(axis[..., 0], 3))[..., None, :]
    over = (lateral == 0).all(-1)
    distance = torch.where(over, height, torch.linalg.vector_norm(torch.cat([lateral, height[..., None]], -1), dim=-1))
    return height, over, distance
