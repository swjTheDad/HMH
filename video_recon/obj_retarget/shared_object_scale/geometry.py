"""Explicit shared/source units and arbitrary oriented support and contact planes."""
import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation


def rigid(value):
    p = np.asarray(value, float)
    if (p.shape != (4, 4) or not np.isfinite(p).all()
            or not np.allclose(p[3], [0, 0, 0, 1])
            or not np.allclose(p[:3, :3].T @ p[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(p[:3, :3]), 1)):
        raise ValueError('Expected rigid 4x4 pose, without scale in rotation')
    return p.copy()


def unit(value):
    v = np.asarray(value, float)
    if v.shape != (3,) or not np.isfinite(v).all() or np.linalg.norm(v) < 1e-12:
        raise ValueError('Expected nonzero finite 3-vector')
    return v / np.linalg.norm(v)


def plane(spec):
    n = unit(spec['normal'])
    p = np.asarray(spec['point'], float)
    if p.shape != (3,) or not np.isfinite(p).all():
        raise ValueError('Expected finite support point in shared units')
    x = np.asarray(spec.get('tangent_u', np.eye(3)[np.argmin(abs(n))]), float)
    x = unit(x - n * (x @ n))
    return n, -float(n @ p), np.stack([x, np.cross(n, x)])


def box_support(scene_path, name, axis=2, sign=1, toward=None):
    """Explicit face of a task-scene box; no assumption about world up or floor.
    axis None: the box's thinnest axis (a wall or panel); sign None: the face toward `toward`
    (a camera centre, so the face the camera sees)."""
    from ..scene import load_scene, quaternion_matrix
    matches = [x for x in load_scene(scene_path)['objects'] if x['name'] == name]
    if len(matches) != 1 or matches[0]['kind'] != 'box':
        raise ValueError('Select one box face or supply an explicit support plane')
    item = matches[0]; R = np.asarray(quaternion_matrix(item['quaternion_wxyz']))
    half = np.asarray(item['geometry']['half_size'])
    axis = int(np.argmin(half)) if axis is None else axis
    if sign is None:
        if toward is None:
            raise ValueError('A box face without sign needs the point it faces')
        sign = 1 if R[:, axis] @ (np.asarray(toward, float) - item['position']) >= 0 else -1
    if axis not in (0, 1, 2) or sign not in (-1, 1):
        raise ValueError('Box face axis/sign invalid')
    u = (axis+1) % 3; v = (axis+2) % 3
    n = R[:, axis]*sign; p = np.asarray(item['position'])+n*half[axis]
    return dict(normal=n.tolist(), point=p.tolist(), tangent_u=R[:, u].tolist(),
                bounds_uv=[-half[u], -half[v], half[u], half[v]], scene_box=name, face_axis=axis, face_sign=sign)


def supported_pose(vertices, scale, pose, support):
    """Translate along the outward plane normal; retain rotation/tangent position."""
    n, d, _ = plane(support); p = rigid(pose)
    gap = float(np.min((vertices @ p[:3, :3].T * scale + p[:3, 3]) @ n + d))
    p[:3, 3] -= n * gap
    return p


def lowest_at(uv, x):
    """Lowest image point (largest y) of the convex outline of the points uv in column x; None outside it."""
    try:
        hull = ConvexHull(uv)
    except (QhullError, ValueError):
        return None
    ys = [a[1] + (b[1] - a[1]) * (x - a[0]) / (b[0] - a[0]) for a, b in uv[hull.simplices]
          if a[0] != b[0] and min(a[0], b[0]) <= x <= max(a[0], b[0])]
    return max(ys) if ys else None


def support_ray_seed(vertices, scale, pose, support, K, camera, pixel, tolerance=.005):
    """Initialize from an explicitly observed support pixel; reject grazing rays.

    The base vertex put on the pixel's ray is one the object shows there: a flat base rests on many
    vertices, and its far corner on that ray would push the whole object along it. Of the base
    vertices (within `tolerance` of the object's size of the lowest), the one kept is the one that,
    placed there, draws the object's lowest outline at the pixel and leaves it where the seed pose
    draws it."""
    n, d, _ = plane(support); p = rigid(pose); C = rigid(camera)
    ray = C[:3, :3] @ np.linalg.solve(K, np.r_[pixel, 1.])
    den = float(ray @ n)
    if abs(den) / np.linalg.norm(ray) < 1e-4:
        raise ValueError('Support ray is parallel to plane; choose another frame')
    distance = -(C[:3, 3] @ n + d) / den
    if distance <= 0:
        raise ValueError('Support intersection is behind camera')
    hit = C[:3, 3] + distance * ray
    rotated = vertices @ p[:3, :3].T * scale
    height = rotated @ n
    base = np.flatnonzero(height <= height.min() + tolerance * np.ptp(rotated, axis=0).max())
    k = int(np.argmin(height))
    if len(base) > 1:
        uv, _ = project(vertices, scale, p, K, C); centre = (uv.min(0) + uv.max(0)) / 2

        def miss(i):
            q = p.copy(); q[:3, 3] = hit - rotated[i]
            uv, _ = project(vertices, scale, q, K, C); low = lowest_at(uv, pixel[0])
            return np.inf if low is None else abs(low - pixel[1]) + np.linalg.norm((uv.min(0) + uv.max(0)) / 2 - centre)
        candidates = base[np.linspace(0, len(base) - 1, min(len(base), 64)).astype(int)]
        misses = [miss(i) for i in candidates]
        if np.isfinite(min(misses)):
            k = int(candidates[int(np.argmin(misses))])
    p[:3, 3] = hit - rotated[k]
    return p


def ray_point(K, camera, pixel, normal, offset):
    """Where the ray through `pixel` meets the plane x.normal + offset = 0 (shared units)."""
    C = rigid(camera); ray = C[:3, :3] @ np.linalg.solve(K, np.r_[pixel, 1.])
    den = float(ray @ normal)
    if abs(den) / np.linalg.norm(ray) < 1e-4:
        raise ValueError('Contact ray is parallel to the contact plane; choose another frame')
    distance = -(C[:3, 3] @ normal + offset) / den
    if distance <= 0:
        raise ValueError('Contact plane is behind the camera along the contact ray')
    return C[:3, 3] + distance * ray


def contact_point(world, normal, tolerance=.005):
    """Middle of the vertices resting on a plane with this normal (within `tolerance` of the
    object's size): one point for a corner, the middle of a line or patch of contact."""
    height = world @ normal
    return world[height <= height.min() + tolerance * np.ptp(world, axis=0).max()].mean(0)


def pivoted(vertices, scale, pose, support, k, target, iterations=4):
    """Rotate the pose about its support contact so vertex k turns towards target(pivot,
    position of k), then rest it on the support again; repeated, because a rounded base rolls
    and moves its contact. None when target() has no answer."""
    n, _, _ = plane(support); p = rigid(pose)
    for i in range(iterations):
        world = vertices @ p[:3, :3].T * scale + p[:3, 3]
        pivot = contact_point(world, n)
        goal = target(pivot, world[k], i)
        if goal is None:
            return None
        a, b = world[k] - pivot, np.asarray(goal) - pivot
        axis = np.cross(a, b); s = np.linalg.norm(axis)
        if s < 1e-12:
            break
        turn = Rotation.from_rotvec(axis / s * np.arctan2(s, a @ b)).as_matrix()
        p[:3, :3] = turn @ p[:3, :3]; p[:3, 3] = turn @ (p[:3, 3] - pivot) + pivot
        p = supported_pose(vertices, scale, p, support)
    return p


def ray_roots(eye, ray, pivot, point):
    """Distances along a unit ray from `eye` where it meets the sphere about `pivot` through
    `point` (the two leans of an object turning about its support contact), or None."""
    b = ray @ (eye - pivot); c = (eye - pivot) @ (eye - pivot) - (point - pivot) @ (point - pivot)
    if b * b - c < 0:
        return None
    return [-b - np.sqrt(b * b - c), -b + np.sqrt(b * b - c)]


def contact_ray_seed(vertices, scale, pose, support, contact, K, camera, pixel):
    """Lean the pose about its support so the vertex seen at the contact pixel points at where
    that pixel's ray meets the contact face. A thin object leaning towards or away from the camera
    looks alike from the front: the contact decides which, and this puts the seed on that side;
    the fit then closes what the start size leaves of the gap."""
    uv, _ = project(vertices, scale, rigid(pose), K, rigid(camera))
    k = int(np.argmin(np.linalg.norm(uv - np.asarray(pixel, float), axis=1)))
    m, e, _ = plane(contact)
    goal = ray_point(K, camera, pixel, m, e)
    return pivoted(vertices, scale, pose, support, k, lambda pivot, point, i: goal)


def mirrored_lean(vertices, scale, pose, support, K, camera, k):
    """The other pose with vertex k on the same camera ray at the same distance from the support
    contact: the lean towards the camera swapped with the lean away from it (None if the ray
    misses that sphere). A single view barely tells these two apart."""
    p = rigid(pose); eye = rigid(camera)[:3, 3]
    ray = vertices[k] @ p[:3, :3].T * scale + p[:3, 3] - eye; ray /= np.linalg.norm(ray)

    def target(pivot, point, i):  # first the far root (the mirror), then the near one as the base rolls
        roots = ray_roots(eye, ray, pivot, point)
        if roots is None:
            return None
        current = (point - eye) @ ray
        pick = (max if i == 0 else min)(roots, key=lambda l: abs(l - current))
        if pick <= 0 or (i == 0 and abs(pick - current) < 1e-9):
            return None
        return eye + pick * ray
    return pivoted(vertices, scale, p, support, k, target)


def project(points, scale, pose, K, camera):
    world = np.asarray(points) @ pose[:3, :3].T * scale + pose[:3, 3]
    cam = (world - camera[:3, 3]) @ camera[:3, :3]
    uvh = cam @ np.asarray(K).T
    # Behind-camera trials stay finite for the solver; physical audit rejects them.
    return uvh[:, :2] / np.maximum(cam[:, 2:], 1e-8), cam


def source_pose(pose_shared, scale_shared, registration_scale, registration_rigid):
    T = rigid(registration_rigid); p = rigid(pose_shared)
    if not np.isfinite(registration_scale) or registration_scale <= 0:
        raise ValueError('Positive source-to-shared scale required')
    out = np.eye(4); out[:3, :3] = T[:3, :3].T @ p[:3, :3]
    out[:3, 3] = T[:3, :3].T @ (p[:3, 3] - T[:3, 3]) / registration_scale
    return out, float(scale_shared / registration_scale)
