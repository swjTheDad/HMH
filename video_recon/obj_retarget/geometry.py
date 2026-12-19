"""All numerical pose updates use a single, documented camera convention."""
import numpy as np
from scipy.spatial.transform import Rotation


def project(vertices, pose, scale, k):
    xyz = (vertices * scale) @ pose[:3, :3].T + pose[:3, 3]
    uvw = xyz @ k.T
    return uvw[:, :2] / uvw[:, 2:], xyz[:, 2]


def translation(uv, depth, k):
    return np.linalg.solve(k, [uv[0], uv[1], 1.0]) * depth


def delta_pose(pose, k, *, dx=0.0, dy=0.0, axis=None, degrees=0.0, depth_fraction=0.0,
               rotation_frame="camera"):
    """dx/dy are projected center pixels, dy positive DOWN. RPY = camera X/Y/Z.

    Camera rotation increments left-multiply R; object-local increments
    right-multiply R. Both rotate about the existing centered object's origin,
    preserving its camera translation; neither rotates around the camera origin.
    Depth-only candidates move along the current viewing ray, preserving center.
    """
    if rotation_frame not in ("camera", "object"):
        raise ValueError("rotation_frame must be camera or object")
    p = pose.copy()
    if axis is not None:
        rv = np.zeros(3)
        rv[axis] = np.deg2rad(degrees)
        increment = Rotation.from_rotvec(rv).as_matrix()
        p[:3, :3] = (increment @ p[:3, :3] if rotation_frame == "camera"
                    else p[:3, :3] @ increment)
    p[:3, 3] *= 1 + depth_fraction
    p[0, 3] += dx * p[2, 3] / k[0, 0]
    p[1, 3] += dy * p[2, 3] / k[1, 1]
    return p


def rotation_distance(a, b):
    return float(np.rad2deg(Rotation.from_matrix(a @ b.T).magnitude()))


def tray_rotation(yaw_deg, tilt_deg):
    """Initialization prior only: mesh +Y open top faces camera-up/forward."""
    tilt, yaw = np.deg2rad([tilt_deg, yaw_deg])
    up = np.array([0.0, -np.cos(tilt), -np.sin(tilt)])
    long = np.array([np.cos(yaw), 0.0, np.sin(yaw)])
    long -= up * np.dot(long, up)
    long /= np.linalg.norm(long)
    return np.stack([long, up, np.cross(long, up)], axis=1)


def mask_box(mask):
    y, x = np.where(mask)
    if not len(x):
        return None
    return np.array([x.min(), y.min(), x.max() + 1, y.max() + 1], dtype=float)


def crop_box(mask, pose, vertices, scale, k, image_size, crop_size):
    """A common crop for every candidate; never independently recenter tiles."""
    box = mask_box(mask)
    if box is None:
        uv, depth = project(vertices, pose, scale, k)
        uv = uv[depth > 0]
        center = np.median(uv, axis=0) if len(uv) else np.array(image_size) / 2
    else:
        center = (box[:2] + box[2:]) / 2
    size = np.minimum(crop_size, image_size).astype(int)
    origin = np.clip(np.round(center - size / 2), 0, np.array(image_size) - size).astype(int)
    return [int(origin[0]), int(origin[1]), int(size[0]), int(size[1])]


def ray_pick(vertices, faces, K, pose, pixel):
    """Nearest positive ray hit through an image pixel on a posed mesh: {face, barycentric}."""
    pixel = np.asarray(pixel, float)
    if pixel.shape != (2,) or not np.isfinite(pixel).all(): raise ValueError('Finite image pixel required')
    R, t = np.asarray(pose)[:3, :3], np.asarray(pose)[:3, 3]
    origin = -R.T@t; direction = R.T@np.linalg.solve(K, np.r_[pixel, 1.]); direction /= np.linalg.norm(direction)
    triangles = np.asarray(vertices)[faces]; a = triangles[:, 1]-triangles[:, 0]; b = triangles[:, 2]-triangles[:, 0]
    h = np.cross(direction, b); det = (a*h).sum(1); valid = abs(det) > 1e-12
    inv = np.divide(1., det, out=np.zeros_like(det), where=valid); s = origin-triangles[:, 0]
    u = inv*(s*h).sum(1); q = np.cross(s, a); v = inv*(q*direction).sum(1); distance = inv*(b*q).sum(1)
    valid &= (u >= -1e-8)&(v >= -1e-8)&(u+v <= 1+1e-8)&(distance > 0)
    if not valid.any(): raise ValueError('Pixel ray misses the fixed object; choose another view or point')
    face = int(np.argmin(np.where(valid, distance, np.inf)))
    bary = np.maximum([1-u[face]-v[face], u[face], v[face]], 0.); bary /= bary.sum()
    return dict(face=face, barycentric=bary.tolist())

