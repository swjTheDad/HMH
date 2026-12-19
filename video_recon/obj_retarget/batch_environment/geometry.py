"""Camera/plane geometry in explicitly registered, possibly non-metric units."""
import numpy as np


def project(points, K, C, *, check=True):
    p = (np.asarray(points, float) - C[:3, 3]) @ C[:3, :3]
    if check and np.any(p[:, 2] <= 1e-8):
        raise ValueError('Geometry behind camera')
    q = p @ K.T
    return q[:, :2] / q[:, 2:3]


def unproject(uv, depth, K, C, scale=1.):
    rays = np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(K).T
    return (rays * np.asarray(depth)[:, None] * scale) @ C[:3, :3].T + C[:3, 3]


def ray_plane(uv, K, C, plane):
    rays = np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(K).T @ C[:3, :3].T
    den = rays @ plane[:3]
    if np.any(np.abs(den) < 1e-7):
        raise ValueError('Surface nearly parallel to viewing ray')
    distance = -(C[:3, 3] @ plane[:3] + plane[3]) / den
    if np.any(distance <= 0):
        raise ValueError('Surface intersection behind camera')
    return C[:3, 3] + rays * distance[:, None]


def basis(normal):
    n = np.asarray(normal, float); n = n / np.linalg.norm(n)
    u = np.eye(3)[np.argmin(np.abs(n))]; u -= n * (u @ n); u /= np.linalg.norm(u)
    return np.stack([u, np.cross(n, u), n], axis=1)


def fit_plane(points, toward):
    p = np.asarray(points, float)
    if len(p) < 30 or not np.isfinite(p).all():
        raise ValueError('Need at least 30 finite surface points')
    extent = np.linalg.norm(np.ptp(p, axis=0))
    if extent <= 1e-10:
        raise ValueError('Degenerate surface')
    weights = np.ones(len(p))
    for _ in range(10):
        center = np.average(p, axis=0, weights=weights)
        _, sv, vt = np.linalg.svd((p - center) * np.sqrt(weights[:, None]), full_matrices=False)
        n = vt[-1]
        if n @ (np.asarray(toward) - center) < 0:
            n = -n
        d = -n @ center; errors = np.abs(p @ n + d)
        sigma = max(extent * 1e-5, float(np.median(errors) * 1.4826))
        weights = 1 / np.maximum(1., errors / (2.5 * sigma))
    if sv[1] / max(sv[0], 1e-12) < .025:
        raise ValueError('Surface points nearly collinear')
    return np.r_[n, d]


def consensus(planes, centers, reference):
    """Equal weight per view; depth offsets cannot tilt the pooled normal."""
    normals = np.asarray(planes)[:, :3].copy()
    normals[(normals @ np.asarray(reference)[:3]) < 0] *= -1
    n = np.median(normals, axis=0)
    if np.linalg.norm(n) < .5:
        raise ValueError('Conflicting surface normals; inspect registration/regions')
    n /= np.linalg.norm(n)
    return np.r_[n, -np.median(np.asarray(centers) @ n)]


def line_errors(points, K, C, endpoints):
    a, b = np.asarray(endpoints, float)
    delta = b - a
    if np.linalg.norm(delta) < 2:
        raise ValueError('Image edge must span at least two native pixels')
    uv = project(points, K, C)
    return ((uv - a) @ np.array([-delta[1], delta[0]])) / np.linalg.norm(delta)


def junction_errors(pixels, K, C, plane_a, plane_b):
    """Image points on a shared edge constrain both planes without pooled depth."""
    p=ray_plane(pixels,K,C,plane_a)
    tangent=plane_b[:3]-plane_a[:3]*(plane_a[:3]@plane_b[:3])
    length=tangent@tangent
    if length<1e-5: raise ValueError('Junction planes are parallel')
    q=p-((p@plane_b[:3]+plane_b[3])/length)[:,None]*tangent
    return (project(q,K,C)-pixels).ravel()
