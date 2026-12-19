"""Diameter of a straight rod part (pole, handle, leg) measured in the source video.

The rod is a range of the mesh along one canonical axis. In frames where the
accepted trajectory shows it slow and not covered by a person, the colour profile
across its projected axis is fit per channel as left background | lit half |
shaded half | right background, blurred by a per-channel Gaussian (chroma is
subsampled, so it is blurrier than luma); the edges are shared by all channels.
width_px x depth / focal is the true diameter in the trajectory's units; dividing
by the object's length along the same axis gives a scale-free diameter ratio.
The mesh's own extent in the same viewing direction gives the per-sample
mesh/observed ratio, so elliptic generated sections are compared fairly.

On synthetic shaded rods (3-6 px, blur 0.4-1 px, 4:2:0 JPEG q40-70) the fit
reads 2-10 % narrow, because a dark rim next to an edge resembles background.

Both halves must also differ from the background on the far side (cross contrast).
Next to another edge (a door frame), the strip of background between the rod and
that edge otherwise fits as the rod's shaded half, and the width doubles.
"""
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr

OFFSETS = np.arange(-9., 9.01, .5)  # px across the axis, full resolution
LIMITS = dict(speed_px=.75, tilt_deg=45., centre_px=3., min_contrast=30., max_rms=.12, width_px=(1., 14.))


def profile(p, o):
    """(n, 3) colours for edges at c -+ w/2: per channel blur s, half levels al/ar, backgrounds bl/br."""
    c, w = p[:2]
    s, al, ar, bl, br = p[2:].reshape(5, 3)
    o = np.asarray(o)[:, None]
    e = [ndtr((o - x) / s) for x in (c - w / 2, c, c + w / 2)]
    return bl * (1 - e[0]) + al * (e[0] - e[1]) + ar * (e[1] - e[2]) + br * e[2]


def fit_width(values, offsets=OFFSETS):
    """Fit one (n, 3) colour profile; returns width/centre/blur (px), contrast, cross_contrast and rms
    (0-255 levels). contrast: each half against the background next to it; cross_contrast: each half
    against the background on the far side."""
    v = np.asarray(values, float)
    core = v[np.abs(offsets) <= 1].mean(0)
    p0 = np.r_[0., 5., [1.] * 3, core, core, v[:3].mean(0), v[-3:].mean(0)]
    lo, hi = np.r_[-6., .5, [.3] * 3, [0.] * 12], np.r_[6., 16., [3.] * 3, [255.] * 12]
    r = least_squares(lambda p: (profile(p, offsets) - v).ravel(), np.clip(p0, lo, hi), bounds=(lo, hi))
    c, w = r.x[:2]
    s, al, ar, bl, br = r.x[2:].reshape(5, 3)
    return dict(width=float(w), centre=float(c), blur=float(np.median(s)),
                contrast=float(min(np.linalg.norm(al - bl), np.linalg.norm(ar - br))),
                cross_contrast=float(min(np.linalg.norm(al - br), np.linalg.norm(ar - bl))),
                rms=float(np.sqrt(np.mean(r.fun ** 2))))


def accepted(fit, limits=LIMITS):
    return (abs(fit['centre']) <= limits['centre_px'] and fit['contrast'] >= limits['min_contrast']
            and fit['cross_contrast'] >= limits['min_contrast']
            and fit['rms'] <= limits['max_rms'] * fit['contrast']
            and limits['width_px'][0] <= fit['width'] <= limits['width_px'][1])


class Rod:
    """A straight part of a canonical mesh: positions t = fraction of the length along `axis`."""

    def __init__(self, vertices, axis=2, span=(.35, .85), window=.015):
        a = vertices[:, axis]
        self.vertices, self.axis, self.span, self.window = vertices, axis, tuple(span), window
        self.start, self.length = float(a.min()), float(np.ptp(a))
        self.others = [k for k in range(3) if k != axis]
        self.t = (a - self.start) / self.length

    def local(self, t):
        return self.vertices[np.abs(self.t - t) < self.window]

    def point(self, t):
        """Centre of the rod section at t."""
        v = self.local(t)[:, self.others]
        p = np.zeros(3)
        p[self.others] = (v.min(0) + v.max(0)) / 2
        p[self.axis] = self.start + t * self.length
        return p

    def extent(self, direction, t):
        """Width of the rod section at t along a direction given in mesh coordinates."""
        d = np.asarray(direction, float).copy()
        d[self.axis] = 0.
        s = self.local(t) @ (d / np.linalg.norm(d))
        return float(s.max() - s.min())

    def section_ratios(self, t=None):
        """Section extents along the two other canonical axes / length (the mesh's own diameter ratios)."""
        t = np.mean(self.span) if t is None else t
        v = self.local(t)[:, self.others]
        return [float(x) for x in np.ptp(v, 0) / self.length]


def plan(track, rod, limits=LIMITS):
    """Trajectory indices where the rod is slow and not strongly tilted in depth: {index: tilt}."""
    mid, chosen = rod.point(np.mean(rod.span)), {}
    pixel = lambda k: (lambda p: p[:2] / p[2])(track.intrinsics(k) @ track.camera_points(k, [mid])[0])

    def speed(i):
        if hasattr(track, 'speed_px'):  # frame sets know their own motion (static sets: none)
            return track.speed_px(i)
        j, k = min(i + 1, len(track.poses) - 1), max(i - 1, 0)
        return np.linalg.norm(pixel(j) - pixel(k)) / max(j - k, 1)
    for i in range(len(track.poses)):
        tilt = float(np.degrees(np.arcsin(min(1., abs(track.poses[i][2, rod.axis])))))
        if tilt <= limits['tilt_deg'] and speed(i) <= limits['speed_px']:
            chosen[i] = tilt
    return chosen


def samples(track, rod, ts=np.linspace(.05, .95, 10), limits=LIMITS):
    """Measured rod widths over the whole video (one decode pass)."""
    chosen = plan(track, rod, limits)
    sx, sy = track.obs_size[0] / track.size[0], track.obs_size[1] / track.size[1]
    rows = []
    for i, frame in track.frames(chosen):
        colour = frame.astype(np.float32)
        K, R = track.intrinsics(i), track.poses[i][:3, :3]
        for f in ts:
            t = rod.span[0] + f * (rod.span[1] - rod.span[0])
            cam = track.camera_points(i, [rod.point(t), rod.point(t + .01)])
            uv = (cam @ K.T)[:, :2] / cam[:, 2:]
            along = (uv[1] - uv[0]) / np.linalg.norm(uv[1] - uv[0])
            normal, (x, y) = np.array([-along[1], along[0]]), uv[0]
            if not (12 <= x < track.size[0] - 12 and 12 <= y < track.size[1] - 12):
                continue
            px, py = int(x * sx), int(y * sy)
            if track.people[i, max(py - 4, 0):py + 5, max(px - 4, 0):px + 5].any():
                continue
            pts = (uv[0][None] + OFFSETS[:, None] * normal[None]).astype(np.float32)
            fit = fit_width(cv2.remap(colour, pts[:, :1], pts[:, 1:], cv2.INTER_LINEAR)[:, 0])
            if not accepted(fit, limits):
                continue
            depth = float(cam[0, 2])
            focal = float(np.hypot(K[0, 0] * normal[0], K[1, 1] * normal[1]))
            across = np.cross(R[:, rod.axis], cam[0] / np.linalg.norm(cam[0]))  # across the silhouette
            local = R.T @ across
            mesh_extent = rod.extent(local, t) * track.scale
            diameter = fit['width'] * depth / focal
            phi = float(np.degrees(np.arctan2(local[rod.others[1]], local[rod.others[0]]))) % 180.
            rows.append(dict(frame=int(track.frame_ids[i]), index=i, t=round(float(t), 3), tilt=round(chosen[i], 1),
                             u=round(float(x), 2), v=round(float(y), 2), normal=[round(float(c), 4) for c in normal],
                             width_px=round(fit['width'], 3), centre_px=round(fit['centre'], 3),
                             blur_px=round(fit['blur'], 3), contrast=round(fit['contrast'], 1),
                             cross_contrast=round(fit['cross_contrast'], 1), depth=round(depth, 5),
                             diameter=diameter, diameter_ratio=diameter / (rod.length * track.scale),
                             mesh_width_px=mesh_extent * focal / depth, ratio=diameter / mesh_extent,
                             phi_deg=round(phi, 2)))
    return rows


def summary(rows, seed=0):
    """Median diameter ratio with a frame-bootstrap interval (samples in one frame are correlated)."""
    if not rows:
        return dict(samples=0)
    by_frame = {}
    for r in rows:
        by_frame.setdefault((r.get('session'), r['frame']), []).append(r)
    frames = list(by_frame)
    stat = lambda rs: (np.median([r['diameter_ratio'] for r in rs]), np.median([r['ratio'] for r in rs]))
    rng = np.random.default_rng(seed)
    boot = np.array([stat([r for j in rng.integers(len(frames), size=len(frames)) for r in by_frame[frames[j]]])
                     for _ in range(400)])
    d, m = stat(rows)
    return dict(samples=len(rows), frames=len(frames), diameter_ratio=float(d),
                diameter_ratio_90=[float(x) for x in np.percentile(boot[:, 0], [5, 95])],
                mesh_to_observed=float(1 / m), observed_width_px=float(np.median([r['width_px'] for r in rows])),
                mesh_width_px=float(np.median([r['mesh_width_px'] for r in rows])),
                blur_px=float(np.median([r['blur_px'] for r in rows])))


def fit_section(points, min_spread_deg=30.):
    """Elliptic rod section from widths seen at several angles around the rod.

    points: [(phi_deg, width)] with phi the direction across the silhouette, measured
    from the first other canonical axis towards the second, and width in any unit
    (e.g. diameter / object length). Width at phi of an ellipse with half-axes A, B is
    2 sqrt((A cos phi)^2 + (B sin phi)^2). An axis counts as observed only when some
    view looks across it within min_spread_deg; otherwise it is reported unobserved.
    """
    phi = np.radians(np.array([p for p, _ in points], float))
    width = np.array([w for _, w in points], float)
    if len(width) < 3:
        return dict(observed=[False, False], points=len(width))
    model = lambda ab: 2 * np.sqrt((ab[0] * np.cos(phi)) ** 2 + (ab[1] * np.sin(phi)) ** 2) - width
    start = np.full(2, np.median(width) / 2)
    r = least_squares(model, start, loss='soft_l1', f_scale=.05 * np.median(width), bounds=([1e-9] * 2, [np.inf] * 2))
    deg = np.degrees(phi) % 180
    near = lambda centre: bool(np.any(np.minimum(np.abs(deg - centre), 180 - np.abs(deg - centre)) <= min_spread_deg))
    return dict(half_axes=[float(x) for x in r.x], diameters=[float(2 * x) for x in r.x], observed=[near(0.), near(90.)],
                rms=float(np.sqrt(np.mean(r.fun ** 2))), points=int(len(width)),
                phi_range_deg=[float(deg.min()), float(deg.max())])
