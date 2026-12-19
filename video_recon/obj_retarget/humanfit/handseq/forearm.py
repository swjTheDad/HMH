"""Visible forearm evidence, with body-only geometry kept as a conditional prior.

Pixels use the observation camera. Positions and bone lengths use scene units.
Image compatibility does not certify depth or anatomical identity. A detector's
score alone is never visibility: the person silhouette must support the point or
line outside the object's visible mask. Short or ambiguous evidence abstains.
"""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_dilation


@dataclass(frozen=True)
class Config:
    score_min: float = .5
    pixel_floor: float = 2.
    person_diagonal_share: float = .015
    boundary_px: int = 1
    line_samples: int = 64
    min_line_tolerances: float = 2.
    bone_uncertainty_share: float = .05


def project(points, K):
    q = np.einsum('...ij,...j->...i', K, points)
    return np.divide(q[..., :2], q[..., 2:3], out=np.full_like(q[..., :2], np.nan),
                     where=q[..., 2:3] > 0)


def _inside(mask, points):
    points = np.asarray(points)
    finite = np.isfinite(points).all(-1)
    xy = np.where(finite[..., None], points, -1).round().astype(int)
    inside = finite & (xy[..., 0] >= 0) & (xy[..., 1] >= 0) & (xy[..., 0] < mask.shape[1]) & (xy[..., 1] < mask.shape[0])
    out = np.zeros(points.shape[:-1], bool)
    out[inside] = mask[xy[..., 1][inside], xy[..., 0][inside]]
    return out


def observe(keypoints, scores, people, object_mask, side, *, config=Config()):
    """Read-only COCO-17 observations, independent of the candidate being tested.

    Two visible endpoints define a detector line. With a hidden wrist, fit the
    visible silhouette's cross-section centres near the elbow; the detector only
    proposes the search direction. Broad torso sections and short prefixes are
    rejected. The output records the source and extrapolation angle uncertainty.
    Occlusion here means unsupported by the supplied visible masks, not a proof
    that the hand is physically behind the object.
    """
    if side not in ('left', 'right'):
        raise ValueError('side must be left or right')
    kp, scores = np.asarray(keypoints, float), np.asarray(scores, float)
    people, object_mask = np.asarray(people, bool), np.asarray(object_mask, bool)
    n = len(kp)
    if kp.shape != (n, 17, 2) or scores.shape != (n, 17) or people.shape != object_mask.shape or people.shape[0] != n:
        raise ValueError('incompatible keypoints, scores and visible masks')
    el, wr, other_el, other_wr = (7, 9, 8, 10) if side == 'left' else (8, 10, 7, 9)
    out = dict(elbow_uv=kp[:, el].copy(), wrist_uv=kp[:, wr].copy(),
               elbow_score=scores[:, el].copy(), wrist_score=scores[:, wr].copy(),
               elbow_visible=np.zeros(n, bool), wrist_visible=np.zeros(n, bool),
               identity_ambiguous=np.zeros(n, bool), wrist_ambiguous=np.zeros(n, bool), line_visible=np.zeros(n, bool),
               line_start=np.full((n, 2), np.nan), line_end=np.full((n, 2), np.nan),
               line_source=np.full(n, 'none', dtype='U24'), tolerance_px=np.full(n, np.nan),
               angle_uncertainty_rad=np.full(n, np.nan), visible_fraction=np.zeros(n))
    for f in range(n):
        xx = np.flatnonzero(people[f].any(axis=0))
        if not len(xx):
            continue
        yy = np.flatnonzero(people[f].any(axis=1))
        tol = max(config.pixel_floor, config.person_diagonal_share * np.hypot(np.ptp(xx), np.ptp(yy)))
        out['tolerance_px'][f] = tol
        occluder = binary_dilation(object_mask[f], iterations=config.boundary_px) if config.boundary_px else object_mask[f]
        visible = people[f] & ~occluder
        e, w = kp[f, el], kp[f, wr]
        # A person mask cannot distinguish one arm from an arm covering it. Where
        # the other detected forearm overlaps, abstain instead of borrowing its
        # silhouette or endpoint as evidence for this arm.
        oe, ow = kp[f, other_el], kp[f, other_wr]
        od = ow - oe
        if min(scores[f, other_el], scores[f, other_wr]) >= config.score_min and np.isfinite(od).all() and od @ od > 0:
            # Only pixels inside the segment's expanded bounding box can overlap.
            extent = np.array(visible.shape[::-1])
            x0, y0 = np.floor(np.clip(np.minimum(oe, ow) - 2 * tol, 0, extent)).astype(int)
            x1, y1 = np.ceil(np.clip(np.maximum(oe, ow) + 2 * tol + 1, 0, extent)).astype(int)
            if x1 > x0 and y1 > y0:
                y, x = np.ogrid[y0:y1, x0:x1]
                dx, dy = x - oe[0], y - oe[1]
                ot = np.clip((dx * od[0] + dy * od[1]) / (od @ od), 0, 1)
                overlap = (dx - ot * od[0]) ** 2 + (dy - ot * od[1]) ** 2 <= (2 * tol) ** 2
                out['wrist_ambiguous'][f] = bool(_inside(overlap, np.rint(w[None]) - [x0, y0])[0])
                visible[y0:y1, x0:x1] &= ~overlap
        ev, wv = _inside(visible, np.stack([e, w])) & (scores[f, [el, wr]] >= config.score_min)
        ambiguous = (np.linalg.norm(e - kp[f, other_el]) < tol and np.linalg.norm(w - kp[f, other_wr]) < tol
                     and min(scores[f, other_el], scores[f, other_wr]) >= config.score_min)
        out['identity_ambiguous'][f] = ambiguous
        out['elbow_visible'][f], out['wrist_visible'][f] = ev and not ambiguous, wv and not ambiguous
        length = np.linalg.norm(w - e)
        if ambiguous or not ev or not np.isfinite(length) or length < config.min_line_tolerances * tol:
            continue
        axis = (w - e) / length
        ts = np.linspace(0, 1, config.line_samples)
        pts = e + ts[:, None] * (w - e)
        support = _inside(visible, pts)
        out['visible_fraction'][f] = support.mean()
        if wv and support[1:-1].mean() >= .8:
            a, b, source = e, w, 'visible_keypoints'
        else:
            # Follow only the contiguous exposed prefix. Never bridge an occluder.
            stop = next((i for i, yes in enumerate(support) if not yes), len(support))
            normal = np.array([-axis[1], axis[0]])
            offsets = np.linspace(-.4 * length, .4 * length, 81)
            centres = []
            for pt in pts[1:stop]:
                hit = _inside(visible, pt + offsets[:, None] * normal)
                edges = np.flatnonzero(np.diff(np.r_[False, hit, False]))
                runs = [(a, b) for a, b in zip(edges[::2], edges[1::2]) if a <= 40 < b]
                if len(runs) != 1:
                    break
                lo, hi = runs[0]
                if lo == 0 or hi == len(offsets) or offsets[hi - 1] - offsets[lo] > .5 * length:
                    break
                centres.append(pt + (offsets[lo] + offsets[hi - 1]) / 2 * normal)
            if len(centres) < 3:
                continue
            centres = np.asarray(centres)
            centre = centres.mean(0)
            _, _, axes = np.linalg.svd(centres - centre, full_matrices=False)
            direction = axes[0] * (1 if axes[0] @ axis >= 0 else -1)
            t = (centres - centre) @ direction
            residual = np.linalg.norm(centres - centre - t[:, None] * direction, axis=1)
            if np.ptp(t) < config.min_line_tolerances * tol or residual.max() > tol or direction @ axis < .7:
                continue
            a, b, source = centre + t.min() * direction, centre + t.max() * direction, 'visible_mask_prefix'
        out['line_visible'][f] = True
        out['line_start'][f], out['line_end'][f], out['line_source'][f] = a, b, source
        out['angle_uncertainty_rad'][f] = np.arctan2(2 * tol, np.linalg.norm(b - a))
    return out


class WristProjection:
    """Soft image constraint on the wrist. Build once and share it across all candidates."""

    def __init__(self, observed, device):
        import torch

        def tensor(values):
            return torch.as_tensor(values, dtype=torch.float32, device=device)

        points = np.flatnonzero(observed['wrist_visible'])
        lines = np.flatnonzero(observed['line_visible'] & ~observed['wrist_visible'])
        self.points = torch.as_tensor(points, device=device)
        self.wrist = tensor(observed['wrist_uv'][points])
        self.radius = tensor(observed['tolerance_px'][points])
        self.lines = torch.as_tensor(lines, device=device)
        self.start = tensor(observed['line_start'][lines])
        segment = tensor(observed['line_end'][lines]) - self.start
        self.length = segment.norm(dim=1)
        self.direction = segment / self.length[:, None]
        self.width = tensor(observed['tolerance_px'][lines])
        self.slope = tensor(np.tan(observed['angle_uncertainty_rad'][lines]))

    def loss(self, uv):
        """Pixel error outside the visible wrist disk or the exposed forearm's widening corridor."""
        import torch

        excess = uv[:, 0] * 0
        if self.points.numel():
            distance = (uv[self.points] - self.wrist).norm(dim=1)
            excess = excess.index_copy(0, self.points, (distance / self.radius - 1).clamp_min(0))
        if self.lines.numel():
            delta = uv[self.lines] - self.start
            along = (delta * self.direction).sum(dim=1)
            cross = (delta[:, 0] * self.direction[:, 1] - delta[:, 1] * self.direction[:, 0]).abs()
            allowance = self.width + (along - self.length).clamp_min(0) * self.slope
            outside = torch.maximum(cross - allowance, self.length - self.width - along).clamp_min(0)
            excess = excess.index_copy(0, self.lines, outside / self.width)
        return torch.nn.functional.smooth_l1_loss(excess, torch.zeros_like(excess), reduction='none')


def ray_shell_intervals(ray, center, inner, outer):
    """Exact positive camera-z intervals inside a sphere shell, at most two.

    ray has z=1; the shell centre and radii are conditional body estimates.
    The two branches must stay separate: their intervening hole is unreachable.
    """
    ray, center = np.asarray(ray, float), np.asarray(center, float)
    if not np.isfinite(np.r_[ray, center, inner, outer]).all() or inner < 0 or outer < inner or not np.isclose(ray[2], 1):
        raise ValueError('finite z-normalized ray and ordered nonnegative radii required')
    a, b = ray @ ray, ray @ center
    def roots(radius):
        d = b * b - a * (center @ center - radius * radius)
        if d < 0:
            return None
        return (b - np.sqrt(d)) / a, (b + np.sqrt(d)) / a
    outside = roots(outer)
    if outside is None or outside[1] <= 0:
        return []
    lo, hi = max(0., outside[0]), outside[1]
    inside = roots(inner) if inner > 0 else None
    if inside is None or inside[1] <= lo or inside[0] >= hi:
        return [(lo, hi)]
    return [(a, b) for a, b in [(lo, min(hi, inside[0])), (max(lo, inside[1]), hi)] if b >= a]


def evaluate(observed, position, rotation, object_pose, K, *, shoulder=None, elbow=None,
             upper=None, lower=None, wrist_axes=None, wrist_limits=None, scale_s=1.,
             valid=None, config=Config()):
    """Image status plus a separately labelled body-conditioned reach/bend status.

    No visible point or line -> unknown, even when the 3D prior disagrees.
    The allowed region is the pixel corridor (or visible wrist disk), intersected
    with the returned shoulder-shell intervals on each tested camera ray. Sampling
    other rays through that corridor builds a volume; no unique hidden depth is
    claimed. Hand orientation checks only flexion/deviation, never forearm twist.
    """
    p, R, P, K = map(lambda x: np.asarray(x, float), (position, rotation, object_pose, K))
    n = len(p)
    K = np.broadcast_to(K, (n, 3, 3))
    if p.shape != (n, 3) or R.shape != (n, 3, 3) or P.shape not in ((n, 3, 4), (n, 4, 4)) or not np.isfinite(scale_s) or scale_s <= 0:
        raise ValueError('invalid state shape or scene scale')
    camera = np.einsum('nij,nj->ni', P[:, :3, :3], p) + P[:, :3, 3]
    Rc = P[:, :3, :3] @ R
    uv = project(camera, K)
    usable = np.isfinite(camera).all(1) & np.isfinite(Rc).all((1, 2)) & (camera[:, 2] > 0)
    if valid is not None:
        usable &= np.asarray(valid, bool)
    out = dict(wrist_camera=camera, wrist_uv=uv, wrist_point_px=np.linalg.norm(uv - observed['wrist_uv'], axis=1),
               line_px=np.full(n, np.nan), line_along_px=np.full(n, np.nan), line_allowance_px=np.full(n, np.nan),
               image_conflict=np.zeros(n, bool), status=np.full(n, 'unknown', dtype='U12'),
               point_conflict=np.zeros(n, bool), line_conflict=np.zeros(n, bool),
               proximal_conflict=np.zeros(n, bool), observation_available=np.zeros(n, bool),
               prior_status=np.full(n, 'unknown', dtype='U12'), reach_excess_mm=np.full(n, np.nan),
               forearm_length_error_mm=np.full(n, np.nan), wrist_bend_deg=np.full((n, 2), np.nan),
               wrist_direction_singular=np.zeros(n, bool),
               wrist_excess_deg=np.full((n, 2), np.nan), depth_intervals=np.full((n, 2, 2), np.nan),
               ray_camera=np.full((n, 3), np.nan))
    for f in range(n):
        if not usable[f]:
            continue
        seen = observed['wrist_visible'][f] or observed['line_visible'][f]
        out['observation_available'][f] = seen
        tol = observed['tolerance_px'][f]
        conflict = observed['wrist_visible'][f] and out['wrist_point_px'][f] > tol
        out['point_conflict'][f] = conflict
        if observed['line_visible'][f]:
            a, b = observed['line_start'][f], observed['line_end'][f]
            length = np.linalg.norm(b - a); direction = (b - a) / length
            along = (uv[f] - a) @ direction
            distance = abs(np.cross(direction, uv[f] - a))
            allowance = tol + max(0., along - length) * np.tan(observed['angle_uncertainty_rad'][f])
            out['line_px'][f], out['line_along_px'][f], out['line_allowance_px'][f] = distance, along, allowance
            out['line_conflict'][f], out['proximal_conflict'][f] = distance > allowance, along < length - tol
            conflict |= out['line_conflict'][f] or out['proximal_conflict'][f]
        out['image_conflict'][f] = conflict
        out['status'][f] = 'conflict' if conflict else ('compatible' if seen else 'unknown')
        ray = camera[f] / camera[f, 2]
        out['ray_camera'][f] = ray
        prior_checks = []
        if shoulder is not None and upper is not None and lower is not None:
            sh = np.asarray(shoulder)[f]
            u, l = float(np.broadcast_to(upper, (n,))[f]), float(np.broadcast_to(lower, (n,))[f])
            if np.isfinite(sh).all() and np.isfinite([u, l]).all() and min(u, l) > 0:
                slack = config.bone_uncertainty_share * (u + l)
                lo, hi = max(0., abs(u - l) - slack), u + l + slack
                intervals = ray_shell_intervals(ray, sh, lo, hi)
                if intervals:
                    out['depth_intervals'][f, :len(intervals)] = intervals
                d = np.linalg.norm(camera[f] - sh)
                excess = max(lo - d, d - hi, 0.)
                out['reach_excess_mm'][f] = excess / scale_s * 1000
                prior_checks.append(excess > 0)
        if elbow is not None:
            direction = camera[f] - np.asarray(elbow)[f]
            length = np.linalg.norm(direction)
            if lower is not None:
                out['forearm_length_error_mm'][f] = abs(length - np.broadcast_to(lower, (n,))[f]) / scale_s * 1000
            if wrist_axes is not None and wrist_limits is not None and np.isfinite(direction).all() and length > 0:
                x, y, z = np.asarray(wrist_axes) @ (Rc[f].T @ (direction / length))
                if x * x + y * y < 1e-12 and z < 0:
                    out['wrist_direction_singular'][f] = True
                    # Antiparallel has no unique swing axis. No axis decomposition
                    # is reported, but every swing exceeds the allowed bend disk.
                    bound = np.linalg.norm(np.max(np.abs(np.asarray(wrist_limits)[:2]), axis=1))
                    prior_checks.append(bool(np.pi > bound))
                    out['prior_status'][f] = 'conflict' if any(prior_checks) else 'unknown'
                    continue
                lateral = np.sqrt(x * x + y * y + 1e-12)
                angle = np.arctan2(lateral, z)
                bend = np.array([angle * y / lateral, -angle * x / lateral])
                limits = np.asarray(wrist_limits)[:2]
                excess = np.maximum(bend - limits[:, 1], 0) + np.maximum(limits[:, 0] - bend, 0)
                out['wrist_bend_deg'][f], out['wrist_excess_deg'][f] = np.degrees(bend), np.degrees(excess)
                prior_checks.append(bool((excess > 0).any()))
        if prior_checks:
            out['prior_status'][f] = 'conflict' if any(prior_checks) else 'compatible'
    return out
