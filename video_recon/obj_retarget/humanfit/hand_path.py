"""Conservative bone/surface tests for a declared piecewise linear joint path.

Every bone sweeps a bilinear patch between adjacent object-frame joint samples.
The signed distance is 1-Lipschitz: a patch is clear only when its centre's
distance minus a bound on the entire patch clears the bone tolerance. Unresolved
cells abstain; sparse time samples are never a continuous-motion certificate.
"""
import numpy as np

from .body import DIGITS, digit_joint


def bone_path(joints, geometry, scale_s, frame_ids=None, valid=None, *, bone_mm=1., max_depth=18):
    """Return located failures and unresolved cells without changing any pose.

    A pass certifies the *linear object-frame joint interpolation* only. Callers
    using another interpolation must supply its samples and preserve this scope.
    Bone thickness is assessed separately by the skin/flesh checks.
    """
    j = np.asarray(joints, float)
    n = len(j)
    ids = np.arange(n) if frame_ids is None else np.asarray(frame_ids)
    good = np.ones(n, bool) if valid is None else np.asarray(valid, bool)
    if j.shape != (n, 21, 3) or ids.shape != (n,) or good.shape != (n,):
        raise ValueError('bone path needs [frames,21,3] joints and matching ids/validity')
    if not np.isfinite(scale_s) or scale_s <= 0 or bone_mm < 0 or max_depth < 0:
        raise ValueError('invalid bone path scale, tolerance or subdivision budget')
    good &= np.isfinite(j).all((1, 2))
    chains = [[0] + [1 + digit_joint(d, k) for k in range(3)] + [16 + i] for i, d in enumerate(DIGITS)]
    pairs = np.array([(a, b) for c in chains for a, b in zip(c[:-1], c[1:])])
    # Include static bones, including an isolated valid frame and the final frame.
    edges = [(f, f) for f in range(n) if good[f]]
    edges += [(f, f + 1) for f in range(n - 1) if good[f] and good[f + 1] and ids[f + 1] == ids[f] + 1]
    status = np.where(good, 'pass', 'unknown').astype('U8')
    gaps = [(int(ids[f]), int(ids[f + 1])) for f in range(n - 1)
            if not (good[f] and good[f + 1] and ids[f + 1] == ids[f] + 1)]
    for f in range(n - 1):
        if not (good[f] and good[f + 1] and ids[f + 1] == ids[f] + 1):
            status[f:f + 2] = 'unknown'
    if not edges:
        return dict(status=status, failures=[], unresolved=[], gaps=gaps,
                    interpolation='linear_joint_object', certified=False)
    f0 = np.repeat([e[0] for e in edges], len(pairs))
    f1 = np.repeat([e[1] for e in edges], len(pairs))
    bones = np.tile(np.arange(len(pairs)), len(edges))
    p = pairs[bones]
    corners = np.stack([j[f0, p[:, 0]], j[f0, p[:, 1]], j[f1, p[:, 0]], j[f1, p[:, 1]]], 1)
    lo = np.zeros((len(corners), 2))
    hi = np.ones_like(lo)
    failures, unresolved, failed = [], [], set()
    tolerance = bone_mm * scale_s / 1000
    for depth in range(max_depth + 1):
        if not len(corners):
            break
        centre = corners.mean(1)
        radius = np.linalg.norm(corners - centre[:, None], axis=-1).max(1)
        distance = geometry.distance(centre)
        collision = np.isfinite(distance) & (distance < -tolerance)
        clear = np.isfinite(distance) & (distance - radius >= -tolerance)
        for k in np.flatnonzero(collision):
            key = (int(f0[k]), int(f1[k]), int(bones[k]))
            if key in failed:
                continue
            failed.add(key)
            status[[f0[k], f1[k]]] = 'fail'
            failures.append(dict(frames=[int(ids[f0[k]]), int(ids[f1[k]])],
                                 part=DIGITS[bones[k] // 4], bone=int(bones[k] % 4),
                                 time_fraction=float((lo[k, 1] + hi[k, 1]) / 2),
                                 bone_fraction=float((lo[k, 0] + hi[k, 0]) / 2),
                                 depth_mm=float(-distance[k] / scale_s * 1000), point=centre[k].tolist()))
        pending = ~(collision | clear)
        pending &= np.array([(int(a), int(b), int(c)) not in failed for a, b, c in zip(f0, f1, bones)])
        if depth == max_depth:
            for k in np.flatnonzero(pending):
                for f in (f0[k], f1[k]):
                    if status[f] != 'fail':
                        status[f] = 'unknown'
                unresolved.append(dict(frames=[int(ids[f0[k]]), int(ids[f1[k]])],
                                       part=DIGITS[bones[k] // 4], bone=int(bones[k] % 4),
                                       reason='subdivision budget', bound_mm=float(radius[k] / scale_s * 1000)))
            break
        corners, lo, hi, f0, f1, bones = [a[pending] for a in (corners, lo, hi, f0, f1, bones)]
        if not len(corners):
            break
        # Bisect the larger geometric dimension; each child remains bilinear.
        spatial = np.maximum(np.linalg.norm(corners[:, 1] - corners[:, 0], axis=-1),
                             np.linalg.norm(corners[:, 3] - corners[:, 2], axis=-1))
        temporal = np.maximum(np.linalg.norm(corners[:, 2] - corners[:, 0], axis=-1),
                              np.linalg.norm(corners[:, 3] - corners[:, 1], axis=-1))
        along = spatial >= temporal
        left, right = corners.copy(), corners.copy()
        ab, cd = (corners[:, 0] + corners[:, 1]) / 2, (corners[:, 2] + corners[:, 3]) / 2
        ac, bd = (corners[:, 0] + corners[:, 2]) / 2, (corners[:, 1] + corners[:, 3]) / 2
        left[along, 1], left[along, 3] = ab[along], cd[along]
        right[along, 0], right[along, 2] = ab[along], cd[along]
        left[~along, 2], left[~along, 3] = ac[~along], bd[~along]
        right[~along, 0], right[~along, 1] = ac[~along], bd[~along]
        middle = (lo + hi) / 2
        hi_left, lo_right = hi.copy(), lo.copy()
        axis = np.where(along, 0, 1)
        hi_left[np.arange(len(lo)), axis] = middle[np.arange(len(lo)), axis]
        lo_right[np.arange(len(lo)), axis] = middle[np.arange(len(lo)), axis]
        corners = np.concatenate([left, right])
        lo, hi = np.concatenate([lo, lo_right]), np.concatenate([hi_left, hi])
        f0, f1, bones = [np.tile(a, 2) for a in (f0, f1, bones)]
    return dict(status=status, failures=failures, unresolved=unresolved, gaps=gaps,
                interpolation='linear_joint_object', certified=bool(np.all(status == 'pass')))


def articulated_path(playback, geometry, scale_s, frame_ids=None, valid=None, *, bone_mm=1., max_depth=22):
    """Certify bone segments on a declared nonlinear playback using speed bounds.

    ``playback.at(edge_indices, fractions)`` gives [queries,21,3] object joints;
    ``playback.speed[edge,joint]`` bounds speed per unit fraction on the entire
    edge. Distance queries are exact. A sampling grid alone is never a proof.
    """
    n = playback.n
    ids = np.arange(n) if frame_ids is None else np.asarray(frame_ids)
    good = np.ones(n, bool) if valid is None else np.array(valid, bool, copy=True)
    speed = np.asarray(playback.speed, float)
    if ids.shape != (n,) or good.shape != (n,) or speed.shape != (max(n - 1, 0), 21):
        raise ValueError('playback needs matching frame ids, validity and endpoint speed bounds')
    if not np.isfinite(scale_s) or scale_s <= 0 or bone_mm < 0 or max_depth < 0 or np.any(speed < 0):
        raise ValueError('invalid articulated path scale, tolerance, speeds or subdivision budget')
    static = playback.at(np.arange(n), np.zeros(n))
    if static.shape != (n, 21, 3):
        raise ValueError('playback must return [queries,21,3] object joints')
    good &= np.isfinite(static).all((1, 2))
    status = np.where(good, 'pass', 'unknown').astype('U8')
    gaps = []
    edges = [(f, f) for f in range(n) if good[f]]
    for f in range(n - 1):
        if good[f] and good[f + 1] and ids[f + 1] == ids[f] + 1 and np.isfinite(speed[f]).all():
            edges.append((f, f + 1))
        else:
            gaps.append((int(ids[f]), int(ids[f + 1])))
            status[f:f + 2] = 'unknown'
    chains = [[0] + [1 + digit_joint(d, k) for k in range(3)] + [16 + i] for i, d in enumerate(DIGITS)]
    pairs = np.array([(a, b) for c in chains for a, b in zip(c[:-1], c[1:])])
    f0, f1 = (np.repeat([e[k] for e in edges], len(pairs)) for k in (0, 1))
    bones = np.tile(np.arange(len(pairs)), len(edges))
    lo = np.zeros((len(bones), 2)); hi = np.ones_like(lo)
    hi[f0 == f1, 1] = 0
    failures, unresolved, failed = [], [], set()
    tolerance = bone_mm * scale_s / 1000
    for depth in range(max_depth + 1):
        if not len(bones):
            break
        middle = (lo + hi) / 2
        joints = playback.at(f0, middle[:, 1])
        a, b = pairs[bones].T
        row = np.arange(len(bones))
        ends = joints[row, a], joints[row, b]
        centre = ends[0] + middle[:, :1] * (ends[1] - ends[0])
        spatial = np.linalg.norm(ends[1] - ends[0], axis=-1) * (hi[:, 0] - lo[:, 0]) / 2
        velocity = np.zeros(len(bones))
        moving = f0 != f1
        velocity[moving] = np.maximum(speed[f0[moving], a[moving]], speed[f0[moving], b[moving]])
        temporal = velocity * (hi[:, 1] - lo[:, 1]) / 2
        distance = geometry.distance(centre)
        collision = np.isfinite(distance) & (distance < -tolerance)
        clear = np.isfinite(distance) & (distance - spatial - temporal >= -tolerance)
        for k in np.flatnonzero(collision):
            key = (int(f0[k]), int(f1[k]), int(bones[k]))
            if key in failed:
                continue
            failed.add(key); status[[f0[k], f1[k]]] = 'fail'
            failures.append(dict(frames=[int(ids[f0[k]]), int(ids[f1[k]])], part=DIGITS[bones[k] // 4],
                                 bone=int(bones[k] % 4), time_fraction=float(middle[k, 1]),
                                 bone_fraction=float(middle[k, 0]), depth_mm=float(-distance[k] / scale_s * 1000),
                                 point=centre[k].tolist()))
        pending = ~(collision | clear)
        pending &= np.array([(int(a), int(b), int(c)) not in failed for a, b, c in zip(f0, f1, bones)], bool)
        if depth == max_depth:
            for k in np.flatnonzero(pending):
                for f in (f0[k], f1[k]):
                    if status[f] != 'fail':
                        status[f] = 'unknown'
                unresolved.append(dict(frames=[int(ids[f0[k]]), int(ids[f1[k]])], part=DIGITS[bones[k] // 4],
                                       bone=int(bones[k] % 4), reason='subdivision budget',
                                       bound_mm=float((spatial[k] + temporal[k]) / scale_s * 1000)))
            break
        axis = np.where(spatial[pending] >= temporal[pending], 0, 1)
        lo, hi, f0, f1, bones = [x[pending] for x in (lo, hi, f0, f1, bones)]
        middle = (lo + hi) / 2
        left_hi, right_lo = hi.copy(), lo.copy()
        row = np.arange(len(lo))
        left_hi[row, axis], right_lo[row, axis] = middle[row, axis], middle[row, axis]
        lo, hi = np.concatenate([lo, right_lo]), np.concatenate([left_hi, hi])
        f0, f1, bones = [np.tile(x, 2) for x in (f0, f1, bones)]
    return dict(status=status, failures=failures, unresolved=unresolved, gaps=gaps,
                interpolation=playback.interpolation, certified=bool(np.all(status == 'pass')))


def touching(cells, a, b):
    """The failures or unresolved cells of the edges that touch frames a..b."""
    return [c for c in cells if any(a <= f <= b for f in c['frames'])]


def around(playback, geometry, scale_s, valid, a, b, **kwargs):
    """articulated_path for frames a..b of a whole clip's playback, certifying only the edges from a-2 to b+2: returns
    (that report, its first frame). Each edge's cells are subdivided and decided on their own (the same samples, speed
    bounds and exact distances), so the statuses of frames a-1..b+1, every edge of which lies in the span, and the
    failures and unresolved cells of the edges touching a..b are those of the whole clip's certification."""
    from .hand_playback import window
    first, last = max(0, a - 2), min(playback.n - 1, b + 2)
    return articulated_path(window(playback, first, last), geometry, scale_s, np.arange(first, last + 1),
                            np.asarray(valid, bool)[first:last + 1], **kwargs), first


def changed_path(path, playback, geometry, scale_s, valid, a, b, **kwargs):
    """The whole clip's articulated_path of `playback`, a motion that differs from the one `path` certified on frames
    a..b only: frames a-1..b+1 and the edges touching a..b certified again (around), the rest kept from `path`."""
    part, first = around(playback, geometry, scale_s, valid, a, b, **kwargs)
    status = np.array(path['status'], copy=True)
    lo, hi = max(0, a - 1), min(len(status) - 1, b + 1)
    status[lo:hi + 1] = part['status'][lo - first:hi - first + 1]
    out = dict(path, status=status, certified=bool(np.all(status == 'pass')))
    for key in ('failures', 'unresolved'):
        out[key] = [c for c in path[key] if not any(a <= f <= b for f in c['frames'])] + touching(part[key], a, b)
    return out
