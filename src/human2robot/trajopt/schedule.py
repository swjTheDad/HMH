"""Support schedule clean-up: which foot-ground contacts are steps, and how high a swing must clear.

The source labels come from a monocular human reconstruction, whose foot placement is uncertain by a
few centimetres. A "swing" that lands where it started is reconstruction noise, not a step, and a
flat-footed robot should keep that foot planted. A real swing has to leave the floor before it
travels, otherwise the foot drags.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter
from scipy.spatial.transform import Rotation, Slerp


def intervals(mask: np.ndarray) -> list[tuple[int, int]]:
    """Half-open ``(first, last)`` runs of true values."""
    changes = np.diff(np.r_[False, np.asarray(mask, dtype=bool), False].astype(int))
    return list(zip(np.flatnonzero(changes == 1).tolist(), np.flatnonzero(changes == -1).tolist()))


def complete_grounded_stance(stance, positions, yaw, fps):
    """Plan stance across missing human support using foot travel, height and adjacent contacts."""
    stance = np.asarray(stance, dtype=bool).copy()
    pos, angles = positions.copy(), yaw.copy()
    missing = ~stance.any(axis=1)
    gaps = intervals(missing)
    if not gaps:
        return stance, pos, angles, ()
    # Changing support costs one lateral transfer. Both terms in the per-frame
    # objective are distances, with the pendulum time setting the height scale.
    width = max(float(np.median(np.linalg.norm(pos[:, 1, :2] - pos[:, 0, :2], axis=1))), .01)
    travel = np.linalg.norm(np.diff(pos, axis=0, prepend=pos[:1]), axis=-1)
    height = pos[:, :, 2] - np.min(pos[:, :, 2], axis=1, keepdims=True)
    cost = travel + height / (fps * np.sqrt(width / 9.81))
    switch = width * (1 - np.eye(2))
    for a, b in gaps:
        score = cost[a].copy()
        if a:
            score += width * ~stance[a - 1]
        parents = []
        for t in range(a + 1, b):
            options = score[:, None] + switch
            parents.append(options.argmin(axis=0))
            score = options.min(axis=0) + cost[t]
        if b < len(stance):
            score += width * ~stance[b]
        foot = int(score.argmin())
        stance[b - 1, foot] = True
        for t in range(b - 2, a - 1, -1):
            previous = int(parents[t - a][foot])
            stance[t, previous] = True
            if previous != foot:
                stance[t + 1, previous] = True
            foot = previous
    for foot in range(2):
        for a, b in intervals(stance[:, foot]):
            segment = np.arange(a, b)
            inferred = segment[missing[segment]]
            if not len(inferred):
                continue
            observed = segment[~missing[segment]]
            anchors = observed if len(observed) else inferred
            pos[inferred, foot, :2] = np.median(pos[anchors, foot, :2], axis=0)
            angles[inferred, foot] = np.median(np.unwrap(angles[anchors, foot]))
    return stance, pos, angles, tuple(gaps)


def merge_small_steps(
    stance: np.ndarray,
    foot_pos: np.ndarray,
    foot_yaw: np.ndarray,
    min_travel_m: float,
    min_yaw_rad: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Turn swings that end within the placement uncertainty of where they began into stance.

    Only swings between two stance phases of the same foot are considered. The merged frames get the
    blend of the two neighbouring footholds as their reference. Returns new arrays.
    """
    stance, foot_pos, foot_yaw = stance.copy(), foot_pos.copy(), foot_yaw.copy()
    frames = len(stance)
    for foot in range(stance.shape[1]):
        changed = True
        while changed:
            changed = False
            runs = intervals(stance[:, foot])
            for (a0, a1), (b0, b1) in zip(runs, runs[1:]):
                before = np.median(foot_pos[a0:a1, foot, :2], axis=0)
                after = np.median(foot_pos[b0:b1, foot, :2], axis=0)
                turn = abs(np.median(foot_yaw[b0:b1, foot]) - np.median(foot_yaw[a0:a1, foot]))
                if np.linalg.norm(after - before) < min_travel_m and turn < min_yaw_rad:
                    u = (np.arange(a1, b0) - a1 + 1.0) / (b0 - a1 + 1.0)
                    foot_pos[a1:b0, foot] = (1 - u)[:, None] * foot_pos[a1 - 1, foot] + u[:, None] * foot_pos[b0, foot]
                    foot_yaw[a1:b0, foot] = (1 - u) * foot_yaw[a1 - 1, foot] + u * foot_yaw[b0, foot]
                    stance[a1:b0, foot] = True
                    changed = True
                    break
    assert len(stance) == frames
    return stance, foot_pos, foot_yaw


def swing_clearance(stance: np.ndarray, apex_m: float) -> np.ndarray:
    """Minimum height of a swinging foot above its stance height: a half-sine arc per swing.

    Swings cut by the clip boundary keep the arc of the part that is observed.
    """
    stance = np.asarray(stance, dtype=bool)
    clearance = np.zeros(stance.shape)
    for foot in range(stance.shape[1]):
        for first, last in intervals(~stance[:, foot]):
            count = last - first
            start = first if first > 0 else first - count  # unobserved take-off: assume a full arc
            end = last if last < len(stance) else last + count
            phase = (np.arange(first, last) - start + 1.0) / (end - start + 1.0)
            clearance[first:last, foot] = apex_m * np.sin(np.pi * phase)
    return clearance


def unattainable_targets(
    position: np.ndarray,
    rotation: np.ndarray,
    fps: float,
    max_acceleration: float,
    max_angular_acceleration: float,
    spread_frames: int,
) -> np.ndarray:
    """Frames at which a pose target moves in a way no hand can: ``(T,)`` bool.

    A per-frame hand solution can switch between two grasps from one frame to the next. Such a jump
    shows up as an acceleration far beyond anything a limb produces. The frames around it are not a
    target but a gap between two targets, and the caller bridges them like a free hand.
    """
    frames = len(position)
    bad = np.zeros(frames, dtype=bool)
    if frames >= 3:
        linear = np.linalg.norm(position[2:] - 2.0 * position[1:-1] + position[:-2], axis=1) * fps**2
        relative = np.einsum("tji,tjk->tik", rotation[:-1], rotation[1:])
        omega = Rotation.from_matrix(relative).as_rotvec() * fps
        angular = np.linalg.norm(omega[1:] - omega[:-1], axis=1) * fps
        jump = (linear > max_acceleration) | (angular > max_angular_acceleration)
        bad[1:-1] = jump
    if spread_frames > 0 and bad.any():
        index = np.flatnonzero(bad)
        for i in index:
            bad[max(0, i - spread_frames) : i + spread_frames + 1] = True
    return bad


def clean_landmarks(points: np.ndarray, fps: float, uncertainty_m: float = 0.035, *, coherent_root: int | None = None) -> np.ndarray:
    """Reject short outliers against a local median and interpolate in source time.

    Each anatomical landmark is estimated independently. Persistent movement
    survives the median test. Valid neighbours determine the replacement.
    """
    points = np.array(points, dtype=float, copy=True)
    finite = np.isfinite(points).all(axis=-1)
    for joint in np.flatnonzero(~finite.all(axis=0)):
        good = np.flatnonzero(finite[:, joint])
        if not len(good):
            raise ValueError(f"No finite observation for landmark {joint}")
        missing = np.flatnonzero(~finite[:, joint])
        for axis in range(3):
            points[missing, joint, axis] = np.interp(missing, good, points[good, joint, axis])
    width = max(3, int(round(0.24 * fps)) | 1)
    center = median_filter(points, size=(width, 1, 1), mode="nearest")
    error = np.linalg.norm(points - center, axis=-1)
    mad = median_filter(error, size=(width, 1), mode="nearest")
    bad = error > np.maximum(uncertainty_m, 4.5 * mad)
    # Symmetric linear predictions cancel the nominal velocity. This catches
    # short reconstruction jumps during fast walking where an ordinary median
    # has a large residual even on valid neighbouring samples.
    radius = min(len(points) // 2, max(3, round(.16 * fps)))
    ticks = np.arange(len(points))
    if radius >= 2:
        estimates = []
        for span in range(1, radius + 1):
            a, b = np.maximum(ticks - span, 0), np.minimum(ticks + span, len(points)-1)
            weight = ((ticks-a) / np.maximum(b-a, 1))[:, None, None]
            estimates.append((1-weight) * points[a] + weight * points[b])
        estimates = np.stack(estimates)
        predicted = np.median(estimates, axis=0)
        scatter = np.median(np.linalg.norm(estimates-predicted, axis=-1), axis=0)
        bad |= np.linalg.norm(points-predicted, axis=-1) > np.maximum(uncertainty_m, 4.5 * scatter)
    if coherent_root is not None:
        bad |= bad[:, [coherent_root]]
    out = points.copy()
    for joint in np.flatnonzero(bad.any(axis=0)):
        bad_frames = np.flatnonzero(bad[:, joint])
        good = np.flatnonzero(~bad[:, joint])
        if good.size:
            for axis in range(3):
                out[bad_frames, joint, axis] = np.interp(bad_frames, good, points[good, joint, axis])
    return out


def grasp_brackets(holding: np.ndarray, unreliable: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Valid neighbours of each doubtful sample within the same labelled hold."""
    left = np.arange(len(holding))
    right = left.copy()
    for start, end in intervals(holding):
        good = np.flatnonzero(~unreliable[start:end]) + start
        bad = np.flatnonzero(unreliable[start:end]) + start
        if good.size:
            idx = np.searchsorted(good, bad)
            left[bad] = good[np.maximum(idx - 1, 0)]
            right[bad] = good[np.minimum(idx, good.size - 1)]
    alpha = (np.arange(len(left)) - left) / np.maximum(right - left, 1)
    return left, right, np.clip(alpha, 0.0, 1.0)


def carry_grasp(
    position: np.ndarray,
    rotation: np.ndarray,
    object_position: np.ndarray,
    object_rotation: np.ndarray,
    holding: np.ndarray,
    unattainable: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Interpolate the observed grasp in object coordinates across a short tracking failure."""
    left, right, alpha = grasp_brackets(holding, unattainable)
    idx = np.arange(len(left))
    changed = (left != idx) | (right != idx)
    local_pos = np.einsum("tji,tj->ti", object_rotation, position - object_position)
    local_rot = object_rotation.transpose(0, 2, 1) @ rotation
    pos, rot = position.copy(), rotation.copy()
    for t in np.flatnonzero(changed):
        a, b, u = left[t], right[t], alpha[t]
        local = (1.0 - u) * local_pos[a] + u * local_pos[b]
        turn = Rotation.from_matrix(local_rot[[a, b]])
        orient = local_rot[a] if a == b else Slerp([0.0, 1.0], turn)(u).as_matrix()
        pos[t], rot[t] = object_position[t] + object_rotation[t] @ local, object_rotation[t] @ orient
    return pos, rot, np.where(alpha <= 0.5, left, right)


def _smoothstep(u: float) -> float:
    u = float(np.clip(u, 0.0, 1.0))
    return u * u * (3.0 - 2.0 * u)


def _blend_local_pose(
    object_position: np.ndarray,
    object_rotation: np.ndarray,
    p0: np.ndarray,
    r0: np.ndarray,
    p1: np.ndarray,
    r1: np.ndarray,
    t: int,
    u: float,
) -> tuple[np.ndarray, np.ndarray]:
    w = _smoothstep(u)
    turn = _log(r0.T @ r1)
    blended = r0 @ _exp(w * turn)
    pos = object_position[t] + object_rotation[t] @ ((1.0 - w) * p0 + w * p1)
    rot = object_rotation[t] @ blended
    return pos, rot


def blend_grasp_transitions(
    position: np.ndarray,
    rotation: np.ndarray,
    object_position: np.ndarray,
    object_rotation: np.ndarray,
    holding: np.ndarray,
    unreliable: np.ndarray,
    window: int,
    moved: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smoothly bridge every non-holding gap adjacent to an unreliable or carried grasp boundary.

    Handles approach into a grasp, release out of a grasp, short inter-grasp gaps (merging overlapping
    release/approach spans into a single bridge), and clip-boundary leading/trailing tails without
    modifying any holding frame.
    """
    position, rotation = position.copy(), rotation.copy()
    n = len(position)
    replaced = np.zeros(n, dtype=bool)
    if n == 0 or int(window) <= 0:
        return position, rotation, replaced

    holding_b = np.asarray(holding, dtype=bool)
    unrel_b = np.asarray(unreliable, dtype=bool)
    moved_b = np.zeros(n, dtype=bool) if moved is None else np.asarray(moved, dtype=bool)
    w_span = max(2, int(window))

    local_pos = np.einsum("tji,tj->ti", object_rotation, position - object_position)
    local_rot = object_rotation.transpose(0, 2, 1) @ rotation

    for e, s in intervals(~holding_b):
        left_anchor = e - 1 if e > 0 else None
        right_anchor = s if s < n else None
        good = [t for t in range(e, s) if not unrel_b[t]]

        out_span: tuple[int, int | None] | None = None
        if left_anchor is not None and (moved_b[left_anchor] or unrel_b[left_anchor : min(s, e + w_span)].any()):
            end_b = next((t for t in good if t >= left_anchor + w_span), None)
            if end_b is None:
                end_b = right_anchor
            out_span = (left_anchor, end_b)

        in_span: tuple[int | None, int] | None = None
        if right_anchor is not None and (moved_b[right_anchor] or unrel_b[max(e, right_anchor - w_span) : right_anchor + 1].any()):
            start_a = next((t for t in reversed(good) if t <= right_anchor - w_span), None)
            if start_a is None:
                start_a = left_anchor
            in_span = (start_a, right_anchor)

        spans: list[tuple[int | None, int | None]] = []
        if out_span is not None and in_span is not None:
            l0, b0 = out_span
            a1, r1 = in_span
            if a1 is None or b0 is None or a1 < b0:
                spans.append((l0, r1))
            else:
                spans.append(out_span)
                spans.append(in_span)
        elif out_span is not None:
            spans.append(out_span)
        elif in_span is not None:
            spans.append(in_span)

        for a, b in spans:
            if a is not None and b is not None:
                if b - a < 2:
                    continue
                p0, r0 = local_pos[a], local_rot[a]
                p1, r1 = local_pos[b], local_rot[b]
                for t in range(a + 1, b):
                    u = (t - a) / (b - a)
                    position[t], rotation[t] = _blend_local_pose(
                        object_position, object_rotation, p0, r0, p1, r1, t, u
                    )
                    replaced[t] = True
            elif a is not None and b is None:
                # Trailing free tail after final hold with no reliable frame >= a + w_span.
                p0, r0 = local_pos[a], local_rot[a]
                if not good:
                    for t in range(a + 1, s):
                        position[t] = object_position[t] + object_rotation[t] @ p0
                        rotation[t] = object_rotation[t] @ r0
                        replaced[t] = True
                else:
                    tgt = good[-1]
                    p1, r1 = local_pos[tgt], local_rot[tgt]
                    for t in range(a + 1, s):
                        u = min(1.0, (t - a) / float(w_span))
                        position[t], rotation[t] = _blend_local_pose(
                            object_position, object_rotation, p0, r0, p1, r1, t, u
                        )
                        replaced[t] = True
            elif a is None and b is not None:
                # Leading free approach before first hold with no reliable frame <= b - w_span.
                p1, r1 = local_pos[b], local_rot[b]
                if not good:
                    for t in range(e, b):
                        position[t] = object_position[t] + object_rotation[t] @ p1
                        rotation[t] = object_rotation[t] @ r1
                        replaced[t] = True
                else:
                    src = good[0]
                    p0, r0 = local_pos[src], local_rot[src]
                    for t in range(e, b):
                        u = max(0.0, 1.0 - (b - t) / float(w_span))
                        position[t], rotation[t] = _blend_local_pose(
                            object_position, object_rotation, p0, r0, p1, r1, t, u
                        )
                        replaced[t] = True

    return position, rotation, replaced


def blend_into_grasp(
    position: np.ndarray,
    rotation: np.ndarray,
    object_position: np.ndarray,
    object_rotation: np.ndarray,
    holding: np.ndarray,
    unreliable: np.ndarray,
    window: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lead an unreliable approach into the grasp it ends in (backwards-compatible wrapper)."""
    position, rotation = position.copy(), rotation.copy()
    replaced = np.zeros(len(position), dtype=bool)
    previous_end = 0
    for start, end in intervals(holding):
        first = max(previous_end, start - window)
        previous_end = end
        if start - first < 2 or not unreliable[first:start].any():
            continue
        while first > 0 and unreliable[first] and not holding[first - 1]:
            first -= 1
        local_rotation = [object_rotation[t].T @ rotation[t] for t in (first, start)]
        local_position = [object_rotation[t].T @ (position[t] - object_position[t]) for t in (first, start)]
        turn = _log(local_rotation[0].T @ local_rotation[1])
        for t in range(first + 1, start):
            u = (t - first) / (start - first)
            u = u * u * (3.0 - 2.0 * u)
            blended = local_rotation[0] @ _exp(u * turn)
            rotation[t] = object_rotation[t] @ blended
            position[t] = object_position[t] + object_rotation[t] @ ((1.0 - u) * local_position[0] + u * local_position[1])
            replaced[t] = True
    return position, rotation, replaced


def _log(r: np.ndarray) -> np.ndarray:
    """Rotation vector of a rotation matrix."""
    return Rotation.from_matrix(r).as_rotvec()


def _exp(w: np.ndarray) -> np.ndarray:
    """Rotation matrix of a rotation vector (Rodrigues)."""
    angle = np.linalg.norm(w)
    if angle < 1e-12:
        return np.eye(3)
    k = np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]]) / angle
    return np.eye(3) + np.sin(angle) * k + (1.0 - np.cos(angle)) * (k @ k)
