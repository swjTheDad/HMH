"""Find a continuous, reachable limb branch before enforcing trajectory-wide contact constraints."""

from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation, Slerp

from .robot import KEYPOINTS, LIMBS, Robot
from .terms import Targets


def reach_seed(robot: Robot, targets: Targets, knot_seconds: float = 0.10) -> np.ndarray:
    """Continue full-body IK along coarse time knots, retaining prescribed fingers and object poses."""
    stride = max(1, round(targets.fps * knot_seconds))
    changes = np.flatnonzero(np.any(np.diff(np.c_[targets.stance, targets.hand_active], axis=0), axis=1)) + 1
    knots = np.unique(np.r_[0:targets.frames:stride, changes, targets.frames - 1])
    joint_names = list(robot.spec.joints)
    arm_idx = {}
    for side in ("left", "right"):
        arm_idx[side] = {
            k: joint_names.index(f"{side}_{k}_joint")
            for k in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll")
            if f"{side}_{k}_joint" in joint_names
        }
    limb_hand = [
        0 if (a.startswith("left_") and any(t in a or t in b for t in ("shoulder", "elbow", "wrist")))
        else (1 if (a.startswith("right_") and any(t in a or t in b for t in ("shoulder", "elbow", "wrist"))) else -1)
        for a, b in LIMBS
    ]

    def candidates(frame, previous, last, alternative_seeds):
        native = targets.qpos[frame].copy()
        pose = native.copy()
        base = robot.root_qadr
        if previous is not None:
            pose[robot.qadr] = previous[robot.qadr]
            pose[base:base + 7] = previous[base:base + 7]
            pose[base:base + 2] += targets.pelvis_pos[frame, :2] - targets.pelvis_pos[last, :2]
        foot_rot = Rotation.from_euler("z", targets.foot_yaw[frame, :, None]).as_matrix()
        rotations = np.concatenate([foot_rot, targets.wrist_rot[frame]])
        positions = np.concatenate([targets.foot_pos[frame], targets.wrist_pos[frame]])
        slots = list(robot.feet + robot.wrists)
        # Position and rotational residuals in metres, with a lever the length of a palm.
        pos_scale = np.r_[np.where(targets.stance[frame], 1., .65),
                          np.where(targets.hand_active[frame], 1., .28)]
        rot_scale = np.r_[[.15, .15], np.where(targets.hand_active[frame], .22, .04)]
        heading = Rotation.from_euler("z", targets.torso_yaw[frame]).as_matrix()

        def fit(seed_pose):
            cur = seed_pose.copy()
            for _ in range(40):
                sw = robot.sweep(cur[None], jacobians=True, contacts=False)
                pos = sw.pos[0, slots]
                rot = sw.rot[0, slots]
                dp = (positions - pos) * pos_scale[:, None]
                dr = Rotation.from_matrix(rotations @ rot.transpose(0, 2, 1)).as_rotvec() * rot_scale[:, None]
                rows = [(sw.jacp[0, slots] * pos_scale[:, None, None]).reshape(-1, robot.dim),
                        (sw.jacr[0, slots] * rot_scale[:, None, None]).reshape(-1, robot.dim)]
                rhs = [dp.ravel(), dr.ravel()]
                # The elbows and knees pick the human flexion branch; active holding
                # arms relax limb hints so grasp orientation takes priority.
                key, jac = robot.point(sw, robot.keypoint_slot, robot.keypoint_offset)
                for limb, (start, end) in enumerate(LIMBS):
                    h_tag = limb_hand[limb]
                    w_limb = 0.06 if (h_tag >= 0 and targets.hand_active[frame, h_tag]) else 0.18
                    a, b = KEYPOINTS.index(start), KEYPOINTS.index(end)
                    segment = key[0, b] - key[0, a]
                    rows.append(w_limb * (jac[0, b] - jac[0, a]))
                    rhs.append(w_limb * (np.linalg.norm(segment) * targets.limb_dir[frame, limb] - segment))
                pelvis = KEYPOINTS.index("pelvis")
                rows.append(0.24 * jac[0, pelvis, :2])
                rhs.append(0.24 * (targets.pelvis_pos[frame, :2] - key[0, pelvis, :2]))
                rows.append(0.10 * sw.jacr[0, robot.torso])
                rhs.append(0.10 * Rotation.from_matrix(heading @ sw.rot[0, robot.torso].T).as_rotvec())
                contacts = []
                if robot.collision is not None:
                    robot.collision.rows(robot, frame, True, contacts)
                violations = [(required - dist, jac) for _, dist, required, jac, _ in contacts if dist < required]
                if violations:
                    depth, direction = zip(*violations, strict=True)
                    rows.append(4.0 * np.stack(direction))
                    rhs.append(4.0 * np.asarray(depth))
                j = np.concatenate(rows)
                b = np.concatenate(rhs)
                gradient = j.T @ b
                blocked = robot.blocked(cur[None], -gradient[None])[0]
                j[:, blocked] = 0.0
                delta = np.linalg.solve(j.T @ j + 0.0015 * np.eye(robot.dim), j.T @ b)
                scale = max(1.0, np.abs(delta).max() / 0.25)
                cur = robot.integrate(cur[None], (delta / scale)[None])[0]
                if np.abs(delta).max() < 0.001:
                    break
            sw = robot.sweep(cur[None], jacobians=False, contacts=False)
            contacts = []
            if robot.collision is not None:
                robot.collision.rows(robot, frame, False, contacts)
            pen = max((required - dist for _, dist, required, _, _ in contacts), default=0.)
            err = np.linalg.norm(positions - sw.pos[0, slots], axis=-1)
            turn = Rotation.from_matrix(rotations @ sw.rot[0, slots].transpose(0, 2, 1)).magnitude()
            tracking = np.max(np.hypot(pos_scale * err, rot_scale * turn))
            kp_end, _ = robot.point(sw, robot.keypoint_slot, robot.keypoint_offset)
            knee_z = min(
                float(kp_end[0, KEYPOINTS.index("left_knee"), 2]),
                float(kp_end[0, KEYPOINTS.index("right_knee"), 2]),
            )
            knee_floor_pen = max(0.0, 0.14 - knee_z)
            return cur, float(tracking + 3.0 * max(0.0, pen) + 4.0 * knee_floor_pen), err, turn

        best_pose, score, err, turn = fit(pose)
        options = [(best_pose, score)]
        if alternative_seeds and score > 0.025:
            bad_sides = [
                side
                for h, side in enumerate(("left", "right"))
                if targets.hand_active[frame, h]
                and (err[2 + h] > 0.015 or turn[2 + h] > 0.14 or score > 0.04)
                and arm_idx[side]
            ]
            if not bad_sides:
                bad_sides = [s for s in ("left", "right") if arm_idx[s]]
            seed_plan = [
                (best_pose, 0.0, 1.5),
                (best_pose, 0.0, -1.5),
                (best_pose, 1.2, 1.5),
                (best_pose, -1.2, -1.5),
                (native, 0.0, 1.5),
                (native, 1.2, 0.0),
                (native, -1.2, 0.0),
            ]
            best_score = score
            for base_seed, sy, wr in seed_plan:
                if best_score < 0.012:
                    break
                alt = base_seed.copy()
                for side in bad_sides:
                    idx = arm_idx[side]
                    sgn = 1.0 if side == "right" else -1.0
                    if "shoulder_pitch" in idx:
                        alt[robot.qadr[idx["shoulder_pitch"]]] = -0.6
                    if "shoulder_yaw" in idx:
                        alt[robot.qadr[idx["shoulder_yaw"]]] = sgn * sy
                    if "elbow" in idx:
                        alt[robot.qadr[idx["elbow"]]] = 1.0
                    if "wrist_roll" in idx:
                        alt[robot.qadr[idx["wrist_roll"]]] = wr
                cand_pose, cand_score, _, _ = fit(alt)
                options.append((cand_pose, cand_score))
                if cand_score < best_score:
                    best_score = cand_score
            # If still trapped in deep squat/self-collision, try one whole-body pelvis retreat seed
            # (backs pelvis away from the floor object with upright knees, never splitting arms).
            if best_score > 0.06:
                pel_rot = Rotation.from_quat(native[base + 3 : base + 7], scalar_first=True).as_matrix()
                pel_fwd = pel_rot[:, 0]
                for back_m, dz_m in ((0.14, 0.06), (0.20, 0.12)):
                    retreat = native.copy()
                    retreat[base : base + 2] -= back_m * pel_fwd[:2]
                    retreat[base + 2] += dz_m
                    cand_pose, cand_score, _, _ = fit(retreat)
                    options.append((cand_pose, cand_score))
                    if cand_score < best_score:
                        best_score = cand_score
        return options

    def travel(a, b, duration):
        change = abs(a[robot.qadr] - b[robot.qadr])
        excess = np.maximum(change - robot.speed * duration, 0.)
        return .20 * np.max(excess) + .016 * np.linalg.norm(change)

    previous = None
    last = knots[0]
    choices = []
    for frame in knots:
        options = candidates(frame, previous, last, True)
        duration = abs(frame - last) / targets.fps
        selected = min(options, key=lambda item: item[1] + (travel(previous, item[0], duration) if previous is not None else 0.))
        choices.append(options)
        previous, last = selected[0], frame

    # Approach feasibility depends on the upcoming grasp. Reverse continuation
    # propagates its elbow branch into earlier frames. Choose the entire knot
    # path by tracking error and motor travel instead of switching greedily.
    previous = min(choices[-1], key=lambda item: item[1])[0]
    last = knots[-1]
    for i in range(len(knots) - 2, -1, -1):
        rev_options = candidates(knots[i], previous, last, True)
        duration = abs(last - knots[i]) / targets.fps
        selected = min(rev_options, key=lambda item: item[1] + travel(previous, item[0], duration))
        choices[i].extend(rev_options)
        previous, last = selected[0], knots[i]
    costs = np.array([score for _, score in choices[0]])
    parents = []
    for i in range(1, len(knots)):
        duration = (knots[i] - knots[i-1]) / targets.fps
        totals = np.array([[costs[k] + travel(prev, pose, duration) + score for pose, score in choices[i]]
                           for k, (prev, _) in enumerate(choices[i-1])])
        parents.append(totals.argmin(axis=0))
        costs = totals.min(axis=0)
    index = int(costs.argmin())
    path = [choices[-1][index][0]]
    for i in range(len(parents) - 1, -1, -1):
        index = parents[i][index]
        path.append(choices[i][index][0])
    poses = np.stack(path[::-1])
    out = targets.qpos.copy()
    if len(knots) == 1:
        return poses
    frames = np.arange(targets.frames)
    base = robot.root_qadr
    qadr = np.r_[base:base + 3, robot.qadr]
    out[:, qadr] = PchipInterpolator(knots, poses[:, qadr], axis=0)(frames)
    quat = slice(base + 3, base + 7)
    out[:, quat] = Slerp(knots, Rotation.from_quat(poses[:, quat], scalar_first=True))(frames).as_quat(scalar_first=True)
    return out
