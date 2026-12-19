"""AgiBot A3 adapter of the whole-trajectory solver.

Turns a packaged 50 Hz task and its hand solution into solver targets, runs the solve, repairs
finger-scene contacts, exports the canonical reference and scores it with the gate metrics.
The object and scene are data: nothing here moves them.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, replace
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from human2robot.metrics.gates import check_report, failures
from human2robot.metrics.stage_a import StageAClip, evaluate
from human2robot.retarget.gait.reference import build_reference, smooth
from human2robot.retarget.omni._common import _pelvis_frame, _torso_frame
from human2robot.retarget.omni.interaction import (
    HumanKeypointMap,
    estimate_morphology_scales,
    normalize_human_morphology,
)
from human2robot.retarget.omni.io import load_human_joints
from human2robot.trajopt import collision
from human2robot.trajopt.config import TrajOptConfig
from human2robot.trajopt.initialization import reach_seed
from human2robot.trajopt.robot import KEYPOINTS, LIMBS, Robot, RobotSpec
from human2robot.trajopt.schedule import (
    blend_grasp_transitions,
    carry_grasp,
    clean_landmarks,
    complete_grounded_stance,
    grasp_brackets,
    intervals,
    merge_small_steps,
    swing_clearance,
    unattainable_targets,
)
from human2robot.trajopt.solver import SolveResult, refine_contact_seed, solve
from human2robot.trajopt.terms import Targets
from tasks.shared_trajectory.contact_evidence import grounded_evidence
from tasks.shared_trajectory.support_timeline import resample_support

from .assets import OUTPUT, load_a3_model, save
from .contact_projection import ContactProjection
from .grasp_geometry import grasp_witnesses, project_grasp_surface
from .scene import assemble, build_scene_policy
from .spec import A3_METRIC_SPEC, LEG_JOINTS, SIDES
from .start_pose import append_settle, choose_start, prepend_stand
from .wholebody_retarget.config import WholeBodyRetargetConfig
from .wholebody_retarget.exporter import export_and_validate_reference
from .wholebody_retarget.kinematics import build_wholebody_index_map, project_coupled_hand_trajectories
from .wholebody_retarget.types import WholeBodySolveResult

WAIST_JOINTS = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")
ARM_JOINTS = tuple(
    f"{side}_{joint}_joint"
    for side in SIDES
    for joint in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
)
KEYPOINT_BODIES = {
    "shoulder": "shoulder_pitch_link", "elbow": "elbow_link", "wrist": "wrist_yaw_link",
    "hip": "hip_pitch_link", "knee": "knee_link", "ankle": "ankle_roll_link",
}  # fmt: skip
PREFIX = "robot/"


def robot_spec(model: mujoco.MjModel, manifest: dict) -> RobotSpec:
    """Resolve the A3 description from the scene model and the asset manifest."""
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)

    def origin(body: str) -> np.ndarray:
        return data.xpos[model.body(PREFIX + body).id]

    def local(body: str, world: np.ndarray) -> tuple[float, float, float]:
        b = model.body(PREFIX + body).id
        return tuple(data.xmat[b].reshape(3, 3).T @ (world - data.xpos[b]))

    keypoints = {
        "pelvis": ("pelvis", local("pelvis", np.mean([origin(f"{s}_hip_pitch_link") for s in SIDES], axis=0))),
        "chest": (
            "torso_link",
            local("torso_link", np.mean([origin(f"{s}_shoulder_pitch_link") for s in SIDES], axis=0)),
        ),
    }
    sole_points, sole_radii = [], []
    for side in SIDES:
        for semantic, body in KEYPOINT_BODIES.items():
            keypoints[f"{side}_{semantic}"] = (f"{side}_{body}", (0.0, 0.0, 0.0))
        points = np.asarray(manifest["feet"][side]["points"], dtype=float)
        keypoints[f"{side}_foot"] = (f"{side}_ankle_roll_link", (float(points[:, 0].max()), 0.0, float(points[:, 2].min())))
        sole_points.append(points)
        sole_radii.append(np.asarray(manifest["feet"][side]["radii"], dtype=float))
    joints = WAIST_JOINTS + ARM_JOINTS + LEG_JOINTS
    limits = manifest["joint_limits"]
    return RobotSpec(
        prefix=PREFIX,
        pelvis="pelvis",
        torso="torso_link",
        feet=tuple(f"{s}_ankle_roll_link" for s in SIDES),
        wrists=tuple(f"{s}_wrist_yaw_link" for s in SIDES),
        leg_joints=LEG_JOINTS,
        waist_joints=WAIST_JOINTS,
        arm_joints=ARM_JOINTS,
        keypoints=keypoints,
        sole_points=tuple(sole_points),
        sole_radii=tuple(sole_radii),
        joint_lower={n: float(limits[n]["lower"]) for n in joints},
        joint_upper={n: float(limits[n]["upper"]) for n in joints},
        joint_speed={n: float(limits[n]["velocity"]) for n in joints},
    )


def _yaw(frames: np.ndarray) -> np.ndarray:
    """Closest rotation about world +Z using both horizontal axes (singularity-safe in deep bends)."""
    y = frames[:, 1, 0] - frames[:, 0, 1]
    x = frames[:, 0, 0] + frames[:, 1, 1]
    mag = np.hypot(x, y)
    reliable = mag > 1e-4
    if not reliable.any():
        return np.zeros(len(frames), dtype=float)
    yaw = np.arctan2(y, x)
    if not reliable.all():
        idx = np.arange(len(frames))
        good = idx[reliable]
        u = np.unwrap(yaw[good])
        return np.interp(idx, good, u)
    return np.unwrap(yaw)


def _repair_foot_env_clearance(robot: Robot, targets: Targets) -> None:
    """Universally repair static-furniture sole collisions before IK seeding (zero change when clear).

    - Grounded stance intervals: minimum-norm horizontal XY shift for the whole interval if any
      native sole sphere violates static environment clearance.
    - Bounded swing intervals: shortest-arc minimum-jerk yaw between bounding stance headings if
      noisy human foot yaw sweeps the sole into static furniture, preserving ankle XYZ and timing.
    """
    world = robot.collision
    if world is None:
        return
    m, d = robot.model, robot.data
    env_geoms = np.flatnonzero(
        ~world.robot_geom & ~world.object_geom & ~world.plane_geom & (m.geom_conaffinity != 0)
    )
    if env_geoms.size == 0:
        return
    d.qpos[:] = targets.qpos[0]
    mujoco.mj_forward(m, d)
    saved_xpos = d.geom_xpos.copy()
    sole_ids = [
        np.flatnonzero(
            (m.geom_bodyid == robot.body_ids[robot.feet[h]]) & (m.geom_type == mujoco.mjtGeom.mjGEOM_SPHERE)
        )
        for h in range(2)
    ]
    fromto = np.zeros(6, dtype=float)

    def _sole_margin(h: int, pos: np.ndarray, yaw: float, frame: int) -> tuple[float, list[tuple[int, int, float, float]]]:
        c, s = float(np.cos(yaw)), float(np.sin(yaw))
        R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)
        phase = world.phase[frame]
        worst = 1e9
        violations: list[tuple[int, int, float, float]] = []
        for sg in sole_ids[h]:
            p_world = pos + R @ m.geom_pos[sg]
            d.geom_xpos[sg] = p_world
            for eg in env_geoms:
                req = world.required_distance(int(sg), int(eg), phase)
                if req is None:
                    continue
                dist = float(mujoco.mj_geomDistance(m, d, int(sg), int(eg), 0.12, fromto))
                if dist >= 0.12:
                    continue
                margin = dist - req
                if margin < worst:
                    worst = margin
                if margin < 0.002:
                    violations.append((int(sg), int(eg), dist, req))
        return worst, violations

    T = targets.frames
    try:
        for h in range(2):
            if sole_ids[h].size == 0:
                continue
            # 1. Grounded stance intervals: horizontal minimum-norm projection if blocked,
            #    with C^2 quintic shift carry across adjacent swing intervals to avoid step jumps.
            stance_runs = intervals(targets.stance[:, h])
            stance_shifts: dict[tuple[int, int], np.ndarray] = {}
            for a, b in stance_runs:
                med_pos = np.median(targets.foot_pos[a:b, h], axis=0)
                med_yaw = float(np.median(targets.foot_yaw[a:b, h]))
                check_frames = sorted({a, (a + b) // 2, b - 1})
                shift = np.zeros(2, dtype=float)
                for _ in range(6):
                    best_step = np.zeros(2, dtype=float)
                    worst_m = 1e9
                    for t in check_frames:
                        m_val, viols = _sole_margin(h, np.r_[med_pos[:2] + shift, med_pos[2]], med_yaw, t)
                        if m_val < worst_m:
                            worst_m = m_val
                        for sg, eg, dist0, req in viols:
                            if dist0 - req >= 0.0:
                                continue
                            # Sign-proof exact horizontal gradient via 0.2 mm finite difference
                            p0 = d.geom_xpos[sg].copy()
                            eps = 2e-4
                            d.geom_xpos[sg] = p0 + np.array([eps, 0.0, 0.0])
                            gx = (float(mujoco.mj_geomDistance(m, d, sg, eg, 0.12, fromto)) - dist0) / eps
                            d.geom_xpos[sg] = p0 + np.array([0.0, eps, 0.0])
                            gy = (float(mujoco.mj_geomDistance(m, d, sg, eg, 0.12, fromto)) - dist0) / eps
                            d.geom_xpos[sg] = p0
                            gn2 = gx * gx + gy * gy
                            if gn2 > 1e-6:
                                need = (req + 0.002) - dist0
                                cand = np.array([gx, gy]) * (need / gn2)
                                if np.linalg.norm(cand) > np.linalg.norm(best_step):
                                    best_step = cand
                    if worst_m >= 0.0 or np.linalg.norm(best_step) < 1e-5:
                        break
                    shift = shift + best_step
                    snorm = float(np.linalg.norm(shift))
                    if snorm > 0.06:
                        shift *= 0.06 / snorm
                        break
                stance_shifts[(a, b)] = shift
                if np.linalg.norm(shift) > 0.0:
                    targets.foot_pos[a:b, h, :2] += shift[None, :]

            for a, b in intervals(~targets.stance[:, h]):
                prev = next(((i, j) for i, j in stance_runs if j == a), None)
                fut = next(((i, j) for i, j in stance_runs if i == b), None)
                sh0 = stance_shifts[prev] if prev is not None else np.zeros(2, dtype=float)
                sh1 = stance_shifts[fut] if fut is not None else np.zeros(2, dtype=float)
                if np.linalg.norm(sh0) > 0.0 or np.linalg.norm(sh1) > 0.0:
                    s = np.arange(1, b - a + 1, dtype=float) / float(b - a + 1)
                    blend = 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5
                    targets.foot_pos[a:b, h, :2] += (1.0 - blend)[:, None] * sh0[None, :] + blend[:, None] * sh1[None, :]

            # 2. Bounded swing intervals: shortest-arc minimum-jerk yaw between median stance headings
            #    if nominal swing hits static furniture, preserving ankle XYZ and timing.
            for a, b in intervals(~targets.stance[:, h]):
                if a <= 0 or b >= T:
                    continue
                worst_orig = min(
                    _sole_margin(h, targets.foot_pos[t, h], float(targets.foot_yaw[t, h]), t)[0]
                    for t in range(a, b)
                )
                if worst_orig >= 0.0:
                    continue
                prev = next(((i, j) for i, j in stance_runs if j == a), None)
                fut = next(((i, j) for i, j in stance_runs if i == b), None)
                if prev is None or fut is None:
                    continue
                y0 = float(np.median(np.unwrap(targets.foot_yaw[prev[0] : prev[1], h])))
                y1 = float(np.median(np.unwrap(targets.foot_yaw[fut[0] : fut[1], h])))
                dy = float(np.arctan2(np.sin(y1 - y0), np.cos(y1 - y0)))
                s = np.arange(1, b - a + 1, dtype=float) / float(b - a + 1)
                blend = 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5
                cand_yaw = y0 + dy * blend
                worst_cand = min(
                    _sole_margin(h, targets.foot_pos[t, h], float(cand_yaw[t - a]), t)[0]
                    for t in range(a, b)
                )
                if worst_cand > worst_orig + 1e-4:
                    targets.foot_yaw[a:b, h] = cand_yaw
    finally:
        d.geom_xpos[:] = saved_xpos


def _repair_free_arm_env_clearance(robot: Robot, targets: Targets) -> None:
    """Keep non-holding (free-air) arm limb/wrist references on the corridor side of thin walls/doors.

    When monocular occlusion places a free-air human elbow or wrist past the centerline of a thin
    static obstacle (e.g. a 4 cm door leaf), closest-point contact normals flip to the far side and
    trap iterative contact projection. Casting a ray from the robot's shoulder along the arm chain
    against static room geoms universally detects such crossings and pulls only blocked non-holding
    segments back to the corridor-facing surface with 6.5 cm clearance (zero change when clear).
    """
    world = robot.collision
    if world is None:
        return
    m, d = robot.model, robot.data
    env_geoms = np.flatnonzero(
        ~world.robot_geom & ~world.object_geom & ~world.plane_geom & (m.geom_conaffinity != 0)
    )
    if env_geoms.size == 0:
        return

    # Rest link lengths (shoulder->elbow, elbow->wrist) on the A3 robot.
    d.qpos[:] = m.qpos0
    mujoco.mj_kinematics(m, d)
    kp0 = robot.keypoints(m.qpos0[None])[0]
    upper_len = [
        float(np.linalg.norm(kp0[KEYPOINTS.index(f"{s}_elbow")] - kp0[KEYPOINTS.index(f"{s}_shoulder")]))
        for s in SIDES
    ]
    lower_len = [
        float(np.linalg.norm(kp0[KEYPOINTS.index(f"{s}_wrist")] - kp0[KEYPOINTS.index(f"{s}_elbow")]))
        for s in SIDES
    ]
    sh_body = [m.body(f"{PREFIX}{s}_shoulder_pitch_link").id for s in SIDES]
    # LIMBS indices: left=(4, 5), right=(6, 7)
    arm_limb_idx = [(4, 5), (6, 7)]
    clear_margin = 0.065

    saved_groups = m.geom_group.copy()
    saved_alpha = m.geom_rgba[:, 3].copy()
    ray_group = np.array([0, 0, 0, 0, 0, 1], dtype=np.uint8)
    try:
        m.geom_group[:] = 0
        m.geom_group[env_geoms] = 5
        # MuJoCo mj_ray ignores geoms with rgba[3] == 0; make collision-only static geoms visible to rays.
        m.geom_rgba[env_geoms, 3] = 1.0
        T = targets.frames
        for t in range(T):
            d.qpos[:] = targets.qpos[t]
            mujoco.mj_kinematics(m, d)
            for h in range(2):
                if targets.hand_active[t, h]:
                    continue  # Never move holding hand targets!
                u_idx, l_idx = arm_limb_idx[h]
                p_sh = d.xpos[sh_body[h]].copy()
                u_dir = targets.limb_dir[t, u_idx].copy()
                l_dir = targets.limb_dir[t, l_idx].copy()
                p_el = p_sh + upper_len[h] * u_dir
                p_wr = p_el + lower_len[h] * l_dir

                # Check ray from shoulder -> wrist and shoulder -> elbow against static room geoms.
                v_sw = p_wr - p_sh
                d_sw = float(np.linalg.norm(v_sw))
                gid = np.array([-1], dtype=np.int32)
                hit_sw = (
                    float(mujoco.mj_ray(m, d, p_sh, v_sw / d_sw, ray_group, 1, -1, gid))
                    if d_sw > 1e-4
                    else -1.0
                )
                hit_se = float(mujoco.mj_ray(m, d, p_sh, u_dir, ray_group, 1, -1, gid))
                blocked_wr = (0.0 < hit_sw < d_sw + clear_margin)
                blocked_el = (0.0 < hit_se < upper_len[h] + clear_margin)
                if not (blocked_wr or blocked_el):
                    continue

                # Pull blocked elbow / wrist back to corridor side of the ray hit point (sliding downward/inward).
                pel = d.xpos[robot.root_body].copy()
                inward = pel - p_sh
                inward[2] = 0.0
                in_norm = float(np.linalg.norm(inward))
                inward = (inward / in_norm) if in_norm > 1e-4 else np.array([0.0, 0.0, 0.0])

                if blocked_el:
                    safe_d = max(0.05, hit_se - clear_margin)
                    p_el_new = p_sh + safe_d * u_dir + 0.04 * inward + np.array([0.0, 0.0, -0.05])
                    u_new = p_el_new - p_sh
                    if float(np.linalg.norm(u_new)) > 1e-4:
                        u_dir = u_new / float(np.linalg.norm(u_new))
                        p_el = p_sh + upper_len[h] * u_dir
                        targets.limb_dir[t, u_idx] = u_dir

                # Re-check elbow -> wrist segment against static room geoms.
                v_ew = p_wr - p_el
                d_ew = float(np.linalg.norm(v_ew))
                if d_ew > 1e-4:
                    ew_dir = v_ew / d_ew
                    hit_ew = float(mujoco.mj_ray(m, d, p_el, ew_dir, ray_group, 1, -1, gid))
                    if blocked_wr or (0.0 < hit_ew < d_ew + clear_margin):
                        # Steer lower arm toward pelvis/front-downward corridor space clear of the obstacle.
                        ref_d = hit_ew if (0.0 < hit_ew < d_ew + clear_margin) else max(0.05, hit_sw - upper_len[h])
                        safe_l = max(0.04, ref_d - clear_margin)
                        p_wr_new = p_el + safe_l * ew_dir + 0.12 * inward + np.array([0.0, 0.0, -0.10])
                        # Verify new elbow->wrist ray is clear; if still blocked, tuck alongside torso.
                        cand = p_wr_new - p_el
                        cn = float(np.linalg.norm(cand))
                        if cn > 1e-4:
                            cand /= cn
                            hit_c = float(mujoco.mj_ray(m, d, p_el, cand, ray_group, 1, -1, gid))
                            if 0.0 < hit_c < lower_len[h] + 0.04:
                                cand = inward * 0.6 + np.array([0.0, 0.0, -0.8])
                                cand /= max(float(np.linalg.norm(cand)), 1e-6)
                            targets.limb_dir[t, l_idx] = cand
                            targets.wrist_pos[t, h] = p_el + lower_len[h] * cand
    finally:
        m.geom_group[:] = saved_groups
        m.geom_rgba[:, 3] = saved_alpha


def _untangle_free_arms_from_env(robot: Robot, targets: Targets, qpos: np.ndarray) -> np.ndarray:
    """Pull deeply penetrating non-holding arms back to the corridor side before ContactProjection.

    When forward torso bending during whole-body solve pushes a free-air arm across the centerline
    of a thin static wall/door (> 8 mm penetration), local MuJoCo contact normals point out the far
    side of the obstacle. Smoothly blending only the blocked free-air arm's 7 joints toward the
    corridor-side tucked neutral posture on non-holding frames restores corridor-side normals
    before ContactProjection runs (zero change when clear).
    """
    world = robot.collision
    if world is None:
        return qpos
    m, d = robot.model, robot.data
    env_set = set(
        int(g)
        for g in np.flatnonzero(
            ~world.robot_geom & ~world.object_geom & ~world.plane_geom & (m.geom_conaffinity != 0)
        )
    )
    if not env_set:
        return qpos

    q = qpos.copy()
    T = len(q)
    jnames = list(robot.spec.joints)
    arm_cols: list[list[int]] = []
    arm_neutral: list[np.ndarray] = []
    arm_geom_sets: list[set[int]] = []
    for h, side in enumerate(SIDES):
        side_j = [f"{side}_{j}_joint" for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]
        idxs = [jnames.index(n) for n in side_j if n in jnames]
        arm_cols.append([int(robot.qadr[i]) for i in idxs])
        arm_neutral.append(np.asarray(targets.neutral[idxs], dtype=float))
        # All robot geoms in the arm subtree (shoulder -> wrist + hand)
        sh_id = m.body(f"{PREFIX}{side}_shoulder_pitch_link").id
        sub = {sh_id}
        for b in range(sh_id + 1, m.nbody):
            if int(m.body_parentid[b]) in sub:
                sub.add(b)
        arm_geom_sets.append(
            {g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in sub and (m.geom_contype[g] or m.geom_conaffinity[g])}
        )

    # Detect non-holding frames where arm h penetrates a static room obstacle by > 8 mm.
    pen_mask = np.zeros((T, 2), dtype=bool)
    m.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
    for t in range(T):
        if targets.hand_active[t, 0] and targets.hand_active[t, 1]:
            continue
        d.qpos[:] = q[t]
        mujoco.mj_kinematics(m, d)
        mujoco.mj_collision(m, d)
        for ci in range(d.ncon):
            c = d.contact[ci]
            if c.dist >= -0.008:
                continue
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 in env_set or g2 in env_set:
                rg = g2 if g1 in env_set else g1
                for h in range(2):
                    if not targets.hand_active[t, h] and rg in arm_geom_sets[h]:
                        pen_mask[t, h] = True

    if not pen_mask.any():
        return q

    taper = 10
    for h in range(2):
        if not pen_mask[:, h].any() or not arm_cols[h]:
            continue
        cols = arm_cols[h]
        # Candidate tucked neutral pose (slightly bent elbow & neutral shoulder clear of walls).
        q_tuck = arm_neutral[h].copy()
        w = np.zeros(T, dtype=float)
        for a, b in intervals(pen_mask[:, h]):
            lo = max(0, a - taper)
            hi = min(T, b + taper)
            for t in range(lo, hi):
                if targets.hand_active[t, h]:
                    continue
                if a <= t < b:
                    wt = 1.0
                elif t < a:
                    s = float(t - lo + 1) / float(max(1, a - lo + 1))
                    wt = 0.5 * (1.0 - np.cos(np.pi * s))
                else:
                    s = float(hi - t) / float(max(1, hi - b + 1))
                    wt = 0.5 * (1.0 - np.cos(np.pi * s))
                w[t] = max(w[t], wt)
        # Verify each blended arm pose actually reduces (or keeps zero) env penetration before writing.
        def _arm_env_pen(pose_q: np.ndarray, h_side: int) -> float:
            d.qpos[:] = pose_q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_collision(m, d)
            worst = 0.0
            for ci in range(d.ncon):
                c = d.contact[ci]
                if c.dist >= 0.0:
                    continue
                g1, g2 = int(c.geom1), int(c.geom2)
                if g1 in env_set or g2 in env_set:
                    rg = g2 if g1 in env_set else g1
                    if rg in arm_geom_sets[h_side]:
                        worst = max(worst, -float(c.dist))
            return worst

        for t in np.flatnonzero(w > 0.0):
            base_pose = q[t].copy()
            base_pen = _arm_env_pen(base_pose, h)
            cand_pose = base_pose.copy()
            cand_pose[cols] = (1.0 - w[t]) * base_pose[cols] + w[t] * q_tuck
            cand_pen = _arm_env_pen(cand_pose, h)
            if cand_pen <= base_pen + 1e-4:
                q[t, cols] = cand_pose[cols]
    return q


def _support(robot_keypoints: np.ndarray, human: np.ndarray, normal: np.ndarray, fps: float, evidence: dict | None):
    """Stance labels and foot references from the source human (at its native rate when available)."""
    if evidence is None:
        return grounded_evidence(build_reference(human, normal, fps, normal[:, [12, 13]]), fps)
    source_fps = float(evidence["fps"])
    original = HumanKeypointMap().extract(np.load(evidence["human_motion"])["human_joints"])
    if not evidence.get("conditioned"):
        original = clean_landmarks(original, source_fps)
    smoothed = smooth(original, source_fps)
    scales = estimate_morphology_scales(smoothed, robot_keypoints)
    source_normal = normalize_human_morphology(
        smoothed, scales, smoothed[:, 6], smoothed[:, 7], align_to_wrist_midpoint=False
    )
    gait = grounded_evidence(
        build_reference(original, source_normal, source_fps, source_normal[:, [12, 13]]), source_fps
    )
    return resample_support(gait, source_fps, fps, len(human))


@dataclass
class HandTargets:
    """What the hand solution asks of the wrists, after making it something a hand can follow."""

    wrist_pos: np.ndarray  # (T, 2, 3)
    wrist_rot: np.ndarray  # (T, 2, 3, 3)
    active: np.ndarray  # (T, 2) holding, with a usable target
    unreliable: np.ndarray  # (T, 2) the hand solution jumps here (reported; repaired where possible)
    source: np.ndarray  # (T, 2) frame whose grasp (hand on object, fingers) each frame uses
    replaced: np.ndarray | None = None  # (T, 2) bool: frames synthesized by carry_grasp or blend_grasp_transitions
    pre_blend_pos: np.ndarray | None = None  # (T, 2, 3) pre-transition free-motion baseline for idempotent re-blending
    pre_blend_rot: np.ndarray | None = None  # (T, 2, 3, 3) pre-transition free-motion baseline for idempotent re-blending


def hand_targets(hands: dict, fps: float, config: TrajOptConfig = TrajOptConfig(), surface=None) -> HandTargets:
    """Wrist targets from the per-frame hand solution.

    The hand solution is solved frame by frame and can hop between grasps, mostly while a grasp
    forms. A hand that holds an object does not jump on it: such frames keep the nearest attainable
    grasp, carried by the object, and an approach that ends in such frames is led into that grasp.
    """
    wrist_pos = np.stack([np.asarray(hands[f"{s}_qpos"][:, :3], dtype=float) for s in SIDES], axis=1)
    wrist_rot = np.stack(
        [Rotation.from_quat(hands[f"{s}_qpos"][:, 3:7], scalar_first=True).as_matrix() for s in SIDES], axis=1
    )
    labelled = np.stack([np.asarray(hands[f"{s}_active"], dtype=bool) for s in SIDES], axis=1)
    object_pos = np.asarray(hands["object_qpos"][:, :3], dtype=float)
    object_rot = Rotation.from_quat(hands["object_qpos"][:, 3:7], scalar_first=True).as_matrix()
    spread = int(round(config.wrist_target_bridge_s * fps))
    window = int(round(config.grasp_approach_s * fps))
    unreliable = np.zeros(labelled.shape, dtype=bool)
    source = np.empty(labelled.shape, dtype=int)
    replaced = np.zeros(labelled.shape, dtype=bool)
    pre_blend_pos = np.empty_like(wrist_pos)
    pre_blend_rot = np.empty_like(wrist_rot)
    for h in range(2):
        unreliable[:, h] = unattainable_targets(
            np.einsum("tji,tj->ti", object_rot, wrist_pos[:, h] - object_pos),
            object_rot.transpose(0, 2, 1) @ wrist_rot[:, h], fps,
            config.wrist_target_max_acc, config.wrist_target_max_ang_acc, spread
        )
        if surface is not None:
            gap, correction = surface
            unreliable[:, h] |= labelled[:, h] & ((gap[:, h] > .008) | (gap[:, h] < -.003))
            # If a whole labelled interval is displaced there is no reliable
            # temporal neighbour. Its closest native surface provides a local
            # observation of translation, bounded by the hand fitter's search.
            from .hand_retarget.config import HandRetargetConfig

            radius = HandRetargetConfig().wrist_pos_bound_m
            for start, end in intervals(labelled[:, h]):
                if unreliable[start:end, h].all():
                    measured = correction[start:end, h]
                    valid = np.linalg.norm(measured, axis=1) <= radius
                    wrist_pos[start:end, h] += measured * valid[:, None]
        wrist_pos[:, h], wrist_rot[:, h], source[:, h] = carry_grasp(
            wrist_pos[:, h], wrist_rot[:, h], object_pos, object_rot, labelled[:, h], unreliable[:, h]
        )
        pre_blend_pos[:, h] = wrist_pos[:, h]
        pre_blend_rot[:, h] = wrist_rot[:, h]
        moved = source[:, h] != np.arange(len(labelled))
        wrist_pos[:, h], wrist_rot[:, h], transition_replaced = blend_grasp_transitions(
            wrist_pos[:, h], wrist_rot[:, h], object_pos, object_rot, labelled[:, h], unreliable[:, h], window, moved=moved
        )
        replaced[:, h] = (labelled[:, h] & unreliable[:, h]) | transition_replaced
    return HandTargets(wrist_pos, wrist_rot, labelled, unreliable, source, replaced, pre_blend_pos, pre_blend_rot)


def build_targets(robot: Robot, scene_qpos: np.ndarray, hands: HandTargets, raw_human: np.ndarray, fps: float,
                  evidence: dict | None, config: TrajOptConfig = TrajOptConfig()) -> Targets:  # fmt: skip
    """Solver targets from the conditioned hand targets and the morphology-normalised human."""
    model = robot.model
    wrist_pos, wrist_rot, active = hands.wrist_pos, hands.wrist_rot, hands.active

    robot_keypoints = robot.keypoints(model.qpos0[None])[0]
    human = HumanKeypointMap().extract(raw_human)
    if not (evidence and evidence.get("conditioned")):
        human = clean_landmarks(human, fps)
    human = smooth(human, fps)
    scales = estimate_morphology_scales(human, robot_keypoints)
    normal = normalize_human_morphology(
        human, scales, wrist_pos[:, 0], wrist_pos[:, 1], align_to_wrist_midpoint=False
    )
    gait = _support(robot_keypoints, human, normal, fps, evidence)
    stance, foot_pos, foot_yaw, gaps = complete_grounded_stance(
        gait.contacts, gait.positions, np.asarray(gait.yaw, dtype=float), fps
    )
    ankle_height = np.array([float(np.max(r - p[:, 2])) for p, r in zip(robot.spec.sole_points, robot.spec.sole_radii)])
    foot_pos[..., 2] += ankle_height[None, :] - 0.035  # the gait reference measures height from a 35 mm ankle
    stance, foot_pos, foot_yaw = merge_small_steps(
        stance, foot_pos, foot_yaw, config.step_min_travel, config.step_min_turn
    )
    clearance = swing_clearance(stance, config.swing_apex)
    foot_pos[..., 2] = np.where(stance, ankle_height[None, :], np.maximum(foot_pos[..., 2], ankle_height[None, :] + clearance))

    pelvis_yaw = _yaw(np.stack([_pelvis_frame(f) for f in human]))
    torso_yaw = _yaw(np.stack([_torso_frame(f) for f in human]))
    torso_yaw += 2 * np.pi * np.round((pelvis_yaw[0] - torso_yaw[0]) / (2 * np.pi))
    pelvis_pos = np.c_[human[:, 0, :2], normal[:, 0, 2] - normal[:, [12, 13], 2].min(axis=1) + ankle_height.max()]
    limbs = np.stack([normal[:, KEYPOINTS.index(b)] - normal[:, KEYPOINTS.index(a)] for a, b in LIMBS], axis=1)
    limbs /= np.maximum(np.linalg.norm(limbs, axis=2, keepdims=True), 1e-9)

    # Initial guess: pelvis on its reference, knees at the human flexion, everything else neutral.
    q = scene_qpos.copy()
    rotation = Rotation.from_euler("z", pelvis_yaw[:, None])
    offset = np.asarray(robot.spec.keypoints["pelvis"][1])
    q[:, robot.root_qadr : robot.root_qadr + 3] = pelvis_pos - rotation.apply(offset)
    q[:, robot.root_qadr + 3 : robot.root_qadr + 7] = rotation.as_quat(scalar_first=True)
    for s, side in enumerate(SIDES):
        thigh, shin = human[:, 10 + s] - human[:, 8 + s], human[:, 12 + s] - human[:, 10 + s]
        cosine = np.sum(thigh * shin, axis=1) / np.linalg.norm(thigh, axis=1) / np.linalg.norm(shin, axis=1)
        knee = np.maximum(np.arccos(np.clip(cosine, -1, 1)), 0.25)
        for joint, angle in (("knee", knee), ("hip_pitch", -0.5 * knee), ("ankle_pitch", -0.5 * knee)):
            q[:, model.joint(f"{PREFIX}{side}_{joint}_joint").qposadr[0]] = angle
    neutral = model.qpos0[robot.qadr].copy()
    jnames = robot.spec.joints
    for side, roll_sgn in (("left", 1.0), ("right", -1.0)):
        for suffix, val in (("shoulder_pitch", 0.05), ("shoulder_roll", roll_sgn * 0.14), ("elbow", 0.35)):
            full = f"{side}_{suffix}_joint"
            if full in jnames:
                idx = jnames.index(full)
                neutral[idx] = np.clip(val, robot.lower[idx], robot.upper[idx])
    return Targets(
        fps=fps, qpos=q, wrist_pos=wrist_pos, wrist_rot=wrist_rot, hand_active=active, inferred_support_intervals=gaps,
        hand_unreliable=hands.unreliable, hand_source=hands.source, stance=stance,
        foot_pos=foot_pos, foot_yaw=foot_yaw, foot_clearance=0.6 * clearance, pelvis_pos=pelvis_pos,
        pelvis_yaw=pelvis_yaw, torso_yaw=torso_yaw, limb_dir=limbs, ankle_height=ankle_height,
        neutral=neutral,
    )  # fmt: skip


def tracking_report(robot: Robot, qpos: np.ndarray, targets: Targets) -> dict:
    """How well the wrists meet the hand solution, and where that solution could not be a target."""
    sweep = robot.sweep(qpos, jacobians=False, contacts=False)
    out = {}
    for h, side in enumerate(SIDES):
        slot = robot.wrists[h]
        position = np.linalg.norm(sweep.pos[:, slot] - targets.wrist_pos[:, h], axis=1)
        relative = np.einsum("tji,tjk->tik", targets.wrist_rot[:, h], sweep.rot[:, slot])
        angle = np.arccos(np.clip((np.trace(relative, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0))
        holding = targets.hand_active[:, h]
        out[side] = {
            "holding_frames": int(holding.sum()),
            "unreliable_target_frames": intervals(targets.hand_unreliable[:, h]),
            "grasp_carried_frames": int((targets.hand_source[:, h] != np.arange(targets.frames)).sum()),
            "position_error_mm": {
                "median": float(1e3 * np.median(position[holding])) if holding.any() else 0.0,
                "max": float(1e3 * position[holding].max()) if holding.any() else 0.0,
                "max_any_frame": float(1e3 * position.max()),
            },
            "rotation_error_deg_max": float(np.degrees(angle[holding].max())) if holding.any() else 0.0,
        }
    return out


@dataclass
class Episode:
    """Everything the solve needs for one packaged episode."""

    task: object
    model: mujoco.MjModel
    policy: dict
    manifest: dict
    index: object
    robot: Robot
    targets: Targets
    hands: dict
    fps: float
    object_bodies: tuple[str, ...]
    prefix: int = 0
    suffix: int = 0
    export_hands: Path | None = None


def prepare_episode(source_task: Path, hands_path: Path, output: Path, config: TrajOptConfig = TrajOptConfig()) -> Episode:
    """Assemble the scene below ``output`` (which must not exist yet) and build the solver inputs."""
    output = Path(output)
    task = assemble(Path(source_task), Path(hands_path), output / "scene_task")
    policy = build_scene_policy(task, output / "scene_task" / "backend")
    manifest = json.loads((OUTPUT / "manifest.json").read_text())
    model = load_a3_model(task.inputs.source_scene)
    hands = dict(np.load(hands_path))
    fps = float(np.asarray(hands["fps"]).item())
    scene_qpos = np.load(task.inputs.source_scene_motion)["qpos"].astype(float)

    # Prescribed columns: object pose from the data, fingers from the hand solution, neck at zero.
    wb = WholeBodyRetargetConfig()
    index = build_wholebody_index_map(model, manifest, wb)
    scene_qpos[:, index.neck_qpos_adrs] = 0.0
    obj_archive = np.load(task.inputs.object_motion)
    obj = np.asarray(obj_archive["qpos"], dtype=float)
    obj_joint_pos = (
        np.asarray(obj_archive["joint_pos"], dtype=float)
        if "joint_pos" in obj_archive.files and len(task.object.articulated_joint_names) > 0
        else None
    )
    if (not np.array_equal(obj[:, :3], hands["object_qpos"][:, :3])
            or not np.allclose(obj[:, 3:7], hands["object_qpos"][:, 3:7], rtol=0., atol=1e-12)):
        raise ValueError("The hand solution refers to a different object trajectory")
    obj = obj.copy()
    obj[:, 3:7] /= np.linalg.norm(obj[:, 3:7], axis=1, keepdims=True)
    if index.object_qpos_adr is not None:
        scene_qpos[:, index.object_qpos_adr : index.object_qpos_adr + 7] = obj
    if obj_joint_pos is not None and index.object_joint_qpos_adrs is not None and len(index.object_joint_qpos_adrs) > 0:
        scene_qpos[:, index.object_joint_qpos_adrs] = obj_joint_pos
    # Fingers belong to the grasp: a frame that takes its grasp from another frame takes its fingers too.
    contacts_path = Path(source_task).parent / "contacts.npz"
    if contacts_path.is_file():
        with np.load(contacts_path) as contacts:
            for side in SIDES:
                hands[f"{side}_active"] = (hands[f"{side}_active"].astype(bool)
                                           | (contacts[f"{side}_weights"].max(axis=1) > 0))
    # Reconcile any 1-2 frame approach->hold boundary offset created when resampled contact weights
    # activate slightly before the discrete review phase start (avoids contradictory active-grasp +
    # hand_object_free avoid constraints on the exact onset frame).
    phases = policy["program"]["phases"]
    for idx_p in range(1, len(phases)):
        prev_p, cur_p = phases[idx_p - 1], phases[idx_p]
        if prev_p.get("id") != "approach":
            continue
        cur_start = int(cur_p["start"])
        earliest = cur_start
        for side in SIDES:
            act_s = np.asarray(hands[f"{side}_active"], dtype=bool)
            if f"{side}_hand" in str(cur_p.get("id", "")) or "bimanual" in str(cur_p.get("id", "")):
                lo_chk = max(int(prev_p["start"]) + 1, cur_start - 3)
                while earliest > lo_chk and act_s[earliest - 1]:
                    earliest -= 1
        if earliest < cur_start:
            prev_p["end"] = earliest
            cur_p["start"] = earliest
            save(output / "scene_task" / "backend" / "scene_policy.json", policy)
    object_bodies = tuple(next(r for r in policy["task"]["regions"] if r["id"] == "object")["bodies"])
    grasp = hand_targets(hands, fps, config, grasp_witnesses(model, index, object_bodies, hands, object_joint_pos=obj_joint_pos))
    conditioned = dict(hands)
    for h, side in enumerate(SIDES):
        fingers = np.array(hands[f"{side}_qpos"], dtype=float, copy=True)
        left, right, alpha = grasp_brackets(grasp.active[:, h], grasp.unreliable[:, h])
        fingers[:, 7:] = (1 - alpha[:, None]) * fingers[left, 7:] + alpha[:, None] * fingers[right, 7:]
        conditioned[f"{side}_qpos"] = fingers
    for side, values in project_coupled_hand_trajectories(conditioned, index, manifest, fps, wb).items():
        scene_qpos[:, index.hand_qpos_adrs[side]] = values
    replaced_mask = grasp.replaced if grasp.replaced is not None else np.zeros_like(grasp.active)
    projected_pos, projected_fingers = project_grasp_surface(
        model,
        index,
        object_bodies,
        grasp.wrist_pos,
        grasp.wrist_rot,
        {s: scene_qpos[:, index.hand_qpos_adrs[s]] for s in SIDES},
        index.hand_qpos_adrs,
        obj,
        grasp.active,
        replaced_mask,
        max_wrist_shift_m=0.025,
        fps=fps,
        joint_limits=manifest["joint_limits"],
        object_joint_pos=obj_joint_pos,
    )
    proj_moved = np.linalg.norm(projected_pos - grasp.wrist_pos, axis=-1) > 1e-4
    if proj_moved.any():
        obj_pos = np.asarray(obj[:, :3], dtype=float)
        obj_rot = Rotation.from_quat(obj[:, 3:7], scalar_first=True).as_matrix()
        win_frames = int(round(config.grasp_approach_s * fps))
        blended_pos = projected_pos.copy()
        blended_rot = grasp.wrist_rot.copy()
        blended_repl = replaced_mask.copy()
        n_frames = len(blended_pos)
        for h in range(2):
            if not proj_moved[:, h].any():
                continue
            # Rebuild from pre-blend free-motion observations + projected held frames so
            # unrelated free tails never suffer compounding double-blend attenuation.
            src_pos_h = projected_pos[:, h].copy()
            src_rot_h = grasp.wrist_rot[:, h].copy()
            if grasp.pre_blend_pos is not None and grasp.pre_blend_rot is not None:
                free_h = ~grasp.active[:, h]
                src_pos_h[free_h] = grasp.pre_blend_pos[free_h, h]
                src_rot_h[free_h] = grasp.pre_blend_rot[free_h, h]
            moved_h = (grasp.source[:, h] != np.arange(n_frames)) | proj_moved[:, h]
            blended_pos[:, h], blended_rot[:, h], tr_repl = blend_grasp_transitions(
                src_pos_h,
                src_rot_h,
                obj_pos,
                obj_rot,
                grasp.active[:, h],
                grasp.unreliable[:, h],
                win_frames,
                moved=moved_h,
            )
            blended_repl[:, h] = (grasp.active[:, h] & grasp.unreliable[:, h]) | tr_repl
        grasp = replace(grasp, wrist_pos=blended_pos, wrist_rot=blended_rot, replaced=blended_repl)
    else:
        grasp = replace(grasp, wrist_pos=projected_pos)
    for side in SIDES:
        scene_qpos[:, index.hand_qpos_adrs[side]] = projected_fingers[side]

    robot = Robot(model, robot_spec(model, manifest))
    adapter = json.loads((output / "scene_task" / "robot_adapter.json").read_text())
    raw_human = load_human_joints(task.inputs.human_motion, hands["frames"])
    targets = build_targets(
        robot, scene_qpos, grasp, raw_human, fps, adapter.get("source_support_evidence"), config
    )
    targets, prefix = prepend_stand(robot, targets)
    targets, suffix = append_settle(robot, targets, obj)
    export_hands = Path(hands_path)
    if prefix or suffix:
        original_frames = len(hands["frames"])
        for field, value in hands.items():
            if value.ndim and len(value) == original_frames and not field.endswith("names"):
                parts = []
                if prefix:
                    parts.append(np.repeat(value[:1], prefix, axis=0))
                parts.append(value)
                if suffix:
                    parts.append(np.repeat(value[-1:], suffix, axis=0))
                hands[field] = np.concatenate(parts)
        hands["frames"] = np.arange(targets.frames)
        export_hands = output / "lead_in_hands.npz"
        np.savez_compressed(export_hands, **hands)
        policy["task"]["timeline"]["frames"] = targets.frames
        if prefix:
            for phase in policy["program"]["phases"]:
                if phase["start"]:
                    phase["start"] += prefix
                phase["end"] += prefix
        if suffix and policy["program"]["phases"]:
            policy["program"]["phases"][-1]["end"] += suffix
        save(output / "scene_task" / "backend" / "scene_policy.json", policy)
    collision.attach(
        robot, policy, object_bodies, A3_METRIC_SPEC.leg_roots, config.collision_config
    )
    _repair_foot_env_clearance(robot, targets)
    _repair_free_arm_env_clearance(robot, targets)
    targets.qpos = reach_seed(robot, targets)
    return Episode(task, model, policy, manifest, index, robot, targets, hands, fps, object_bodies, prefix, suffix, export_hands)


def _project_contacts(episode, seed, config):
    first = ContactProjection(episode, seed).solve(seed)
    if first.converged:
        return first
    blocked = first.history[-1]["by_group"]
    if not blocked.get("clearance") or not (blocked.get("stance") or blocked.get("floor")):
        return first
    # Replan blocked rigid stance placement within foothold budget, then re-project.
    retry = ContactProjection(episode, first.qpos, replan_m=2.5 * config.foothold_pos)
    if not retry.replanned_stances:
        return first
    second = retry.solve(first.qpos)
    second.history[0].update(replanned_stances=retry.replanned_stances, before_replan=first.history)
    return second


def retarget_episode(
    source_task: Path,
    hands_path: Path,
    output: Path,
    config: TrajOptConfig = TrajOptConfig(),
    log=print,
) -> dict:
    """Solve one episode. ``source_task`` is the packaged 50 Hz task; ``output`` must not exist yet."""
    started = time.perf_counter()
    output = Path(output)
    episode = prepare_episode(source_task, hands_path, output, config)
    task, model, policy = episode.task, episode.model, episode.policy
    robot, targets, fps = episode.robot, episode.targets, episode.fps
    object_bodies, frames = episode.object_bodies, episode.targets.frames
    prepared = time.perf_counter()

    result: SolveResult = solve(robot, targets, config, log=log)
    solved = time.perf_counter()
    q_seed_proj = _untangle_free_arms_from_env(robot, targets, result.qpos)
    projection = _project_contacts(episode, q_seed_proj, config)
    if not result.converged and projection.converged:
        fit = refine_contact_seed(robot, targets, config, projection.qpos, log=log)
        solved += fit.elapsed_s
        if fit.converged:
            result = fit
            projection = _project_contacts(episode, fit.qpos, config)
    qpos = projection.qpos
    polished = time.perf_counter()

    lineage_path = Path(source_task).parent / "lineage.json"
    lineage = json.loads(lineage_path.read_text()) if lineage_path.is_file() else {}
    orig_len = frames - episode.prefix - episode.suffix
    source_frame = np.clip(np.arange(frames) - episode.prefix, 0, max(orig_len - 1, 0))
    original_map = np.asarray(lineage.get("source_frame", np.arange(orig_len)), dtype=float)
    frame_kind = np.full(frames, "source", dtype="<U6")
    if episode.prefix:
        frame_kind[: episode.prefix] = "prefix"
    if episode.suffix:
        frame_kind[frames - episode.suffix :] = "settle"
    reference = output / "reference_50hz"
    validation = export_and_validate_reference(
        model=model,
        solve_result=WholeBodySolveResult(
            qpos=qpos,
            fps=fps,
            frames=np.arange(frames, dtype=np.int64),
            source_frame=source_frame.astype(float),
            original_source_frame=original_map[source_frame],
            original_source_fps=float(lineage.get("source_fps", fps)),
            diagnostics={"solver": "human2robot.trajopt", "cost": result.cost, "terms": result.terms,
                         "iterations": result.iterations, "initial_fit_converged": result.converged,
                         "converged": projection.converged},
        ),
        hands_npz_path=episode.export_hands,
        scene_policy_cfg=policy,
        scene_zip_src=output / "scene_task" / "scene" / "scene.zip",
        output_dir=reference,
        object_name=str(task.object.name),
        object_body=str(task.object.body),
        object_free_joint=str(task.object.free_joint) if task.object.free_joint else None,
        articulated_joint_names=tuple(task.object.articulated_joint_names),
        stance_phase=targets.stance.astype(np.float32),
        frame_kind=frame_kind,
    )  # fmt: skip
    exported = time.perf_counter()

    hand_active = targets.hand_active
    raw_pos = np.stack([episode.hands[f"{s}_qpos"][:, :3] for s in SIDES], axis=1)
    raw_rot = np.stack([Rotation.from_quat(episode.hands[f"{s}_qpos"][:, 3:7], scalar_first=True).as_matrix()
                        for s in SIDES], axis=1)
    raw_targets = replace(targets, wrist_pos=raw_pos, wrist_rot=raw_rot, hand_active=hand_active)
    palm = raw_pos + np.einsum("thij,hj->thi", raw_rot, A3_METRIC_SPEC.palm_offsets)
    metrics = evaluate(StageAClip(model, qpos, fps, targets.stance, hand_active, object_bodies, palm), A3_METRIC_SPEC)
    src = slice(episode.prefix, frames - episode.suffix if episode.suffix else None)
    source_metrics = evaluate(StageAClip(model, qpos[src], fps, targets.stance[src], hand_active[src],
                                         object_bodies, palm[src]), A3_METRIC_SPEC) if (episode.prefix or episode.suffix) else metrics
    # Additional V3 posture & boundary diagnostics (hip_yaw peak, terminal velocity).
    hip_yaw_qadrs = [robot.qadr[i] for i, n in enumerate(robot.spec.joints) if n.endswith("hip_yaw_joint")]
    hip_yaw_max_deg = float(np.degrees(np.max(np.abs(qpos[:, hip_yaw_qadrs])))) if hip_yaw_qadrs else 0.0
    body_vel = np.diff(qpos[:, robot.qadr], axis=0) * fps
    end_vel_body_max = float(np.max(np.abs(body_vel[-1]))) if len(body_vel) else 0.0
    src_end_idx = max(0, (frames - episode.suffix) - 2)
    src_end_vel_body_max = float(np.max(np.abs(body_vel[min(src_end_idx, len(body_vel) - 1)]))) if len(body_vel) else 0.0
    obj_arch_end = np.load(task.inputs.object_motion)
    original = np.asarray(obj_arch_end["qpos"], dtype=float)[source_frame]
    if episode.index.object_qpos_adr is not None:
        actual = qpos[:, episode.index.object_qpos_adr : episode.index.object_qpos_adr + 7]
        position_delta = np.linalg.norm(actual[:, :3] - original[:, :3], axis=1)
        turn = Rotation.from_quat(actual[:, 3:7], scalar_first=True).inv() * Rotation.from_quat(original[:, 3:7], scalar_first=True)
        object_preserved = bool(np.all(position_delta == 0.) and turn.magnitude().max() < 1e-12)
    else:
        orig_j = np.asarray(obj_arch_end["joint_pos"], dtype=float)[source_frame]
        act_j = qpos[:, episode.index.object_joint_qpos_adrs]
        j_err = float(np.max(np.abs(act_j - orig_j)))
        d_chk = mujoco.MjData(model)
        bid_chk = model.body(f"{task.object.name}/{task.object.body}").id
        act_p = np.empty((len(qpos), 3), dtype=float)
        act_q = np.empty((len(qpos), 4), dtype=float)
        for ti in range(len(qpos)):
            d_chk.qpos[:] = qpos[ti]
            mujoco.mj_kinematics(model, d_chk)
            act_p[ti] = d_chk.xpos[bid_chk]
            act_q[ti] = d_chk.xquat[bid_chk]
        position_delta = np.linalg.norm(act_p - original[:, :3], axis=1)
        turn = Rotation.from_quat(act_q, scalar_first=True).inv() * Rotation.from_quat(original[:, 3:7], scalar_first=True)
        object_preserved = bool(j_err <= 1e-12 and position_delta.max() < 1e-5 and turn.magnitude().max() < 1e-5)
    corrections = {}
    for h, side in enumerate(SIDES):
        held = hand_active[src, h]
        linear = 1000 * np.linalg.norm(targets.wrist_pos[src, h] - raw_pos[src, h], axis=1)[held]
        angle = np.degrees(Rotation.from_matrix(targets.wrist_rot[src, h] @ raw_rot[src, h].transpose(0, 2, 1)).magnitude())[held]
        corrections[side] = {"source_holding_frames": int(held.sum()),
                             "position_mm_p50_p95_max": np.percentile(linear, [50, 95, 100]).tolist() if linear.size else [],
                             "angle_deg_p50_p95_max": np.percentile(angle, [50, 95, 100]).tolist() if angle.size else []}
    report = {
        "frames": frames, "synthetic_lead_in_frames": episode.prefix, "synthetic_settle_frames": episode.suffix,
        "source_metrics": source_metrics,
        "v3_diagnostics": {
            "hip_yaw_max_deg": round(hip_yaw_max_deg, 2),
            "end_vel_body_max_rad_s": round(end_vel_body_max, 3),
            "source_end_vel_body_max_rad_s": round(src_end_vel_body_max, 3),
        },
        "inferred_support_intervals_50hz_source": targets.inferred_support_intervals,
        "object_preserved": object_preserved,
        "object_pose_error": {"position_max_m": float(position_delta.max()), "angle_max_rad": float(turn.magnitude().max())},
        "observation_corrections": corrections,
        "lead_in": choose_start(episode, qpos),
        "metrics": metrics,
        "tracking": tracking_report(robot, qpos, replace(targets, hand_active=hand_active)),
        "tracking_raw": tracking_report(robot, qpos, raw_targets),
        "validation": {k: v for k, v in validation.items() if k != "wholebody_diagnostics"},
        "solver": {"cost": result.cost, "terms": result.terms, "iterations": result.iterations,
                   "initial_fit_converged": result.converged, "converged": projection.converged,
                   "projection": projection.history},
        "seconds": {
            "prepare": round(prepared - started, 2),
            "solve": round(solved - prepared, 2),
            "contact_projection": round(polished - solved, 2),
            "export_and_validate": round(exported - polished, 2),
            "total": round(time.perf_counter() - started, 2),
        },
    }  # fmt: skip
    failed = failures(check_report(Path(source_task).parent.name, report))
    report["passed"] = not failed
    report["failed_checks"] = [c.name for c in failed]
    save(output / "report.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_task", type=Path, help="packaged 50 Hz task.json")
    parser.add_argument("hands", type=Path, help="hand_trajectory.npz at 50 Hz")
    parser.add_argument("output", type=Path)
    parser.add_argument("--override", type=json.loads, default={}, help="JSON object of TrajOptConfig fields")
    parser.add_argument("--quiet", action="store_true", help="do not print solver iterations")
    args = parser.parse_args()
    report = retarget_episode(
        args.source_task, args.hands, args.output, replace(TrajOptConfig(), **args.override),
        log=(lambda _: None) if args.quiet else print,
    )  # fmt: skip
    print(json.dumps(report, indent=1, default=float))
    raise SystemExit(0 if report["passed"] else 2)
