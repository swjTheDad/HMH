"""End-to-end 50 Hz bimanual hand retargeting pipeline & backward-compatible IO."""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
from scipy.interpolate import interp1d
from scipy.spatial.transform import Rotation, Slerp

from human2robot.data.contracts import load_task

from ..assets import save
from ..hand_model import HandModel
from .anatomy import HandPalmarAnatomy
from .config import DIST_PATCH_SLICE, PALM_PATCH_SLICE, HandRetargetConfig
from .contact_evidence import extract_bimanual_evidence
from .keyframes import (
    BimanualCollisionOracle,
    SingleHandFrameObjective,
    interpolate_qpos_spline,
    run_single_trf_with_continuation,
    select_adaptive_keyframes,
    select_viterbi_basin_path,
    solve_bimanual_frame,
    solve_keyframe_basin_candidates,
)
from .types import BimanualTrajectoryResult, HandSequenceEvidence


def _slice_evidence(ev: HandSequenceEvidence, ids: np.ndarray) -> HandSequenceEvidence:
    return HandSequenceEvidence(
        side=ev.side,
        frames=ev.frames[ids],
        fps=ev.fps,
        object_qpos=ev.object_qpos[ids],
        human_joints_obj=ev.human_joints_obj[ids],
        human_tips_obj=ev.human_tips_obj[ids],
        upstream_tip_anchors_obj=ev.upstream_tip_anchors_obj[ids],
        upstream_tip_weights=ev.upstream_tip_weights[ids],
        patch_weights=ev.patch_weights[ids],
        patch_targets_obj=ev.patch_targets_obj[ids],
        patch_raw_targets_obj=ev.patch_raw_targets_obj[ids],
        patch_normals_obj=ev.patch_normals_obj[ids],
        phase_clearances_m=ev.phase_clearances_m[ids],
    )


def _format_frame_report(
    hand: HandModel,
    ev: HandSequenceEvidence,
    frame_idx: int,
    meta: dict[str, Any],
    *,
    nfev: int,
    success: bool | None,
    bimanual_resolved: bool,
) -> dict[str, Any]:
    clr = float(ev.phase_clearances_m[frame_idx])
    w12 = ev.patch_weights[frame_idx]
    surf_d = np.asarray(meta.get("patch_surf_dists", np.zeros(12)), dtype=np.float64)
    return {
        "cost": float(meta.get("cost", 0.0)),
        "nfev": int(nfev),
        "solver_success": bool(success) if success is not None else None,
        "bimanual_resolved": bool(bimanual_resolved),
        "convex_object_penetration_m": max(0.0, float(meta["object_depth"]) - clr),
        "native_self_penetration_m": float(meta["self_depth"]),
        "inter_hand_violation_m": float(meta.get("inter_hand_viol_m", 0.0)),
        "finger_order_violation_m": float(meta.get("finger_order_viol", 0.0)),
        "required_clearance_m": clr,
        "clearance_violation_m": float(meta["max_depth"]),
        "contact_tip_error_m": np.asarray(meta["upstream_tip_error"], dtype=np.float64).tolist(),
        "scaled_tip_error_m": np.asarray(meta["tip_error"], dtype=np.float64).tolist(),
        "palm_surface_dist_m": surf_d[PALM_PATCH_SLICE].tolist(),
        "palm_contact_weights": w12[PALM_PATCH_SLICE].tolist(),
        "contact_weights": ev.upstream_tip_weights[frame_idx].tolist(),
        "patch_weights_12": w12.tolist(),
        "palm_rotation_change_rad": float(meta.get("palm_rot_norm_rad", 0.0)),
        "independent_joint_count": len(hand.active),
        "physical_joint_count": len(hand.names),
    }


_SIDE_VITERBI_CTX: tuple[Any, ...] | None = None


def _solve_side_keyframe_viterbi(side: str) -> tuple[str, np.ndarray]:
    assert _SIDE_VITERBI_CTX is not None
    ev_pair, oracle, kf_indices, contiguous_full, fps, config = _SIDE_VITERBI_CTX
    ev_side = ev_pair[side]
    hand = HandModel(side)
    anatomy = HandPalmarAnatomy(hand)
    cands_per_kf = []
    prev_cands = None
    for kf in kf_indices:
        obj = SingleHandFrameObjective(hand, anatomy, oracle, ev_side, int(kf), config)
        cands = solve_keyframe_basin_candidates(obj, prev_candidates=prev_cands)
        cands_per_kf.append(cands)
        prev_cands = cands
    if contiguous_full:
        chosen = select_viterbi_basin_path(hand, kf_indices, cands_per_kf, fps, config)
    else:
        chosen = [c[0] for c in cands_per_kf]
    return side, np.stack([c.qpos for c in chosen], axis=0)


def solve_bimanual_trajectory(
    task_or_path: Any,
    config: HandRetargetConfig = HandRetargetConfig(),
    frames: np.ndarray | list[int] | None = None,
    progress_dir: Path | None = None,
) -> BimanualTrajectoryResult:
    """Run global keyframe-Viterbi + PCHIP/SO(3) spline + 50Hz bimanual polish."""
    t_start = time.perf_counter()
    if progress_dir is not None:
        Path(progress_dir).mkdir(parents=True, exist_ok=True)
    raw_ev_pair, oracle = extract_bimanual_evidence(task_or_path, config=config)
    total_raw = len(raw_ev_pair["left"].frames)
    contiguous_full = frames is None
    ids = np.arange(total_raw, dtype=np.int64) if frames is None else np.asarray(frames, dtype=np.int64)
    ev_pair = {side: _slice_evidence(raw_ev_pair[side], ids) for side in ("left", "right")}
    n_frames = len(ids)
    fps = float(ev_pair["left"].fps)

    hands = {side: HandModel(side) for side in ("left", "right")}
    anatomies = {side: HandPalmarAnatomy(hands[side]) for side in ("left", "right")}
    bimanual_col = BimanualCollisionOracle(hands)
    # --- Stage 1: Global Keyframe Multi-Seed Search & Viterbi Basin Selection ---
    if contiguous_full and n_frames > 3:
        kf_indices = select_adaptive_keyframes(ev_pair, config)
    else:
        kf_indices = np.arange(n_frames, dtype=np.int64)

    global _SIDE_VITERBI_CTX
    kf_qpos: dict[str, np.ndarray] = {}
    _SIDE_VITERBI_CTX = (ev_pair, oracle, kf_indices, contiguous_full, fps, config)
    try:
        if len(kf_indices) >= 12:
            with ProcessPoolExecutor(max_workers=2, mp_context=get_context("fork")) as side_pool:
                for side, q_arr in side_pool.map(_solve_side_keyframe_viterbi, ("left", "right")):
                    kf_qpos[side] = q_arr
        else:
            for s_name in ("left", "right"):
                side, q_arr = _solve_side_keyframe_viterbi(s_name)
                kf_qpos[side] = q_arr
    finally:
        _SIDE_VITERBI_CTX = None

    # Resolve any inter-hand proximity directly on keyframes before spline interpolation:
    for m, kf in enumerate(kf_indices):
        q_l, q_r = kf_qpos["left"][m], kf_qpos["right"][m]
        wrist_dist = float(np.linalg.norm(q_l[:3] - q_r[:3]))
        viol_hh, _ = bimanual_col.max_violation(q_l, q_r, config.inter_hand_clearance_m)
        if viol_hh > 0.0 or wrist_dist < config.inter_hand_active_dist_m:
            objs_kf = {
                s: SingleHandFrameObjective(
                    hands[s], anatomies[s], oracle, ev_pair[s], int(kf), config
                )
                for s in ("left", "right")
            }
            x_pair = {s: objs_kf[s].qpos_to_x(kf_qpos[s][m]) for s in ("left", "right")}
            low_pair = {s: objs_kf[s].low for s in ("left", "right")}
            high_pair = {s: objs_kf[s].high for s in ("left", "right")}
            q_bi, _, _, _ = solve_bimanual_frame(
                objs_kf,
                bimanual_col,
                x_pair,
                low_pair,
                high_pair,
                config,
                use_temporal_prior=False,
                max_nfev=config.keyframe_max_nfev,
            )
            kf_qpos["left"][m] = q_bi["left"]
            kf_qpos["right"][m] = q_bi["right"]

    # --- Stage 2: Shape-Preserving PCHIP + SO(3) Dense Trajectory Warm-Start ---
    if contiguous_full and n_frames > len(kf_indices):
        spline_qpos = {
            side: interpolate_qpos_spline(hands[side], kf_indices, kf_qpos[side], n_frames, fps)
            for side in ("left", "right")
        }
    else:
        spline_qpos = {side: kf_qpos[side].copy() for side in ("left", "right")}

    # Measure the dense interpolant against current-frame evidence. Only a
    # violated observation or collision needs a new nonlinear solve. The
    # subsequent full-body solve enforces native joint speeds and mimic limits.
    local_poses = {side: poses.copy() for side, poses in spline_qpos.items()}
    rep_grid = {side: [] for side in hands}
    for t in range(n_frames):
        objectives, seeds, records = {}, {}, {}
        for side, hand in hands.items():
            ev = ev_pair[side]
            obj = SingleHandFrameObjective(hand, anatomies[side], oracle, ev, t, config)
            x = np.clip(obj.qpos_to_x(spline_qpos[side][t]), obj.low + 1e-7, obj.high - 1e-7)
            _, _, meta = obj.evaluate(x)
            active = ev.patch_weights[t] >= config.upstream_hand_gate_thresh
            gap = np.max(np.abs(np.asarray(meta["patch_surf_dists"])[active]), initial=0.)
            candidate = None
            if meta["max_depth"] > .0008 or meta["finger_order_viol"] > .0008 or gap > config.surf_contact_sigma_m:
                candidate = run_single_trf_with_continuation(
                    obj, x, obj.low, obj.high, use_temporal_prior=False, max_nfev=config.polish_max_nfev)
                x, meta = candidate.x, candidate.meta
            local_poses[side][t] = hand.data.qpos
            objectives[side], seeds[side] = obj, x
            report = _format_frame_report(hand, ev, t, meta, nfev=candidate.nfev if candidate else 0,
                                          success=candidate.success if candidate else None, bimanual_resolved=False)
            report["fit_mode"] = "surface_fit" if candidate else "verified_interpolation"
            records[side] = report
        violation, _ = bimanual_col.max_violation(local_poses["left"][t], local_poses["right"][t],
                                                  config.inter_hand_clearance_m)
        if violation > 0:
            poses, meta, nfev, ok = solve_bimanual_frame(
                objectives, bimanual_col, seeds, {s: o.low for s, o in objectives.items()},
                {s: o.high for s, o in objectives.items()}, config, use_temporal_prior=False,
                max_nfev=config.polish_max_nfev)
            for side, hand in hands.items():
                local_poses[side][t] = poses[side]
                records[side] = _format_frame_report(hand, ev_pair[side], t, meta[side],
                                                     nfev=nfev, success=ok, bimanual_resolved=True)
                records[side]["fit_mode"] = "bimanual_contact"
        for side in hands:
            rep_grid[side].append(records[side])
        if progress_dir is not None and (t % 20 == 0 or t + 1 == n_frames):
            save(progress_dir / "progress.json", {"completed": t + 1, "total": n_frames})

    # Transform object-local trajectories to world coordinates:
    obj_q = ev_pair["left"].object_qpos
    rot_obj = Rotation.from_quat(obj_q[:, 3:7], scalar_first=True)
    world_poses: dict[str, np.ndarray] = {}
    for side in ("left", "right"):
        loc = local_poses[side]
        wld = loc.copy()
        wld[:, :3] = rot_obj.apply(loc[:, :3]) + obj_q[:, :3]
        wld[:, 3:7] = (rot_obj * Rotation.from_quat(loc[:, 3:7], scalar_first=True)).as_quat(scalar_first=True)
        world_poses[side] = wld

    frame_reports: list[dict[str, Any]] = []
    for side in ("left", "right"):
        for t, src_frame in enumerate(ev_pair[side].frames):
            frame_reports.append({"side": side, "frame": int(src_frame), **rep_grid[side][t]})

    # Compute exact inter-hand penetration across all solved frames:
    max_hh_pen_m = 0.0
    for t in range(n_frames):
        _, pen_t = bimanual_col.max_violation(
            local_poses["left"][t], local_poses["right"][t], config.inter_hand_clearance_m
        )
        max_hh_pen_m = max(max_hh_pen_m, pen_t)

    elapsed_s = float(time.perf_counter() - t_start)
    summary = {
        "frames": int(n_frames),
        "keyframes": int(len(kf_indices)),
        "elapsed_sec": round(elapsed_s, 3),
        "convex_object_penetration_max_m": float(
            max((r["convex_object_penetration_m"] for r in frame_reports), default=0.0)
        ),
        "native_self_penetration_max_m": float(
            max((r["native_self_penetration_m"] for r in frame_reports), default=0.0)
        ),
        "inter_hand_penetration_max_m": float(max_hh_pen_m),
        "clearance_violation_max_m": float(
            max((r["clearance_violation_m"] for r in frame_reports), default=0.0)
        ),
    }

    return BimanualTrajectoryResult(
        frames=ev_pair["left"].frames,
        fps=fps,
        object_qpos=obj_q,
        left_qpos_world=world_poses["left"],
        right_qpos_world=world_poses["right"],
        left_qpos_local=local_poses["left"],
        right_qpos_local=local_poses["right"],
        left_joint_names=np.array(hands["left"].names),
        right_joint_names=np.array(hands["right"].names),
        left_active=np.max(ev_pair["left"].patch_weights, axis=1) > 0.05,
        right_active=np.max(ev_pair["right"].patch_weights, axis=1) > 0.05,
        left_contact_weights=ev_pair["left"].patch_weights[:, DIST_PATCH_SLICE],
        right_contact_weights=ev_pair["right"].patch_weights[:, DIST_PATCH_SLICE],
        left_patch_weights=ev_pair["left"].patch_weights,
        right_patch_weights=ev_pair["right"].patch_weights,
        keyframe_indices=kf_indices,
        frame_reports=frame_reports,
        summary=summary,
    )


def save_trajectory_outputs(
    result: BimanualTrajectoryResult,
    task_path: Path,
    output_dir: Path,
    *,
    representatives_only: bool = False,
) -> dict[str, Any]:
    """Write `hand_trajectory.npz`, `report.json`, `summary.json`, and `lineage.json`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_dir / "hand_trajectory.npz",
        frames=result.frames,
        fps=np.array(result.fps),
        object_qpos=result.object_qpos,
        left_qpos=result.left_qpos_world,
        left_object_local_qpos=result.left_qpos_local,
        left_joint_names=result.left_joint_names,
        left_active=result.left_active,
        left_contact_weights=result.left_contact_weights,
        left_patch_weights=result.left_patch_weights,
        right_qpos=result.right_qpos_world,
        right_object_local_qpos=result.right_qpos_local,
        right_joint_names=result.right_joint_names,
        right_active=result.right_active,
        right_contact_weights=result.right_contact_weights,
        right_patch_weights=result.right_patch_weights,
        keyframe_indices=result.keyframe_indices,
    )
    save(output_dir / "report.json", result.frame_reports)
    save(output_dir / "summary.json", {"task": str(Path(task_path).resolve()), **result.summary})
    save(
        output_dir / "lineage.json",
        {
            "task": str(task_path),
            "source": "canonical human mesh/hands and 12-patch palmar contact topology",
            "solver": "agibot_a3.hand_retarget.v2_12patch_viterbi_spline",
            "robot_joint_seed_from_g1_or_xhand": False,
            "representatives_only": bool(representatives_only),
            "visual_review_required": True,
            "scene_collision_review_required": True,
            "summary": result.summary,
        },
    )
    print(json.dumps({"task": str(task_path), **result.summary}), flush=True)
    return result.summary


def downsample_hand_trajectory_to_task(
    hands_50hz_path: str | Path,
    target_task_path: str | Path,
    output_dir: str | Path,
) -> Path:
    """Downsample a solved 50 Hz `hand_trajectory.npz` onto canonical source-rate task frames (~30 Hz)."""
    h50 = dict(np.load(hands_50hz_path))
    task_src = load_task(Path(target_task_path))
    hum_src = np.load(task_src.inputs.human_motion)
    obj_src = np.load(task_src.inputs.object_motion)

    frames_src = np.asarray(hum_src["frames"])
    fps_src = float(task_src.fps)
    fps_50 = float(np.asarray(h50["fps"]).reshape(-1)[0])
    n_src = len(frames_src)
    n_50 = len(h50["frames"])

    t_50 = np.arange(n_50, dtype=np.float64) / fps_50
    t_src = np.clip(np.arange(n_src, dtype=np.float64) / fps_src, 0.0, t_50[-1])

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_npz: dict[str, Any] = {
        "frames": frames_src,
        "fps": np.array(fps_src),
        "object_qpos": np.asarray(obj_src["qpos"], dtype=np.float64),
    }

    nearest_idx = np.clip(np.rint(t_src * fps_50).astype(int), 0, n_50 - 1)
    for side in ("left", "right"):
        hand = HandModel(side)
        q50 = np.asarray(h50[f"{side}_qpos"], dtype=np.float64)
        pos_src = interp1d(t_50, q50[:, :3], axis=0)(t_src)
        quat_src = Slerp(t_50, Rotation.from_quat(q50[:, 3:7], scalar_first=True))(t_src).as_quat(
            scalar_first=True
        )
        act_cols = [hand.names.index(n) for n in hand.active]
        act_50 = q50[:, 7:][:, act_cols]
        act_src = np.clip(interp1d(t_50, act_50, axis=0)(t_src), hand.low[None, :], hand.high[None, :])
        phys_src = act_src @ hand.coupling.T

        out_npz[f"{side}_qpos"] = np.hstack([pos_src, quat_src, phys_src])
        out_npz[f"{side}_joint_names"] = np.array(hand.names)
        out_npz[f"{side}_active"] = np.asarray(h50[f"{side}_active"])[nearest_idx]

    out_file = out_dir / "hand_trajectory.npz"
    np.savez_compressed(out_file, **out_npz)
    save(
        out_dir / "lineage.json",
        {
            "task": str(target_task_path),
            "source_50hz_hand_trajectory": str(Path(hands_50hz_path).resolve()),
            "solver": "agibot_a3.hand_retarget.downsampled_from_50hz",
            "robot_joint_seed_from_g1_or_xhand": False,
        },
    )
    return out_file
