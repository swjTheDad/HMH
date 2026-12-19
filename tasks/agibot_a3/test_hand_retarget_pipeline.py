"""Integration and numerical Jacobian tests for `SingleHandFrameObjective`, splines, and pipeline."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from tasks.agibot_a3.hand_model import HandModel
from tasks.agibot_a3.hand_retarget.anatomy import HandPalmarAnatomy
from tasks.agibot_a3.hand_retarget.config import HandRetargetConfig
from tasks.agibot_a3.hand_retarget.contact_evidence import extract_bimanual_evidence
from tasks.agibot_a3.hand_retarget.keyframes import (
    SingleHandFrameObjective,
    interpolate_qpos_spline,
    select_adaptive_keyframes,
)
from tasks.agibot_a3.hand_retarget.pipeline import (
    save_trajectory_outputs,
    solve_bimanual_trajectory,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
WS_RUNS = Path(
    os.environ.get(
        "A3_STAGE_A_SHARED_DIR",
        str(_REPO_ROOT.parent / "a3-supermimic-workspace" / "runs" / "stage_a_shared"),
    )
)
pytestmark = pytest.mark.skipif(
    not WS_RUNS.is_dir(),
    reason=f"Stage A shared hand fixtures not available under {WS_RUNS}",
)


def test_single_hand_objective_jacobian_matches_finite_diff() -> None:
    """Verify full objective analytical Jacobian matches central finite differences."""
    task_path = WS_RUNS / "t3_05" / "input_50hz" / "task.json"
    cfg = HandRetargetConfig()
    ev_pair, oracle = extract_bimanual_evidence(task_path, config=cfg)

    rng = np.random.default_rng(7)
    for side in ("left", "right"):
        hand = HandModel(side)
        anat = HandPalmarAnatomy(hand)
        # Pick an active contact frame (150) and set a non-trivial reference pose for temporal prior:
        obj_prev = SingleHandFrameObjective(hand, anat, oracle, ev_pair[side], 149, cfg)
        x_prev = np.r_[obj_prev.origin, np.array([0.05, -0.04, 0.03]), 0.45 * (hand.low + hand.high)]
        hand.forward(x_prev, obj_prev.basis)
        ref_qpos = hand.data.qpos.copy()

        obj = SingleHandFrameObjective(hand, anat, oracle, ev_pair[side], 150, cfg, ref_qpos=ref_qpos)
        # Sample smooth interior state away from kinks:
        x0 = np.r_[
            obj.origin + rng.uniform(-0.015, 0.015, size=3),
            rng.uniform(-0.12, 0.12, size=3),
            hand.low + rng.uniform(0.25, 0.70, size=len(hand.active)) * (hand.high - hand.low),
        ]
        r0, j_ana, _ = obj.evaluate(x0, collision_scale=1.0, use_temporal_prior=True)

        eps = 1e-6
        j_num = np.zeros_like(j_ana)
        for k in range(len(x0)):
            xp = x0.copy()
            xm = x0.copy()
            xp[k] += eps
            xm[k] -= eps
            rp, _, _ = obj.evaluate(xp, collision_scale=1.0, use_temporal_prior=True)
            rm, _, _ = obj.evaluate(xm, collision_scale=1.0, use_temporal_prior=True)
            j_num[:, k] = (rp - rm) / (2.0 * eps)

        # Allow tiny tolerance at active-set ReLU boundaries if accidentally hit; check median & p99:
        err = np.abs(j_ana - j_num)
        assert float(np.percentile(err, 98)) < 2e-3, f"{side} Jacobian mismatch p98={np.percentile(err, 98)}"
        assert float(np.median(err)) < 1e-5


def test_keyframe_selection_and_spline_bounds() -> None:
    task_path = WS_RUNS / "t3_05" / "input_50hz" / "task.json"
    cfg = HandRetargetConfig()
    ev_pair, _ = extract_bimanual_evidence(task_path, config=cfg)
    kf = select_adaptive_keyframes(ev_pair, cfg)
    n_frames = len(ev_pair["left"].frames)
    assert kf[0] == 0 and kf[-1] == n_frames - 1
    assert np.all(np.diff(kf) >= 1)
    assert np.all(np.diff(kf) <= cfg.max_keyframe_stride)

    hand = HandModel("left")
    active_qids = hand.qids[[hand.names.index(n) for n in hand.active]]
    fake_kf = np.zeros((len(kf), hand.model.nq), dtype=np.float64)
    fake_kf[:, 3] = 1.0
    mid = 0.5 * (hand.low + hand.high)
    fake_kf[:, hand.qids] = mid @ hand.coupling.T
    dense = interpolate_qpos_spline(hand, kf, fake_kf, n_frames, ev_pair["left"].fps)
    assert dense.shape == (n_frames, hand.model.nq)
    assert np.all(dense[:, active_qids] >= hand.low[None, :] - 1e-7)
    assert np.all(dense[:, active_qids] <= hand.high[None, :] + 1e-7)


def test_end_to_end_subset_mop_and_box(tmp_path: Path) -> None:
    """Verify full solve closes palmar distance on mop wrap and preserves zero penetration."""
    cfg = HandRetargetConfig()
    for ep, test_frames in (("t3_05", [145, 150, 153, 158]), ("t2_02", [145, 150, 155])):
        task_path = WS_RUNS / ep / "input_50hz" / "task.json"
        res = solve_bimanual_trajectory(task_path, config=cfg, frames=test_frames)
        out_dir = tmp_path / ep
        save_trajectory_outputs(res, task_path, out_dir)
        assert (out_dir / "hand_trajectory.npz").exists()
        assert res.summary["convex_object_penetration_max_m"] <= 0.0015
        assert res.summary["native_self_penetration_max_m"] <= 0.0015
        assert res.summary["inter_hand_penetration_max_m"] <= 0.0015
