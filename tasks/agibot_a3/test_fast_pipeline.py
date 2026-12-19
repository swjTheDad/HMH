"""Unit tests for forward-only SQP merit equivalence, early stopping, and 50Hz->source hand downsampling."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import pytest

from human2robot.data.contracts import load_task
from tasks.agibot_a3.hand_model import HandModel
from tasks.agibot_a3.hand_retarget.pipeline import downsample_hand_trajectory_to_task
from tasks.agibot_a3.scene import assemble, prepare_backend
from tasks.shared_trajectory.evaluation import executor
from tasks.shared_trajectory.optimizer import ConstrainedTrajectory, Settings

_REPO_ROOT = Path(__file__).resolve().parents[2]
WS = Path(
    os.environ.get(
        "A3_TEST_WORKSPACE_DIR",
        str(_REPO_ROOT.parent / "a3-supermimic-workspace"),
    )
)
pytestmark = pytest.mark.skipif(
    not (WS / "runs" / "stage_a_clean_v2").is_dir(),
    reason=f"Stage A benchmark workspace not available under {WS}",
)


def test_downsample_hand_trajectory_to_task_mimic_and_limits() -> None:
    h50 = WS / "runs" / "stage_a_clean_v2" / "t2_01" / "hands_50hz" / "hand_trajectory.npz"
    src_task = WS / "data" / "tasks_shared" / "t2_01" / "task.json"
    with tempfile.TemporaryDirectory() as tmp:
        out_npz_path = downsample_hand_trajectory_to_task(h50, src_task, Path(tmp) / "hands_src")
        d = dict(np.load(out_npz_path))
        obj = np.load(load_task(src_task).inputs.object_motion)
        np.testing.assert_array_equal(d["frames"], obj["frames"])
        np.testing.assert_allclose(d["object_qpos"], obj["qpos"], atol=0.0)
        for side in ("left", "right"):
            hand = HandModel(side)
            q = d[f"{side}_qpos"]
            assert q.shape == (len(obj["frames"]), 7 + len(hand.names))
            norms = np.linalg.norm(q[:, 3:7], axis=1)
            np.testing.assert_allclose(norms, 1.0, atol=1e-12)
            act_cols = [hand.names.index(n) for n in hand.active]
            act = q[:, 7:][:, act_cols]
            assert np.all(act >= hand.low[None, :] - 1e-9)
            assert np.all(act <= hand.high[None, :] + 1e-9)
            np.testing.assert_allclose(q[:, 7:], act @ hand.coupling.T, atol=1e-12)


def test_evaluate_forward_exact_equivalence_single_and_parallel() -> None:
    h50 = WS / "runs" / "stage_a_clean_v2" / "t2_01" / "hands_50hz" / "hand_trajectory.npz"
    src_task = WS / "data" / "tasks_shared" / "t2_01" / "task.json"
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        h_src = downsample_hand_trajectory_to_task(h50, src_task, tmp_path / "hands_src")
        task = assemble(src_task, h_src, tmp_path / "body_test")
        backend, provider, targets, raw = prepare_backend(task, tmp_path / "body_test" / "backend")
        settings = Settings(
            iterations=4,
            evaluation_workers=4,
            wrist_position_tolerance=0.02,
            wrist_axis_tolerance=0.10,
        )
        opt = ConstrainedTrajectory(backend, provider, raw, targets, settings)
        rng = np.random.default_rng(42)
        q_test = opt.initial.copy()
        q_test[:, :2] += rng.normal(0.0, 0.008, size=q_test[:, :2].shape)
        anchors_test = opt.anchors.copy() + rng.normal(0.0, 0.005, size=opt.anchors.shape)

        # Single-process reference linearization vs forward-only evaluation:
        obj_lin, con_lin, hard_lin, _, _ = opt.linearize(q_test, anchors_test)
        rhs_lin = np.asarray(obj_lin.lower)
        err_lin = opt.residuals(con_lin)
        vel_lin = float(opt.residuals(hard_lin).max(initial=0.0))

        obj_sq_fwd, err_fwd, vel_fwd = opt.evaluate_forward(q_test, anchors_test)
        np.testing.assert_allclose(obj_sq_fwd, float(rhs_lin @ rhs_lin), rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(err_fwd, err_lin, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(vel_fwd, vel_lin, rtol=1e-11, atol=1e-11)

        # Parallel process-pool evaluation equivalence:
        with executor(opt, settings.evaluation_workers) as pool:
            opt.pool = pool
            try:
                obj_sq_par, err_par, vel_par = opt.evaluate_forward(q_test, anchors_test)
            finally:
                opt.pool = None
        np.testing.assert_allclose(obj_sq_par, float(rhs_lin @ rhs_lin), rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(err_par, err_lin, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(vel_par, vel_lin, rtol=1e-11, atol=1e-11)


def test_anchor_yaw_branch_cut_geodesic() -> None:
    from tasks.shared_trajectory.footsteps import anchor_error

    # Prior unwrapped across +pi (+234.2 deg) vs arctan2 principal sheet (-132.8 deg) = +7.0 deg, NOT +367.0 deg:
    prior = np.array([-0.69, -0.87, np.radians(234.2)])
    current = np.array([-0.69, -0.87, np.radians(-132.8)])
    err = anchor_error(prior, current)
    np.testing.assert_allclose(np.degrees(err[2]), 7.0, atol=1e-9)

