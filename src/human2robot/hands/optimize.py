"""Run the vendored bounded X-Hand optimizer for one converted ParaHome frame."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .retarget_and_optimize import (
    DENSE_CONTACT_SAMPLE_POINTS,
    DENSE_CONTACT_WEIGHT,
    HandResult,
    retarget_and_optimize,
)


def run_optimize(
    work_dir: Path,
    render: bool = False,
    *,
    task_profile: str = "default",
    hand_package: str | Path | None = None,
    joint_bimanual: bool | None = None,
    left_activation_weight: float = 1.0,
    right_activation_weight: float = 1.0,
    bimanual_blend: float = 1.0,
    dense_contact_weight: float = DENSE_CONTACT_WEIGHT,
    dense_contact_sample_points: int = DENSE_CONTACT_SAMPLE_POINTS,
    penetration_weight: float = 0.0,
    penetration_margin_m: float = 0.003,
    penetration_sample_points: int = 32,
    restart_seed: int | None = None,
    wrist_xyz_jitter_m: float = 0.0,
    wrist_rot_jitter_rad: float = 0.0,
    joint_jitter_rad: float = 0.0,
    left_qpos_prior: np.ndarray | None = None,
    right_qpos_prior: np.ndarray | None = None,
    temporal_weight: float = 0.0,
    inactive_retarget_alpha: float = 0.0,
    wrist_rot_prior_weight: float | None = None,
    wrist_rot_temporal_weight: float | None = None,
    joint_pose_prior_weight: float | None = None,
    joint_pose_temporal_weight: float | None = None,
    palm_orient_prior_weight: float | None = None,
) -> dict[str, HandResult]:
    """Optimize both hands and persist ``xhand_grasp.npz`` in ``work_dir``.

    Rendering is intentionally outside this package. The parameter remains for
    compatibility with the ParaHome converter and rejects accidental use.
    """
    if render:
        raise ValueError("The vendored optimizer is headless; render the aggregated trajectory separately")
    work_dir = Path(work_dir)
    mano_npz = work_dir / "mano_pregrasp.npz"
    object_npz = work_dir / "object.npz"
    if not mano_npz.exists() or not object_npz.exists():
        raise FileNotFoundError(f"{work_dir} is missing mano_pregrasp.npz or object.npz")

    if joint_bimanual is None:
        with np.load(mano_npz, allow_pickle=True) as mano:
            joint_bimanual = str(mano.get("category", "")) == "bimanual"

    weights = {}
    optional_weights = {
        "wrist_rot_prior_weight": wrist_rot_prior_weight,
        "wrist_rot_temporal_weight": wrist_rot_temporal_weight,
        "joint_pose_prior_weight": joint_pose_prior_weight,
        "joint_pose_temporal_weight": joint_pose_temporal_weight,
        "palm_orient_prior_weight": palm_orient_prior_weight,
    }
    weights.update({name: value for name, value in optional_weights.items() if value is not None})
    return retarget_and_optimize(
        mano_npz,
        object_npz,
        out_dir=work_dir,
        task_profile=task_profile,
        hand_package=hand_package,
        joint_bimanual=bool(joint_bimanual),
        left_activation_weight=left_activation_weight,
        right_activation_weight=right_activation_weight,
        bimanual_blend=bimanual_blend,
        dense_contact_weight=dense_contact_weight,
        dense_contact_sample_points=dense_contact_sample_points,
        penetration_weight=penetration_weight,
        penetration_margin_m=penetration_margin_m,
        penetration_sample_points=penetration_sample_points,
        restart_seed=restart_seed,
        wrist_xyz_jitter_m=wrist_xyz_jitter_m,
        wrist_rot_jitter_rad=wrist_rot_jitter_rad,
        joint_jitter_rad=joint_jitter_rad,
        left_qpos_prior=left_qpos_prior,
        right_qpos_prior=right_qpos_prior,
        temporal_weight=temporal_weight,
        inactive_retarget_alpha=inactive_retarget_alpha,
        **weights,
    )
