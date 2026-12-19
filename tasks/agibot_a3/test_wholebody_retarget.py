"""Mechanical, differential and full-clip export checks for clean A3 retargeting."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from human2robot.physics.reference import velocities
from tasks.agibot_a3.assets import OUTPUT
from tasks.agibot_a3.hand_model import HandModel
from tasks.agibot_a3.wholebody_retarget import WholeBodyIndexMap, WholeBodyRetargetConfig
from tasks.agibot_a3.wholebody_retarget.exporter import export_and_validate_reference
from tasks.agibot_a3.wholebody_retarget.kinematics import (
    FREE_NQ,
    FREE_NV,
    QUAT,
    SIDES,
    XYZ,
    WholeBodySceneCollisionBarrier,
    body_pose_and_palm_jacobians,
    build_wholebody_index_map,
    project_coupled_hand_trajectories,
    quat_error_rotvec_wxyz,
)
from tasks.agibot_a3.wholebody_retarget.solver import solve_wholebody_trajectory
from tasks.shared_trajectory.optimizer import Settings

_REPO_ROOT = Path(__file__).resolve().parents[2]
_RUN_CANDIDATES = (
    _REPO_ROOT / "runs",
    _REPO_ROOT.parent / "runs",
    _REPO_ROOT.parent / "a3-supermimic-workspace" / "runs",
)
RUNS = Path(
    os.environ.get(
        "A3_TEST_RUNS_DIR",
        str(next((c for c in _RUN_CANDIDATES if c.is_dir()), _RUN_CANDIDATES[0])),
    )
)
pytestmark = pytest.mark.skipif(
    not (RUNS / "stage_a_shared").is_dir(),
    reason=f"Stage A benchmark fixtures not available under {RUNS}",
)
CLIPS = ("t2_02", "t3_05")


@dataclass
class _Clip:
    model: mujoco.MjModel
    reference_dir: Path
    reference: dict[str, np.ndarray]
    hands_path: Path
    hands: dict[str, np.ndarray]
    policy: dict[str, Any]


def _load_clip(name: str) -> _Clip:
    selected = json.loads((RUNS / "stage_a_shared" / name / "selected.json").read_text())
    ref = Path(selected["reference_dir"])
    hands = RUNS / "stage_a_clean_v1" / name / "hands_50hz" / "hand_trajectory.npz"
    with np.load(ref / "robot_reference.npz") as prior, np.load(hands) as clean:
        return _Clip(
            mujoco.MjModel.from_binary_path(str(ref / "scene.mjb")),
            ref,
            dict(prior),
            hands,
            dict(clean),
            json.loads((Path(selected["body_dir"]) / "backend/scene_policy.json").read_text()),
        )


@pytest.fixture(scope="module")
def manifest() -> dict[str, Any]:
    return json.loads((OUTPUT / "manifest.json").read_text())


@pytest.fixture(scope="module")
def box() -> _Clip:
    return _load_clip(CLIPS[0])


def test_index_map_and_mechanical_bounds(box: _Clip, manifest: dict[str, Any]) -> None:
    model = box.model
    cfg = WholeBodyRetargetConfig(joint_limit_margin_rad=0.001)
    idx = build_wholebody_index_map(model, manifest, cfg)
    assert idx.opt_dofs.shape == (35,)
    assert idx.hinge_qpos_adrs.shape == idx.hinge_opt_dofs.shape == (29,)
    assert np.unique(idx.opt_dofs).size == len(idx.opt_dofs)
    np.testing.assert_array_equal(idx.opt_dofs, np.r_[np.arange(FREE_NV), idx.hinge_opt_dofs])
    groups = (idx.upper_opt_cols, idx.leg_opt_cols)
    assert tuple(map(len, groups)) == (17, 12)
    np.testing.assert_array_equal(np.concatenate(groups), np.arange(FREE_NV, len(idx.opt_dofs)))
    for col in idx.leg_opt_cols:
        assert any(token in idx.hinge_names[col - FREE_NV] for token in ("_hip_", "_knee_", "_ankle_"))
    joints = [model.joint("robot/" + n).id for n in idx.hinge_names]
    np.testing.assert_array_equal(idx.hinge_qpos_adrs, model.jnt_qposadr[joints])
    np.testing.assert_array_equal(idx.hinge_opt_dofs, model.jnt_dofadr[joints])
    limits = [manifest["joint_limits"][name] for name in idx.hinge_names]
    np.testing.assert_array_equal(
        idx.hinge_lower, np.array([r["lower"] for r in limits]) + cfg.joint_limit_margin_rad
    )
    np.testing.assert_array_equal(
        idx.hinge_upper, np.array([r["upper"] for r in limits]) - cfg.joint_limit_margin_rad
    )
    np.testing.assert_array_equal(idx.hinge_vmax, [r["velocity"] for r in limits])
    neck = [model.joint(f"robot/{n}").qposadr[0] for n in ("head_yaw_joint", "ultra_head_pitch_joint")]
    np.testing.assert_array_equal(idx.neck_qpos_adrs, neck)
    parts = [np.arange(FREE_NQ), idx.hinge_qpos_adrs, idx.neck_qpos_adrs]
    for side in SIDES:
        h = HandModel(side)
        assert len(idx.hand_qpos_adrs[side]) == 16
        assert len(idx.hand_active_cols[side]) == 10
        np.testing.assert_array_equal(
            idx.hand_qpos_adrs[side], [model.joint("robot/" + n).qposadr[0] for n in h.names]
        )
        np.testing.assert_array_equal(np.array(h.names)[idx.hand_active_cols[side]], h.active)
        parts.append(idx.hand_qpos_adrs[side])
    obj = next(
        j
        for j in range(model.njnt)
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE and not model.joint(j).name.startswith("robot/")
    )
    assert idx.object_qpos_adr == model.jnt_qposadr[obj] and idx.object_dof_adr == model.jnt_dofadr[obj]
    parts.append(idx.object_qpos_adr + np.arange(FREE_NQ))
    assert np.unique(np.concatenate(parts)).size == sum(map(len, parts))


def _finite_difference(
    model: mujoco.MjModel, q: np.ndarray, dofs: np.ndarray, value: Callable[[np.ndarray], np.ndarray]
) -> np.ndarray:
    eps = 1e-6
    columns = []
    for dof in dofs:
        v = np.zeros(model.nv)
        v[dof] = 1
        plus, minus = q.copy(), q.copy()
        mujoco.mj_integratePos(model, plus, v, eps)
        mujoco.mj_integratePos(model, minus, v, -eps)
        columns.append((value(plus) - value(minus)) / (2 * eps))
    return np.column_stack(columns)


def test_palm_and_world_rotation_jacobians(box: _Clip) -> None:
    m = box.model
    data = mujoco.MjData(m)
    q = box.reference["qpos"][len(box.reference["qpos"]) // 2]
    r = Rotation.from_rotvec([0.4, -0.7, 0.1])
    for side in SIDES:
        body = m.body(f"robot/{side}_wrist_yaw_link").id
        offset = np.asarray(getattr(WholeBodyRetargetConfig(), f"palm_center_local_{side}"))
        data.qpos[:] = q
        mujoco.mj_kinematics(m, data)
        pos, quat, jp, jr, palm, j_palm = body_pose_and_palm_jacobians(m, data, body, offset)
        assert body_pose_and_palm_jacobians(m, data, body)[-2:] == (None, None)
        np.testing.assert_allclose(palm, pos + Rotation.from_quat(quat, scalar_first=True).apply(offset))
        target = (r * Rotation.from_quat(quat, scalar_first=True)).as_quat(scalar_first=True)
        for cover in (-1, 1):
            np.testing.assert_allclose(
                quat_error_rotvec_wxyz(cover * target, quat), r.as_rotvec(), atol=1e-14
            )

        def fk(pose: np.ndarray) -> np.ndarray:
            data.qpos[:] = pose
            mujoco.mj_kinematics(m, data)
            point = data.xpos[body] + data.xmat[body].reshape(3, 3) @ offset
            return np.r_[data.xpos[body], quat_error_rotvec_wxyz(data.xquat[body], quat), point]

        numerical = _finite_difference(m, q, np.arange(m.nv), fk)
        np.testing.assert_allclose(np.vstack((jp, jr, j_palm)), numerical, atol=1e-6, rtol=0)


def test_coupled_finger_range_speed_endpoints_and_order(box: _Clip, manifest: dict[str, Any]) -> None:
    cfg = WholeBodyRetargetConfig()
    idx = build_wholebody_index_map(box.model, manifest)
    manifest = deepcopy(manifest)
    count, fps = 15, 50.0
    inputs: dict[str, np.ndarray] = {}
    for side in SIDES:
        hand = HandModel(side)
        active = np.tile((hand.low + hand.high) / 2, (count, 1))
        child, rule = next((n, r) for n, r in manifest["mimic"].items() if n in hand.names)
        parent = hand.active.index(rule["joint"])
        center = active[0, parent] * float(rule["multiplier"])
        # A passive link alone supplies both the tightest position interval and speed.
        manifest["joint_limits"][child].update(lower=center - 0.02, upper=center + 0.02, velocity=0.07)
        active[count // 2, parent] = hand.high[parent] + 1
        q = np.zeros((count, hand.model.nq))
        q[:, QUAT.start] = 1
        q[:, FREE_NQ:] = (active @ hand.coupling.T)[:, ::-1]
        inputs[f"{side}_joint_names"] = np.array(hand.names[::-1])
        inputs[f"{side}_qpos"] = q
    snapshot = {k: v.copy() for k, v in inputs.items()}
    out = project_coupled_hand_trajectories(inputs, idx, manifest, fps, cfg)
    for side in SIDES:
        hand = HandModel(side)
        q = out[side]
        assert q.shape == (count, len(hand.names))
        np.testing.assert_allclose(q[[0, -1]], inputs[f"{side}_qpos"][[0, -1], FREE_NQ:][:, ::-1], atol=1e-15)
        for i, name in enumerate(hand.names):
            lim = manifest["joint_limits"][name]
            assert q[:, i].min() >= lim["lower"] + cfg.joint_limit_margin_rad - 1e-15
            assert q[:, i].max() <= lim["upper"] - cfg.joint_limit_margin_rad + 1e-15
            assert np.abs(np.diff(q[:, i])).max() * fps <= lim["velocity"] * cfg.velocity_limit_scale + 1e-13
            if name in manifest["mimic"]:
                rule = manifest["mimic"][name]
                np.testing.assert_allclose(
                    q[:, i],
                    float(rule["multiplier"]) * q[:, hand.names.index(rule["joint"])],
                    atol=1e-15,
                    rtol=0,
                )
    for k, values in inputs.items():
        np.testing.assert_array_equal(values, snapshot[k])


@pytest.mark.parametrize("clearance", [-0.00015, 0.00015])
def test_barrier_jacobians_and_zero_margin_contact_modes(tmp_path: Path, clearance: float) -> None:
    # The sphere-plane distance has unique witnesses on either side of zero. A second
    # sphere on the pelvis gives an independent, smooth, native robot-self contact.
    model = mujoco.MjModel.from_xml_string("""
    <mujoco><worldbody><geom name="surface" type="plane" size="1 1 .01"/>
      <body name="robot/pelvis"><freejoint name="robot/root"/>
        <geom name="robot/shell" type="sphere" size=".02" pos=".17 .0394 0"/>
        <body name="robot/arm"><joint name="robot/shoulder" axis="0 0 1"/>
          <inertial pos="0 0 0" mass=".1" diaginertia=".01 .01 .01"/>
          <body name="robot/wrist" pos=".12 0 0"><joint name="robot/wrist_joint" axis="0 1 0"/>
            <geom name="robot/probe" type="sphere" size=".02" pos=".05 0 0"/>
          </body></body></body></worldbody></mujoco>
    """)
    scene = tmp_path / "scene.mjb"
    mujoco.mj_saveModel(model, str(scene))
    cfg = WholeBodyRetargetConfig()
    regions = [{"id": "hand", "geoms": ["robot/probe"]}, {"id": "ground", "geoms": ["surface"]}]
    phases = [{"id": mode, "start": i, "end": i + 1} for i, mode in enumerate(("allow", "avoid"))]
    rules = [
        dict(
            id=p["id"],
            mode=p["id"],
            a="hand",
            b="ground",
            phases=[p["id"]],
            load_bearing=False,
            clearance_m=0.0,
            penetration_tolerance_m=0.0,
        )
        for p in phases
    ]
    policy = {
        "task": {"scene": str(scene), "robot_root": "robot/pelvis", "regions": regions},
        "program": {"default_clearance_m": 0, "phases": phases, "contacts": rules},
    }
    # This small analytical model uses the same free-root and hinge tangent coordinates.
    hinge = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE)
    idx = WholeBodyIndexMap(
        pelvis_body_id=model.body("robot/pelvis").id,
        foot_body_ids={},
        wrist_body_ids={"left": model.body("robot/wrist").id},
        object_qpos_adr=-1,
        object_dof_adr=-1,
        opt_dofs=np.arange(model.nv),
        leg_opt_cols=np.array([], int),
        upper_opt_cols=model.jnt_dofadr[hinge],
        hinge_opt_dofs=model.jnt_dofadr[hinge],
        hinge_qpos_adrs=model.jnt_qposadr[hinge],
        hinge_names=tuple(model.joint(j).name for j in hinge),
        hinge_lower=np.full(len(hinge), -np.inf),
        hinge_upper=np.full(len(hinge), np.inf),
        hinge_vmax=np.full(len(hinge), np.inf),
        neck_qpos_adrs=np.array([], int),
        hand_qpos_adrs={},
        hand_active_cols={},
    )
    barrier = WholeBodySceneCollisionBarrier(model, idx, policy, cfg)
    q = model.qpos0.copy()
    q[2] = model.geom("robot/probe").size[0] + clearance
    for t, margin in enumerate((0.0004, cfg.scene_collision_margin_m)):
        ev = barrier.evaluate(q, t)
        expected = [
            cfg.scene_collision_margin_m - clearance,
            margin - clearance,
            cfg.self_collision_margin_m + 0.0006,
        ]
        np.testing.assert_allclose(ev.residual, expected, atol=1e-12)
        assert ev.self_penetration == pytest.approx(0.0006)
        numerical = _finite_difference(
            model, q, idx.opt_dofs, lambda pose: barrier.evaluate(pose, t).residual
        )
        np.testing.assert_allclose(ev.jacobian, numerical, atol=1e-6, rtol=0)


def test_convex_mesh_barrier_jacobian_on_real_grasp(box: _Clip, manifest: dict[str, Any]) -> None:
    idx = build_wholebody_index_map(box.model, manifest)
    cfg = WholeBodyRetargetConfig()
    barrier = WholeBodySceneCollisionBarrier(box.model, idx, box.policy)
    t = len(box.reference["frames"]) // 2
    pose = box.reference["qpos"][t].copy()
    for side, q in project_coupled_hand_trajectories(box.hands, idx, manifest, 50.0, cfg).items():
        pose[idx.hand_qpos_adrs[side]] = q[t]
    ev = barrier.evaluate(pose, t)
    assert len(ev.residual) and ev.residual.max() > cfg.scene_collision_margin_m
    numeric = _finite_difference(box.model, pose, idx.opt_dofs, lambda p: barrier.evaluate(p, t).residual)
    np.testing.assert_allclose(ev.jacobian, numeric, atol=1e-5, rtol=0)


def test_single_frame_normalizes_object_and_locks_neck(box: _Clip, manifest: dict[str, Any]) -> None:
    idx = build_wholebody_index_map(box.model, manifest)
    prior = box.reference["qpos"][:1].copy()
    prior[:, idx.neck_qpos_adrs] = 0.12
    hands = {k: box.hands[k][:1].copy() for k in ("left_qpos", "right_qpos", "object_qpos")}
    unit = hands["object_qpos"][:, QUAT].copy()
    hands["object_qpos"][:, QUAT] *= -2.0
    result = solve_wholebody_trajectory(box.model, prior, hands, box.policy, manifest)
    adr = idx.object_qpos_adr
    np.testing.assert_allclose(result.qpos[:, adr : adr + FREE_NQ][:, QUAT], -unit, atol=1e-14)
    np.testing.assert_array_equal(hands["object_qpos"][:, QUAT], -2 * unit)
    np.testing.assert_array_equal(result.qpos[:, idx.neck_qpos_adrs], 0)
    np.testing.assert_array_equal(prior[:, idx.neck_qpos_adrs], 0.12)
    np.testing.assert_array_equal(velocities(box.model, result.qpos, result.fps), 0)


@pytest.mark.integration
@pytest.mark.parametrize("episode", CLIPS)
def test_full_clip_solve_and_export(episode: str, tmp_path: Path, manifest: dict[str, Any]) -> None:
    clip = _load_clip(episode)
    m, source = clip.model, clip.reference
    cfg = WholeBodyRetargetConfig()
    fps = float(source["fps"])
    prior = source["qpos"].copy()
    result = solve_wholebody_trajectory(
        m,
        prior,
        clip.hands,
        clip.policy,
        manifest,
        fps=fps,
        source_frame=source["source_frame"],
        original_source_frame=source["original_source_frame"],
        original_source_fps=float(source["original_source_fps"]),
        config=cfg,
    )
    idx = build_wholebody_index_map(m, manifest, cfg)
    q = result.qpos
    np.testing.assert_array_equal(prior, source["qpos"])
    np.testing.assert_array_equal(q[:, idx.neck_qpos_adrs], 0)
    assert np.all(q[:, idx.hinge_qpos_adrs] >= idx.hinge_lower - 1e-14)
    assert np.all(q[:, idx.hinge_qpos_adrs] <= idx.hinge_upper + 1e-14)
    assert np.all(
        np.abs(np.diff(q[:, idx.hinge_qpos_adrs], axis=0)) * fps
        <= idx.hinge_vmax * cfg.velocity_limit_scale + 1e-12
    )
    assert (q[:, 2] - prior[:, 2]).max() <= cfg.pelvis_max_lift_above_prior_m + 1e-14
    assert np.abs(q[:, :2] - prior[:, :2]).max() <= cfg.pelvis_max_xy_shift_m + 1e-14
    js = next(j for j in range(m.njnt) if m.jnt_qposadr[j] == idx.object_qpos_adr)
    obj_name, obj_joint = m.joint(js).name.split("/", 1)
    obj_body = m.body(m.jnt_bodyid[js]).name.removeprefix(obj_name + "/")
    output = tmp_path / episode
    validation = export_and_validate_reference(
        m,
        result,
        clip.hands_path,
        clip.policy,
        clip.reference_dir / "scene.zip",
        output,
        object_name=obj_name,
        object_body=obj_body,
        object_free_joint=obj_joint,
    )
    assert validation == json.loads((output / "validation.json").read_text())
    assert validation["kinematic_scene_passed"] is True, validation
    assert validation["mimic_error_max_rad"] < 1e-12
    assert validation["joint_limit_violation_max_rad"] == 0.0
    assert validation["joint_speed_violation_max_rad_s"] == 0.0
    assert validation["scene_violation_max_m"] < 0.002
    assert validation["native_self_penetration_max_m"] < 0.002
    diag = result.diagnostics
    assert diag["scene_violation_max_m"] == pytest.approx(validation["scene_violation_max_m"], abs=1e-8)
    assert diag["self_penetration_max_m"] == pytest.approx(
        validation["native_self_penetration_max_m"], abs=1e-8
    )

    # Measure the actual exported wrists, fingers, feet and timebase independently of solve diagnostics.
    with np.load(output / "robot_reference.npz") as exported, np.load(output / "native_hands.npz") as native:
        np.testing.assert_array_equal(exported["qpos"], q)
        velocity = velocities(m, q, fps)
        np.testing.assert_array_equal(exported["qvel"], velocity)
        assert (
            np.linalg.norm(velocity[:, XYZ], axis=1).max()
            <= Settings.root_velocity_limit * cfg.velocity_limit_scale + 1e-12
        )
        assert (
            np.linalg.norm(velocity[:, XYZ.stop : FREE_NV], axis=1).max()
            <= Settings.root_angular_velocity_limit * cfg.velocity_limit_scale + 1e-12
        )
        for key in ("frames", "source_frame", "original_source_frame", "original_source_fps"):
            np.testing.assert_array_equal(exported[key], source[key])
        np.testing.assert_allclose(
            native["object_qpos"][:, XYZ], clip.hands["object_qpos"][:, XYZ], atol=1e-14
        )
        np.testing.assert_allclose(
            native["object_qpos"][:, QUAT], clip.hands["object_qpos"][:, QUAT], atol=1e-14
        )
        palm_error = []
        for side in SIDES:
            offset = np.asarray(getattr(cfg, f"palm_center_local_{side}"))
            actual, target = native[f"{side}_qpos"], clip.hands[f"{side}_qpos"]

            def palm(wrist: np.ndarray) -> np.ndarray:
                return wrist[:, XYZ] + Rotation.from_quat(wrist[:, QUAT], scalar_first=True).apply(offset)

            palm_error.extend(np.linalg.norm(palm(actual) - palm(target), axis=1))
        assert np.median(palm_error) == pytest.approx(diag["median_palm_pos_err_m"], abs=1e-10)
        assert np.median(palm_error) < 0.004
    feet = list(idx.foot_body_ids.values())
    data = mujoco.MjData(m)

    def foot_positions(poses: np.ndarray) -> np.ndarray:
        result = []
        for pose in poses:
            data.qpos[:] = pose
            mujoco.mj_kinematics(m, data)
            result.append(data.xpos[feet].copy())
        return np.asarray(result)

    foot_error = np.linalg.norm(foot_positions(q) - foot_positions(prior), axis=2).max()
    assert foot_error == pytest.approx(diag["max_foot_pos_err_m"], abs=1e-10)
    assert foot_error < 0.002
