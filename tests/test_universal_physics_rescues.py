"""Unit tests for universal physics rescues (deep-bend yaw, static rest settle, frustum camera)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation


def _write_unit_cube_obj(path: Path, half_xyz: tuple[float, float, float]) -> Path:
    hx, hy, hz = half_xyz
    verts = [
        (-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz),
        (-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz),
    ]
    faces = [
        (1, 2, 3), (1, 3, 4), (5, 7, 6), (5, 8, 7),
        (1, 5, 6), (1, 6, 2), (2, 6, 7), (2, 7, 3),
        (3, 7, 8), (3, 8, 4), (4, 8, 5), (4, 5, 1),
    ]
    lines = [f"v {x} {y} {z}" for x, y, z in verts] + [f"f {a} {b} {c}" for a, b, c in faces]
    path.write_text("\n".join(lines) + "\n")
    return path


def test_yaw_continuous_under_deep_forward_bend() -> None:
    """Closest-Z-rotation yaw must remain smooth even when torso bends past 115 degrees."""
    pytest.importorskip("fcl")
    from tasks.agibot_a3.trajopt_adapter import _yaw
    t = np.linspace(0.0, 1.0, 51)
    true_yaw = np.linspace(-0.4, 0.3, len(t))
    # Smooth pitch sweeping through 115 degrees (well past 90 deg where atan2(R[1,0], R[0,0]) flips)
    pitch = np.radians(115.0 * np.sin(np.pi * t))
    R = Rotation.from_euler("zy", np.column_stack([true_yaw, pitch])).as_matrix()
    yaw = _yaw(R)
    max_step_deg = float(np.degrees(np.max(np.abs(np.diff(yaw)))))
    assert max_step_deg < 3.0, f"Unexpected yaw discontinuity under deep bend: {max_step_deg:.2f} deg"


def test_static_precontact_rest_projection_settles_and_skips_cleanly(tmp_path: Path) -> None:
    """Floating/slightly-tilted static box settles to native free_rest; stable or tumbling boxes are untouched."""
    pytest.importorskip("fcl")
    from tasks.agibot_a3.resample_inputs import _project_static_precontact_rest
    obj_mesh = _write_unit_cube_obj(tmp_path / "box.obj", (0.08, 0.08, 0.15))
    task = SimpleNamespace(
        object=SimpleNamespace(collision_meshes=[obj_mesh], mass_kg=0.85, part_mass_fractions=()),
        environment=(),
    )
    old_time = np.arange(30) / 30.0
    time = np.arange(50) / 50.0
    lw = np.zeros((30, 1), dtype=float)
    lw[15:] = 1.0  # first contact at t = 0.5 s -> frame 25 at 50 Hz
    data = {"left_weights": lw, "right_weights": np.zeros_like(lw)}

    # 1. Already-stable box resting cleanly on z=0.15 -> must return None (exact no-op).
    q_stable = np.zeros((50, 7), dtype=float)
    q_stable[:, 2] = 0.15
    q_stable[:, 3] = 1.0
    out_stable, meta_stable = _project_static_precontact_rest(task, q_stable, data, old_time, time)
    assert meta_stable is None
    assert np.array_equal(out_stable, q_stable)

    # 2. Floating 15 mm + tilted 5 deg static box -> settles cleanly & fades smoothly after first contact.
    q_tilt = np.zeros((50, 7), dtype=float)
    q_tilt[:, 2] = 0.165
    tilt_quat = Rotation.from_euler("x", np.radians(5.0)).as_quat(scalar_first=True)
    q_tilt[:, 3:7] = tilt_quat
    # Move smoothly upward after frame 30 to simulate lift
    q_tilt[30:, 2] += np.linspace(0.0, 0.12, 20)
    out_tilt, meta_tilt = _project_static_precontact_rest(task, q_tilt, data, old_time, time)
    assert meta_tilt is not None and meta_tilt["applied"] is True
    assert meta_tilt["fresh_undamped_free_rest_pos_m"] <= 0.005
    assert meta_tilt["fresh_undamped_free_rest_rot_rad"] <= 0.03
    assert np.allclose(out_tilt[-1], q_tilt[-1])

    # 3. Un-restable 45-deg balanced-on-corner box (> 12 deg tilt) -> must reject & return None.
    q_tip = np.zeros((50, 7), dtype=float)
    q_tip[:, 2] = 0.22
    q_tip[:, 3:7] = Rotation.from_euler("xy", [np.radians(40.0), np.radians(35.0)]).as_quat(scalar_first=True)
    out_tip, meta_tip = _project_static_precontact_rest(task, q_tip, data, old_time, time)
    assert meta_tip is None
    assert np.array_equal(out_tip, q_tip)

    # 4. Box resting on a primitive box support (tabletop at z=0.80) -> must respect support and NOT drop.
    task_box = SimpleNamespace(
        object=SimpleNamespace(collision_meshes=[obj_mesh], mass_kg=0.85, part_mass_fractions=()),
        environment=(
            SimpleNamespace(name="pedestal", kind="box", position=(0.0, 0.0, 0.40), yaw=0.0, half_size=(0.30, 0.30, 0.40)),
        ),
    )
    q_on_box = np.zeros((50, 7), dtype=float)
    q_on_box[:, 2] = 0.95  # bottom at z=0.80 flush on pedestal top
    q_on_box[:, 3] = 1.0
    out_on_box, meta_on_box = _project_static_precontact_rest(task_box, q_on_box, data, old_time, time)
    assert meta_on_box is None
    assert np.array_equal(out_on_box, q_on_box)


def test_choose_front_camera_avoids_occluding_cabinet_wall() -> None:
    """Frustum raycast camera must steer away from a blocking wall placed in front of the robot."""
    pytest.importorskip("mjlab")
    from pipeline.render_release_mp4 import _choose_front_camera
    xml = """
    <mujoco>
      <worldbody>
        <geom name="floor" type="plane" size="5 5 0.1"/>
        <body name="robot/pelvis" pos="0 0 1">
          <freejoint name="robot/free_joint"/>
          <geom name="robot/torso" type="capsule" size="0.1 0.2"/>
        </body>
        <body name="cabinet" pos="0.8 0 1">
          <geom name="cabinet/wall" type="box" size="0.05 1.2 1.2"/>
        </body>
      </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    qref = np.zeros((10, model.nq), dtype=float)
    qref[:, 2] = 1.0
    qref[:, 3] = 1.0  # facing +X (directly into the cabinet wall at x=+0.8)
    az, dist, _el = _choose_front_camera(model, qref, obj_name="")
    # Ideal front-view would be az=180 (looking from +X through the wall); camera must steer clear!
    assert abs(((az - 180.0 + 180.0) % 360.0) - 180.0) >= 45.0
    assert dist >= 2.0
