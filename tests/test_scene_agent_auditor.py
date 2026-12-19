"""Unit tests for Stage 0c room auditor Stage B compatibility check."""

from __future__ import annotations

from pathlib import Path

from tasks.agibot_a3.scene_agent.auditor import (
    _check_stage_b_environment_specs,
    _resolve_rl_python,
    check_uncovered_visual_obstacles,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_stage_b_environment_spec_check_runs_in_rl_python(tmp_path: Path) -> None:
    """Validating a Stage B room XML succeeds from py-retarget via the RL interpreter."""
    xml_path = tmp_path / "cabinet.xml"
    xml_path.write_text(
        '<mujoco model="cabinet">\n'
        "  <worldbody>\n"
        '    <body name="cabinet" pos="0 0 0">\n'
        '      <geom name="panel_0" type="box" size="0.5 0.5 0.02" pos="0 0 0.02"/>\n'
        "    </body>\n"
        "  </worldbody>\n"
        "</mujoco>\n"
    )
    rl_py = _resolve_rl_python(REPO_ROOT)
    ok, err = _check_stage_b_environment_specs(
        [{"name": "cabinet", "xml": str(xml_path)}],
        REPO_ROOT,
        rl_py,
    )
    assert ok, f"Expected Stage B environment_spec check to pass, got error: {err}"
    assert err is None


def test_stage_b_environment_spec_check_rejects_broken_xml(tmp_path: Path) -> None:
    """Broken MuJoCo XML fails Gate 3 instead of silently passing."""
    bad_xml = tmp_path / "broken.xml"
    bad_xml.write_text("<mujoco><worldbody><geom type='not_a_real_geom'/></worldbody></mujoco>\n")
    rl_py = _resolve_rl_python(REPO_ROOT)
    ok, err = _check_stage_b_environment_specs(
        [{"name": "broken", "xml": str(bad_xml)}],
        REPO_ROOT,
        rl_py,
    )
    assert not ok
    assert err is not None


def test_portable_scene_zip_loads_across_mujoco_versions(tmp_path: Path) -> None:
    """A scene.mjb with a sibling scene.zip loads cleanly in the RL MuJoCo interpreter."""
    import subprocess

    import mujoco

    spec = mujoco.MjSpec()
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[10, 10, 0.1])
    spec.worldbody.add_geom(name="box", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.2, 0.2, 0.2], pos=[0, 0, 0.2])
    model = spec.compile()
    mjb_path = tmp_path / "scene.mjb"
    mujoco.mj_saveModel(model, str(mjb_path))
    spec.to_zip(str(tmp_path / "scene.zip"))

    rl_py = _resolve_rl_python(REPO_ROOT)
    proc = subprocess.run(
        [
            rl_py,
            "-c",
            "import sys; from human2robot.scene.model_io import load_model; m = load_model(sys.argv[1]); assert m.ngeom == 2",
            str(mjb_path),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_uncovered_visual_obstacle_guard_catches_ghost_backrest_and_passes_solid(tmp_path: Path) -> None:
    """Visual-only obstacles in the human workspace must be flagged; backed visuals pass."""
    import numpy as np

    xml_ghost = tmp_path / "chair_ghost.xml"
    xml_ghost.write_text(
        '<mujoco model="chair">\n'
        "  <worldbody>\n"
        '    <body name="chair">\n'
        '      <geom name="seat_col" type="box" pos="0 0 0.45" size="0.20 0.20 0.02" contype="1" conaffinity="3"/>\n'
        '      <geom name="seat_vis" type="box" pos="0 0 0.45" size="0.20 0.20 0.02" contype="0" conaffinity="0"/>\n'
        '      <geom name="back_vis" type="box" pos="0 -0.20 0.80" size="0.20 0.015 0.08" contype="0" conaffinity="0"/>\n'
        '      <geom name="far_curtain_vis" type="box" pos="0 -2.0 1.2" size="0.8 0.02 1.0" contype="0" conaffinity="0"/>\n'
        "    </body>\n"
        "  </worldbody>\n"
        "</mujoco>\n"
    )
    seat_cb = {
        "entity": "chair",
        "geom": "seat_col",
        "center": [0.0, 0.0, 0.45],
        "rot": np.eye(3).tolist(),
        "half_size": [0.20, 0.20, 0.02],
    }
    back_cb = {
        "entity": "chair",
        "geom": "back_col",
        "center": [0.0, -0.20, 0.80],
        "rot": np.eye(3).tolist(),
        "half_size": [0.20, 0.015, 0.08],
    }
    human_pts = np.array([[0.0, -0.20, 0.80], [0.05, -0.195, 0.82]], dtype=np.float64)

    # Without backrest collision box, back_vis is flagged while far_curtain_vis & seat_vis are ignored.
    findings_ghost = check_uncovered_visual_obstacles(
        [{"name": "chair", "xml": str(xml_ghost)}],
        [seat_cb],
        human_pts,
    )
    assert [f["geom"] for f in findings_ghost] == ["back_vis"]

    # Once backrest collision box is present, zero uncovered visual obstacles remain.
    findings_solid = check_uncovered_visual_obstacles(
        [{"name": "chair", "xml": str(xml_ghost)}],
        [seat_cb, back_cb],
        human_pts,
    )
    assert findings_solid == []


