import mujoco
import numpy as np

from human2robot.physics.reference import body_kinematics, velocities
from human2robot.scene.extensions import BodyHeight


def test_fk_velocity_rotating_body():
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><body name="body"><freejoint/><geom size=".1"/></body></worldbody></mujoco>'
    )
    from scipy.spatial.transform import Rotation

    t = np.arange(11) / 50
    q = np.tile(model.qpos0, (11, 1))
    q[:, 0] = 2 * t
    q[:, 3:] = Rotation.from_euler("z", (3 * t)[:, None]).as_quat()[:, [3, 0, 1, 2]]
    _, _, lin, ang = body_kinematics(model, q, 50, ["body"])
    np.testing.assert_allclose(lin[:, 0], np.tile([2, 0, 0], (11, 1)), atol=1e-12)
    np.testing.assert_allclose(ang[:, 0], np.tile([0, 0, 3], (11, 1)), atol=1e-12)
    np.testing.assert_allclose(velocities(model, q, 50)[:, :3], lin[:, 0], atol=1e-12)


def test_optional_height_constraint_sign_and_jacobian():
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><body name="body"><freejoint/><geom size=".1"/></body></worldbody></mujoco>'
    )
    data = mujoco.MjData(model)
    data.qpos[2] = 0.4
    mujoco.mj_forward(model, data)
    constraint = BodyHeight(model, "body", minimum=0.5, maximum=0.8)
    a, b = constraint.linearize(model, data, [0, 1, 2])
    np.testing.assert_allclose(a, [[0, 0, 1], [0, 0, -1]])
    np.testing.assert_allclose(b, [0.1, -0.4])
    assert np.all(a @ np.array([0, 0, 0.2]) >= b)


def test_physical_repair_keeps_body_and_object_fixed(tray_task):
    p = tray_task.output_dir / "reference"
    if not (p / "before_hand_repair.npy").exists():
        import pytest

        pytest.skip("Reference integration run not present")
    model = mujoco.MjModel.from_binary_path(str(p / "scene.mjb"))
    before = np.load(p / "before_hand_repair.npy")
    after = np.load(p / "qpos_50hz.npy")
    mutable = []
    for j in range(model.njnt):
        if any(s in model.joint(j).name for s in ("shoulder", "elbow", "wrist", "_hand_")):
            mutable.append(model.jnt_qposadr[j])
    fixed = sorted(set(range(model.nq)) - set(mutable))
    np.testing.assert_array_equal(before[:, fixed], after[:, fixed])
    assert np.isfinite(after).all()
