"""Real generalized-coordinate branch continuity, including quaternion equivalence."""

from types import SimpleNamespace

import mujoco
import numpy as np

from .initial_branches import select_branches
from .optimizer import Settings


def test_whole_clip_branch_selection_avoids_alternating_ik_and_quaternion_signs():
    model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody><body>
    <freejoint/><geom type="sphere" size=".1"/><body pos="0 0 .2">
    <joint name="hinge" range="-180 180"/><geom type="capsule" size=".03 .1"/>
    </body></body></worldbody></mujoco>""")
    joint = SimpleNamespace(name="hinge", dof_address=6)
    backend = SimpleNamespace(dofs=np.arange(7), joints=[joint], joint_velocity_limits={"hinge": 2.0})
    opt = SimpleNamespace(model=model, backend=backend, d=7, local={6: 6}, fps=50, settings=Settings())
    candidates = np.tile(model.qpos0, (6, 2, 1))
    candidates[:, 0, 7] = [1, -1, 1, -1, 1, -1]
    candidates[:, 1, 7] = -candidates[:, 0, 7]
    candidates[1::2, :, 3:7] *= -1  # Same root rotations with opposite quaternion signs.
    unary = np.tile([0.0, 0.1], (6, 1))
    chosen, report = select_branches(opt, candidates, unary)
    poses = candidates[np.arange(6), chosen]
    np.testing.assert_allclose(np.diff(poses[:, 7]), 0, atol=1e-12)
    assert report["maximum_relative_speed_excess_before"] > 40
    assert report["maximum_relative_speed_excess_after"] == 0
    assert report["non_source_seed_frames"] == 3
