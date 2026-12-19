from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING

import mujoco
import numpy as np
import torch
from mjlab.tasks.tracking.mdp.commands import (
    MotionCommand,
    MotionCommandCfg,
    MotionLoader,
)
from mjlab.utils.lab_api.math import (
    matrix_from_quat,
    quat_apply,
    quat_apply_inverse,
    quat_error_magnitude,
)
from mjlab.viewer.debug_visualizer import DebugVisualizer

from human2robot.data.reference_hold import phase_end_frame
from human2robot.rl.robot import HAND_TOPOLOGY_GEOMS, HAND_TOPOLOGY_LABELS

XHAND_JOINT_NAMES = (
    "left_hand_thumb_bend_joint",
    "left_hand_thumb_rota_joint1",
    "left_hand_thumb_rota_joint2",
    "left_hand_index_bend_joint",
    "left_hand_index_joint1",
    "left_hand_index_joint2",
    "left_hand_mid_joint1",
    "left_hand_mid_joint2",
    "left_hand_ring_joint1",
    "left_hand_ring_joint2",
    "left_hand_pinky_joint1",
    "left_hand_pinky_joint2",
    "right_hand_thumb_bend_joint",
    "right_hand_thumb_rota_joint1",
    "right_hand_thumb_rota_joint2",
    "right_hand_index_bend_joint",
    "right_hand_index_joint1",
    "right_hand_index_joint2",
    "right_hand_mid_joint1",
    "right_hand_mid_joint2",
    "right_hand_ring_joint1",
    "right_hand_ring_joint2",
    "right_hand_pinky_joint1",
    "right_hand_pinky_joint2",
)

PALM_SITE_NAMES = ("left_xhand_palm_site", "right_xhand_palm_site")
PALM_BODY_NAMES = ("left_hand_link", "right_hand_link")

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.envs import ManagerBasedRlEnv


class ObjectMotionLoader(MotionLoader):
    """BeyondMimic robot motion plus a source-frame-aligned object trajectory."""

    def __init__(
        self,
        motion_file: str,
        body_indexes: torch.Tensor,
        device: str = "cpu",
        body_names: tuple[str, ...] | None = None,
    ) -> None:
        super().__init__(motion_file, body_indexes, device=device, body_names=body_names)
        with np.load(motion_file, allow_pickle=False) as data:
            self.phase_end_frame = phase_end_frame(data, self.time_step_total)
            required = (
                "object_pos_w",
                "object_quat_w",
                "object_lin_vel_w",
                "object_ang_vel_w",
                "xhand_left_qpos",
                "xhand_right_qpos",
                "left_active",
                "right_active",
            )
            missing = [name for name in required if name not in data]
            if missing:
                raise KeyError(f"Object tracking motion is missing arrays: {missing}")
            arrays = {
                name: torch.as_tensor(data[name], dtype=torch.float32, device=device) for name in required
            }
            explicit_topology = None
            if "left_contact_topology" in data and "right_contact_topology" in data:
                left_topology = np.asarray(data["left_contact_topology"], dtype=np.bool_)
                right_topology = np.asarray(data["right_contact_topology"], dtype=np.bool_)
                if left_topology.ndim != 2 or left_topology.shape[1] != 6:
                    raise ValueError("left_contact_topology must have shape (T, 6)")
                if right_topology.shape != left_topology.shape:
                    raise ValueError("left/right contact topology shapes must match")
                explicit_topology = torch.as_tensor(
                    np.concatenate((left_topology, right_topology), axis=-1),
                    dtype=torch.bool,
                    device=device,
                )

        for name, value in arrays.items():
            if not torch.isfinite(value).all():
                raise ValueError("Nonfinite motion array " + name)
            if value.shape[0] != self.time_step_total:
                raise ValueError(f"{name} has {value.shape[0]} frames, expected {self.time_step_total}")
        self.object_pos_w = arrays["object_pos_w"]
        self.object_quat_w = arrays["object_quat_w"]
        self.object_lin_vel_w = arrays["object_lin_vel_w"]
        self.object_ang_vel_w = arrays["object_ang_vel_w"]
        if arrays["xhand_left_qpos"].shape[-1] != 19 or arrays["xhand_right_qpos"].shape[-1] != 19:
            raise ValueError("X-Hand qpos arrays must have shape (T, 19)")
        if arrays["left_active"].ndim != 1 or arrays["right_active"].ndim != 1:
            raise ValueError("X-Hand active masks must have shape (T,)")
        self.xhand_left_qpos = arrays["xhand_left_qpos"]
        self.xhand_right_qpos = arrays["xhand_right_qpos"]
        self.left_active = arrays["left_active"].bool()
        self.right_active = arrays["right_active"].bool()
        self.explicit_hand_contact_topology = explicit_topology

    @property
    def xhand_joint_pos(self) -> torch.Tensor:
        return torch.cat((self.xhand_left_qpos[:, 7:], self.xhand_right_qpos[:, 7:]), dim=-1)


class ObjectMotionCommand(MotionCommand):
    cfg: ObjectMotionCommandCfg

    def __init__(self, cfg: ObjectMotionCommandCfg, env: ManagerBasedRlEnv):
        with np.load(cfg.motion_file, allow_pickle=False) as archive:
            if not np.isclose(float(np.asarray(archive["fps"]).reshape(-1)[0]) * env.step_dt, 1):
                raise ValueError("Reference sampling rate must match the control rate")
        super().__init__(cfg, env)
        self.object: Entity = env.scene[cfg.object_name]
        self.motion = ObjectMotionLoader(
            self.cfg.motion_file,
            self.body_indexes,
            device=self.device,
            body_names=self.cfg.body_names,
        )
        motion_joint_ids, motion_joint_names = self.robot.find_joints(
            tuple(str(name) for name in self.motion.joint_names), preserve_order=True
        )
        self._motion_joint_ids = torch.tensor(motion_joint_ids, dtype=torch.long, device=self.device)
        xhand_joint_ids, _ = self.robot.find_joints(("left_hand_.*", "right_hand_.*"), preserve_order=False)
        self._xhand_joint_ids = torch.tensor(xhand_joint_ids, dtype=torch.long, device=self.device)
        if len(motion_joint_names) != self.motion.joint_pos.shape[-1]:
            raise ValueError(
                "Motion joint_names do not match joint_pos columns: "
                f"{len(motion_joint_names)} vs {self.motion.joint_pos.shape[-1]}"
            )
        if self._motion_joint_ids.numel() != self.motion.joint_pos.shape[-1]:
            raise ValueError("Motion file joints do not match the robot entity")
        if self._xhand_joint_ids.numel() != 24:
            raise ValueError(f"Expected 24 X-Hand joints in G1 entity, got {self._xhand_joint_ids.numel()}")
        palm_body_ids, _ = self.robot.find_bodies(PALM_BODY_NAMES, preserve_order=True)
        self._palm_body_ids = torch.tensor(
            palm_body_ids,
            dtype=torch.long,
            device=self.device,
        )
        caster_joint_names_expected = self.cfg.articulated_object_joint_names
        if caster_joint_names_expected:
            caster_joint_ids, caster_joint_names = self.object.find_joints(
                caster_joint_names_expected,
                preserve_order=True,
            )
        else:
            caster_joint_ids, caster_joint_names = (), ()
        if tuple(caster_joint_names) != caster_joint_names_expected:
            raise ValueError(
                "Object joints do not match the configured reference ordering: "
                f"{tuple(caster_joint_names)} vs {caster_joint_names_expected}"
            )
        self._caster_joint_ids = torch.tensor(
            caster_joint_ids,
            dtype=torch.long,
            device=self.device,
        )
        (
            self._hand_contact_topology,
            self._hand_contact_side,
            self._reference_hand_pos_w,
            self._palm_offsets,
        ) = self._build_reference_hand_data()
        if self.motion.explicit_hand_contact_topology is not None:
            explicit = self.motion.explicit_hand_contact_topology
            if explicit.shape[0] != self.motion.time_step_total:
                raise ValueError("Explicit contact topology frame count does not match motion")
            # Explicit topology is generated with the same optimized X-Hand/object
            # source and therefore takes precedence over post-hoc MuJoCo contacts.
            self._hand_contact_topology = explicit

        self.metrics["error_object_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_object_rot"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_object_lin_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_object_ang_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_hand_chair_relative_pos"] = torch.zeros(self.num_envs, device=self.device)
        self._object_ghost_model: mujoco.MjModel | None = None

    @property
    def object_pos_w(self) -> torch.Tensor:
        return self.motion.object_pos_w[self.time_steps] + self._env.scene.env_origins

    @property
    def object_quat_w(self) -> torch.Tensor:
        return self.motion.object_quat_w[self.time_steps]

    @property
    def object_lin_vel_w(self) -> torch.Tensor:
        return self.motion.object_lin_vel_w[self.time_steps]

    @property
    def object_ang_vel_w(self) -> torch.Tensor:
        return self.motion.object_ang_vel_w[self.time_steps]

    @property
    def motion_joint_ids(self) -> torch.Tensor:
        return self._motion_joint_ids

    @property
    def robot_joint_pos(self) -> torch.Tensor:
        return self.robot.data.joint_pos[:, self._motion_joint_ids]

    @property
    def robot_joint_vel(self) -> torch.Tensor:
        return self.robot.data.joint_vel[:, self._motion_joint_ids]

    @property
    def xhand_joint_pos(self) -> torch.Tensor:
        return self.motion.xhand_joint_pos[self.time_steps]

    @property
    def xhand_joint_ids(self) -> torch.Tensor:
        """Entity-local joint ids in the left-then-right motion order."""
        return self._xhand_joint_ids

    @property
    def hand_contact_topology(self) -> torch.Tensor:
        """Reference contact mask in ``HAND_TOPOLOGY_LABELS`` order."""
        return self._hand_contact_topology[self.time_steps]

    @property
    def hand_contact_side(self) -> torch.Tensor:
        """Reference contact side: -1=front, +1=back, 0=no contact."""
        return self._hand_contact_side[self.time_steps]

    @property
    def reference_hand_pos_w(self) -> torch.Tensor:
        return self._reference_hand_pos_w[self.time_steps] + self._env.scene.env_origins[:, None, :]

    @property
    def simulated_hand_pos_w(self) -> torch.Tensor:
        body_pos = self.robot.data.body_link_pos_w[:, self._palm_body_ids]
        body_quat = self.robot.data.body_link_quat_w[:, self._palm_body_ids]
        offsets = self._palm_offsets[None, :, :].expand(self.num_envs, -1, -1)
        return body_pos + quat_apply(body_quat, offsets)

    @property
    def reference_hand_chair_relative_pos(self) -> torch.Tensor:
        return self.reference_hand_object_relative_pos

    @property
    def reference_hand_object_relative_pos(self) -> torch.Tensor:
        object_quat = self.object_quat_w[:, None, :].expand(-1, 2, -1)
        return quat_apply_inverse(
            object_quat,
            self.reference_hand_pos_w - self.object_pos_w[:, None, :],
        )

    @property
    def simulated_hand_chair_relative_pos(self) -> torch.Tensor:
        return self.simulated_hand_object_relative_pos

    @property
    def simulated_hand_object_relative_pos(self) -> torch.Tensor:
        object_quat = self.simulated_object_quat_w[:, None, :].expand(-1, 2, -1)
        return quat_apply_inverse(
            object_quat,
            self.simulated_hand_pos_w - self.simulated_object_pos_w[:, None, :],
        )

    def _build_reference_hand_data(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Infer reference palm positions and contacts in the compiled scene."""
        model = self._env.sim.mj_model
        data = mujoco.MjData(model)
        geom_to_slot: dict[int, int] = {}
        for slot, local_name in enumerate(HAND_TOPOLOGY_GEOMS):
            geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"robot/{local_name}")
            if geom_id < 0:
                raise ValueError(f"Missing hand topology geom: {local_name}")
            geom_to_slot[geom_id] = slot
        object_geom_ids = {
            geom_id
            for geom_id in range(model.ngeom)
            if (model.geom(geom_id).name or "").startswith(
                f"{self.cfg.object_name}/{self.cfg.object_collision_prefix}"
            )
            and (model.geom_contype[geom_id] or model.geom_conaffinity[geom_id])
        }
        if not object_geom_ids:
            raise ValueError(
                "No object collision geoms found for hand topology: "
                f"{self.cfg.object_name}/{self.cfg.object_collision_prefix}"
            ) and (model.geom_contype[geom_id] or model.geom_conaffinity[geom_id])
        palm_site_ids = []
        palm_offsets = []
        for site_name in PALM_SITE_NAMES:
            site_id = mujoco.mj_name2id(
                model,
                mujoco.mjtObj.mjOBJ_SITE,
                f"robot/{site_name}",
            )
            if site_id < 0:
                raise ValueError(f"Missing X-Hand palm site: {site_name}")
            palm_site_ids.append(site_id)
            palm_offsets.append(np.asarray(model.site_pos[site_id], dtype=np.float32))

        robot_free_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "robot/floating_base_joint")
        object_free_joint = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            f"{self.cfg.object_name}/{self.cfg.object_free_joint_name}",
        )
        if robot_free_joint < 0 or object_free_joint < 0:
            raise ValueError("Reference topology requires robot and object free joints")
        robot_free_qadr = int(model.jnt_qposadr[robot_free_joint])
        object_free_qadr = int(model.jnt_qposadr[object_free_joint])

        joint_qadr: dict[str, int] = {}
        for name in self.motion.joint_names:
            joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"robot/{name}")
            if joint_id < 0:
                raise ValueError(f"Reference topology is missing robot joint: {name}")
            joint_qadr[name] = int(model.jnt_qposadr[joint_id])
        xhand_qadr: list[int] = []
        for name in XHAND_JOINT_NAMES:
            joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"robot/{name}")
            if joint_id < 0:
                raise ValueError(f"Reference topology is missing X-Hand joint: {name}")
            xhand_qadr.append(int(model.jnt_qposadr[joint_id]))

        source_body_pos = self.motion.body_pos_w[:, 0].detach().cpu().numpy()
        source_body_quat = self.motion.body_quat_w[:, 0].detach().cpu().numpy()
        object_pos = self.motion.object_pos_w.detach().cpu().numpy()
        object_quat = self.motion.object_quat_w.detach().cpu().numpy()
        joint_pos = self.motion.joint_pos.detach().cpu().numpy()
        xhand_pos = np.concatenate(
            (
                self.motion.xhand_left_qpos[:, 7:].detach().cpu().numpy(),
                self.motion.xhand_right_qpos[:, 7:].detach().cpu().numpy(),
            ),
            axis=-1,
        )
        object_joint_qadr = []
        if self.cfg.articulated_object_joint_names:
            with np.load(self.cfg.motion_file, allow_pickle=False) as archive:
                if tuple(archive["object_joint_names"]) != self.cfg.articulated_object_joint_names:
                    raise ValueError("Object articulation ordering differs")
                object_joint_reference = archive["object_joint_pos"].copy()
            object_joint_qadr = [
                model.joint(self.cfg.object_name + "/" + name).qposadr[0]
                for name in self.cfg.articulated_object_joint_names
            ]
        topology = np.zeros((self.motion.time_step_total, len(HAND_TOPOLOGY_LABELS)), dtype=np.bool_)
        side = np.zeros_like(topology, dtype=np.int8)
        hand_positions = np.zeros((self.motion.time_step_total, 2, 3), dtype=np.float32)
        for frame in range(self.motion.time_step_total):
            data.qpos[:] = 0.0
            data.qpos[robot_free_qadr : robot_free_qadr + 7] = np.concatenate(
                (source_body_pos[frame], source_body_quat[frame])
            )
            data.qpos[object_free_qadr : object_free_qadr + 7] = np.concatenate(
                (object_pos[frame], object_quat[frame])
            )
            for column, name in enumerate(self.motion.joint_names):
                data.qpos[joint_qadr[name]] = joint_pos[frame, column]
            for column, qadr in enumerate(xhand_qadr):
                data.qpos[qadr] = xhand_pos[frame, column]
            if object_joint_qadr:
                data.qpos[object_joint_qadr] = object_joint_reference[frame]
            mujoco.mj_forward(model, data)
            hand_positions[frame] = data.site_xpos[palm_site_ids]

            positions: list[list[np.ndarray]] = [[] for _ in HAND_TOPOLOGY_LABELS]
            for contact_index in range(data.ncon):
                contact = data.contact[contact_index]
                if contact.geom1 in geom_to_slot and contact.geom2 in object_geom_ids:
                    slot = geom_to_slot[contact.geom1]
                elif contact.geom2 in geom_to_slot and contact.geom1 in object_geom_ids:
                    slot = geom_to_slot[contact.geom2]
                else:
                    continue
                positions[slot].append(np.asarray(contact.pos, dtype=np.float64))
            rotation = np.empty((3, 3), dtype=np.float64)
            mujoco.mju_quat2Mat(rotation.ravel(), object_quat[frame])
            for slot, contact_positions in enumerate(positions):
                if not contact_positions:
                    continue
                topology[frame, slot] = True
                local = rotation.T @ (np.mean(contact_positions, axis=0) - object_pos[frame])
                if self.cfg.contact_side_axis is not None:
                    side[frame, slot] = np.int8(
                        1 if local[self.cfg.contact_side_axis] * self.cfg.contact_side_sign < 0.0 else -1
                    )
        return (
            torch.as_tensor(topology, dtype=torch.bool, device=self.device),
            torch.as_tensor(side, dtype=torch.int8, device=self.device),
            torch.as_tensor(hand_positions, dtype=torch.float32, device=self.device),
            torch.as_tensor(np.stack(palm_offsets), dtype=torch.float32, device=self.device),
        )

    @property
    def left_active(self) -> torch.Tensor:
        return self.motion.left_active[self.time_steps]

    @property
    def right_active(self) -> torch.Tensor:
        return self.motion.right_active[self.time_steps]

    @property
    def simulated_object_pos_w(self) -> torch.Tensor:
        return self.object.data.root_link_pos_w

    @property
    def simulated_object_quat_w(self) -> torch.Tensor:
        return self.object.data.root_link_quat_w

    @property
    def simulated_object_lin_vel_w(self) -> torch.Tensor:
        return self.object.data.root_link_lin_vel_w

    @property
    def simulated_object_ang_vel_w(self) -> torch.Tensor:
        return self.object.data.root_link_ang_vel_w

    def _update_metrics(self) -> None:
        super()._update_metrics()
        self.metrics["error_object_pos"] = torch.linalg.vector_norm(
            self.object_pos_w - self.simulated_object_pos_w,
            dim=-1,
        )
        self.metrics["error_object_rot"] = quat_error_magnitude(
            self.object_quat_w,
            self.simulated_object_quat_w,
        )
        self.metrics["error_object_lin_vel"] = torch.linalg.vector_norm(
            self.object_lin_vel_w - self.simulated_object_lin_vel_w,
            dim=-1,
        )
        self.metrics["error_object_ang_vel"] = torch.linalg.vector_norm(
            self.object_ang_vel_w - self.simulated_object_ang_vel_w,
            dim=-1,
        )
        hand_error = self.reference_hand_chair_relative_pos - self.simulated_hand_chair_relative_pos
        self.metrics["error_hand_chair_relative_pos"] = torch.linalg.vector_norm(
            hand_error,
            dim=-1,
        ).mean(dim=-1)

    def _update_command(self) -> None:
        super()._update_command()
        self.robot.set_joint_position_target(self.xhand_joint_pos, joint_ids=self._xhand_joint_ids)

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)
        self.robot.write_joint_state_to_sim(
            self.xhand_joint_pos[env_ids],
            torch.zeros_like(self.xhand_joint_pos[env_ids]),
            joint_ids=self._xhand_joint_ids,
            env_ids=env_ids,
        )
        self.robot.set_joint_position_target(
            self.xhand_joint_pos[env_ids],
            joint_ids=self._xhand_joint_ids,
            env_ids=env_ids[:, None],
        )
        object_state = torch.cat(
            (
                self.object_pos_w,
                self.object_quat_w,
                self.object_lin_vel_w,
                self.object_ang_vel_w,
            ),
            dim=-1,
        )
        self.object.write_root_state_to_sim(object_state[env_ids], env_ids=env_ids)
        if self._caster_joint_ids.numel() > 0:
            caster_pos, caster_vel = self._reference_caster_state(env_ids)
            self.object.write_joint_state_to_sim(
                caster_pos,
                caster_vel,
                joint_ids=self._caster_joint_ids,
                env_ids=env_ids,
            )
        self.object.clear_state(env_ids=env_ids)

    def _reference_caster_state(self, env_ids):
        """Explicit articulated-object reference; no task-specific wheel inference."""
        import numpy as np

        if not hasattr(self, "_object_joint_reference"):
            with np.load(self.cfg.motion_file, allow_pickle=False) as data:
                names = tuple(str(n) for n in data["object_joint_names"])
                if names != self.cfg.articulated_object_joint_names:
                    raise ValueError("Articulated object reference joint order mismatch")
                self._object_joint_reference = tuple(
                    torch.as_tensor(data[k], device=self.device, dtype=torch.float32)
                    for k in ("object_joint_pos", "object_joint_vel")
                )
        return tuple(value[self.time_steps[env_ids]] for value in self._object_joint_reference)

    @property
    def reference_wheel_angular_velocity(self):
        if not self.cfg.wheel_joint_names:
            raise ValueError("Wheel reward requires explicit wheel_joint_names")
        _, velocity = self._reference_caster_state(torch.arange(self.num_envs, device=self.device))
        columns = [self.cfg.articulated_object_joint_names.index(n) for n in self.cfg.wheel_joint_names]
        return velocity[:, columns]

    @property
    def simulated_wheel_angular_velocity(self):
        ids, _ = self.object.find_joints(self.cfg.wheel_joint_names, preserve_order=True)
        return self.object.data.joint_vel[:, ids]

    def _debug_vis_impl(self, visualizer: DebugVisualizer) -> None:
        super()._debug_vis_impl(visualizer)
        env_idx = visualizer.env_idx
        if self.cfg.viz.mode == "ghost":
            if self._object_ghost_model is None:
                self._object_ghost_model = copy.deepcopy(self._env.sim.mj_model)
                source_rgba = self._env.sim.mj_model.geom_rgba
                self._object_ghost_model.geom_rgba[:, 3] = 0.0
                object_geom_ids = self.object.indexing.geom_ids.cpu().numpy()
                visible_geom_ids = object_geom_ids[source_rgba[object_geom_ids, 3] > 0.0]
                self._object_ghost_model.geom_rgba[visible_geom_ids] = np.asarray(
                    self.cfg.object_ghost_color, dtype=np.float32
                )

            object_qadr = self.object.indexing.free_joint_q_adr.cpu().numpy()
            qpos = self._env.sim.data.qpos[env_idx].cpu().numpy().copy()
            qpos[object_qadr[:3]] = self.object_pos_w[env_idx].cpu().numpy()
            qpos[object_qadr[3:7]] = self.object_quat_w[env_idx].cpu().numpy()
            visualizer.add_ghost_mesh(
                qpos,
                model=self._object_ghost_model,
                label=f"desired_{self.cfg.object_name}",
            )

        visualizer.add_frame(
            position=self.object_pos_w[env_idx].cpu().numpy(),
            rotation_matrix=matrix_from_quat(self.object_quat_w[env_idx]).cpu().numpy(),
            scale=0.18,
            label=f"desired_{self.cfg.object_name}",
            axis_colors=((1.0, 0.5, 0.2), (1.0, 0.8, 0.2), (0.2, 0.8, 1.0)),
        )


@dataclass(kw_only=True)
class ObjectMotionCommandCfg(MotionCommandCfg):
    object_name: str
    object_ghost_color: tuple[float, float, float, float] = (0.15, 0.85, 0.75, 0.38)
    object_collision_prefix: str = "object_collision_"
    object_free_joint_name: str = "object_free_joint"
    articulated_object_joint_names: tuple[str, ...] = ()
    wheel_joint_names: tuple[str, ...] = ()
    contact_side_axis: int | None = None
    contact_side_sign: int = -1

    def build(self, env: ManagerBasedRlEnv) -> ObjectMotionCommand:
        return ObjectMotionCommand(self, env)
