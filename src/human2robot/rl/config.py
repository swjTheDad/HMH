"""Direct interaction task configuration, with the accepted tray defaults."""

from __future__ import annotations

from functools import partial

from mjlab.entity import EntityCfg
from mjlab.managers.manager_term_config import EventTermCfg, ObservationTermCfg, TerminationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.tracking.config.g1.env_cfgs import unitree_g1_flat_tracking_env_cfg
from mjlab.tasks.tracking.config.g1.rl_cfg import unitree_g1_tracking_ppo_runner_cfg
from mjlab.tasks.tracking.mdp.terminations import motion_complete
from mjlab.utils.noise import UniformNoiseCfg

from human2robot.scene.builder import environment_spec, object_spec

from .mdp import object_observations as obs
from .mdp import scene_signals
from .mdp.commands import ObjectMotionCommandCfg
from .rewards import build_rewards
from .robot import G1_JOINT_PATTERNS, HAND_TOPOLOGY_GEOMS, robot_cfg


def env_cfg(task, motion_file, *, play=False, num_envs=None):
    cfg = unitree_g1_flat_tracking_env_cfg(play=play)
    cfg.scene.entities["robot"] = robot_cfg(task.robot)
    cfg.scene.entities[task.object.name] = EntityCfg(spec_fn=partial(object_spec, task.object))
    import math

    for item in task.environment:
        cfg.scene.entities[item.name] = EntityCfg(
            spec_fn=partial(environment_spec, item),
            init_state=EntityCfg.InitialStateCfg(
                pos=item.position, rot=(math.cos(item.yaw / 2), 0, 0, math.sin(item.yaw / 2))
            ),
        )
    hand_sensor = "hand_" + task.object.name + "_contact"
    sensors = [
        ContactSensorCfg(
            name=hand_sensor,
            primary=ContactMatch(mode="geom", pattern=HAND_TOPOLOGY_GEOMS, entity="robot"),
            secondary=ContactMatch(mode="subtree", pattern=task.object.body, entity=task.object.name),
            fields=("found", "pos", "normal"),
            reduce="maxforce",
            num_slots=1,
        )
    ]
    goal_sensor = None
    if task.goal_support:
        goal_sensor = task.object.name + "_end_table_contact"
        sensors.append(
            ContactSensorCfg(
                name=goal_sensor,
                primary=ContactMatch(mode="subtree", pattern=task.object.body, entity=task.object.name),
                secondary=ContactMatch(mode="body", pattern=task.goal_support, entity=task.goal_support),
                fields=("found",),
                reduce="maxforce",
                num_slots=1,
            )
        )
    sensors.append(
        ContactSensorCfg(
            name="feet_ground_contact",
            primary=ContactMatch(
                mode="subtree", pattern=("left_ankle_roll_link", "right_ankle_roll_link"), entity="robot"
            ),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("found", "pos"),
            reduce="maxforce",
            num_slots=1,
            track_air_time=True,
        )
    )
    for item in task.environment:
        if item.protect_robot_body:
            sensors.append(
                ContactSensorCfg(
                    name=item.body_contact_sensor or f"body_{item.name}_contact",
                    primary=ContactMatch(mode="body", pattern=task.robot.protected_bodies, entity="robot"),
                    secondary=ContactMatch(mode="body", pattern=item.name, entity=item.name),
                    fields=("found",),
                    reduce="none",
                    num_slots=1,
                )
            )
    cfg.scene.sensors += tuple(sensors)
    base = cfg.commands["motion"]
    cfg.commands["motion"] = ObjectMotionCommandCfg(
        resampling_time_range=base.resampling_time_range,
        debug_vis=False,
        motion_file=str(motion_file),
        anchor_body_name=base.anchor_body_name,
        body_names=base.body_names,
        entity_name=base.entity_name,
        object_name=task.object.name,
        object_collision_prefix="" if task.object.xml else task.object.name + "_collision_",
        object_free_joint_name=task.object.free_joint,
        articulated_object_joint_names=task.object.articulated_joint_names,
        wheel_joint_names=task.object.wheel_joint_names,
        contact_side_axis=None,
        pose_range={},
        velocity_range={},
        joint_position_range=(0.0, 0.0),
        adaptive_kernel_size=base.adaptive_kernel_size,
        adaptive_lambda=base.adaptive_lambda,
        adaptive_uniform_ratio=base.adaptive_uniform_ratio,
        adaptive_alpha=base.adaptive_alpha,
        sampling_mode="start" if play else "front_biased",
        front_bias_power=2.0,
        front_bias_min_weight=0.15,
        min_rollout_frames=task.training.min_rollout_frames,
        terminate_at_motion_end=True,
        viz=base.viz,
        reset_joint_limit_mode="hard",
    )
    cfg.actions["joint_pos"].actuator_names = G1_JOINT_PATTERNS
    object_terms = {
        "object_target_pos_b": (obs.object_target_position_b, 0.01),
        "object_target_ori_b": (obs.object_target_orientation_b, 0.02),
        "object_pos_error_b": (obs.object_position_error_b, 0.005),
        "object_ori_error_b": (obs.object_orientation_error_b, 0.01),
        "object_lin_vel_error_b": (obs.object_linear_velocity_error_b, 0.05),
        "object_ang_vel_error_b": (obs.object_angular_velocity_error_b, 0.05),
    }
    for group in ("policy", "critic"):
        for term in ("joint_pos", "joint_vel"):
            cfg.observations[group].terms[term].params["asset_cfg"] = SceneEntityCfg(
                "robot", joint_names=G1_JOINT_PATTERNS, preserve_order=False
            )
        for name, (fn, noise) in object_terms.items():
            cfg.observations[group].terms[name] = ObservationTermCfg(
                func=fn,
                params={"command_name": "motion"},
                noise=UniformNoiseCfg(n_min=-noise, n_max=noise) if group == "policy" else None,
            )
        cfg.observations[group].terms["task_phase"] = ObservationTermCfg(
            func=scene_signals.task_phase, params={"command_name": "motion"}
        )
        cfg.observations[group].terms["contact_state"] = ObservationTermCfg(
            func=scene_signals.contact_state, params={"hand_sensor": hand_sensor, "goal_sensor": goal_sensor}
        )
    cfg.rewards = build_rewards(task)
    cfg.terminations["ee_body_pos"].params["body_names"] = ("left_ankle_roll_link", "right_ankle_roll_link")
    cfg.terminations["motion_complete"] = TerminationTermCfg(
        func=motion_complete, time_out=True, params={"command_name": "motion"}
    )
    cfg.terminations["tray_dropped"] = TerminationTermCfg(
        func=scene_signals.object_below_reference, params={"command_name": "motion", "height_error": 0.35}
    )
    cfg.events.pop("push_robot", None)
    cfg.events["reset_scene_to_default"] = EventTermCfg(
        mode="reset", func=scene_signals.reset_interaction_scene
    )
    cfg.scene.env_spacing = task.training.env_spacing
    cfg.scene.extent = 5.0
    cfg.scene.num_envs = num_envs or task.training.num_envs_per_gpu
    cfg.sim.nconmax = 256
    cfg.sim.njmax = 2000
    cfg.sim.contact_sensor_maxmatch = 256
    cfg.sim.mujoco.solver = "cg"
    cfg.sim.mujoco.iterations = 100
    cfg.sim.ls_parallel = False
    if task.training.solver_tolerance is not None:
        cfg.sim.mujoco.tolerance = task.training.solver_tolerance
    cfg.episode_length_s = 16.0
    cfg.viewer.distance = 4.0
    cfg.viewer.elevation = -12.0
    cfg.viewer.azimuth = 135.0
    return cfg


def rl_cfg(task):
    cfg = unitree_g1_tracking_ppo_runner_cfg()
    cfg.experiment_name = "human2robot"
    cfg.run_name = task.name
    cfg.logger = "tensorboard"
    cfg.wandb_tags = ()
    cfg.policy.init_noise_std = 0.35
    cfg.algorithm.learning_rate = 3e-4
    cfg.algorithm.entropy_coef = 0.002
    cfg.algorithm.desired_kl = 0.008
    cfg.num_steps_per_env = 32
    cfg.max_iterations = task.training.iterations
    cfg.save_interval = task.training.save_interval
    cfg.seed = task.training.seed
    return cfg
