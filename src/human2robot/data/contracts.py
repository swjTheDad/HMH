"""Versioned task contract. Every filesystem path resolves from the task file."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RobotSpec(StrictModel):
    xml: Path
    omni_xml: Path
    hand_package: Path
    hand_collision_manifest: Path | None = None
    palm_bounds: dict[str, list[list[float]]] = Field(default_factory=dict)
    root_body: str = "pelvis"
    protected_bodies: tuple[str, ...] = ("pelvis", "waist_yaw_link", "waist_roll_link", "torso_link")
    soft_limit_factor: float = Field(default=0.9, gt=0, le=1)


class ObjectSpec(StrictModel):
    name: str
    body: str
    free_joint: str | None = None
    visual_mesh: Path | None = None
    collision_meshes: list[Path] = Field(default_factory=list)
    xml: Path | None = None
    mass_kg: float = Field(gt=0)
    part_mass_fractions: tuple[float, ...] = ()
    soft_parts: tuple[int, ...] = ()
    friction: tuple[float, float, float] = (0.9, 0.015, 0.001)
    articulated_joint_names: tuple[str, ...] = ()
    wheel_joint_names: tuple[str, ...] = ()

    @model_validator(mode="after")
    def geometry_available(self):
        if not set(self.wheel_joint_names) <= set(self.articulated_joint_names):
            raise ValueError("wheel_joint_names must be a subset of articulated_joint_names")
        if self.free_joint is None and not self.articulated_joint_names:
            raise ValueError("Object must specify free_joint or articulated_joint_names")
        if self.free_joint is None and self.xml is None:
            raise ValueError("Fixed-base articulated object requires an explicit object XML")
        if self.xml is None and (self.visual_mesh is None or not self.collision_meshes):
            raise ValueError(
                "Provide either a self-contained object XML or visual and convex collision meshes"
            )
        return self


class EnvironmentSpec(StrictModel):
    name: str
    kind: Literal["table", "box", "xml"] = "table"
    position: tuple[float, float, float] = (0, 0, 0)
    yaw: float = 0
    half_size: tuple[float, float, float] = (0.15, 0.14, 0.025)
    top_z: float = 0.8
    leg_half_width: float = 0.022
    leg_edge_inset: float = 0.055
    xml: Path | None = None
    friction: tuple[float, float, float] = (0.8, 0.015, 0.001)
    protect_robot_body: bool = True
    body_contact_sensor: str | None = None

    @model_validator(mode="after")
    def valid_geometry(self):
        if any(x <= 0 for x in self.half_size):
            raise ValueError("Geometry half sizes must be positive")
        if self.kind == "table" and (
            self.top_z <= 2 * self.half_size[2] or min(self.half_size[:2]) <= self.leg_edge_inset
        ):
            raise ValueError("Table dimensions do not support the specified legs")
        if self.kind == "xml" and self.xml is None:
            raise ValueError("XML environment geometry requires xml")
        return self


class Inputs(StrictModel):
    human_motion: Path
    human_mesh: Path | None = None
    object_motion: Path
    hand_trajectory: Path | None = None
    hand_problem: Path | None = None
    human_hands: Path | None = None
    contact_targets: Path | None = None
    wrist_targets: Path | None = None
    source_scene: Path | None = None
    source_scene_motion: Path | None = None
    source_video: Path | None = None


class OptimizationSpec(StrictModel):
    omni: dict = Field(default_factory=dict)
    additional_constraints: list[dict] = Field(default_factory=list)
    use_model_constraints: bool = False
    gait_iterations: int = Field(default=35, ge=1)
    gait_initial: Path | None = None
    hand_repair: bool = True
    hand_repair_settings: dict = Field(default_factory=dict)


class TrainingSpec(StrictModel):
    num_envs_per_gpu: int = Field(default=4096, ge=1)
    iterations: int = Field(default=10000, ge=1)
    save_interval: int = Field(default=100, ge=1)
    seed: int = 42
    gpu_ids: list[int] = Field(default_factory=lambda: list(range(8)))
    env_spacing: float = 0
    solver_tolerance: float | None = None
    reward_profile: str = "tray_v1"
    reward_changes: list[dict] = Field(default_factory=list)
    min_rollout_frames: int = 100


class Task(StrictModel):
    schema_version: Literal["human2robot-task/v1"] = "human2robot-task/v1"
    name: str
    intent: str
    output_dir: Path
    inputs: Inputs
    robot: RobotSpec
    object: ObjectSpec
    environment: list[EnvironmentSpec] = Field(default_factory=list)
    goal_support: str | None = None
    fps: float = Field(gt=0)
    optimization: OptimizationSpec = Field(default_factory=OptimizationSpec)
    training: TrainingSpec = Field(default_factory=TrainingSpec)
    contact_regions: dict[str, dict] = Field(default_factory=dict)
    model_review: Path | None = None
    evaluation: dict = Field(default_factory=dict)
    plugin_modules: tuple[str, ...] = ()

    @model_validator(mode="after")
    def consistent_names(self):
        names = [e.name for e in self.environment]
        if (
            len(names) != len(set(names))
            or self.object.name in names
            or set(names) & {"robot", "terrain"}
            or self.object.name in {"robot", "terrain"}
        ):
            raise ValueError("Scene entity names must be unique")
        if self.goal_support is not None and self.goal_support not in names:
            raise ValueError("goal_support must identify an environment entity")
        return self


def load_task(path: Path, *, check_inputs: bool = True) -> Task:
    path = Path(path).resolve()
    task = Task.model_validate_json(path.read_text())

    def resolve(model):
        for name in type(model).model_fields:
            value = getattr(model, name)
            if isinstance(value, Path):
                setattr(
                    model,
                    name,
                    (path.parent / value).resolve() if not value.is_absolute() else value.resolve(),
                )
            elif isinstance(value, BaseModel):
                resolve(value)
            elif isinstance(value, list):
                for i, item in enumerate(value):
                    if isinstance(item, Path):
                        value[i] = (path.parent / item).resolve()
                    elif isinstance(item, BaseModel):
                        resolve(item)

    resolve(task)
    if check_inputs:
        required = [task.inputs.human_motion, task.inputs.object_motion, task.robot.xml, task.robot.omni_xml]
        if missing := [str(p) for p in required if not p.is_file()]:
            raise FileNotFoundError("Missing task inputs: " + ", ".join(missing))
        with np.load(task.inputs.human_motion, allow_pickle=False) as data:
            joints = np.asarray(data["human_joints"])
            if (
                joints.ndim != 3
                or joints.shape[1] < 55
                or joints.shape[2] != 3
                or not np.isfinite(joints).all()
            ):
                raise ValueError("human_joints must be finite metric world positions [T,>=55,3]")
            if "fps" in data and not np.isclose(float(data["fps"]), task.fps):
                raise ValueError("Task and human sample rates differ")
    if check_inputs:
        with np.load(task.inputs.human_motion, allow_pickle=False) as human:
            frames = np.asarray(human["frames"])
            count = len(human["human_joints"])
        if count < 2 or frames.shape != (count,) or np.any(np.diff(frames) <= 0):
            raise ValueError("Human motion needs at least two strictly ordered samples")
        for path, key, width in [
            (task.inputs.object_motion, "qpos", 7),
            (task.inputs.hand_trajectory, "sim_left_qpos", 19),
        ]:
            if path is None:
                continue
            with np.load(path, allow_pickle=False) as motion:
                if not np.array_equal(motion["frames"], frames):
                    raise ValueError("Human/object/hand sample IDs differ")
                if "fps" in motion and not np.isclose(float(motion["fps"]), task.fps):
                    raise ValueError("Input sample rates differ")
                q = np.asarray(motion[key])
                if q.shape != (count, width) or not np.isfinite(q).all():
                    raise ValueError("Invalid pose array " + key)
                if not np.allclose(np.linalg.norm(q[:, 3:7], axis=-1), 1, atol=1e-4):
                    raise ValueError("Pose quaternions must be unit wxyz")
                if width == 7 and task.object.articulated_joint_names:
                    if "joint_names" not in motion or "joint_pos" not in motion:
                        raise ValueError("Articulated object motion requires joint_names and joint_pos")
                    if tuple(str(n) for n in motion["joint_names"]) != task.object.articulated_joint_names:
                        raise ValueError("Articulated object joint_names mismatch")
                    jp = np.asarray(motion["joint_pos"])
                    if jp.shape != (count, len(task.object.articulated_joint_names)) or not np.isfinite(jp).all():
                        raise ValueError("Invalid articulated object joint_pos")
                if width == 19:
                    right = motion["sim_right_qpos"]
                    if (
                        right.shape != q.shape
                        or not np.isfinite(right).all()
                        or not np.allclose(np.linalg.norm(right[:, 3:7], axis=-1), 1, atol=1e-4)
                    ):
                        raise ValueError("Invalid right hand trajectory")
                    for side in ("left", "right"):
                        if motion[side + "_active"].shape != (count,):
                            raise ValueError("Invalid hand activation mask")
        if task.inputs.wrist_targets:
            from human2robot.retarget.omni.io import load_wrist_targets

            wrist = load_wrist_targets(task.inputs.wrist_targets, target_frame="xhand-base", fps=task.fps)
            if not np.array_equal(wrist.frames, frames):
                raise ValueError("Wrist targets use a different timeline")
            for transforms in (wrist.left, wrist.right):
                if transforms.shape != (count, 4, 4) or not np.isfinite(transforms).all():
                    raise ValueError("Invalid wrist transforms")
                rotation = transforms[:, :3, :3]
                if not np.allclose(
                    rotation @ rotation.transpose(0, 2, 1), np.eye(3), atol=1e-5
                ) or not np.allclose(np.linalg.det(rotation), 1, atol=1e-5):
                    raise ValueError("Wrist rotations must be proper SO(3) matrices")
    return task


def write_task(path: Path, task: Task) -> None:
    from .transforms import save_json

    save_json(path, json.loads(task.model_dump_json()))
