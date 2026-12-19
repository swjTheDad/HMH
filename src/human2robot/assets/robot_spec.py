"""Pure MuJoCo robot geometry, shared by optimization and RL."""

import json
import re
from pathlib import Path

import mujoco
import numpy as np


def _load_official_xhand_spec(source: Path) -> mujoco.MjSpec:
    """Load the self-contained official package and make it MJLab-editable.

    The package XML includes standalone MuJoCo actuators. MJLab owns actuator
    construction, so those XML entries are removed before the existing G1 and
    X-Hand actuator configurations are applied by ``Entity``.
    """
    spec = mujoco.MjSpec.from_file(str(source))
    for actuator in list(spec.actuators):
        spec.delete(actuator)
    for key in list(spec.keys):
        spec.delete(key)
    sensor_renames = {
        "imu_gyro": "imu_ang_vel",
        "frame_vel": "imu_lin_vel",
    }
    for sensor in spec.sensors:
        short_name = sensor.name.split("/")[-1]
        if short_name in sensor_renames:
            sensor.name = sensor_renames[short_name]
        if short_name == "frame_vel":
            # Match the original MJLab G1 body-frame linear-velocity observation.
            sensor.type = mujoco.mjtSensor.mjSENS_VELOCIMETER

    assets: dict[str, bytes] = {}
    for mesh in spec.meshes:
        mesh_file = Path(mesh.file)
        if not mesh_file.is_absolute():
            mesh_file = source.parent / mesh_file
        mesh_file = mesh_file.resolve()
        if not mesh_file.is_file():
            raise FileNotFoundError(f"Official G1+XHAND mesh referenced by {source} is missing: {mesh_file}")
        # Keep the exact XML-relative key because the spec is later attached to
        # the scene and compiled outside the source XML's directory.
        assets[mesh.file] = mesh_file.read_bytes()
    spec.assets = assets

    hand_collision = re.compile(r"^(left|right)_(xhand_palm|hand_.*)_collision$")
    foot_collision_count = {"left": 0, "right": 0}
    for geom in spec.geoms:
        geom_name = geom.name or ""
        parent_name = geom.parent.name.split("/")[-1] if geom.parent is not None else ""
        if hand_collision.fullmatch(geom_name):
            # Official simplified palm/fingertip collision layer. It must contact
            # chair geoms (type 1, affinity 2) but not native G1 collision geoms.
            geom.contype = 2
            geom.conaffinity = 1
        elif parent_name.endswith("_ankle_roll_link"):
            # Preserve the official foot collision geometry and its visual geoms.
            if geom.contype != 0 or geom.conaffinity != 0:
                side = parent_name.split("_", maxsplit=1)[0]
                foot_collision_count[side] += 1
                geom.name = f"{side}_foot{foot_collision_count[side]}_collision"
            continue
        else:
            # The chair task's physical interaction layer is feet + X-Hand only,
            # matching the previous run's collision policy.
            geom.contype = 0
            geom.conaffinity = 0
    return spec


def robot_spec(config, *, repaired_collision=True):
    """Build the identical robot collision model for offline and online use."""
    spec = _load_official_xhand_spec(config.xml)
    original = mujoco.MjSpec.from_file(str(config.xml))
    if len(spec.geoms) != len(original.geoms):
        raise ValueError("Robot collision restoration requires matching geometry order")
    for geom, source in zip(spec.geoms, original.geoms, strict=True):
        if source.contype or source.conaffinity:
            geom.contype, geom.conaffinity = 2, 1
    for side, bounds in config.palm_bounds.items():
        bounds = np.asarray(bounds)
        geom = spec.geom(side + "_xhand_palm_collision")
        geom.pos, geom.size = bounds.mean(0), np.diff(bounds, axis=0)[0] / 2
    if repaired_collision and config.hand_collision_manifest:
        path = config.hand_collision_manifest
        manifest = json.loads(path.read_text())
        if manifest["schema"] != "xhand-distal-visual-hulls-v1" or len(manifest["geoms"]) != 10:
            raise ValueError("Expected ten mesh-derived X-Hand distal hulls")
        assets = dict(spec.assets)
        for item in manifest["geoms"]:
            mesh = Path(item["mesh_file"])
            if not mesh.is_absolute():
                mesh = (path.parent / mesh).resolve()
            geom = spec.geom(item["geom_name"])
            if geom.parent.name != item["body_name"]:
                raise ValueError("Hand collision mesh is in a different local frame")
            assets[mesh.name] = mesh.read_bytes()
            spec.add_mesh(name=item["mesh_name"], file=mesh.name, maxhullvert=min(128, item["hull_vertices"]))
            geom.type = mujoco.mjtGeom.mjGEOM_MESH
            geom.meshname = item["mesh_name"]
            geom.pos = [0, 0, 0]
            geom.quat = [1, 0, 0, 0]
            geom.size = [1, 1, 1]
        spec.assets = assets
    return spec
