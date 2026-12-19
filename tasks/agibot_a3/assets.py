"""Derive loadable A3 assets without modifying the pinned official files."""

import argparse
import copy
import hashlib
import json
import os
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from human2robot.data.transforms import diagnostic_json
from human2robot.scene.model_io import load_model

_DEFAULT_DATA_ROOT = Path(os.environ.get("HMH_DATA_ROOT", str(Path(__file__).resolve().parents[2] / "data")))
COMMIT = "589f508ff357447c610a3f3004419035ddc8f153"
VENDOR = Path(os.environ.get("A3_VENDOR_DIR", str(_DEFAULT_DATA_ROOT / "assets/agibot_a3/vendor")))
OUTPUT = Path(os.environ.get("A3_DERIVED_DIR", str(_DEFAULT_DATA_ROOT / "assets/agibot_a3/derived_v1")))


def save(path, value):
    path.write_text(json.dumps(diagnostic_json(value), ensure_ascii=False, indent=2) + "\n")


def mesh_dirs(output=None):
    """Directories holding the vendor meshes referenced by the derived A3 models."""
    robot_xml = Path(output or OUTPUT) / "robot.xml"
    if not robot_xml.is_file():
        return ()
    compiler = ET.parse(robot_xml).getroot().find("compiler")
    if compiler is None or not compiler.get("meshdir"):
        return ()
    directory = Path(compiler.get("meshdir"))
    return ((directory if directory.is_absolute() else (robot_xml.parent / directory).resolve()),)


def load_a3_model(path):
    """Load a derived A3 model or an A3 scene; `.mjb` caches fall back to their `.xml`/`.zip` sibling."""
    return load_model(path, asset_dirs=mesh_dirs())


def write(root, path):
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    model = mujoco.MjModel.from_xml_path(str(path))
    mujoco.mj_saveModel(model, str(path.with_suffix(".mjb")))
    return model


def prepare(vendor=VENDOR, output=OUTPUT):
    actual = subprocess.check_output(["git", "-C", str(vendor), "rev-parse", "HEAD"], text=True).strip()
    if actual != COMMIT:
        raise ValueError("Unexpected vendor revision; inspect before adapting")
    output.mkdir(parents=True, exist_ok=False)
    source = vendor / "a3_ultra_t3d0/mjcf/a3_ultra_t3d0.xml"
    urdf = vendor / "a3_ultra_t3d0/urdf/model.urdf"
    root = ET.parse(source).getroot()
    missing_includes = [x.get("file") for x in root.findall("include")]
    for x in root.findall("include") + root.findall("keyframe"):
        root.remove(x)
    # This is a robot-only model; each task supplies its actual floor and scene.
    root.find("compiler").set("meshdir", str((source.parent / "../meshes").resolve()))
    names = {b.get("name"): b.get("name").replace("_Link", "_link") for b in root.iter("body")}
    names["pelvis_link"] = "pelvis"
    for el in root.iter():
        if el.tag == "body":
            el.set("name", names[el.get("name")])
        for key in ("body", "body1", "body2"):
            if el.get(key) in names:
                el.set(key, names[el.get(key)])
        if el.get("objtype") == "body" and el.get("objname") in names:
            el.set("objname", names[el.get("objname")])
    for body in root.iter("body"):
        for k, geom in enumerate(body.findall("geom")):
            if not geom.get("name"):
                geom.set("name", f"{body.get('name')}_{geom.get('class', 'geom')}_{k}")
    model = write(root, output / "robot.xml")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    ur = ET.parse(urdf).getroot()
    limits = {
        j.get("name"): {k: float(v) for k, v in j.find("limit").attrib.items()}
        for j in ur.findall("joint")
        if j.find("limit") is not None
    }
    mimic = {
        j.get("name"): j.find("mimic").attrib for j in ur.findall("joint") if j.find("mimic") is not None
    }
    # Numerical body solve has 29 body joints. Neck and fingers retain physical
    # joints in robot.xml; only this backend freezes them at their zero pose.
    body_root = copy.deepcopy(root)
    for tag in ("actuator", "sensor", "equality"):
        for item in body_root.findall(tag):
            body_root.remove(item)
    for body in body_root.iter("body"):
        for joint in body.findall("joint"):
            if joint.get("name", "").startswith(("L_", "R_", "head_", "ultra_head_")):
                body.remove(joint)
    backend = write(body_root, output / "body.xml")
    feet = {}
    for side in ("left", "right"):
        body_id = model.body(side + "_ankle_roll_link").id
        ids = [
            i
            for i in range(model.ngeom)
            if model.geom_bodyid[i] == body_id and (model.geom_contype[i] or model.geom_conaffinity[i])
        ]
        if any(model.geom_type[i] != mujoco.mjtGeom.mjGEOM_SPHERE for i in ids):
            raise ValueError("Inspect new foot collision representation")
        points, radii = model.geom_pos[ids], model.geom_size[ids, 0]
        height = float(np.max(radii - points[:, 2]))
        support = points[np.abs(points[:, 2] - radii + height) < 1e-6]
        feet[side] = {
            "points": points.tolist(),
            "radii": radii.tolist(),
            "ankle_height": height,
            "support_points": support.tolist(),
        }
        # Standalone hand retains the complete official wrist/hand geometry,
        # all 16 physical finger joints and the six mimic constraints.
        hand = copy.deepcopy(root)
        world = hand.find("worldbody")
        wrist = copy.deepcopy(hand.find(f".//body[@name='{side}_wrist_yaw_link']"))
        world.clear()
        world.append(wrist)
        wrist.set("pos", "0 0 0")
        wrist.set("quat", "1 0 0 0")
        for joint in wrist.findall("joint"):
            wrist.remove(joint)
        ET.SubElement(wrist, "freejoint", name="hand_free_joint")
        for tag in ("sensor",):
            for item in hand.findall(tag):
                hand.remove(item)
        hand_bodies = {b.get("name") for b in wrist.iter("body")}
        for contact in hand.findall("contact"):
            for item in list(contact):
                if not {item.get("body1"), item.get("body2")} <= hand_bodies:
                    contact.remove(item)
        prefix = "L_" if side == "left" else "R_"
        for container in (hand.find("actuator"), hand.find("equality")):
            for item in list(container):
                if not item.get("joint", item.get("joint1", "")).startswith(prefix):
                    container.remove(item)
        write(hand, output / f"{side}_hand.xml")
    report = {
        "schema": "agibot-a3-asset-adapter/v1",
        "repository": "https://github.com/AgibotTech/A3-A3U-robot-model",
        "commit": actual,
        "urdf": str(urdf),
        "source_mjcf": str(source),
        "source_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (source, urdf)},
        "removed_external_scene_includes": missing_includes,
        "body_name_map": names,
        "joint_limits": limits,
        "mimic": mimic,
        "feet": feet,
        "nq": model.nq,
        "nv": model.nv,
        "actuators": model.nu,
        "body_optimization_nv": backend.nv,
        "model_mass_kg": float(model.body_mass.sum()),
        "fixed_neck_reference": True,
        "motor_gains_validated": False,
        "source_keyframe_not_used_for_retargeting": True,
    }
    save(output / "manifest.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vendor", type=Path, default=VENDOR)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    print(json.dumps(prepare(args.vendor, args.output), ensure_ascii=False, indent=2))
