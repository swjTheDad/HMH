"""Export each actual mjlab suite scene for native CPU MuJoCo reset and replay audits."""

import hashlib
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from campaign_paths import CLIPS, RUNS, SUITES
from finalize_clips import exact_default
from mjlab.scene import Scene
from supermimic.tasks.a3.assets import A3_DERIVED_DIR, a3_native_spec
from supermimic.tasks.a3.env_cfg import A3Clip, a3_objwm_env_cfg


def main():
    meshes = ET.parse(A3_DERIVED_DIR / "robot.xml").getroot()
    vendor = A3_DERIVED_DIR / meshes.find("compiler").get("meshdir", ".")
    robot_paths = {e.get("name"): vendor / e.get("file") for e in meshes.findall("asset/mesh")}
    native = a3_native_spec().compile()
    for family, eps in SUITES.items():
        for ep in eps:
            (RUNS / "preparation" / ep).mkdir(parents=True, exist_ok=True)
            with np.load(CLIPS / ep / "motion_objwm.npz") as z:
                np.save(RUNS / "preparation" / ep / "native_default.npy", exact_default(z, native))
        clip = A3Clip.load(CLIPS / eps[0] / "clip.json")
        cfg = a3_objwm_env_cfg(clip, play=True)
        scene = Scene(cfg.scene, device="cpu")
        model = scene.compile()
        cfg.sim.mujoco.apply(model)
        root = ET.fromstring(scene.spec.to_xml())
        # MjSpec.attach prefixes mesh filenames internally. Recover the exact reviewed
        # files by name and compare bytes, so a 3.4 CPU model needs no copied assets.
        assets = scene.spec.assets
        paths = {f"robot/{k}": v for k, v in robot_paths.items()}
        obj = clip.object
        paths[f"{obj.name}/{obj.name}_visual_mesh"] = Path(obj.visual_mesh)
        for i, path in enumerate(obj.collision_meshes):
            paths[f"{obj.name}/{obj.name}_hull_{i:03d}"] = Path(path)
        for mesh in root.findall("asset/mesh"):
            if mesh.get("file") is None:
                continue
            file = mesh.get("file")
            target = paths.get(mesh.get("name"))
            if target is None:
                # The room may use arbitrary authored meshes. Preserve its compiled
                # asset bytes even when the source has no stable external filename.
                data = assets.get(file)
                if data is None:
                    target = Path(file).resolve(strict=True)
                else:
                    folder = RUNS / "preparation/cpu_models/assets"
                    folder.mkdir(parents=True, exist_ok=True)
                    target = folder / (hashlib.sha256(data).hexdigest() + Path(file).suffix)
                    if not target.exists():
                        target.write_bytes(data)
            if file in assets and target.read_bytes() != assets[file]:
                raise ValueError(f"Compiled mesh does not match the source asset {target}")
            mesh.set("file", str(target))
        opt = root.find("option")
        if opt is None:
            opt = ET.SubElement(root, "option")
        for k in ("timestep", "gravity", "integrator", "impratio", "cone", "jacobian", "solver",
                  "iterations", "tolerance", "ls_iterations", "ls_tolerance", "ccd_iterations"):
            value = getattr(cfg.sim.mujoco, k)
            if k == "solver":
                value = {"newton": "Newton", "cg": "CG", "pgs": "PGS"}[value]
            opt.set(k, " ".join(map(str, value)) if isinstance(value, tuple) else str(value))
        # Omit the checkerboard texture generated in memory. It is visual only.
        for tex in root.findall("asset/texture"):
            if tex.get("file") is None and tex.get("builtin") is None:
                for material in root.findall("asset/material"):
                    if material.get("texture") == tex.get("name"):
                        material.attrib.pop("texture")
                root.find("asset").remove(tex)
        folder = RUNS / "preparation" / "cpu_models"
        folder.mkdir(exist_ok=True, parents=True)
        ET.ElementTree(root).write(folder / (family + ".xml"), encoding="utf-8")
        print(family, "mjlab compiled", model.nq, model.nv, model.nu, model.neq,
              "mass", model.body(f"{obj.name}/{obj.body}").mass.tolist(), "MuJoCo", mujoco.__version__)


if __name__ == "__main__":
    main()
