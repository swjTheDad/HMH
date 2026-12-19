"""Wire an audited `RoomPackage` into Stage A 50 Hz tasks, `ScenePolicy`, and Stage B `ObjWM`."""

from __future__ import annotations

import itertools
import json
import shutil
from pathlib import Path
from typing import Any

import mujoco

from human2robot.data.contracts import load_task
from human2robot.scene.builder import environment_spec as h2r_env_spec
from human2robot.scene.builder import object_spec as h2r_obj_spec

from ..assets import OUTPUT, save


def apply_room_package_to_episodes(
    room_dir: str | Path,
    episode_task_dirs: list[Path],
    stage_a_shared_dirs: list[Path] | None = None,
) -> list[str]:
    """Update `environment.json` and `task.json` across episodes (preserving `*.orig_room.bak` once)."""
    rdir = Path(room_dir).resolve()
    val = json.loads((rdir / "room_validation.json").read_text())
    if not val.get("all_gates_passed"):
        raise ValueError(f"Refusing to apply unvalidated RoomPackage {rdir}: {val}")

    raw_entries = json.loads((rdir / "environment.json").read_text())
    env_entries = []
    for entry in raw_entries:
        e_copy = dict(entry)
        if "xml" in e_copy:
            xp = Path(e_copy["xml"])
            if not xp.is_absolute() or not xp.is_file():
                cand = rdir / xp.name
                if cand.is_file():
                    e_copy["xml"] = str(cand.resolve())
        env_entries.append(e_copy)
    updated: list[str] = []

    for ep_dir in episode_task_dirs:
        ep_dir = Path(ep_dir).resolve()
        for fname in ("environment.json", "task.json"):
            fp = ep_dir / fname
            bak = ep_dir / f"{fname}.orig_room.bak"
            if fp.is_file() and not bak.is_file():
                shutil.copy2(fp, bak)

        (ep_dir / "environment.json").write_text(json.dumps(env_entries, indent=2) + "\n")
        (ep_dir / "room_package.json").write_text(json.dumps({"room_dir": str(rdir)}, indent=2) + "\n")
        t_doc = json.loads((ep_dir / "task.json").read_text())
        t_doc["environment"] = env_entries
        (ep_dir / "task.json").write_text(json.dumps(t_doc, indent=2, ensure_ascii=False) + "\n")
        load_task(ep_dir / "task.json", check_inputs=False)
        updated.append(ep_dir.name)

    if stage_a_shared_dirs:
        for sa_dir in stage_a_shared_dirs:
            inp50 = Path(sa_dir).resolve() / "input_50hz"
            t50_path = inp50 / "task.json"
            if t50_path.is_file():
                bak = inp50 / "task.json.orig_room.bak"
                if not bak.is_file():
                    shutil.copy2(t50_path, bak)
                t50 = json.loads(t50_path.read_text())
                t50["environment"] = env_entries
                t50_path.write_text(json.dumps(t50, indent=2, ensure_ascii=False) + "\n")
                (inp50 / "room_package.json").write_text(json.dumps({"room_dir": str(rdir)}, indent=2) + "\n")
                load_task(t50_path, check_inputs=False)
    return updated


def build_updated_a3_scene_and_policy(
    task_50_path: str | Path,
    prior_scene_policy_cfg: dict[str, Any],
    out_scene_dir: str | Path,
) -> tuple[mujoco.MjModel, dict[str, Any], Path]:
    """Compile fresh A3 50 Hz `scene.mjb` + `scene.zip` + updated `scene_policy_cfg` for the new room."""
    out_dir = Path(out_scene_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    task = load_task(Path(task_50_path))

    spec = mujoco.MjSpec()
    spec.option.timestep = 0.005
    spec.option.ccd_iterations = 50
    spec.worldbody.add_geom(
        name="terrain",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[100, 100, 0.1],
        contype=1,
        conaffinity=7,
        friction=[1.0, 0.005, 0.0001],
        rgba=[0.2, 0.3, 0.4, 1.0],
    )
    entities = {
        "robot": mujoco.MjSpec.from_file(str(OUTPUT / "robot.xml")),
        task.object.name: h2r_obj_spec(task.object),
    }
    entities.update({e.name: h2r_env_spec(e) for e in task.environment})
    for name, entity in entities.items():
        spec.attach(entity, prefix=name + "/", frame=spec.worldbody.add_frame())
    spec.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_NATIVECCD
    model = spec.compile()

    mjb_path = out_dir / "scene.mjb"
    zip_path = out_dir / "scene.zip"
    mujoco.mj_saveModel(model, str(mjb_path))
    spec.to_zip(str(zip_path))

    # Rebuild regions + self-collision rules dynamically against the new `model`:
    regions: list[dict[str, Any]] = [
        {"id": "ground", "geoms": ["terrain"]},
        {"id": "object", "bodies": [f"{task.object.name}/{task.object.body}"]},
    ]
    for side in ("left", "right"):
        regions += [
            {"id": f"{side}_hand", "subtrees": [f"robot/{side}_wrist_yaw_link"]},
            {"id": f"{side}_foot", "subtrees": [f"robot/{side}_ankle_roll_link"]},
        ]
    for e in task.environment:
        if e.kind == "table":
            regions.append({"id": e.name, "geoms": [f"{e.name}/{e.name}_top"]})
        else:
            regions.append({"id": e.name, "subtrees": [f"{e.name}/{e.name}"]})

    native_bodies = sorted(
        {
            int(model.geom_bodyid[g])
            for g in range(model.ngeom)
            if (model.geom_contype[g] or model.geom_conaffinity[g]) and model.geom(g).name.startswith("robot/")
        }
    )
    excluded = {int(x) for x in model.exclude_signature}
    for bid in native_bodies:
        regions.append({"id": f"native_body_{bid}", "bodies": [model.body(bid).name]})

    valid_region_ids = {r["id"] for r in regions}
    base_contacts = [
        c
        for c in prior_scene_policy_cfg["program"]["contacts"]
        if not str(c["id"]).startswith("native_self_")
        and c["a"] in valid_region_ids
        and c["b"] in valid_region_ids
    ]
    all_phase_ids = [p["id"] for p in prior_scene_policy_cfg["program"]["phases"]]
    for a, b in itertools.combinations(native_bodies, 2):
        wa, wb = int(model.body_weldid[a]), int(model.body_weldid[b])
        if (
            wa == wb
            or int(model.body_weldid[model.body_parentid[wa]]) == wb
            or int(model.body_weldid[model.body_parentid[wb]]) == wa
        ):
            continue
        if (a << 16) + b in excluded:
            continue
        base_contacts.append(
            {
                "id": f"native_self_{a}_{b}",
                "a": f"native_body_{a}",
                "b": f"native_body_{b}",
                "mode": "avoid",
                "load_bearing": False,
                "phases": all_phase_ids,
                "clearance_m": 0.0,
                "penetration_tolerance_m": 0.0,
                "reason": "Native model self-collision; vendor exclusions retained",
            }
        )

    new_policy_cfg = {
        "task": {
            **dict(prior_scene_policy_cfg["task"]),
            "scene": str(mjb_path),
            "regions": regions,
        },
        "program": {
            "phases": prior_scene_policy_cfg["program"]["phases"],
            "contacts": base_contacts,
            "default_clearance_m": prior_scene_policy_cfg["program"]["default_clearance_m"],
        },
    }
    save(out_dir / "scene_policy.json", new_policy_cfg)
    return model, new_policy_cfg, zip_path
