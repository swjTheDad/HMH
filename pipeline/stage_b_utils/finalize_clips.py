"""Freeze exact native references, initial conditions, and the shared grip law."""

import os
from pathlib import Path

import numpy as np
import torch
from campaign_paths import CLIPS, CONFIGS_DIR, REFS, ROOT, RUNS, SOURCE, SUITES, digest, read_json, write_json
from supermimic.tasks.a3.assets import a3_manifest
from supermimic.tasks.a3.env_cfg import A3Clip
from supermimic.tasks.a3.mdp import grip_offsets


def exact_default(z, model):
    names = z["joint_names"].tolist()
    limits = np.array([model.joint(n).range for n in names])
    return grip_offsets(torch.from_numpy(z["contact_phase"]), names, limits).numpy()


def freeze_episode(ep, family):
    path = CLIPS / ep / "clip.json"
    clip = read_json(path)
    motion = Path(clip["motion_file"])
    audit_path = RUNS / "preparation" / ep / "reset_audit.json"
    audit = read_json(audit_path)
    if audit["start_frame"] is None or audit["start_frame"] != clip["start_frame"]:
        raise ValueError(f"{ep} has no verified reset at its Stage A start")
    rules = a3_manifest()["mimic"]
    with np.load(motion) as z, np.load(REFS / ep / "reference_50hz/motion_50hz.npz") as source:
        names = z["joint_names"].tolist()
        src_names = source["physical_joint_names"].tolist()
        if "preload_offset" in z:
            raise ValueError(f"{ep} contains a clip-specific controller offset")
        for field in ("joint_pos", "joint_vel"):
            for j, name in enumerate(names):
                if name in rules:
                    master = rules[name]["joint"]
                    expected = z[field][:, names.index(master)] * np.float32(rules[name]["multiplier"])
                else:
                    expected = source["physical_" + field][:, src_names.index(name)]
                np.testing.assert_array_equal(z[field][:, j], expected)
        for field in ("object_pos_w", "object_quat_w", "object_lin_vel_w", "object_ang_vel_w",
                      "body_pos_w", "source_frame", "original_source_frame"):
            np.testing.assert_array_equal(z[field], source[field].astype(z[field].dtype))
        pelvis = source["body_names"].tolist().index("pelvis")
        for suffix in ("pos_w", "quat_w", "lin_vel_w", "ang_vel_w"):
            np.testing.assert_array_equal(z["root_" + suffix], source["body_" + suffix][:, pelvis])
        np.testing.assert_array_equal(z["contact_phase"], np.stack([source["left_active"], source["right_active"]], axis=1))
    return {
        "episode": ep, "family": family, "frames": clip["frames"], "fps": clip["fps"], "start_frame": clip["start_frame"],
        "clip": str(path.relative_to(ROOT)), "clip_sha256": digest(path), "motion_file": str(motion.relative_to(ROOT)),
        "motion_sha256": digest(motion), "stage_a_sha256": clip["provenance"]["motion_50hz_sha256"],
        "stage_a_reference": clip["provenance"]["stage_a_reference"], "reset_audit": str(audit_path),
        "object_mass_kg": clip["object"]["mass_kg"], "materials": clip["materials"], "material_sha256": digest(clip["materials"]),
        "room_xmls": {item["xml"]: digest(item["xml"]) for item in clip["environment"]},
        "meshes": {str(p): digest(p) for p in [clip["object"]["visual_mesh"], *clip["object"]["collision_meshes"]]},
    }


def finalize():
    docs, suites = {}, {}
    for family, episodes in SUITES.items():
        for ep in episodes:
            docs[ep] = freeze_episode(ep, family)
        path = CLIPS / (family + "_6clip_v4.json")
        suite = A3Clip.load(path)
        if [docs[e]["start_frame"] for e in episodes] != list(suite.clip_start_offsets):
            raise ValueError(f"{family} reset offsets changed at suite load")
        suites[family] = str(path.relative_to(ROOT))
    write_json(CLIPS / "manifest_12clips.json", {
        "schema": "a3-physics-campaign/v2", "episode_count": len(docs), "source": str(SOURCE),
        "visual_priors_sha256": digest(os.environ.get("A3_PHYSICS_PRIORS", CONFIGS_DIR / "visual_physics_priors.json")),
        "suites": suites, "episodes": docs,
    })


if __name__ == "__main__":
    finalize()
