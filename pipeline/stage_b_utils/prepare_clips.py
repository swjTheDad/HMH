"""Package accepted 50 Hz references with the reviewed physics priors."""

import concurrent.futures
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from campaign_paths import (
    A3_DERIVED_DIR,
    CLIPS,
    EPISODES,
    REFS,
    RUNS,
    SM,
    SOURCE,
    SUITES,
    TASKS_DIR,
    campaign_env,
    digest,
    episode_family,
    read_json,
    resolve_prior,
    write_json,
)
from e2e_paths import object_physics


def prepare(ep, *, refs=REFS, clip_root=CLIPS, logs=RUNS):
    report = read_json(refs / ep / "report.json")
    if report.get("passed") is not True or report["lead_in"]["start_frame"] is None:
        raise ValueError(f"{ep}: Stage A promotion gate failed")
    task = TASKS_DIR / ep / "task.json"
    if not task.is_file():
        task = SOURCE / "data/tasks_shared" / ep / "task.json"
    task_doc = read_json(task)
    family = episode_family(ep, task)
    prior = resolve_prior(family)
    physical = object_physics(prior, task_doc["object"])
    expected_mass = physical["mass_kg"]
    expected_fracs = list(physical["part_mass_fractions"])
    expected_soft = list(physical["soft_parts"])
    out = clip_root / ep
    env = campaign_env()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    log_dir = logs / "preparation" / ep
    log_dir.mkdir(parents=True, exist_ok=True)
    with (log_dir / "prepare.log").open("w") as log:
        subprocess.run([
            SM, "-m", "supermimic.scripts.prepare_objwm_clip",
            "--episode", ep, "--family", family, "--stage-a", refs / ep,
            "--reference", refs / ep / "reference_50hz",
            "--task", task, "--out", out, "--materials", prior["materials_file"],
            "--mass-kg", str(expected_mass), "--start-frame", str(report["lead_in"]["start_frame"]),
            "--object-friction", *map(str, physical["friction"]),
            "--part-mass-fractions", *map(str, expected_fracs),
            "--soft-parts", *map(str, expected_soft),
        ], cwd=log_dir, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    clip = read_json(out / "clip.json")
    # Stage A validated the exact linkage before exporting to FP32. Independent
    # rounding of masters and passives can introduce a one-ULP mismatch on load.
    # Use the same FP32 product that the native SuperMimic mimic metric evaluates.
    rules = read_json(A3_DERIVED_DIR / "manifest.json")["mimic"]
    path = Path(clip["motion_file"])
    motion = dict(np.load(path))
    names = motion["joint_names"].tolist()
    corrections = {}
    for field in ("joint_pos", "joint_vel"):
        arr = motion[field]
        worst = 0.0
        for passive, rule in rules.items():
            assert float(rule["offset"]) == 0
            i, j = names.index(passive), names.index(rule["joint"])
            exact = arr[:, j] * np.float32(rule["multiplier"])
            worst = max(worst, float(np.abs(arr[:, i] - exact).max()))
            arr[:, i] = exact
            assert np.array_equal(arr[:, i], arr[:, j] * np.float32(rule["multiplier"]))
        corrections[field] = worst
    with path.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f, **motion)
    path.with_suffix(".tmp").replace(path)
    clip["scene_group"] = next((group for group, members in SUITES.items() if ep in members), family)
    clip["initial_joint_pos"] = dict(zip(names, motion["joint_pos"][clip["start_frame"]].tolist()))
    clip["provenance"]["native_mimic"] = {
        "joints": len(rules), "arithmetic": "FP32 as loaded by ObjectMotionLoader",
        "max_adjustment_from_stage_a": corrections, "max_residual_rad": 0.0,
    }
    write_json(out / "clip.json", clip)
    obj = clip["object"]
    v = clip["provenance"]["stage_a_validation"]
    assert v["kinematic_scene_passed"] is True and v["mimic_error_max_rad"] == 0
    assert clip["fps"] == 50 and abs(float(obj["mass_kg"]) - expected_mass) < 1e-6
    assert obj["part_mass_fractions"] == expected_fracs
    assert obj["soft_parts"] == expected_soft
    for room in clip["environment"]:
        path = Path(room["xml"])
        assert path.is_file(), f"Missing room XML for {ep}: {path}"
        geoms = ET.parse(path).findall(".//geom")
        assert len(geoms) >= 1
    print(ep, clip["frames"], "packager start", clip["start_frame"], flush=True)
    return ep, clip


def main():
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        docs = dict(pool.map(prepare, EPISODES))
    for family, eps in SUITES.items():
        first = docs[eps[0]]
        mesh_hashes = [digest(p) for p in first["object"]["collision_meshes"]]
        for ep in eps[1:]:
            assert docs[ep]["environment"] == first["environment"]
            assert [digest(p) for p in docs[ep]["object"]["collision_meshes"]] == mesh_hashes
        write_json(CLIPS / (family + "_6clip_v4.json"), {
            "schema": "supermimic-objwm-a3-suite/v1", "family": family,
            "suite": family + "_6clip_v4", "clips": [ep + "/clip.json" for ep in eps],
        })


if __name__ == "__main__":
    main()
