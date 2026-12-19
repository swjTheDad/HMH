"""Measure the common zero-residual controller in native CPU and 64 Warp worlds."""

from __future__ import annotations

import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
from campaign_paths import CLIPS, RUNS, SM, SUITES, campaign_env, fingerprint, read_json, write_json
from cpu_physics import SceneModel
from e2e_paths import allowed_gpu_ids
from finalize_clips import exact_default
from mjlab.scene import Scene
from scipy.spatial.transform import Rotation
from supermimic.scripts.eval_objwm_a3 import _quat_up_and_roll
from supermimic.tasks.a3.assets import a3_controller_parameters, a3_native_spec
from supermimic.tasks.a3.env_cfg import A3Clip, a3_objwm_env_cfg

from human2robot.metrics.rollouts import STABILITY_THRESHOLDS, verify_cohort


def measure_cpu(clip_path: Path, velocity_ff: float = 0.0):
    clip = A3Clip.load(clip_path)
    cfg = a3_objwm_env_cfg(clip, play=True)
    cfg.actions["joint_pos"].velocity_ff = float(velocity_ff)
    model = Scene(cfg.scene, "cpu").compile()
    cfg.sim.mujoco.apply(model)
    with np.load(clip.motion_file) as data:
        motion = dict(data)
    replay = SceneModel(model, motion, clip.family, clip.object.name, clip.object.body, clip.object.free_joint)
    offset = exact_default(motion, a3_native_spec().compile())
    if velocity_ff != 0.0:
        ctrl_params = a3_controller_parameters()
        jnames = motion["joint_names"].tolist()
        td_vec = np.array(
            [
                ctrl_params[n]["damping"] / max(ctrl_params[n]["stiffness"], 1e-6)
                if n in ctrl_params
                else 0.0
                for n in jnames
            ],
            dtype=offset.dtype,
        )
        offset = offset + float(velocity_ff) * motion["joint_vel"] * td_vec[None, :]
    pelvis = model.body("robot/pelvis").id
    feet = [model.body(f"robot/{s}_ankle_roll_link").id for s in ("left", "right")]
    start = clip.start_frame
    replay.reset(start)
    initial_writes = replay.object_writes
    trace = []
    slip, foot_tilts = [], []
    previous = replay.d.xpos[feet, :2].copy()
    for t in range(start, clip.frames - 1):
        replay.control(t, offset[t])
        before = replay.d.time
        mujoco.mj_step(model, replay.d, nstep=cfg.decimation)
        if not np.isclose(replay.d.time - before, cfg.decimation * model.opt.timestep, rtol=1e-8, atol=1e-10):
            raise FloatingPointError(f"Native simulation time discontinuity at frame {t}")
        mujoco.mj_forward(model, replay.d)
        d = replay.d
        if not all(np.isfinite(v).all() for v in (d.qpos, d.qvel, d.qacc)):
            raise FloatingPointError(f"Nonfinite native state at frame {t}")
        active = motion["stance_phase"][t + 1] > .5
        both = active & (motion["stance_phase"][t] > .5)
        tilt = np.degrees(np.arccos(np.clip(d.xmat[feet, 8], -1., 1.)))
        xy = d.xpos[feet, :2].copy()
        speed = 100. * clip.fps * np.linalg.norm(xy - previous, axis=1)
        previous = xy
        slip.extend(speed[both])
        foot_tilts.extend(tilt[active])
        up, roll = _quat_up_and_roll(d.xquat[pelvis])
        ref = Rotation.from_quat(motion["root_quat_w"][t+1], scalar_first=True).as_matrix()[:, 2]
        trace.append([float(np.linalg.norm(d.xpos[pelvis]-motion["root_pos_w"][t+1])),
                      float(np.degrees(np.arccos(np.clip(up @ ref, -1., 1.)))), float(roll),
                      float(np.linalg.norm(d.xpos[replay.obj]-motion["object_pos_w"][t+1]))])
    pos, lean, roll, _ = np.asarray(trace).T
    metrics = {"pelvis_pos_err_p95_m": float(np.percentile(pos, 95)),
               "pelvis_tilt_err_p95_deg": float(np.percentile(lean, 95)), "pelvis_roll_max_deg": float(roll.max()),
               "stance_foot_tilt_p95_deg": float(np.percentile(foot_tilts, 95)), "stance_foot_slip_mean_cm_s": float(np.mean(slip))}
    return {"worlds": 1, "frames": clip.frames, "start_frame": start, "evaluated_steps": len(trace), "finite": True, "clock_continuous": True,
            "object_writes_during_episode": replay.object_writes-initial_writes,
            "metrics": metrics, "trace_fields": ["pelvis_error_m", "pelvis_tilt_error_deg", "pelvis_abs_roll_deg", "object_error_m"],
            "trace": trace}


def pilot_family():
    import os

    family = os.environ.get("A3_PILOT_SUITE")
    if family is None:
        family = "c1_neon" if "c1_neon" in SUITES else next(iter(SUITES))
    if family not in SUITES:
        raise ValueError(f"Unknown pilot evaluation cohort {family}")
    return family


def zero_family(family, gpus):
    root = RUNS / "zero_s1" / family
    signature = fingerprint(family)
    result = root / "gate.json"
    if result.is_file():
        old = read_json(result)
        if (old.get("protocol") == "numerical-zero-v1" and old.get("fingerprint") == signature
                and old.get("passed") is True):
            return
    episodes = SUITES[family]

    def evaluate_group(items):
        gpu, members = items
        for ep in members:
            folder = root / ep
            folder.mkdir(parents=True, exist_ok=True)
            path = CLIPS / ep / "clip.json"
            cpu = measure_cpu(path)
            write_json(folder / "cpu.json", cpu)
            env = campaign_env()
            env.update(CUDA_VISIBLE_DEVICES=str(gpu), CUDA_DEVICE_ORDER="PCI_BUS_ID")
            with (folder / "warp.log").open("w") as log:
                subprocess.run([SM, "-m", "supermimic.scripts.eval_objwm_a3", "--policy", "zero", "--clip", path,
                                "--seed", "1", "--num-envs", "64", "--device", "cuda:0", "--no-video", "--out", folder / "warp"],
                               cwd=RUNS, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)

    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        list(pool.map(evaluate_group, [(gpu, episodes[i::len(gpus)]) for i, gpu in enumerate(gpus)]))
    rows = {}
    for ep in episodes:
        folder = root / ep
        cpu, warp = read_json(folder / "cpu.json"), read_json(folder / "warp/metrics.json")
        verify_cohort(warp, seed=1)
        complete = (cpu["finite"] is True and cpu["clock_continuous"] is True
                    and warp["start_frame"] == cpu["start_frame"] and warp["evaluated_steps"] == cpu["evaluated_steps"]
                    and cpu["frames"] == warp["clip_frames"] and cpu["object_writes_during_episode"] == 0)
        physical = {backend: {k: value < STABILITY_THRESHOLDS[k] for k, value in metrics.items()}
                    for backend, metrics in (("cpu", cpu["metrics"]), ("warp", warp["stability_metrics_all_worlds"]))}
        rows[ep] = {"complete": complete, "stability": physical, "stable_success_rate": warp["stable_success_rate"],
                    "cpu": str(folder / "cpu.json"), "warp": str(folder / "warp/metrics.json"), "passed": complete,
                    "physical_stability_passed": all(all(v.values()) for v in physical.values())}
    passed = all(v["passed"] for v in rows.values())
    write_json(result, {"protocol": "numerical-zero-v1", "family": family, "fingerprint": signature,
                        "passed": passed, "physical_stability_passed": all(v["physical_stability_passed"] for v in rows.values()),
                        "episodes": rows})
    if not passed:
        raise RuntimeError(f"{family} zero-residual CPU/Warp numerical gate failed. See {result}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=tuple(SUITES))
    args = parser.parse_args()
    zero_family(args.family or pilot_family(), allowed_gpu_ids())
