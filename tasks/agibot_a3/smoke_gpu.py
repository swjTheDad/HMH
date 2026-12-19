"""One-world native-model GPU integration check; never starts a training job."""

import argparse
import json
from pathlib import Path

import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp

from .assets import load_a3_model


def run(scene, motion, output):
    model = load_a3_model(scene)
    source_flags = int(model.opt.disableflags)
    # Warp cannot select CPU libccd. Convert only this in-memory execution model.
    model.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
    data = mujoco.MjData(model)
    data.qpos[:] = np.load(motion)["qpos"][0]
    mujoco.mj_forward(model, data)
    wp.init()
    with wp.ScopedDevice("cuda:0"):
        gpu_model = mjw.put_model(model)
        gpu_data = mjw.put_data(model, data, nworld=1, nconmax=256, njmax=2048)
        for _ in range(2):
            mjw.step(gpu_model, gpu_data)
        wp.synchronize()
        q, v = gpu_data.qpos.numpy(), gpu_data.qvel.numpy()
    report = {
        "scene": str(scene),
        "motion": str(motion),
        "worlds": 1,
        "steps": 2,
        "nq": model.nq,
        "nv": model.nv,
        "actuators": model.nu,
        "equality_constraints": model.neq,
        "finite": bool(np.isfinite(q).all() and np.isfinite(v).all()),
        "scope": "GPU scene/linkage load and two zero-control integration steps only",
        "tracking_or_task_success_validated": False,
        "training_started": False,
        "source_disableflags": source_flags,
        "gpu_disableflags": int(model.opt.disableflags),
        "collision_backend": "Warp native; CPU libccd selection flag removed explicitly",
    }
    output.write_text(json.dumps(report, indent=2) + "\n")
    if not report["finite"]:
        raise ValueError("Nonfinite GPU smoke state")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene", type=Path)
    p.add_argument("motion", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    print(json.dumps(run(a.scene, a.motion, a.output)), flush=True)
