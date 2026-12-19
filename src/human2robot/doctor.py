"""Report actual dependencies and input contracts without modifying the system."""

import importlib.metadata as metadata
import sys


def doctor(task):
    import numpy as np

    from .scene.builder import build_scene

    model = build_scene(task).compile()
    versions = {}
    for name in (
        "human2robot",
        "numpy",
        "scipy",
        "mujoco",
        "trimesh",
        "osqp",
        "torch",
        "mjlab",
        "mujoco-warp",
        "rsl-rl-lib",
    ):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    legacy = [p for p in sys.path if "human-data-gen" in p]
    if legacy:
        raise RuntimeError("Legacy repository is on the runtime import path: " + str(legacy))
    return {
        "python": sys.executable,
        "versions": versions,
        "task": task.name,
        "scene": {"nq": model.nq, "nv": model.nv, "geoms": model.ngeom, "mocap_entities": model.nmocap},
        "independent_imports": True,
        "human_frames": len(np.load(task.inputs.human_motion)["frames"]),
        "review_exists": bool(task.model_review and task.model_review.is_file()),
    }
