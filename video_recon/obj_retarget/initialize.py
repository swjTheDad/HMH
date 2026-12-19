"""Fresh tray initialization from asset, DA3-LARGE and all SAM3 mask pieces."""
from pathlib import Path

import numpy as np

from .common import observations, save_revision, write_json
from .geometry import mask_box, project, translation
from .assets import orientation_candidates, select_scale_frame
from .refine import Objective, local_search
from .render import Renderer


def centered_pose(rotation, depth, box, vertices, scale, k):
    p = np.eye(4)
    p[:3, :3] = rotation
    target = (box[:2] + box[2:]) / 2
    p[:3, 3] = translation(target, depth, k)
    # Align rendered geometry's bbox center, not the biased mean of sampled vertices.
    for _ in range(2):
        uv, _ = project(vertices, p, scale, k)
        center = (uv.min(axis=0) + uv.max(axis=0)) / 2
        p[:2, 3] += (target - center) * p[2, 3] / k[[0, 1], [0, 1]]
    return p


def single_frame_seed(c, obs, objective, i):
    root, size = Path(c["run_dir"]), c["fit_size"]
    box = mask_box(objective.mask[i])
    if box is None:
        raise ValueError("Scale keyframe has no object mask")
    vertices = obs["vertices"]
    choices = []
    best = None
    for r, orientation_info in orientation_candidates(c["initialize"]):
        # Width determines an initial scale at observed depth; test nearby scales.
        trial = np.eye(4)
        trial[:3, :3] = r
        trial[:3, 3] = translation((box[:2] + box[2:]) / 2, obs["center_depth"][i], objective.k[i])
        small_scale = 0.01
        uv, _ = project(vertices, trial, small_scale, objective.k[i])
        estimate = small_scale * (box[2] - box[0]) / np.ptp(uv[:, 0])
        for factor in c["initialize"]["scale_factors"]:
            scale = estimate * factor
            pose = centered_pose(r, obs["center_depth"][i], box, vertices, scale, objective.k[i])
            with Renderer(root / "mesh_centered.obj", scale, size) as renderer:
                result = objective.measure(renderer, i, pose)
            if not np.isfinite(result['loss']):
                continue
            entry = dict(**orientation_info, scale=float(scale), **result)
            choices.append(entry)
            if best is None or result["loss"] < best[0]:
                best = (result["loss"], scale, pose, entry)
    if best is None:
        raise ValueError(f'No admissible object orientation/scale candidate at frame {i}')
    _, scale, seed, chosen = best
    return scale, seed, chosen, dict(selected=chosen, candidates=choices)


def initialize(c):
    root = Path(c["run_dir"])
    if (root / "state.json").exists():
        raise FileExistsError("Initialization already exists; use a new run_dir for a fresh start")
    obs = observations(c)
    size = c["fit_size"]
    objective = Objective.from_config(obs, c)
    i = select_scale_frame(obs, c["initialize"]["scale_frame"])
    mode = c["initialize"].get("scale_estimation", {}).get("mode", "single_frame")
    if mode in ('asset_calibration', 'task_asset'):
        from .scale import fixed_asset_scale_seed
        scale, seed, chosen, report = fixed_asset_scale_seed(c, obs, objective, i, centered_pose)
        write_json(root / 'reports' / 'scale_calibration.json', report)
    elif mode == "multi_frame":
        from .scale import estimate_multiframe, select_scale_frames
        if objective.orientation_prior is not None:
            selected, _ = select_scale_frames(obs, c['initialize']['scale_estimation'])
            rotations = [r for r, _ in orientation_candidates(c['initialize'])]
            for frame in sorted(set(selected + [i])):
                admissible = False
                for rotation in rotations:
                    candidate = np.eye(4)
                    candidate[:3, :3] = rotation
                    if not objective.orientation_terms(frame, candidate)['orientation_prior_rejected']:
                        admissible = True
                        break
                if not admissible:
                    raise ValueError(f'No admissible upright orientation candidate at scale frame {frame}')
        scale, seed, chosen, report = estimate_multiframe(c, obs, objective, i, centered_pose)
        write_json(root / "reports" / "scale_calibration.json", report)
    elif mode == "single_frame":
        scale, seed, chosen, report = single_frame_seed(c, obs, objective, i)
    else:
        raise ValueError(f"Unknown scale estimation mode: {mode}")
    vertices = obs["vertices"]
    # Scale is frozen after this search. Every later pose remains in the same gauge.
    n = len(obs["frame_ids"])
    poses = np.tile(seed, (n, 1, 1))
    settings = dict(c["refine"], passes=2, rotation_step_deg=8.0,
                    max_rotation_from_initial_deg=35.0, max_translation_from_initial_px=24.0)
    with Renderer(root / "mesh_centered.obj", scale, size) as renderer:
        previous = seed
        for frame in range(n):
            box = mask_box(objective.mask[frame])
            if box is None:
                poses[frame] = previous
                objective.require_orientation(frame, poses[frame])
                continue
            pose = centered_pose(previous[:3, :3], obs["center_depth"][frame], box,
                                 vertices, scale, objective.k[frame])
            poses[frame] = local_search(renderer, objective, frame, pose, pose,
                                       previous, settings, size[0] / c["image_size"][0])
            previous = poses[frame]
            if frame % 25 == 0:
                print(f"Initialize object pose {frame}/{n}", flush=True)
    revision = save_revision(c, poses, scale, "initialize", dict(
        source="fresh DA3-LARGE-1.1 + SAM3 + asset; no legacy V6 pose import",
        scale_frame=i, selected=chosen, semantic_prior=c["initialize"].get("orientation_mode", "upright"),
        visibility_model=objective.visibility_model))
    write_json(root / "reports" / "initialization.json", report)
    print(f"Initialized {revision}; frozen global scale={scale:.8f}", flush=True)
