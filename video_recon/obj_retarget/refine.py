"""Small bounded, numerical object-only refinement. No visual decisions here."""
from pathlib import Path

import cv2
import numpy as np

from .common import head, load_pose, observations, save_revision, write_json
from .geometry import delta_pose, rotation_distance
from .render import Renderer


class Objective:
    def __init__(self, obs, size, orientation_prior=None, *, environment_occlusion=None):
        w, h = size
        oh, ow = obs["masks"].shape[1:]
        self.k = obs["K"].copy()
        self.k[:, 0] *= w / ow
        self.k[:, 1] *= h / oh
        def resize(key):
            return np.stack([cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST) for m in obs[key]])
        self.mask, self.person = resize("masks").astype(bool), resize("people").astype(bool)
        self.depth, self.reliable = resize("depth"), resize("reliable").astype(bool)
        self.orientation_prior = None
        if orientation_prior is not None:
            self._configure_orientation_prior(orientation_prior, obs)
        self.environment_depth = None
        self.visibility_model = dict(person_mask=True, static_environment=environment_occlusion)
        if environment_occlusion is not None:
            from .environment_occlusion import render_environment_depth
            self.environment_depth = render_environment_depth(environment_occlusion, obs, self.k, size)

    @classmethod
    def from_config(cls, obs, config, *, size=None, use_orientation_prior=True):
        prior = config.get('initialize', {}).get('orientation_prior') if use_orientation_prior else None
        return cls(obs, config['fit_size'] if size is None else size, prior,
                   environment_occlusion=config.get('environment_occlusion'))

    def _configure_orientation_prior(self, prior, obs):
        if not isinstance(prior, dict):
            raise ValueError('orientation_prior must be an explicit source-world upright configuration')
        vectors = {}
        for key in ('canonical_axis', 'world_up'):
            value = np.asarray(prior.get(key), dtype=float)
            if value.shape != (3,) or not np.isfinite(value).all() or np.linalg.norm(value) < 1e-8:
                raise ValueError(f'Invalid orientation_prior {key}')
            vectors[key] = value / np.linalg.norm(value)
        soft = float(prior.get('soft_tolerance_deg', 10.))
        hard = float(prior.get('max_tilt_deg', 25.))
        weight = float(prior.get('weight', 1.))
        if not np.isfinite([soft, hard, weight]).all() or not 0 <= soft < hard <= 180 or weight <= 0:
            raise ValueError('orientation_prior requires 0 <= soft tolerance < maximum <= 180 and positive weight')
        source = prior.get('source', {})
        frames = source.get('reviewed_frames', []) if isinstance(source, dict) else []
        if (not isinstance(source, dict) or source.get('reviewer') not in ('assistant_visual', 'user_visual')
                or not str(source.get('rationale', '')).strip() or not isinstance(frames, list) or not frames
                or any(type(i) is not int or i not in set(map(int, obs['frame_ids'])) for i in frames)):
            raise ValueError('orientation_prior requires actual reviewed source frames, reviewer and rationale')
        cameras = np.asarray(obs['c2w'], dtype=float)
        if cameras.shape != (len(self.mask), 4, 4) or not np.isfinite(cameras).all():
            raise ValueError('orientation_prior requires matching finite camera-to-world transforms')
        rotations = cameras[:, :3, :3]
        if (not np.allclose(rotations.transpose(0, 2, 1) @ rotations, np.eye(3), atol=1e-3)
                or not np.allclose(np.linalg.det(rotations), 1., atol=1e-3)):
            raise ValueError('orientation_prior requires proper camera-to-world rotations')
        self.orientation_prior = dict(**vectors, soft_tolerance_deg=soft, max_tilt_deg=hard, weight=weight)
        self.camera_to_world_rotations = rotations

    def orientation_terms(self, frame, pose):
        """Evaluate an object-local axis in the actual source-world camera gauge."""
        if self.orientation_prior is None:
            return {}
        prior = self.orientation_prior
        axis = self.camera_to_world_rotations[frame] @ pose[:3, :3] @ prior['canonical_axis']
        if not np.isfinite(axis).all() or np.linalg.norm(axis) < 1e-8:
            raise ValueError('Invalid object rotation for orientation_prior')
        axis /= np.linalg.norm(axis)
        angle = float(np.rad2deg(np.arccos(np.clip(axis @ prior['world_up'], -1., 1.))))
        excess = max(0., angle - prior['soft_tolerance_deg'])
        penalty = prior['weight'] * (excess / (prior['max_tilt_deg'] - prior['soft_tolerance_deg'])) ** 2
        return dict(orientation_tilt_deg=angle, orientation_prior_penalty=float(penalty),
                    orientation_prior_rejected=bool(angle > prior['max_tilt_deg'] + 1e-7))

    def require_orientation(self, frame, pose):
        if self.orientation_terms(frame, pose).get('orientation_prior_rejected', False):
            raise ValueError(f'No admissible upright object pose at frame {frame}')

    def measure(self, renderer, frame, pose):
        prior = self.orientation_terms(frame, pose)
        if prior.get('orientation_prior_rejected', False):
            return dict(loss=float('inf'), iou=None, depth_error=None, valid_depth_pixels=0, **prior)
        alpha, dep, _ = renderer.render(pose, self.k[frame])
        mask = self.mask[frame]
        visible = alpha.astype(bool) & ~(self.person[frame] & ~mask)
        visibility = {}
        if self.environment_depth is not None:
            # Do not discard a cabinet's whole 2-D footprint: an object in front
            # remains visible. An observed object pixel still in the union penalizes
            # candidates incorrectly placed behind an obstacle.
            occluded = alpha.astype(bool) & (dep > self.environment_depth[frame])
            visible &= ~occluded
            visibility = dict(environment_occluded_pixels=int(occluded.sum()),
                              rendered_object_pixels=int(np.count_nonzero(alpha)))
        intersection = visible & mask
        union = visible | mask
        iou = float(intersection.sum() / max(1, union.sum()))
        valid = intersection & self.reliable[frame] & np.isfinite(dep)
        depth_error = (float(np.median(np.abs(dep[valid] - self.depth[frame][valid])))
                       if valid.sum() >= 4 else None)
        depth_relative = (depth_error / float(np.median(self.depth[frame][valid]))
                          if depth_error is not None else 0.10)
        if not mask.any():
            return dict(loss=prior.get('orientation_prior_penalty', 0.0), iou=None,
                        depth_error=None, valid_depth_pixels=0, **prior, **visibility)
        return dict(loss=1 - iou + 0.4 * min(depth_relative / 0.04, 3.0)
                         + prior.get('orientation_prior_penalty', 0.0), iou=iou,
                    depth_error=depth_error, valid_depth_pixels=int(valid.sum()), **prior, **visibility)


def local_search(renderer, objective, i, pose, anchor, previous, config, pixel_ratio, report=None):
    """Coordinate descent around `anchor` (its turn, shift and depth limits and its weak prior stay those of the anchor)
    over `passes` shrinking steps; each step is swept up to config['repeat'] times (default once) until a sweep moves
    nothing. report (a dict): stop ('step_stationary': every step stopped moving; 'budget_exhausted': some step still
    moved after `repeat` sweeps), boundary_hit (the last step's sweeps turned down a better candidate for leaving the
    limits around the anchor), sweeps."""
    project = getattr(objective, 'project_pose', lambda frame, value: value)
    projections = getattr(objective, 'project_candidates', lambda frame, value: [project(frame,value)])
    initial_candidates = projections(i, pose.copy())
    current = initial_candidates[0]
    max_rot = config["max_rotation_from_initial_deg"]
    # Older explicit configurations retain their original fixed-depth search.
    depth_step = float(config.get("depth_step_fraction", 0.))
    depth_limit = float(config.get("max_depth_from_initial_fraction", 0.))
    if (not np.isfinite([depth_step, depth_limit]).all()
            or not 0 <= depth_step <= .25 or not 0 <= depth_limit <= .5
            or depth_step > depth_limit):
        raise ValueError("Depth search requires 0 <= step <= .25 and step <= maximum <= .5")
    if not np.isfinite(anchor).all() or anchor[2, 3] <= 0:
        raise ValueError("Depth search requires a finite anchor in front of the camera")
    anchor_center = objective.k[i] @ anchor[:3, 3]
    anchor_uv = anchor_center[:2] / anchor_center[2]
    bounded = [0]
    def score(p, *, require_depth=False):
        if not np.isfinite(p).all() or p[2, 3] <= 0:
            return float("inf")
        angle = rotation_distance(p[:3, :3], anchor[:3, :3])
        center = objective.k[i] @ p[:3, 3]
        shift = np.linalg.norm(center[:2] / center[2] - anchor_uv) / pixel_ratio
        if angle > max_rot or shift > config["max_translation_from_initial_px"] + 1e-9:
            bounded[0] += 1
            return float("inf")
        if abs(p[2, 3] / anchor[2, 3] - 1.) > depth_limit + 1e-9:
            bounded[0] += 1
            return float("inf")
        result = objective.measure(renderer, i, p)
        if require_depth and result.get("valid_depth_pixels", 0) < 4:
            return float("inf")
        # Weak priors: retain orientation through occlusion and discourage jitter.
        temporal = rotation_distance(p[:3, :3], previous[:3, :3]) if previous is not None else 0
        return result["loss"] + 0.015 * (angle / 10) ** 2 + 0.018 * (temporal / 10) ** 2
    if len(initial_candidates)>1:
        current = min(initial_candidates,key=score)
    repeat, sweeps, capped = max(1, int(config.get("repeat", 1))), 0, False
    for iteration in range(config["passes"]):
        rot = config["rotation_step_deg"] / (iteration + 1)
        px = config["translation_step_px"] * pixel_ratio / (iteration + 1)
        options = [dict(dx=-px), dict(dx=px), dict(dy=-px), dict(dy=px)]
        options.extend(dict(axis=a, degrees=s * rot) for a in range(3) for s in [-1, 1])
        if depth_step:
            fraction = depth_step / (iteration + 1)
            options.extend(dict(depth_fraction=s * fraction) for s in [-1, 1])
        bounded[0] = 0
        for sweep in range(repeat):
            start = current
            # Coordinate descent: accept only improvements, then rerender the combined pose.
            for pair in range(0, len(options), 2):
                depth_pair = "depth_fraction" in options[pair]
                # XY/rotation updates can change overlap. Check the current pose
                # now, and require depth evidence on every candidate as well.
                if depth_pair and objective.measure(renderer, i, current).get("valid_depth_pixels", 0) < 4:
                    continue
                candidates = [current] + [p for d in options[pair:pair+2]
                                          for p in projections(i,delta_pose(current,objective.k[i],**d))]
                current = candidates[int(np.argmin([score(p, require_depth=depth_pair) for p in candidates]))]
            sweeps += 1
            if current is start:
                break
        else:
            capped = capped or repeat > 1
    if report is not None:
        report.update(stop='budget_exhausted' if capped else 'step_stationary', boundary_hit=bool(bounded[0]), sweeps=sweeps)
    if hasattr(objective, 'project_pose') and not np.isfinite(score(current)):
        raise ValueError(f'No admissible environment-constrained pose within source bounds at frame {i}')
    objective.require_orientation(i, current)
    return current


def refine(c):
    parent = head(c)
    before = load_pose(c, parent)
    obs = observations(c)
    size = c["fit_size"]
    objective = Objective.from_config(obs, c)
    poses = before["poses_camera"].copy()
    report = []
    with Renderer(Path(c["run_dir"]) / "mesh_centered.obj", float(before["scale"]), size) as renderer:
        for i in range(len(poses)):
            objective.require_orientation(i, poses[i])
            initial = poses[i].copy()
            old = objective.measure(renderer, i, initial)
            if objective.mask[i].any():
                poses[i] = local_search(renderer, objective, i, initial, initial,
                                         poses[i-1] if i else None, c["refine"], size[0] / c["image_size"][0])
            report.append(dict(frame=i, before=old, after=objective.measure(renderer, i, poses[i])))
            if i % 25 == 0:
                print(f"Numerical refine {i}/{len(poses)}", flush=True)
    revision = save_revision(c, poses, before["scale"], "numerical_refine",
                             {"settings": c["refine"], "visual_review": False,
                              "visibility_model": objective.visibility_model}, expected_head=parent)
    write_json(Path(c["run_dir"]) / "reports" / f"{revision}_refine.json", report)
    print(f"Numerical refinement -> {revision}", flush=True)
