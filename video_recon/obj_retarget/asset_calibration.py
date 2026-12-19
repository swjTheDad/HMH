"""One rigid asset's shared aspect and scale from original SAM3/DA3 evidence.

Only aspect is baked into the output mesh. Per-frame poses are nuisance
parameters, never a trajectory or a visual acceptance. No human input is used.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh
import yaml

from .common import read_json, write_json
from .input_checks import checked_digest as sha256

SCHEMA = 'obj-retarget-asset-calibration/v1'
REVIEW_SCHEMA = 'obj-retarget-asset-calibration-review/v1'
OBSERVATION_KEYS = ('masks', 'people', 'depth', 'conf', 'reliable', 'K', 'c2w', 'frame_ids', 'fps')


def observation_digest(obs):
    """Bind actual numeric observations, independent of NPZ container metadata."""
    digest = hashlib.sha256()
    for key in OBSERVATION_KEYS:
        value = np.ascontiguousarray(obs[key])
        if value.dtype.hasobject:
            raise ValueError('Object arrays are not calibration observations')
        digest.update(json.dumps([key, value.dtype.str, value.shape]).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def factor_axes(log_axes):
    """Unique positive scalar and determinant-one diagonal aspect correction."""
    log_axes = np.asarray(log_axes, dtype=float)
    if log_axes.shape != (3,) or not np.isfinite(log_axes).all():
        raise ValueError('Expected three finite log axis factors')
    mean = float(log_axes.mean())
    scalar, ratios = float(np.exp(mean)), np.exp(log_axes - mean)
    if not np.isfinite(scalar) or not np.isfinite(ratios).all() or scalar <= 0:
        raise ValueError('Axis factors must remain positive and finite')
    return scalar, ratios


def reviewed_frames(obs, review, video_sha256, settings):
    """Visibility is reviewed in source RGB; reliability is measured, not filled."""
    if (review.get('schema_version') != REVIEW_SCHEMA
            or review.get('reviewer') not in ('assistant_visual', 'user_visual')
            or review.get('source_video_sha256') != video_sha256):
        raise ValueError('Calibration review must bind the original video and visual reviewer')
    frame_ids = np.asarray(obs['frame_ids'])
    if frame_ids.ndim != 1 or len(set(map(int, frame_ids))) != len(frame_ids):
        raise ValueError('Observation frame IDs must be unique')
    lookup = {int(frame): i for i, frame in enumerate(frame_ids)}
    rows, eligible, seen = [], [], set()
    for item in review.get('frames', []):
        frame = item.get('frame_id')
        if type(frame) is not int or frame not in lookup or frame in seen:
            raise ValueError('Reviewed frame must occur exactly once in original observations')
        seen.add(frame)
        visibility = item.get('visibility')
        if visibility not in ('unoccluded', 'slight_contact_occlusion', 'occluded', 'uncertain') or not str(item.get('rationale', '')).strip():
            raise ValueError('Every calibration frame needs visibility and source rationale')
        if visibility == 'slight_contact_occlusion' and item.get('outer_contour_visible') is not True:
            raise ValueError('Slight contact occlusion requires explicitly visible overall contour; cabinets are not contact occlusion')
        i = lookup[frame]
        mask = np.asarray(obs['masks'][i], dtype=bool)
        valid = (np.asarray(obs['reliable'][i], dtype=bool) & mask
                 & np.isfinite(obs['depth'][i]) & (obs['depth'][i] > 0)
                 & np.isfinite(obs['conf'][i]))
        area, count = int(mask.sum()), int(valid.sum())
        rejection = None
        if visibility not in ('unoccluded', 'slight_contact_occlusion'):
            rejection = 'source_not_reviewed_unoccluded'
        elif mask[[0, -1]].any() or mask[:, [0, -1]].any():
            rejection = 'mask_touches_image_border'
        elif area < int(settings.get('min_mask_pixels', 64)):
            rejection = 'insufficient_mask'
        elif count < int(settings.get('min_depth_pixels', 32)) or count / max(area, 1) < float(settings.get('min_depth_fraction', .2)):
            rejection = 'insufficient_reliable_depth'
        depth = obs['depth'][i][valid]
        row = {'frame_id': frame, 'observation_index': i, 'visibility': visibility,
                   'rationale': item['rationale'], 'mask_pixels': area, 'reliable_depth_pixels': count,
                   'rejection': rejection, 'selected': False,
                   'median_depth': float(np.median(depth)) if count else None,
                   'relative_depth_mad': float(np.median(np.abs(depth - np.median(depth))) / np.median(depth)) if count else None}
        rows.append(row)
        if rejection is None:
            eligible.append(row)
    minimum, maximum = int(settings.get('min_frames', 3)), int(settings.get('max_frames', 6))
    if not 3 <= minimum <= maximum <= 24:
        raise ValueError('Calibration requires 3 <= min_frames <= max_frames <= 24')
    if len(eligible) < minimum:
        raise ValueError(f'Need at least {minimum} reviewed unoccluded frames with reliable original depth; got {len(eligible)}')
    eligible.sort(key=lambda row: row['observation_index'])
    selected = [eligible[int(i)] for i in np.linspace(0, len(eligible)-1, min(maximum, len(eligible)), dtype=int)]
    for row in selected:
        row['selected'] = True
    return [row['observation_index'] for row in selected], rows


def search_axes(initial_scalar, evaluate, *, scalar_bounds, ratio_bounds=(.5, 2.),
                log_steps=(.18, .09, .045), trim_fraction=.2, sensitivity_step=.08):
    """Deterministic bounded coordinate search with profiled frame poses.

    Each candidate starts from its parent's nuisance poses; no complete SO(3)
    search occurs inside this loop. Sensitivity is local evidence, not a CI.
    """
    from .scale import robust_mean
    low, high = map(float, scalar_bounds)
    rlow, rhigh = map(float, ratio_bounds)
    steps = np.asarray(log_steps, dtype=float)
    if (not np.isfinite([low, high, rlow, rhigh, initial_scalar, sensitivity_step]).all()
            or not 0 < low < high or not low <= initial_scalar <= high
            or not 0 < rlow <= 1 <= rhigh or rlow == rhigh
            or steps.ndim != 1 or not 1 <= len(steps) <= 12
            or not np.isfinite(steps).all() or (steps <= 0).any()
            or not 0 <= trim_fraction < .5 or not 0 < sensitivity_step < .5):
        raise ValueError('Invalid finite positive calibration bounds/search budget')
    history = []

    def trial(logs, seeds, kind):
        scalar, ratios = factor_axes(logs)
        if (scalar < low * (1-1e-12) or scalar > high * (1+1e-12)
                or (ratios < rlow * (1-1e-12)).any() or (ratios > rhigh * (1+1e-12)).any()):
            return None
        rows, poses = evaluate(scalar, ratios, seeds)
        losses = [row['loss'] for row in rows]
        score = robust_mean(losses, trim_fraction)
        if not np.isfinite(score):
            raise ValueError('No finite calibration candidate; inspect original masks/depth/mesh')
        entry = {'index': len(history), 'kind': kind, 'scalar': scalar, 'aspect_ratios': ratios.tolist(),
                     'loss': float(score), 'frames': rows}
        history.append(entry)
        print(f"Asset calibration candidate {entry['index']}: {kind}, scale={scalar:.7g}, "
              f"aspect={np.round(ratios, 4).tolist()}, robust_loss={score:.5f}", flush=True)
        return {'logs': np.asarray(logs).copy(), 'poses': poses, 'entry': entry}

    best = trial(np.full(3, np.log(initial_scalar)), None, 'initial')
    directions = [np.ones(3)] + [np.eye(3)[i] - 1/3 for i in range(3)]
    for step in steps:
        for axis, direction in enumerate(directions):
            parent = best
            candidates = [trial(parent['logs'] + sign * step * direction, parent['poses'],
                                f'step_{float(step):g}_direction_{axis}_{sign:+d}') for sign in (-1, 1)]
            best = min([parent] + [c for c in candidates if c is not None], key=lambda c: c['entry']['loss'])
    # Profile each physical axis in both directions around the selected solution.
    sensitivity = []
    for axis in range(3):
        probes = [trial(best['logs'] + sign * sensitivity_step * np.eye(3)[axis], best['poses'],
                        f'sensitivity_axis_{axis}_{sign:+d}') for sign in (-1, 1)]
        deltas = [None if p is None else p['entry']['loss'] - best['entry']['loss'] for p in probes]
        sensitivity.append({'axis': 'xyz'[axis], 'log_step': sensitivity_step, 'loss_change_minus_plus': deltas,
                                'weak_local_evidence': bool(any(d is None or d < .005 for d in deltas))})
    scalar, ratios = factor_axes(best['logs'])
    boundary = bool(scalar <= low * 1.01 or scalar >= high / 1.01
                    or (ratios <= rlow * 1.01).any() or (ratios >= rhigh / 1.01).any())
    return {'selected': best['entry'], 'candidates': history, 'local_axis_sensitivity': sensitivity,
                'at_search_boundary': boundary, 'scalar_bounds': [low, high], 'ratio_bounds': [rlow, rhigh],
                'log_steps': steps.tolist(), 'trim_fraction': trim_fraction,
                'optimization': 'bounded coordinate descent; local pose nuisance; no global optimum guarantee'}, best['poses']


class CalibrationObjective:
    """Reuse the trajectory renderer/objective; never its temporal prior."""
    def __init__(self, mesh, obs, frames, settings, work_dir):
        from .refine import Objective
        self.mesh, self.obs, self.frames, self.settings = mesh, obs, frames, settings
        self.size = list(settings.get('fit_size', [256, 144]))
        self.objective = Objective(obs, self.size, settings.get('initialize', {}).get('orientation_prior'))
        self.path = Path(work_dir) / 'candidate.obj'
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.initial_poses = None
        self.bootstrap_rotations = {}

    def bootstrap(self):
        from .assets import orientation_candidates
        from .geometry import mask_box, project, translation
        from .initialize import centered_pose
        from .render import Renderer
        settings = {'orientation_mode': 'so3', 'orientation_samples': 32}
        settings.update(self.settings.get('initialize', {}))
        mask_axis = settings.get('orientation_mode') == 'mask_axis'
        rotations = None if mask_axis else list(orientation_candidates(settings))
        if not mask_axis and (not rotations or len(rotations) > 256):
            raise ValueError('Use 1..256 explicit/calibration orientation seeds')
        self.mesh.export(self.path)
        choices = []
        # Compile a potentially large Hunyuan mesh once. Rendering V+t/s at
        # scale 1 preserves pixels; multiplying rendered depth by s restores
        # original DA3 units. This is an exact perspective gauge identity.
        with Renderer(self.path, 1., self.size) as renderer:
            scaled_renderer = _ScaleView(renderer)
            for frame in self.frames:
                if mask_axis:
                    rotations = mask_axis_candidates(self.objective.mask[frame], self.objective.k[frame], settings)
                self.bootstrap_rotations[frame] = rotations
                box = mask_box(self.objective.mask[frame])
                if box is None:
                    raise ValueError('Reviewed object mask disappeared at fit resolution')
                valid = (self.obs['reliable'][frame].astype(bool) & self.obs['masks'][frame].astype(bool)
                         & np.isfinite(self.obs['depth'][frame]) & (self.obs['depth'][frame] > 0))
                depth = float(np.median(self.obs['depth'][frame][valid]))
                best = None
                for rotation, _ in rotations:
                    trial = np.eye(4)
                    trial[:3, :3] = rotation
                    trial[:3, 3] = translation((box[:2] + box[2:])/2, depth, self.objective.k[frame])
                    tiny = depth / max(self.mesh.extents) * .001
                    uv, _ = project(self.mesh.vertices, trial, tiny, self.objective.k[frame])
                    extent = np.ptp(uv, axis=0)
                    # Both axes constrain a size hypothesis. Width alone is
                    # ill-conditioned for a nearly vertical thin object.
                    scalar = tiny * float(extent @ (box[2:]-box[:2])) / float(extent @ extent)
                    pose = centered_pose(rotation, depth, box, self.mesh.vertices, scalar, self.objective.k[frame])
                    scaled_renderer.scale = scalar
                    result = self.objective.measure(scaled_renderer, frame, pose)
                    if np.isfinite(result['loss']) and (best is None or result['loss'] < best[0]):
                        best = (result['loss'], scalar, pose)
                if best is None:
                    raise ValueError(f'No admissible asset orientation on reviewed frame {frame}')
                choices.append(best)
                print(f'Asset calibration orientation seed: frame {int(self.obs["frame_ids"][frame])}, loss={best[0]:.5f}', flush=True)
        self.initial_poses = np.stack([choice[2] for choice in choices])
        return float(np.median([choice[1] for choice in choices]))

    def __call__(self, scalar, ratios, seeds):
        from .geometry import mask_box
        from .initialize import centered_pose
        from .refine import local_search
        from .render import Renderer
        mesh = self.mesh.copy()
        mesh.vertices = np.asarray(self.mesh.vertices) * ratios
        # MuJoCo caches mesh resources by path and filesystem timestamps.
        # Give each distinct geometry a content identity even within one second.
        digest = hashlib.sha256(np.asarray(mesh.vertices).tobytes()).hexdigest()[:20]
        candidate_path = self.path.with_name(f'candidate_{digest}.obj')
        mesh.export(candidate_path)
        settings = {'passes': 2, 'rotation_step_deg': 4., 'translation_step_px': 3.,
                        'max_rotation_from_initial_deg': 30., 'max_translation_from_initial_px': 16.,
                        'depth_step_fraction': .03, 'max_depth_from_initial_fraction': .2}
        settings.update(self.settings.get('nuisance_pose', {}))
        poses, rows = [], []
        reseed = seeds is None and bool(self.bootstrap_rotations)
        seeds = self.initial_poses if seeds is None else seeds
        with Renderer(candidate_path, scalar, self.size) as renderer:
            for j, frame in enumerate(self.frames):
                seed = seeds[j]
                box = mask_box(self.objective.mask[frame])
                pose = centered_pose(seed[:3, :3], seed[2, 3], box, mesh.vertices, scalar, self.objective.k[frame])
                if reseed:
                    # Bootstrap hypotheses used a separate size per frame.
                    # Once size is shared, re-evaluate the finite orientations
                    # at that exact size; a local rotation search cannot undo
                    # a large scale/foreshortening ambiguity by itself.
                    best = (self.objective.measure(renderer, frame, pose)['loss'], pose)
                    for rotation, _ in self.bootstrap_rotations[frame]:
                        candidate = centered_pose(rotation, seed[2, 3], box, mesh.vertices, scalar, self.objective.k[frame])
                        loss = self.objective.measure(renderer, frame, candidate)['loss']
                        if np.isfinite(loss) and loss < best[0]:best = (loss, candidate)
                    pose = best[1]
                pose = local_search(renderer, self.objective, frame, pose, pose, None, settings,
                                    self.size[0] / self.obs['masks'].shape[2])
                row = self.objective.measure(renderer, frame, pose)
                rows.append(dict(frame_id=int(self.obs['frame_ids'][frame]), observation_index=frame, **row))
                poses.append(pose)
        candidate_path.unlink()
        return rows, np.stack(poses)


def mask_axis_candidates(mask, k, settings):
    """Finite elongated-silhouette hypotheses, not an orientation constraint.

    Both polarities, axial spins and out-of-image-plane tilts remain candidates.
    Near-isotropic masks are rejected instead of inventing a stable principal axis.
    """
    from scipy.spatial.transform import Rotation
    ys, xs = np.nonzero(mask)
    if len(xs) < 3:
        raise ValueError('mask_axis needs an elongated nonempty mask')
    rays = np.linalg.solve(np.asarray(k, float), np.stack([xs, ys, np.ones_like(xs)]))[:2].T
    values, vectors = np.linalg.eigh(np.cov(rays.T))
    if values[-1] <= 0 or values[-1] < 2 * max(values[0], 1e-12):
        raise ValueError('mask_axis is ambiguous for a near-isotropic silhouette; use explicit or SO3 seeds')
    direction = np.r_[vectors[:, -1], 0.]
    axis = np.asarray(settings.get('canonical_axis', [0., 0., 1.]), float)
    tilts = np.asarray(settings.get('depth_tilts_deg', [-60., -30., 0., 30., 60.]), float)
    spins = np.asarray(settings.get('axial_spins_deg', [0., 45., 90., 135.]), float)
    if (axis.shape != (3,) or not np.isfinite(axis).all() or np.linalg.norm(axis) < 1e-8
            or tilts.ndim != 1 or spins.ndim != 1 or not np.isfinite(tilts).all() or not np.isfinite(spins).all()
            or (np.abs(tilts) >= 90).any() or not 1 <= 2*len(tilts)*len(spins) <= 256):
        raise ValueError('mask_axis needs a finite axis and 1..256 bounded tilt/spin hypotheses')
    axis /= np.linalg.norm(axis)
    result = []
    for sign in (-1, 1):
        for tilt in tilts:
            angle = np.deg2rad(tilt)
            target = sign * (np.cos(angle)*direction + np.array([0., 0., np.sin(angle)]))
            align = Rotation.align_vectors(target[None], axis[None])[0]
            for spin in spins:
                rotation = align * Rotation.from_rotvec(axis*np.deg2rad(spin))
                result.append((rotation.as_matrix(), dict(mode='mask_axis', polarity=sign,
                    depth_tilt_deg=float(tilt), axial_spin_deg=float(spin))))
    return result


class _ScaleView:
    """Perspective-equivalent scale hypotheses without recompiling one mesh."""
    def __init__(self, renderer):
        self.renderer, self.scale = renderer, 1.

    def render(self, pose, k):
        normalized = pose.copy()
        normalized[:3, 3] /= self.scale
        mask, depth, rgb = self.renderer.render(normalized, k)
        return mask, depth * self.scale, rgb


def _verify_files(files):
    for path, expected in files.items():
        if not Path(path).is_file() or sha256(path) != expected:
            raise ValueError(f'Asset calibration input/output changed: {path}')


def calibration_binding(path, mesh_path=None, video=None, profile=None, obs=None):
    """Validate immutable calibration inputs/output and a pipeline attachment."""
    path = Path(path).resolve()
    report = read_json(path)
    if report.get('schema_version') != SCHEMA or report.get('status') != 'needs_asset_review':
        raise ValueError('Expected a numerical asset calibration, not a trajectory acceptance')
    scalar = float(report['scalar'])
    ratios = np.asarray(report['aspect_ratios'], dtype=float)
    if (not np.isfinite(scalar) or scalar <= 0 or ratios.shape != (3,)
            or not np.isfinite(ratios).all() or (ratios <= 0).any() or not np.isclose(np.prod(ratios), 1., atol=1e-8)):
        raise ValueError('Calibration requires one positive scalar and determinant-one aspect')
    files = dict(report['input_sha256'])
    files.update(report['output_sha256'])
    _verify_files(files)
    output_mesh = report['calibrated_mesh']
    if mesh_path is not None and (Path(mesh_path).resolve() != Path(output_mesh).resolve()
                                  or sha256(mesh_path) != report['output_sha256'][output_mesh]):
        raise ValueError('asset.mesh must be the exact ratio-baked calibrated mesh')
    if video is not None and sha256(video) != report['source_video_sha256']:
        raise ValueError('Asset calibration belongs to another source video')
    if profile is not None and not np.allclose(profile.get('source_to_canonical_rotation', np.eye(3)), np.eye(3), atol=1e-12):
        raise ValueError('Calibrated mesh is already canonical; profile rotation must be identity')
    if obs is not None and observation_digest(obs) != report['observation_digest']:
        raise ValueError('Asset calibration observations/cameras/timeline do not match this job')
    return {'path': str(path), 'sha256': sha256(path), 'files': files, 'scalar': scalar,
                'observation_digest': report['observation_digest'], 'calibrated_mesh': output_mesh}


def verify_calibration_binding(binding):
    if sha256(binding['path']) != binding['sha256']:
        raise ValueError('Asset calibration report changed')
    _verify_files(binding['files'])
    report = read_json(binding['path'])
    for key in ('scalar', 'observation_digest', 'calibrated_mesh'):
        if binding[key] != report[key]:
            raise ValueError(f'Asset calibration binding {key} does not match report')
    if binding['files'] != dict(report['input_sha256'], **report['output_sha256']):
        raise ValueError('Asset calibration file binding does not match report')


def allow_first_attachment(previous, current):
    """Only an additive calibration binding before numerical initialization.

    Caller must still compare all other bindings and reject any numerical state.
    New fitting code may only add the new module, never change existing hashes.
    """
    result = dict(previous)
    if 'asset_calibration' not in previous and 'asset_calibration' in current:
        old_code, new_code = previous.get('fit_code', {}), current.get('fit_code', {})
        if {k: v for k, v in new_code.items() if k != 'asset_calibration.py'} == old_code:
            result['asset_calibration'] = current['asset_calibration']
            result['fit_code'] = new_code
    return result


def bind_job_calibration(job, profile, settings):
    """Opt-in attachment; keep every legacy job and scale mode unchanged."""
    path = job.get('asset', {}).get('calibration')
    if path is None:
        return None
    if job.get('object_seed') is not None or job.get('support_ray_gauge') is not None:
        raise ValueError('asset.calibration cannot be combined with object_seed/support_ray_gauge scale changes')
    if not job['asset'].get('mesh'):
        raise ValueError('asset.calibration requires its calibrated asset.mesh')
    explicit = job.get('settings', {}).get('initialize', {}).get('scale_estimation', {}).get('mode')
    if explicit not in (None, 'asset_calibration'):
        raise ValueError('asset.calibration requires fixed asset_calibration scale mode')
    binding = calibration_binding(path, job['asset']['mesh'], job['video'], profile)
    settings['initialize']['scale_estimation'] = {'mode': 'asset_calibration'}
    settings['asset_calibration'] = binding
    return binding


def calibrate(mesh_path, obs_path, manifest_path, review_path, output, *, settings=None, config_path=None):
    from .assets import prepare
    from .cache import implementation
    settings = dict(settings or {})
    code_files = ('asset_calibration.py', 'assets.py', 'scale.py', 'initialize.py', 'refine.py', 'render.py', 'geometry.py')
    code = implementation(*code_files)
    output = Path(output).resolve()
    if not output.is_relative_to('/data') or (output.exists() and any(output.iterdir())):
        raise ValueError('Choose an empty new calibration output directory under /data')
    input_paths = [Path(p).resolve() for p in (mesh_path, obs_path, manifest_path, review_path)]
    if config_path:
        input_paths.append(Path(config_path).resolve())
    inputs = {str(p): sha256(p) for p in input_paths}
    manifest = read_json(manifest_path)
    if manifest.get('observation_config'):
        record = manifest['observation_config']
        inputs[record['path']] = record['sha256']
    sources = manifest.get('source_sha256', {})
    if (manifest.get('da3_model') != 'DA3-LARGE-1.1' or not sources
            or manifest.get('da3_preprocess') != 'upper_bound_resize'):
        raise ValueError('Use original pipeline SAM3/DA3 observations with their inputs.json')
    _verify_files(sources)
    inputs.update(sources)
    review = read_json(review_path)
    video_sha = review.get('source_video_sha256')
    if video_sha not in sources.values():
        raise ValueError('Reviewed source video is absent from observation provenance')
    with np.load(obs_path, allow_pickle=False) as z:
        obs = dict(z)
    if (len(obs['frame_ids']) != manifest['frames'] or float(obs['fps']) != float(manifest['fps'])
            or list(obs['masks'].shape[:0:-1]) != manifest['image_size']):
        raise ValueError('Observation manifest frame count/fps/image size mismatch')
    frames, selection = reviewed_frames(obs, review, video_sha, settings)
    output.mkdir(parents=True, exist_ok=True)
    prepared = prepare(mesh_path, output/'raw_canonical', {
        'source_to_canonical_rotation': settings.get('source_to_canonical_rotation', np.eye(3).tolist())})
    mesh = trimesh.Trimesh(prepared['vertices'], prepared['faces'], process=False)
    objective = CalibrationObjective(mesh, obs, frames, settings, output/'work')
    estimated = objective.bootstrap()
    initial = float(settings.get('initial_scalar', estimated))
    report, poses = search_axes(initial, objective,
        scalar_bounds=settings.get('scalar_bounds', [initial*.5, initial*2]),
        ratio_bounds=settings.get('ratio_bounds', [.5, 2.]), log_steps=settings.get('log_steps', [.18, .09, .045]),
        trim_fraction=float(settings.get('trim_fraction', .2)), sensitivity_step=float(settings.get('sensitivity_step', .08)))
    scalar = report['selected']['scalar']
    ratios = np.asarray(report['selected']['aspect_ratios'])
    mesh.vertices = prepared['vertices'] * ratios
    mesh_path_out = output/'calibrated_mesh.obj'
    mesh.export(mesh_path_out)
    pose_path = output/'nuisance_poses.npz'
    np.savez_compressed(pose_path, poses_camera=poses, poses_world=obs['c2w'][frames] @ poses,
                        scale=np.array(scalar), frame_ids=obs['frame_ids'][frames], fps=obs['fps'])
    _verify_files(inputs)
    if implementation(*code_files) != code:
        raise ValueError('Calibration implementation changed during fitting')
    result = {'schema_version': SCHEMA, 'status': 'needs_asset_review', 'acceptance_scope': 'none',
        'source_video_sha256': video_sha, 'input_sha256': inputs,
        'output_sha256': {str(p): sha256(p) for p in (mesh_path_out, pose_path)},
        'calibrated_mesh': str(mesh_path_out), 'scalar': scalar, 'aspect_ratios': ratios.tolist(),
        'source_to_canonical_rotation': settings.get('source_to_canonical_rotation', np.eye(3).tolist()),
        'raw_canonical_center': prepared['mesh_center'].tolist(), 'calibrated_extent': mesh.extents.tolist(),
        'extent_in_source_units': (mesh.extents * scalar).tolist(),
        'convention': 'calibrated_vertex = aspect * (R_source_to_canonical @ raw_vertex - raw_canonical_center); camera_point = pose.R @ (scalar * calibrated_vertex) + pose.t',
        'units': 'DA3 source reconstruction units; not measured meters; any downstream common metric transform is separate',
        'nuisance_pose_scope': 'selected original frames only; initialization hypotheses, not trajectory or visual acceptance',
        'observation_digest': observation_digest(obs), 'frame_count': len(obs['frame_ids']), 'fps': float(obs['fps']),
        'frame_selection': selection, 'settings': settings, 'bootstrap_scalar': estimated, 'search': report,
        'code': code,
        'limitations': ['Hidden/completed views and hands are not calibration measurements.',
                     'SAM3 and DA3 errors can bias shape and scale; source units are not calibrated meters.',
                     'Local pose and aspect ambiguities remain; sensitivity is not a statistical confidence interval.',
                     'Mesh details/topology are unchanged; only one diagonal aspect and shared scalar were fitted.']}
    path = output/'asset.calibration.json'
    write_json(path, result)
    print(f'Calibration candidate ready for asset review: {path}', flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mesh', required=True, help='Original Hunyuan mesh; never modified')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--observations', help='Original pipeline observations.npz')
    source.add_argument('--observation-config', help='Existing sources/image_size/initialize YAML; builds observations only')
    parser.add_argument('--observation-manifest', help='Defaults to inputs.json beside observations')
    parser.add_argument('--review', required=True, help='Reviewed original visibility frames JSON')
    parser.add_argument('--output', required=True, help='New directory under /data')
    parser.add_argument('--config', help='Calibration bounds/axis convention/finite search budget YAML')
    args = parser.parse_args()
    settings = yaml.safe_load(Path(args.config).read_text()) if args.config else {}
    obs_path = args.observations
    manifest_path = args.observation_manifest
    if args.observation_config:
        from .cache import files_fingerprint
        from .observations import build
        cfg = yaml.safe_load(Path(args.observation_config).read_text())
        obs_root = Path(args.output).resolve().with_name(Path(args.output).name + '_observations')
        if not obs_root.is_relative_to('/data') or obs_root.exists():
            raise ValueError('Observation output must be a new sibling under /data')
        before = sha256(args.observation_config)
        sources = cfg['sources']
        original_files = [sources['video'], sources['masks']]
        original_files += [Path(sources['da3_dir'])/f'{name}.npy' for name in ('depth', 'conf', 'intrinsics', 'extrinsics')]
        original_files += list(Path(sources['da3_rgb_dir']).glob('*.png'))
        original_sha = files_fingerprint(original_files)
        arrays, manifest = build(cfg)
        _verify_files(original_sha)
        if sha256(args.observation_config) != before:
            raise ValueError('Observation config changed during read')
        obs_root.mkdir(parents=True)
        manifest['observation_config'] = {'path': str(Path(args.observation_config).resolve()), 'sha256': before}
        obs_path, manifest_path = obs_root/'observations.npz', obs_root/'inputs.json'
        np.savez_compressed(obs_path, **arrays)
        write_json(manifest_path, manifest)
    manifest_path = manifest_path or Path(obs_path).with_name('inputs.json')
    calibrate(args.mesh, obs_path, manifest_path, args.review, args.output,
              settings=settings, config_path=args.config)


if __name__ == '__main__':
    main()
