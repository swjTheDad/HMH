"""Estimate one rigid-object scale from temporally distributed observations.

Each frame chooses its own orientation at each shared scale. Only calibration
uses these independent poses; trajectory propagation remains in initialize.py.
"""
from pathlib import Path

import numpy as np

from .assets import orientation_candidates
from .geometry import mask_box, project, translation
from .render import Renderer


def fixed_asset_scale_seed(c, obs, objective, frame, centered_pose):
    """Search only orientation/translation; consume calibrated scalar exactly once."""
    from .asset_calibration import observation_digest, verify_calibration_binding
    from .common import read_json
    from .refine import local_search
    binding = c.get('task_asset') or c.get('asset_calibration')
    if binding is None:
        raise ValueError('Fixed asset scale mode requires a bound calibration or task asset')
    root = Path(c['run_dir'])
    asset = read_json(root/'asset.json')
    if c.get('task_asset'):
        from .task_data import bind_episode_job
        reg = read_json(binding['registration'])
        published = read_json(binding['asset'])
        if reg['status'] != 'accepted' or reg['binding'] != binding['binding'] or published['binding'] != binding['asset_binding']:
            raise ValueError('Shared registration/assets changed')
        if obs['frame_ids'].tolist() != binding['frame_ids']:
            raise ValueError('Registration timeline differs from observations')
        with np.load(binding['cameras'], allow_pickle=False) as z:
            if not np.array_equal(z['K'], obs['K']) or not np.array_equal(z['c2w'], obs['c2w']):
                raise ValueError('Registration camera trajectory/intrinsics differ from observations')
        expected = binding['mesh_sha256']
    else:
        verify_calibration_binding(binding)
        if observation_digest(obs) != binding['observation_digest']:
            raise ValueError('Calibrated observations changed before initialization')
        expected = binding['files'][binding['calibrated_mesh']]
    if asset['source_sha256'] != expected:
        raise ValueError('Initialization mesh does not come from the bound fixed geometry')
    scale = float(binding['scalar'])
    box = mask_box(objective.mask[frame])
    if box is None:
        raise ValueError('Initialization frame has no object mask')
    best, candidates = None, []
    with Renderer(root/'mesh_centered.obj', scale, c['fit_size']) as renderer:
        for rotation, info in orientation_candidates(c['initialize']):
            pose = centered_pose(rotation, obs['center_depth'][frame], box, obs['vertices'], scale, objective.k[frame])
            result = objective.measure(renderer, frame, pose)
            if not np.isfinite(result['loss']):
                continue
            entry = dict(**info, scale=scale, **result)
            candidates.append(entry)
            if best is None or entry['loss'] < best[0]:
                best = (entry['loss'], pose, entry)
        if best is None:
            raise ValueError('No admissible orientation for the calibrated asset')
        seed = local_search(renderer, objective, frame, best[1], best[1], None, c['refine'],
                            c['fit_size'][0]/c['image_size'][0])
    return scale, seed, best[2], dict(mode='task_asset' if c.get('task_asset') else 'asset_calibration', scalar=scale,
        calibration=binding, selected=best[2], candidates=candidates,
        scale_frozen_after_calibration=True, aspect_baked_in_mesh=True,
        policy='Only pose initialized here; source calibration nuisance poses are not imported or accepted')


def support_ray_binding(job, job_path):
    """Bind an opt-in calibration and optional seed without treating either as accepted."""
    from .common import read_json, sha256
    from .input_checks import checked_digest as sha256
    from .cache import files_fingerprint, implementation
    from .support_plane import load_support_plane
    spec = job.get('support_ray_gauge')
    if spec is None:
        if job.get('object_seed') is not None:
            raise ValueError('object_seed currently requires explicit support_ray_gauge')
        return None
    if not isinstance(spec, dict) or not spec.get('support_plane'):
        raise ValueError('support_ray_gauge requires a support_plane JSON')
    bounds = np.asarray(spec.get('alpha_bounds', [.85, 1.15]), dtype=float)
    if bounds.shape != (2,) or not np.isfinite(bounds).all() or not 0 < bounds[0] < bounds[1]:
        raise ValueError('support_ray_gauge requires two positive ordered alpha_bounds')
    support = load_support_plane(spec['support_plane'])
    evidence = support['document']['source_evidence']
    groups = evidence.get('groups')
    if not isinstance(groups, list) or len(groups) < 2:
        raise ValueError('support_ray_gauge needs at least two explicit support frame groups')
    names, ids = set(), []
    for group in groups:
        if (not isinstance(group, dict) or not isinstance(group.get('name'), str)
                or not group['name'].strip() or group['name'] in names):
            raise ValueError('Support frame groups need unique nonempty names')
        frames = group.get('frame_ids')
        if not isinstance(frames, list) or len(frames) < 2 or any(type(i) is not int for i in frames):
            raise ValueError('Each support frame group needs at least two source frame IDs')
        names.add(group['name']); ids.extend(frames)
    if len(set(ids)) != len(ids) or set(ids) != set(evidence['frame_ids']):
        raise ValueError('Support groups must be disjoint and cover exactly the support source frame IDs')
    result = dict(config=spec, support_plane=support,
                  job_config=dict(path=str(Path(job_path).resolve()), sha256=sha256(job_path)),
                  code=implementation('scale.py', 'pipeline.py', 'support_plane.py'))
    if job.get('object_seed') is not None:
        seed = job['object_seed']
        if not isinstance(seed, dict):
            raise ValueError('object_seed must declare source_run, pose, pose_sha256 and mesh_sha256')
        source = Path(seed['source_run']).resolve()
        if source == Path(job['run_dir']).resolve():
            raise ValueError('Object seed must be reused in a new run')
        pose = Path(seed['pose']).resolve()
        allowed = [source/'object'/kind/'poses' for kind in ['numerical', 'refined']]
        if not any(pose.parent == directory for directory in allowed) or pose.suffix != '.npz':
            raise ValueError('Object seed must be an immutable pose revision in its declared source run')
        manifest_path, revision_path = source/'manifest.json', pose.with_suffix('.json')
        manifest, revision = read_json(manifest_path), read_json(revision_path)
        mesh = Path(manifest['asset_cache'])/'mesh_centered.obj'
        human = Path(manifest['human_scene'])/'human.npz'
        digest = sha256(pose)
        if seed.get('pose_sha256') != digest or revision.get('sha256') != digest or revision.get('revision') != pose.stem:
            raise ValueError('Object seed pose SHA256/revision lineage mismatch')
        if seed.get('mesh_sha256') != sha256(mesh):
            raise ValueError('Object seed centered mesh SHA256 mismatch')
        if manifest.get('job', {}).get('run_dir') and Path(manifest['job']['run_dir']).resolve() != source:
            raise ValueError('Object seed manifest source-run lineage mismatch')
        if manifest.get('binding', {}).get('video') != sha256(job['video']):
            raise ValueError('Object seed source video mismatch')
        result['object_seed'] = dict(declaration=seed, source_run=str(source), pose=str(pose),
            mesh=str(mesh.resolve()), human=str(human.resolve()),
            files=files_fingerprint([pose, revision_path, manifest_path, mesh, human]),
            acceptance='Seed provenance only; source acceptance is neither required nor inherited')
    return result


def verify_support_ray_binding(binding):
    """Verify stored external inputs even on completed runs, without requiring current code."""
    from .common import sha256
    from .input_checks import checked_digest as sha256
    from .cache import files_fingerprint
    from .support_plane import validate_support_binding
    validate_support_binding(binding['support_plane'])
    config = binding['job_config']
    if sha256(config['path']) != config['sha256']:
        raise ValueError('Support-ray job configuration changed; create a new run')
    seed = binding.get('object_seed')
    if seed and files_fingerprint(seed['files']) != seed['files']:
        raise ValueError('Support-ray object seed/mesh/human/source lineage changed; create a new run')


def validate_support_ray_inputs(binding, obs, human_path, mesh_path):
    """Cross-check a seed against the actual new run, not just its own metadata."""
    from .common import validate_pose, sha256
    from .input_checks import checked_digest as sha256
    verify_support_ray_binding(binding)
    frame_ids = np.asarray(obs['frame_ids'])
    if len(np.unique(frame_ids)) != len(frame_ids):
        raise ValueError('Support-ray source frame IDs must be unique')
    if not set(binding['support_plane']['document']['source_evidence']['frame_ids']) <= set(map(int, frame_ids)):
        raise ValueError('Support-ray support frame ID missing from observations')
    with np.load(human_path, allow_pickle=False) as z:
        for key in ['frame_ids', 'fps']:
            if not np.array_equal(z[key], obs[key]):
                raise ValueError(f'Support-ray human/observation {key} mismatch')
    seed = binding.get('object_seed')
    if seed is None:
        return None
    if sha256(mesh_path) != sha256(seed['mesh']):
        raise ValueError('Support-ray new-run centered mesh differs from seed mesh')
    if sha256(human_path) != sha256(seed['human']):
        raise ValueError('Support-ray new-run human differs from fixed seed-source human')
    with np.load(seed['pose'], allow_pickle=False) as z:
        data = dict(z)
    validate_pose(data)
    for key, observation_key in [('frame_ids', 'frame_ids'), ('fps', 'fps'), ('intrinsics', 'K'),
                                  ('camera_to_world', 'c2w'), ('mesh_center', 'mesh_center')]:
        if not np.array_equal(data[key], obs[observation_key]):
            raise ValueError(f'Support-ray object seed {key} mismatch')
    if (data['poses_camera'].shape != (len(frame_ids), 4, 4)
            or not np.allclose(data['poses_world'], obs['c2w'] @ data['poses_camera'], rtol=0, atol=1e-9)):
        raise ValueError('Support-ray object seed world/camera pose mismatch')
    return data


def _robust_ray_factor(a, b):
    """One global least-squares scalar, with deterministic MAD/Huber reweighting."""
    denominator = float(a @ a)
    if not np.isfinite(denominator) or denominator <= 1e-20:
        raise ValueError('Support plane cannot identify a camera-ray scale from these frames')
    ordinary = -float(a @ b) / denominator
    alpha, weights = ordinary, np.ones(len(a))
    floor = max(1e-12, 1e-6 * float(np.median(np.abs(b))))
    for _ in range(20):
        residual = a * alpha + b
        center = np.median(residual)
        mad = float(np.median(np.abs(residual - center)))
        threshold = max(3 * 1.4826 * mad, floor)
        weights = np.minimum(1., threshold / np.maximum(np.abs(residual - center), floor))
        fitted = -float((weights * a) @ b) / float((weights * a) @ a)
        if abs(fitted - alpha) < 1e-12:
            alpha = fitted
            break
        alpha = fitted
    return alpha, dict(ordinary_ls_alpha=ordinary, robust_alpha=alpha, weights=weights.tolist(),
                       method='One shared scalar: least squares followed by up to 20 MAD/Huber reweighted least-squares iterations')


def fit_support_ray_gauge(pose, vertices, obs, binding):
    """CPU-only gauge calibration; no renderer, human edit, or visual acceptance."""
    from .common import validate_pose
    validate_pose(pose)
    document = binding['support_plane']['document']
    normal = np.asarray(document['normal'], dtype=float)
    offset = float(document['offset'])
    vertices = np.asarray(vertices, dtype=float)
    camera = np.asarray(pose['poses_camera'], dtype=float)
    c2w = np.asarray(obs['c2w'], dtype=float)
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices) or not np.isfinite(vertices).all()
            or c2w.shape != camera.shape or not np.isfinite(c2w).all()
            or not np.allclose(c2w[:, 3], [0, 0, 0, 1], rtol=0, atol=1e-7)
            or not np.allclose(c2w[:, :3, :3].transpose(0, 2, 1) @ c2w[:, :3, :3], np.eye(3), rtol=0, atol=1e-6)
            or not np.allclose(np.linalg.det(c2w[:, :3, :3]), 1, rtol=0, atol=1e-6)):
        raise ValueError('Support-ray fitting requires finite mesh vertices and proper camera-to-world transforms')
    # x_world(alpha) = R_c2w * alpha * (scale * R_obj * v + t_obj) + t_c2w.
    # The camera origin is NEVER scaled. For positive alpha, min height is affine.
    a, b = [], []
    for p, w in zip(camera, c2w, strict=True):
        points = (vertices * float(pose['scale'])) @ p[:3, :3].T + p[:3, 3]
        if (points[:, 2] <= 0).any():
            raise ValueError('Support-ray seed mesh contains vertices behind its camera')
        a.append(float(np.min(points @ w[:3, :3].T @ normal)))
        b.append(float(w[:3, 3] @ normal + offset))
    a, b = np.asarray(a), np.asarray(b)
    ids = list(map(int, pose['frame_ids']))
    index = {frame: i for i, frame in enumerate(ids)}
    support_ids = document['source_evidence']['frame_ids']
    selected = np.array([index[frame] for frame in support_ids])
    alpha, solver = _robust_ray_factor(a[selected], b[selected])
    bounds = binding['config'].get('alpha_bounds', [.85, 1.15])
    if not bounds[0] <= alpha <= bounds[1]:
        raise ValueError(f'Support-ray alpha {alpha:.9g} is outside allowed bounds {bounds}; rejected, not clipped')
    output = {key: np.array(value, copy=True) for key, value in pose.items()}
    output['scale'] = np.array(float(pose['scale']) * alpha)
    output['poses_camera'] = camera.copy()
    output['poses_camera'][:, :3, 3] *= alpha
    output['poses_world'] = c2w @ output['poses_camera']
    validate_pose(output)
    before, after = a + b, a * alpha + b
    rows, normalized_error, pixel_error = [], 0., 0.
    selected_weights = dict(zip(support_ids, solver['weights'], strict=True))
    for i, (p, q) in enumerate(zip(camera, output['poses_camera'], strict=True)):
        old = (vertices * float(pose['scale'])) @ p[:3, :3].T + p[:3, 3]
        new = (vertices * float(output['scale'])) @ q[:3, :3].T + q[:3, 3]
        normalized_error = max(normalized_error, float(np.max(np.abs(old[:, :2]/old[:, 2:] - new[:, :2]/new[:, 2:]))))
        k = obs['K'][i]
        old_uv, new_uv = old @ k.T, new @ k.T
        pixel_error = max(pixel_error, float(np.max(np.abs(old_uv[:, :2]/old_uv[:, 2:] - new_uv[:, :2]/new_uv[:, 2:]))))
        depth = dict(origin_before=float(p[2, 3]), origin_after=float(q[2, 3]),
                     origin_delta=float(q[2, 3]-p[2, 3]),
                     mesh_median_before=float(np.median(old[:, 2])), mesh_median_after=float(np.median(new[:, 2])))
        if 'center_depth' in obs:
            depth['da3_center_depth'] = float(obs['center_depth'][i])
        rows.append(dict(frame_index=i, source_frame_id=ids[i], support=ids[i] in selected_weights,
                         fit_weight=selected_weights.get(ids[i]),
                         minimum_height_before=float(before[i]), minimum_height_after=float(after[i]),
                         camera_depth_source_world=depth))
    if normalized_error > 1e-10 or pixel_error > 1e-7:
        raise ValueError('Support-ray projection equivalence check failed')

    def summary(values):
        return dict(mean=float(values.mean()), rmse=float(np.sqrt(np.mean(values**2))),
                    minimum=float(values.min()), maximum=float(values.max()), max_abs=float(np.max(np.abs(values))))

    groups = []
    for group in document['source_evidence']['groups']:
        ix = np.array([index[frame] for frame in group['frame_ids']])
        own_alpha, own_solver = _robust_ray_factor(a[ix], b[ix])
        held = np.array([i for i in selected if i not in set(ix)])
        groups.append(dict(name=group['name'], source_frame_ids=group['frame_ids'], alpha_fitted_alone=own_alpha,
                           own_alpha_within_bounds=bool(bounds[0] <= own_alpha <= bounds[1]), solver=own_solver,
                           residual_with_global_alpha=summary(after[ix]),
                           held_out_source_frame_ids=[ids[i] for i in held],
                           held_out_residual_using_group_alpha=summary(a[held]*own_alpha+b[held])))
    report = dict(schema='support-ray-gauge/v1', status='numerical_only_requires_visual_and_support_review',
                  alpha=alpha, alpha_bounds=list(bounds), scale_before=float(pose['scale']), scale_after=float(output['scale']),
                  solver=solver, support_source_frame_ids=support_ids, groups=groups, frames=rows,
                  support_residual_before=summary(before[selected]), support_residual_after=summary(after[selected]),
                  projection=dict(max_normalized_error=normalized_error, max_pixel_error=pixel_error,
                                  scope='Object vertices only; human/object/scene occlusion ordering can change and requires actual visual review'),
                  frozen=['object rotations', 'camera intrinsics and c2w', 'human', 'environment scene'],
                  limitation='Minimum mesh vertex height only, not four separately supported feet or calibrated metric truth. Carry frames never fit the plane. One scalar is applied to the entire sequence.')
    return output, report


def calibrate_support_ray_gauge(c):
    """Publish a bound numerical revision; subsequent visual scale stays frozen."""
    import trimesh
    from .common import head, load_pose, observations, read_json, save_revision, sha256, write_json
    from .input_checks import checked_digest as sha256
    from .cache import materialize, verify
    spec = c['support_ray_gauge']
    binding = spec['binding']
    verify_support_ray_binding(binding)
    root, parent = Path(c['run_dir']), head(c)
    metadata = read_json(root/'poses'/f'{parent}.json')
    if metadata['kind'] == 'support_ray_gauge':
        details = metadata['details']
        if details['binding'] != binding:
            raise ValueError('Support-ray calibration changed; use a new run')
        verify(details['cache'])
        write_json(root/'reports'/f'{parent}_support_ray_gauge.json', read_json(Path(details['cache'])/'report.json'))
        return parent
    obs, before = observations(c), load_pose(c, parent)
    validate_support_ray_inputs(binding, obs, spec['human_cache'], root/'mesh_centered.obj')
    inputs = dict(binding=binding, pose_sha256=sha256(root/'poses'/f'{parent}.npz'),
                  mesh_sha256=sha256(root/'mesh_centered.obj'), human_sha256=sha256(spec['human_cache']))
    def build(destination):
        vertices = trimesh.load(root/'mesh_centered.obj', force='mesh', process=False).vertices
        result, report = fit_support_ray_gauge(before, vertices, obs, binding)
        report.update(input_revision=parent, inputs=inputs)
        np.savez_compressed(destination/'poses.npz', **result)
        write_json(destination/'report.json', report)
    cached = materialize(spec['cache_root'], 'support_ray_gauge', inputs, build)
    with np.load(cached/'poses.npz', allow_pickle=False) as z:
        revision = save_revision(c, z['poses_camera'], z['scale'], 'support_ray_gauge',
            dict(binding=binding, input_revision=parent, cache=str(cached),
                 report_sha256=sha256(cached/'report.json'), acceptance='Numerical calibration only; new visual review required'),
            expected_head=parent)
    write_json(root/'reports'/f'{revision}_support_ray_gauge.json', read_json(cached/'report.json'))
    return revision


def select_scale_frames(obs, settings):
    """Choose the best supported frame in each time bin, without a first-frame bias."""
    count = int(settings.get("frame_count", 9))
    minimum = int(settings.get("min_frames", 3))
    if not 3 <= minimum <= count:
        raise ValueError("Multi-frame scale requires frame_count >= min_frames >= 3")
    records = []
    for i, mask in enumerate(obs["masks"]):
        mask = mask.astype(bool)
        area = int(mask.sum())
        valid = mask & obs["reliable"][i].astype(bool) & np.isfinite(obs["depth"][i]) & (obs["depth"][i] > 0)
        pixels = int(valid.sum())
        fraction = pixels / max(area, 1)
        clipped = bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())
        reason = None
        if area < settings.get("min_mask_pixels", 64):
            reason = "small_or_empty_mask"
        elif clipped:
            reason = "mask_touches_image_border"
        elif pixels < settings.get("min_reliable_pixels", 32) or fraction < settings.get("min_reliable_fraction", 0.2):
            reason = "insufficient_reliable_depth"
        elif not np.isfinite(obs["center_depth"][i]) or obs["center_depth"][i] <= 0:
            reason = "invalid_center_depth"
        relative_mad = None
        quality = 0.0
        if reason is None:
            values = obs["depth"][i][valid]
            median = float(np.median(values))
            relative_mad = float(np.median(np.abs(values - median)) / median)
            quality = float(np.sqrt(area) * fraction / (1 + 20 * relative_mad))
        records.append(dict(frame=i, mask_pixels=area, reliable_pixels=pixels,
                            reliable_fraction=fraction, relative_depth_mad=relative_mad,
                            quality=quality, rejection=reason))
    selected = []
    gap = max(1, int(settings.get("min_frame_gap", len(records) // (2 * count))))
    for group in np.array_split(np.arange(len(records)), min(count, len(records))):
        eligible = [records[i] for i in group if records[i]["rejection"] is None
                    and (not selected or i - selected[-1] >= gap)]
        if eligible:
            selected.append(max(eligible, key=lambda x: x["quality"])["frame"])
    if len(selected) < minimum:
        raise ValueError(f"Multi-frame scale has only {len(selected)} reliable time bins; need {minimum}")
    return selected, records


def robust_mean(losses, trim_fraction):
    values = np.sort(np.asarray(losses, dtype=float))
    if not len(values) or not np.isfinite(values).all() or not 0 <= trim_fraction < 0.5:
        raise ValueError("Expected finite frame losses and 0 <= trim_fraction < 0.5")
    trim = int(len(values) * trim_fraction)
    return float(values[trim:len(values)-trim].mean())


def search_scale(scales, evaluate, *, fine_steps=7, trim_fraction=0.2):
    """Profile per-frame poses out, then minimize a robust multi-frame loss in scale."""
    grid = np.unique(np.asarray(scales, dtype=float))
    if len(grid) < 3 or not np.isfinite(grid).all() or (grid <= 0).any() or fine_steps < 3:
        raise ValueError("Scale search needs >= 3 positive finite scales and fine steps")
    trials = {}

    def measure(scale):
        scale = float(scale)
        if scale not in trials:
            frames = evaluate(scale)
            trials[scale] = dict(scale=scale, loss=robust_mean([x["loss"] for x in frames], trim_fraction), frames=frames)
        return trials[scale]["loss"]

    # One bounded expansion avoids silently accepting the first search limit.
    expanded = False
    for attempt in range(2):
        best = int(np.argmin([measure(s) for s in grid]))
        if best not in (0, len(grid)-1) or attempt == 1:
            break
        lo, hi = grid[0], grid[-1]
        grid = np.geomspace(lo * (0.7 if best == 0 else 1), hi * (1.3 if best == len(grid)-1 else 1), len(grid))
        expanded = True
    for scale in np.geomspace(grid[max(0, best-1)], grid[min(len(grid)-1, best+1)], fine_steps):
        measure(scale)
    chosen = min(trials.values(), key=lambda x: x["loss"])
    ordered = sorted(trials.values(), key=lambda x: x["scale"])
    return dict(selected=chosen, candidates=ordered, expanded=expanded,
                at_search_boundary=chosen["scale"] in (ordered[0]["scale"], ordered[-1]["scale"]),
                trim_fraction=trim_fraction)


def estimate_multiframe(c, obs, objective, seed_frame, centered_pose):
    settings = c["initialize"]["scale_estimation"]
    frames, quality = select_scale_frames(obs, settings)
    orientations = list(orientation_candidates(c["initialize"]))
    boxes = {i: mask_box(objective.mask[i]) for i in set(frames + [seed_frame])}
    if any(box is None for box in boxes.values()):
        raise ValueError("Scale/seed frame mask disappeared at fit resolution")
    vertices = obs["vertices"]
    estimates = []
    for i in frames:
        box = boxes[i]
        for rotation, _ in orientations:
            trial = np.eye(4)
            trial[:3, :3] = rotation
            trial[:3, 3] = translation((box[:2] + box[2:]) / 2, obs["center_depth"][i], objective.k[i])
            uv, depth = project(vertices, trial, 0.01, objective.k[i])
            width = float(np.ptp(uv[:, 0]))
            if np.isfinite(uv).all() and (depth > 0.001).all() and width > 0:
                estimates.append(0.01 * (box[2] - box[0]) / width)
    if not estimates:
        raise ValueError("No valid projected scale proposals")
    low, high = np.quantile(estimates, [0.1, 0.9]) * [0.8, 1.2]
    mesh = Path(c["run_dir"]) / "mesh_centered.obj"

    def fit_frame(renderer, scale, i):
        best = None
        for rotation, info in orientations:
            pose = centered_pose(rotation, obs["center_depth"][i], boxes[i], vertices, scale, objective.k[i])
            _, depth = project(vertices, pose, scale, objective.k[i])
            if not np.isfinite(pose).all() or not (depth > 0.001).all():
                continue
            result = dict(frame=i, **info, **objective.measure(renderer, i, pose), pose_camera=pose.tolist())
            if best is None or result["loss"] < best["loss"]:
                best = result
        if best is None:
            raise ValueError(f"No valid scale calibration pose for frame {i}")
        return best

    def evaluate(scale):
        with Renderer(mesh, scale, c["fit_size"]) as renderer:
            results = [fit_frame(renderer, scale, i) for i in frames]
        score = robust_mean([x["loss"] for x in results], settings.get("trim_fraction", 0.2))
        print(f"Multi-frame scale {scale:.8f}: loss={score:.6f}, frames={frames}", flush=True)
        return results

    report = search_scale(np.geomspace(low, high, int(settings.get("coarse_steps", 13))), evaluate,
                          fine_steps=int(settings.get("fine_steps", 7)), trim_fraction=settings.get("trim_fraction", 0.2))
    scale = report["selected"]["scale"]
    with Renderer(mesh, scale, c["fit_size"]) as renderer:
        seed = fit_frame(renderer, scale, seed_frame)
    pose = np.array(seed.pop("pose_camera"))
    chosen = dict(seed, scale=scale, multiframe_loss=report["selected"]["loss"])
    report.update(mode="multi_frame", selected_frames=frames, frame_quality=quality, seed_frame=seed_frame,
                  scale_frozen_after_calibration=True,
                  limitation="Shared scale in DA3 units, not metric ground truth. Per-frame orientation search is discrete; shape/depth/occlusion errors can still bias scale.")
    return scale, pose, chosen, report
