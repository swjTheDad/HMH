"""Versioned shared geometry and independently registered demonstration timelines.

The task world is related to a reconstruction by x_task = s R x_source + t.
This adapter leaves raw network predictions and the single-video schema intact.
"""
from __future__ import annotations

import copy
import os
import re
import shutil
import uuid
from pathlib import Path

import numpy as np

from .cache import fingerprint, lock
from .common import read_json, write_json
from .input_checks import checked_digest as sha256

SCHEMA = 'obj-retarget-task/v1'


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,95}', value):
        raise ValueError('Expected a simple task/episode/version identifier')
    return value


def require_asset_owner():
    if os.environ.get('OBJ_RETARGET_TASK_ROLE')=='worker':
        raise PermissionError('Shared asset changes belong to the designated main task; submit an asset diagnostic')


def rigid(value):
    m = np.asarray(value, dtype=float)
    if (m.shape != (4, 4) or not np.isfinite(m).all()
            or not np.allclose(m[3], [0, 0, 0, 1], atol=1e-10)
            or not np.allclose(m[:3, :3].T @ m[:3, :3], np.eye(3), atol=1e-7)
            or not np.isclose(np.linalg.det(m[:3, :3]), 1., atol=1e-7)):
        raise ValueError('Expected a proper finite rigid transform')
    return m


def similarity(scale, transform):
    scale = float(scale)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Registration scale must be positive')
    return scale, rigid(transform)


def transform_points(points, scale, transform):
    scale, m = similarity(scale, transform)
    return scale * np.asarray(points) @ m[:3, :3].T + m[:3, 3]


def transform_poses(poses, scale, transform):
    scale, m = similarity(scale, transform)
    result = np.asarray(poses, dtype=float).copy()
    result[..., :3, :3] = m[:3, :3] @ result[..., :3, :3]
    result[..., :3, 3] = transform_points(result[..., :3, 3], scale, m)
    return result


def fit_similarity(source, target):
    """Static correspondences only; rank >=2 required, never invent identity."""
    x, y = np.asarray(source, float), np.asarray(target, float)
    if x.shape != y.shape or x.ndim != 2 or x.shape[1] != 3 or len(x) < 3 or not np.isfinite([x, y]).all():
        raise ValueError('Need matching finite Nx3 static landmarks')
    a, b = x - x.mean(0), y - y.mean(0)
    if min(np.linalg.matrix_rank(a), np.linalg.matrix_rank(b)) < 2:
        raise ValueError('Degenerate/collinear alignment evidence')
    u, d, vt = np.linalg.svd(b.T @ a / len(x))
    sign = np.array([1., 1., np.linalg.det(u @ vt)])
    rotation = u @ np.diag(sign) @ vt
    scale = float(d @ sign / np.mean(np.sum(a*a, axis=1)))
    m = np.eye(4); m[:3, :3] = rotation
    m[:3, 3] = y.mean(0) - scale * rotation @ x.mean(0)
    error = np.linalg.norm(transform_points(x, scale, m) - y, axis=1)
    return scale, m, error


def actual_review(review, binding, evidence, *, accepted=True):
    """Validate a supplied review, never produce a visual verdict from a machine run."""
    if (review.get('binding') != binding or review.get('reviewer') not in ('assistant_visual', 'user_visual')
            or not review.get('notes', '').strip() or review.get('status') != ('accepted' if accepted else review.get('status'))):
        raise ValueError('A bound actual visual review with notes is required')
    seen = review.get('viewed_evidence', [])
    known = {fingerprint(e): e for e in evidence}
    if not seen or any(key not in known for key in seen):
        raise ValueError('List the actual viewed evidence IDs, not generated/mocked approval')
    for key in seen:
        e = known[key]
        if sha256(e['path']) != e['sha256']:
            raise ValueError('Reviewed evidence changed')
        from PIL import Image
        with Image.open(e['path']) as image:image.verify()
    return copy.deepcopy(review)


def evidence_records(records, episodes):
    result = []
    for row in records:
        row = dict(row)
        episode = episodes.get(row.get('episode_id'))
        if (episode is None or type(row.get('frame_id')) is not int or row['frame_id'] < 0
                or row.get('video_sha256') != episode['video_sha256']):
            raise ValueError('Evidence must identify episode, exact video and source frame_id')
        path = Path(row['path']).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        row.update(path=str(path), sha256=sha256(path))
        result.append(row)
    if not result:
        raise ValueError('Source evidence is required')
    return result


def create_task(root, videos, *, task_id, config=None, sessions=None):
    root = Path(root).resolve(); identifier(task_id)
    paths = sorted({str(Path(p).resolve()) for p in videos})
    if not paths or any(not Path(p).is_file() for p in paths):
        raise ValueError('Provide a nonempty list of existing videos')
    root.mkdir(parents=True, exist_ok=True)
    with lock(root/'.task.lock',timeout=30.):
        if (root/'task.json').exists():
            old = read_json(root/'task.json')
            if old['task_id'] != task_id or sorted(e['video'] for e in old['episodes'].values()) != paths:
                raise ValueError('Task/video list changed; create a new task')
            from .input_checks import metadata
            for ep in old['episodes'].values():
                if ep.get('video_metadata') and metadata(ep['video'])!=ep['video_metadata']:
                    raise ValueError('Task video metadata changed; create a new input version/task')
            # Resume uses saved configuration; updates are explicit, never defaults.
            return old
        cfg = dict(config or {})
        cfg.setdefault('model', 'gpt-6.1-sol'); cfg.setdefault('model_reasoning_effort', 'max')
        if cfg['model'] is None:cfg['model']='gpt-6.1-sol'
        if cfg['model_reasoning_effort'] is None:cfg['model_reasoning_effort']='max'
        cfg.setdefault('monitor_interval_seconds', 1800)
        cfg.setdefault('max_workers', 1); cfg.setdefault('max_tmux_sessions', 4)
        cfg.setdefault('gpu_slots', 1); cfg.setdefault('max_attempts', 3); cfg.setdefault('max_repairs', 3)
        for key in ('max_workers','max_tmux_sessions','gpu_slots','max_attempts','max_repairs','monitor_interval_seconds'):
            if key in ('max_attempts','max_repairs') and cfg[key] is None:continue
            if type(cfg[key]) not in ((int,float) if key=='monitor_interval_seconds' else (int,)) or cfg[key]<=0:raise ValueError(f'{key} must be positive')
        if cfg.get('gpu_devices') and len(cfg['gpu_devices'])<cfg['gpu_slots']:raise ValueError('Declare a GPU device for every heavy compute slot')
        if cfg.get('gpu_min_free_mb') is not None and (not np.isfinite(cfg['gpu_min_free_mb']) or cfg['gpu_min_free_mb']<0):raise ValueError('gpu_min_free_mb must be finite and nonnegative')
        if cfg.get('cpu_threads') is not None and (type(cfg['cpu_threads']) is not int or cfg['cpu_threads']<1):raise ValueError('cpu_threads must be a positive integer')
        sessions=sessions or cfg.get('capture_sessions') or {'default':{'camera_intrinsics':'per_episode_required'}}
        episodes = {}
        for index, path in enumerate(paths):
            eid = f'e{index:04d}_{fingerprint(path)[:8]}'
            directory = root/'episodes'/eid; directory.mkdir(parents=True)
            session=cfg.get('capture_session_by_video',{}).get(path,'default')
            if session not in sessions:raise ValueError('Unknown capture session for video')
            episodes[eid] = dict(episode_id=eid, video=path, video_sha256=sha256(path),
                capture_session=session, output_dir=str(directory), status='needs_assets', asset_version=None)
            from .input_checks import metadata
            episodes[eid]['video_metadata']=metadata(path)
        result = dict(schema_version=SCHEMA, task_id=task_id, config=cfg,
                      capture_sessions=sessions or {'default': {'camera_intrinsics': 'per_episode_required'}},
                      episodes=episodes, assets={}, active_asset_version=None, changes=[])
        write_json(root/'task.json', result)
        return result


def discover_videos(folder):
    return sorted(p for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() in ('.mp4', '.mov', '.mkv', '.avi', '.webm'))


def asset_draft(root, version, *, mesh, scene, coordinates, evidence, calibration=None, asset_id=None, episode_ids=None, identity_review=None):
    """Stage normalized geometry for review. Publication is a separate command."""
    require_asset_owner()
    from .assets import prepare
    from .scene import export_bundle,load_scene
    root = Path(root); version = identifier(version)
    task = read_json(root/'task.json')
    if coordinates.get('units') not in ('m', 'reference_units') or not coordinates.get('reference'):
        raise ValueError('Declare measured meters or a named common reference unit')
    if coordinates['units'] == 'm' and not coordinates.get('measured_length_evidence'):
        raise ValueError('Meters require a measured length reference')
    environment=load_scene(scene,require_review=True)
    if coordinates['units']=='m' and environment['coordinates']['units']!='m':
        raise ValueError('Normalize and review environment geometry in the same task meter frame before asset publication')
    evidence = evidence_records(evidence, task['episodes'])
    members = sorted(episode_ids or {e['episode_id'] for e in evidence})
    if not members or not set(members)<=set(task['episodes']):raise ValueError('Declare actual episode asset membership')
    if identity_review is None or identity_review.get('reviewer') not in ('assistant_visual','user_visual') or identity_review.get('same_asset') is not True or not identity_review.get('notes'):
        raise ValueError('Actually review task identity across the declared episodes before sharing an asset')
    if sorted(identity_review.get('episode_ids',[]))!=members:
        raise ValueError('Identity review must cover all declared asset members')
    if not set(members)<= {e['episode_id'] for e in evidence}:
        raise ValueError('Retain source evidence from every episode in this asset group')
    calibration_record=None
    if calibration:
        calibration_record=read_json(calibration)
        if (calibration_record.get('schema_version')!='multi-video-asset-calibration/v1'
                or fingerprint({k:v for k,v in calibration_record.items() if k!='binding'})!=calibration_record.get('binding')
                or sha256(mesh)!=calibration_record['mesh_sha256']):
            raise ValueError('Shared calibration must bind this exact shared mesh and report')
        for source in calibration_record['evidence']:
            if source['episode_id'] not in members or source['video_sha256']!=task['episodes'][source['episode_id']]['video_sha256']:
                raise ValueError('Shared calibration evidence belongs to another episode/video')
        if coordinates['units']!=calibration_record['units']:raise ValueError('Shared calibration units mismatch')
        calibration_evidence=evidence_records(calibration_record['images'],task['episodes'])
        if any(e['sha256']!=original['sha256'] for e,original in zip(calibration_evidence,calibration_record['images'])):
            raise ValueError('Shared calibration comparison changed')
        evidence+=calibration_evidence
    dest = root/'drafts'/version
    with lock(root/'.task.lock',timeout=30.):
        if dest.exists():
            raise ValueError('Asset draft version already exists')
        dest.mkdir(parents=True)
        arrays = prepare(mesh, dest/'object')
        export_bundle(scene, dest/'environment', require_review=True)
        if calibration_record:
            write_json(dest/'calibration.json',calibration_record)
            calibration=dict(path='calibration.json',binding=calibration_record['binding'])
        result = dict(schema_version='task-assets/v1', version=version, task_id=task['task_id'],
                      asset_id=identifier(asset_id or version), episode_ids=members, identity_review=identity_review, coordinates=coordinates,
                      dimensions=np.ptp(arrays['vertices'], axis=0).tolist(),
                      axes='canonical XYZ; object origin at bounds center',
                      evidence=evidence, calibration=calibration, status='needs_asset_review',
                      object_mesh='object/mesh_centered.obj', environment_scene='environment/scene.json')
        result['files'] = {str(p.relative_to(dest)): sha256(p) for p in dest.rglob('*') if p.is_file()}
        result['binding'] = fingerprint(result)
        write_json(dest/'asset.json', result)
        return result


def publish_asset(root, version, review):
    require_asset_owner()
    root = Path(root); identifier(version)
    with lock(root/'.task.lock',timeout=30.):
        task = read_json(root/'task.json'); draft = root/'drafts'/version
        asset = read_json(draft/'asset.json')
        verify_asset_record(asset)
        actual_review(review, asset['binding'], asset['evidence'])
        viewed={e['episode_id'] for e in asset['evidence'] if fingerprint(e) in review['viewed_evidence']}
        if not set(asset['episode_ids'])<=viewed:raise ValueError('Review actual evidence from every asset member')
        if asset.get('calibration'):
            calibration=read_json(draft/asset['calibration']['path'])
            if not {fingerprint(e) for e in calibration['images']}<=set(review['viewed_evidence']):
                raise ValueError('Actually review every selected multi-video silhouette/depth comparison')
        for name, digest in asset['files'].items():
            if sha256(draft/name) != digest:
                raise ValueError('Draft geometry changed after review')
        destination = root/'assets'/version
        if destination.exists():
            existing = read_json(destination/'asset.json')
            if existing['binding'] != asset['binding'] or existing['review'] != review:
                raise ValueError('Published assets are immutable')
            return existing
        destination.parent.mkdir(exist_ok=True)
        temp = destination.parent/f'.{version}.{uuid.uuid4().hex}'
        shutil.copytree(draft, temp)
        asset.update(status='ready', review=review)
        write_json(temp/'asset.json', asset)
        for path in temp.rglob('*'):
            path.chmod(0o555 if path.is_dir() else 0o444)
        temp.chmod(0o555); os.rename(temp, destination)
        task['assets'][version] = str(destination/'asset.json'); task['active_asset_version'] = version
        # Existing episodes retain their exact version and results. Adoption is explicit.
        for ep in task['episodes'].values():
            if ep['asset_version'] is None and ep['episode_id'] in asset['episode_ids']:
                ep.update(asset_version=version, status='needs_alignment_review')
        write_json(root/'task.json', task)
        return asset


def register_episode(root, episode_id, request):
    root = Path(root)
    with lock(root/'.task.lock',timeout=30.):
        task = read_json(root/'task.json'); ep = task['episodes'][episode_id]
        version = request.get('asset_version', ep['asset_version'])
        asset = read_json(task['assets'][version])
        verify_asset_record(asset)
        if asset['status'] != 'ready':
            raise ValueError('Shared asset must be published')
        evidence = evidence_records(request['evidence'], task['episodes'])
        if any(e['episode_id'] != episode_id for e in evidence):
            raise ValueError('Registration evidence belongs to another video')
        if sha256(ep['video']) != ep['video_sha256']:
            raise ValueError('Video changed; create a new task/input version')
        from .scene import load_scene
        environment=load_scene(Path(task['assets'][version]).parent/asset['environment_scene'])
        overrides=request.get('environment_overrides',{})
        if not set(overrides)<={o['name'] for o in environment['objects']}:raise ValueError('Unknown environment instance override')
        for value in overrides.values():rigid(value)
        scale, transform, error = fit_similarity(request['source_static_points'], request['task_static_points'])
        camera_path = Path(request['cameras']).resolve()
        with np.load(camera_path, allow_pickle=False) as z:
            cameras = dict(z)
        ids = cameras['frame_ids']; k = cameras['K']; c2w = cameras['c2w']
        if (ids.ndim != 1 or len(ids) < 1 or not np.all(np.diff(ids) > 0)
                or k.shape != (len(ids), 3, 3) or c2w.shape != (len(ids), 4, 4)
                or not np.isfinite(k).all() or np.any(k[:, [0, 1], [0, 1]] <= 0)):
            raise ValueError('Supply actual per-frame camera intrinsics, motion and source frame IDs')
        for pose in c2w:
            rigid(pose)
        tolerance = float(request['max_error_task_units'])
        confidence = float(request['confidence'])
        if not np.isfinite(tolerance) or tolerance <= 0 or not 0 <= confidence <= 1:
            raise ValueError('Invalid registration tolerance/confidence')
        result = dict(schema_version='task-registration/v1', episode_id=episode_id,
                      task_id=task['task_id'], asset_version=version, asset_binding=asset['binding'],
                      video_sha256=ep['video_sha256'], source_to_task_scale=scale,
                      source_to_task_rigid=transform.tolist(), cameras=str(camera_path),
                      source_static_points=request['source_static_points'],task_static_points=request['task_static_points'],
                      cameras_sha256=sha256(camera_path), frame_ids=ids.tolist(),
                      evidence=evidence, confidence=confidence, errors_task_units=error.tolist(),
                      max_error_task_units=tolerance, environment_overrides=request.get('environment_overrides', {}),
                      status='needs_alignment_review', units=asset['coordinates']['units'])
        if request.get('dynamic_environment_objects'):
            result['blocker'] = 'Dynamic environment motion is unsupported by this static adapter'
        if error.max() > tolerance or confidence <= 0:
            result['blocker'] = 'Alignment evidence exceeds declared error/confidence bounds'
        result['binding'] = fingerprint(result)
        directory = Path(ep['output_dir'])/'registrations'; directory.mkdir(exist_ok=True)
        dest = directory/f"{result['binding'][:20]}.json"
        if not dest.exists():
            write_json(dest, result)
        return result, dest


def accept_registration(path, review):
    path = Path(path)
    with lock(path.parent/'.registration.lock'):
        record = read_json(path)
        verify_registration_record(record)
        if record.get('blocker'):
            raise ValueError(record['blocker'])
        if sha256(record['cameras']) != record['cameras_sha256']:
            raise ValueError('Registration cameras changed')
        actual_review(review, record['binding'], record['evidence'])
        if record.get('review') and record['review'] != review:
            raise ValueError('Registration review already recorded')
        record.update(status='accepted', review=review)
        write_json(path, record)
        return record


def instance_scene(asset_path, registration_path, output, *, source_timeline=None):
    """Publish a consistent new scene/visual/collision/XML bundle after conversion."""
    import tempfile
    from .scene import export_bundle
    output=Path(output)
    if output.exists():raise ValueError('Scene instance output already exists')
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.registered-scene-',dir=output.parent) as tmp:
        source=_instance_scene(asset_path,registration_path,Path(tmp)/'source',source_timeline=source_timeline)
        export_bundle(source,output,require_review=False)
        shutil.copyfile(source.parent/'task_instance.json',output/'task_instance.json')
    return output/'scene.json'


def _instance_scene(asset_path, registration_path, output, *, source_timeline=None):
    """Instantiate task geometry in source units. Alignment review is not inherited."""
    from .scene import load_scene, export_bundle, quaternion_matrix, matrix_quaternion, validate_scene
    asset_path, output = Path(asset_path), Path(output)
    asset, reg = read_json(asset_path), read_json(registration_path)
    verify_asset_record(asset);verify_registration_record(reg)
    if reg['asset_binding'] != asset['binding'] or reg['status'] != 'accepted':
        raise ValueError('needs_alignment_review: registration must match published geometry')
    s, m = similarity(reg['source_to_task_scale'], reg['source_to_task_rigid'])
    scene_path = asset_path.parent/asset['environment_scene']
    if output.exists():
        raise ValueError('Scene instance output already exists')
    export_bundle(scene_path, output, require_review=True)
    scene = load_scene(output/'scene.json')
    scene['source']={'video_sha256':reg['video_sha256']}
    if source_timeline is not None:
        count, fps = source_timeline.get('frame_count'), source_timeline.get('fps')
        if (type(count) is not int or count < 1 or not isinstance(fps, (int, float))
                or not np.isfinite(fps) or fps <= 0
                or min(reg['frame_ids']) < 0 or max(reg['frame_ids']) >= count):
            raise ValueError('Registered scene needs the actual source video timeline')
        scene['source'].update(frame_count=count,fps=float(fps))
    inherited_evidence={obj['name']:obj['provenance'] for obj in scene['objects']}
    source_evidence=[]
    for i,item in enumerate(reg['evidence']):
        path=Path(item['path']);target=output/'registration_evidence'/f'{i}{path.suffix}'
        target.parent.mkdir(exist_ok=True);shutil.copyfile(path,target)
        source_evidence.append(dict(frame_id=item['frame_id'],observation=item.get('observation','Registration evidence; instance placement still requires review'),visibility='observed',image=str(target.relative_to(output)),image_sha256=sha256(target)))
    scene['review'] = {'status': 'needs_scene_review'}
    scene['coordinates'] = dict(world_frame='episode_source_world', units='uncalibrated',
        meters_per_unit=s if reg['units'] == 'm' else None,
        scale_status='calibrated' if reg['units'] == 'm' else 'unknown',
        calibration=f"Derived geometry; registration {reg['binding']}; placement review pending",
        up_axis=(m[:3, :3].T @ np.asarray(scene['coordinates']['up_axis'])).tolist())
    for obj in scene['objects']:
        obj['provenance']=dict(evidence=copy.deepcopy(source_evidence),assumptions=['Shared geometry inherited; placement transformed by the independently reviewed registration'])
        override = reg['environment_overrides'].get(obj['name'])
        pose = np.eye(4); pose[:3, :3] = quaternion_matrix(obj['quaternion_wxyz']); pose[:3, 3] = obj['position']
        if override is not None:
            pose = rigid(override)
        obj['position'] = ((m[:3, :3].T @ (pose[:3, 3] - m[:3, 3]))/s).tolist()
        obj['quaternion_wxyz'] = matrix_quaternion((m[:3, :3].T @ pose[:3, :3]).tolist())
        for key, value in obj['geometry'].items():
            obj['geometry'][key] = (np.asarray(value)/s).tolist()
        if obj.get('visual_mesh'):
            import trimesh
            p = output/obj['visual_mesh']['path']
            mesh = trimesh.load(p, process=False, force='mesh'); mesh.vertices /= s; p.chmod(0o644); mesh.export(p)
            obj['visual_mesh']['sha256'] = sha256(p)
    validate_scene(scene, base_dir=output)
    write_json(output/'scene.json', scene)
    write_json(output/'task_instance.json', dict(asset=str(asset_path), registration=str(registration_path),
        inherited_geometry_review=asset['review'],inherited_geometry_evidence=inherited_evidence, placement_status='needs_scene_review'))
    return output/'scene.json'


def bind_episode_job(job, settings, profile=None):
    """New scale source; legacy asset_calibration source validation is untouched."""
    spec = job.get('task_episode')
    if not spec:
        return
    if (job.get('asset', {}).get('calibration') is not None
            or job.get('support_ray_gauge') is not None):
        raise ValueError('Shared assets use their registered scale, not per-video mesh calibration')
    if profile is None:
        profile=job.get('asset',{}).get('profile',{})
        if isinstance(profile,str):
            import yaml
            profile=yaml.safe_load(Path(profile).read_text())
    if not np.array_equal(np.asarray(profile.get('source_to_canonical_rotation',np.eye(3))),np.eye(3)):
        raise ValueError('Published shared axes are fixed; do not reorient the mesh in an episode profile')
    asset_path = Path(spec['asset']); asset = read_json(asset_path)
    reg = read_json(spec['registration'])
    verify_asset_record(asset);verify_registration_record(reg)
    if (asset['status'] != 'ready' or reg['status'] != 'accepted'
            or reg['asset_binding'] != asset['binding'] or reg['episode_id'] != spec['episode_id']
            or sha256(job['video']) != reg['video_sha256']
            or sha256(reg['cameras']) != reg['cameras_sha256']):
        raise ValueError('needs_alignment_review: shared asset/video/camera binding mismatch')
    mesh = asset_path.parent/asset['object_mesh']
    if Path(job['asset']['mesh']).resolve() != mesh.resolve() or sha256(mesh) != asset['files'][asset['object_mesh']]:
        raise ValueError('Worker must use the published shared mesh')
    settings['initialize']['scale_estimation'] = {'mode': 'task_asset'}
    settings['task_asset'] = dict(asset=str(asset_path), registration=spec['registration'],
        binding=reg['binding'], scalar=1./reg['source_to_task_scale'], mesh_sha256=sha256(mesh),
        asset_binding=asset['binding'], frame_ids=reg['frame_ids'], cameras=reg['cameras'])


def export_task_motion(registration_path, object_path, output, human_path=None):
    reg = read_json(registration_path)
    verify_registration_record(reg)
    if reg['status'] != 'accepted':
        raise ValueError('needs_alignment_review')
    with np.load(object_path, allow_pickle=False) as z:
        obj = dict(z)
    if obj['frame_ids'].tolist() != reg['frame_ids']:
        raise ValueError('Independent episode timeline mismatch')
    if sha256(reg['cameras'])!=reg['cameras_sha256']:raise ValueError('Registered cameras changed')
    with np.load(reg['cameras'],allow_pickle=False) as cameras:
        if not np.array_equal(cameras['c2w'],obj['camera_to_world']) or not np.array_equal(cameras['K'],obj['intrinsics']):
            raise ValueError('Exported motion does not use this episode camera registration')
    s, m = similarity(reg['source_to_task_scale'], reg['source_to_task_rigid'])
    result = dict(obj)
    result['poses_world'] = transform_poses(obj['poses_world'], s, m)
    result['camera_to_world'] = transform_poses(obj['camera_to_world'], s, m)
    result['poses_camera'] = obj['poses_camera'].copy(); result['poses_camera'][:, :3, 3] *= s
    result['scale'] = np.asarray(float(obj['scale'])*s)
    result['units'] = np.array(reg['units'])
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output/'object_task.npz', **result)
    if human_path:
        with np.load(human_path, allow_pickle=False) as z:
            human = dict(z)
        if not np.array_equal(human['frame_ids'],obj['frame_ids']):raise ValueError('Human and episode timelines differ')
        for key in ('vertices_camera', 'joints_camera'):
            if key in human:
                world = np.einsum('nij,nvj->nvi', obj['camera_to_world'][:, :3, :3], human[key]) + obj['camera_to_world'][:, None, :3, 3]
                human[key.replace('_camera', '_task')] = transform_points(world, s, m)
                human[key+'_task_units']=human[key]*s
        human['camera_to_task_world']=result['camera_to_world']
        human['global_scale_task_units']=np.asarray(float(human['global_scale'])*s)
        human['task_units']=np.asarray(reg['units'])
        np.savez_compressed(output/'human_task.npz', **human)
    write_json(output/'provenance.json', dict(registration=reg, object_source=str(object_path),
        human_source=str(human_path) if human_path else None,depth_source_to_task_multiplier=s,
        human_convention='Original camera/model arrays retained; *_task are task-world positions, *_camera_task_units are task-unit camera positions.'))
    return output


def adopt_asset(root, episode_ids, version):
    """Explicit dependency invalidation; leave old outputs and raw caches intact."""
    require_asset_owner()
    root=Path(root);identifier(version)
    with lock(root/'.task.lock',timeout=30.):
        task=read_json(root/'task.json');asset=read_json(task['assets'][version])
        scheduler=read_json(root/'scheduler.json') if (root/'scheduler.json').exists() else {'sessions':{}}
        for eid in episode_ids:
            ep=task['episodes'][eid]
            if eid not in asset['episode_ids']:raise ValueError('Episode was not reviewed as a member of this asset group')
            if scheduler['sessions'].get(eid,{}).get('status') in ('running','starting','resource_wait'):
                raise ValueError('Stop the active worker before explicitly adopting a new asset version')
            if ep['asset_version']==version:continue
            ep.setdefault('history',[]).append({k:v for k,v in ep.items() if k!='history'})
            ep.update(asset_version=version,status='needs_alignment_review',invalidated=['registration','object_motion','hand_motion','collision','visual_review'],
                      preserved=['source_video','raw_network_prediction_caches'])
            for key in ('submission','result_version','main_review','reviewed_result_version'):ep.pop(key,None)
        write_json(root/'task.json',task)
        return task


def verify_asset_record(asset):
    expected={k:v for k,v in asset.items() if k not in ('binding','review')}
    expected['status']='needs_asset_review'
    if fingerprint(expected)!=asset['binding']:raise ValueError('Shared asset manifest content/version changed')
    if asset['status']=='ready' and asset.get('review',{}).get('binding')!=asset['binding']:
        raise ValueError('Published asset lacks its bound review')


def verify_registration_record(reg):
    expected={k:v for k,v in reg.items() if k not in ('binding','review')}
    expected['status']='needs_alignment_review'
    if fingerprint(expected)!=reg['binding']:raise ValueError('Registration content/version changed')
    if reg['status']=='accepted' and (reg.get('blocker') or reg.get('review',{}).get('binding')!=reg['binding']):
        raise ValueError('Registration lacks valid bound acceptance')
