"""Small, versioned CLI operations; all expensive predictions are existing inputs."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import copy
import csv
import hashlib
import json
import time

import cv2
import numpy as np
import trimesh

from ..batch_environment.data import Clip, image, video_info
from ..corrections import load_plugin, sha256
from ..workflow.io import read, write
from ..workflow.shared_environment import similarity
from .fitting import ScaleContext, ScaleCorrection, blocked, fit
from .geometry import box_support, rigid, source_pose


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def stamp(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=sha256(path))


def check(records):
    for row in records:
        if sha256(row['path']) != row['sha256']:
            raise ValueError('Input/evidence changed: ' + row['path'])


def registration_accepted(registration, cameras):
    """Support current manifests and legacy explicitly bound registration reviews."""
    review = registration.get('review', {})
    accepted = registration.get('status') == 'accepted' or (
        review.get('status') == 'accepted' and bool(registration.get('binding'))
        and review.get('binding') == registration['binding'])
    if registration.get('cameras_sha256') and sha256(cameras) != registration['cameras_sha256']:
        raise ValueError('Registration is bound to a different camera cache')
    return accepted


def edge_axis(mask, side='bottom', trim=.15):
    """Image angle (degrees, x right, y down, modulo 180) of the mask's outermost pixels on one side,
    fitted as a straight line over the middle of that side (`trim` of its length left out at each
    end). Returns (angle, fitted [x, y] pixels, rms px); the fit is repeated without outliers."""
    if side not in ('bottom', 'top', 'left', 'right') or not 0 <= trim < .5:
        raise ValueError('mask_edge side must be bottom/top/left/right and trim in [0, .5)')
    m = np.asarray(mask) > 0
    if side in ('left', 'right'):
        angle, points, rms = edge_axis(m.T, 'bottom' if side == 'right' else 'top', trim)
        return float((90 - angle) % 180), points[:, ::-1], rms
    ys, xs = np.nonzero(m)
    if not len(xs):
        raise ValueError('mask_edge needs a nonempty mask')
    span = np.ptp(xs)
    cols = np.arange(int(xs.min() + trim * span), int(xs.max() - trim * span) + 1)
    cols = cols[m[:, cols].any(0)]
    if len(cols) < 5:
        raise ValueError('mask_edge needs at least five columns on that side')
    rows = np.array([np.nonzero(m[:, c])[0][-1 if side == 'bottom' else 0] for c in cols], float)
    use = np.ones(len(cols), bool)
    for _ in range(2):
        fit = np.polyfit(cols[use], rows[use], 1)
        res = rows - np.polyval(fit, cols)
        mad = np.median(np.abs(res[use] - np.median(res[use])))
        use = np.abs(res - np.median(res[use])) <= max(2., 3 * mad)
    fit = np.polyfit(cols[use], rows[use], 1)
    rms = float(np.sqrt(np.mean((rows[use] - np.polyval(fit, cols[use])) ** 2)))
    return float(np.degrees(np.arctan(fit[0])) % 180), np.c_[cols[use], rows[use]], rms


def operation(output, spec):
    out = Path(output).resolve()
    if out.exists():
        if (out/'operation.json').is_file() and read(out/'operation.json') == spec and (out/'summary.json').is_file():
            check(read(out/'completion.json'))
            return out, read(out/'summary.json')
        raise ValueError('Use a new output version; existing directory is not this completed operation: ' + str(out))
    out.mkdir(parents=True)
    write(out/'operation.json', spec)
    return out, None


def registered_only(rows, videos):
    """Videos registered to the scene that no frame can sample (never at rest whole and untouched): they take the
    shared size through their registration alone. Each says why."""
    names = [row.get('video') for row in rows]
    if len(set(names)) != len(names) or not set(names) <= set(videos) or not all(row.get('why') for row in rows):
        raise ValueError('registered_only lists registered videos once each, each with why none of its frames can be a sample')
    return set(names)


def scale_row(v, shared_scale, evidence, why=None):
    """One video's entry of shared_scale.json: source_mesh_scale = S / a, and what checked it there."""
    a, _ = similarity(v['registration'])
    return dict(video=v['id'], source_to_shared_scale=a, source_mesh_scale=shared_scale/a, evidence=evidence,
                **({'why': why} if why else {}), cameras=stamp(v['cameras']), registration=v['registration'])


def finish(out, **summary):
    files = [stamp(v) for v in summary.values() if isinstance(v, str) and Path(v).is_absolute() and Path(v).is_file()]
    write(out/'completion.json', files)
    write(out/'summary.json', summary)
    return summary


def prepare(request_path, output):
    request_path = Path(request_path).resolve(); base = request_path.parent
    r = copy.deepcopy(read(request_path)); records = [stamp(request_path)]

    def path(value):
        p = Path(value); p = (p if p.is_absolute() else base/p).resolve()
        records.append(stamp(p)); return str(p)

    if r.get('schema') != 'shared-object-scale-request/v1' or not str(r.get('units', '')).strip():
        raise ValueError('Expected shared-object-scale-request/v1 and explicit shared units')
    if not r.get('object_id') or not r.get('scene_group'):
        raise ValueError('Declare one physical object and one shared scene group')
    r['mesh'] = path(r['mesh']); r['scene'] = path(r['scene'])
    if r.get('mesh_colors'):  # part colours of the mesh (face manifest) for the renders
        r['mesh_colors'] = path(r['mesh_colors'])
    if r.get('environment_manifest'):
        manifest_path = path(r['environment_manifest']); manifest = read(manifest_path)
        if manifest.get('schema') != 'batch-environment/v1' or manifest.get('scene_group') != r['scene_group']:
            raise ValueError('Environment manifest must match the declared scene group')
        if r.get('videos'):
            raise ValueError('Use environment_manifest or explicit videos, not both')
        r['environment_manifest'] = manifest_path
        r['videos'] = copy.deepcopy(manifest['videos'])
        for v in r['videos']:
            for key in ('video', 'cameras', 'registration'):
                if isinstance(v.get(key), str):
                    p = Path(v[key]); v[key] = str(p if p.is_absolute() else Path(manifest_path).parent/p)
    if r.get('plugin'):
        r['plugin']['path'] = path(r['plugin']['path'])
        r['plugin']['sha256'] = sha256(r['plugin']['path'])
        plugin, _ = load_plugin(r['plugin'])
        if not isinstance(plugin, ScaleCorrection):
            raise ValueError('Scale plugin must subclass ScaleCorrection')
    videos = {}; clips = {}
    for v in r['videos']:
        if v['id'] in videos:
            raise ValueError('Duplicate video id')
        v['cameras'] = path(v['cameras'])
        if isinstance(v['registration'], str):
            v['registration'] = read(path(v['registration']))
        similarity(v['registration'])
        if not registration_accepted(v['registration'], v['cameras']):
            raise ValueError('Register cameras to the shared environment before scale fitting')
        if len(v['camera_size']) != 2 or min(v['camera_size']) <= 0:
            raise ValueError('camera_size must describe the supplied K')
        if v.get('video'):
            v['video'] = path(v['video']); v.update(video_info(v['video']))
        videos[v['id']] = v; clips[v['id']] = Clip(v)
    if not videos or not r.get('samples'):
        raise ValueError('Need videos and explicit sample frames')
    seen = set()
    # Resolve and hash supplied sources/masks before creating the version directory.
    for s in r['samples']:
        if s['id'] in seen or s['video'] not in videos or type(s['frame']) is not int or s['frame'] < 0:
            raise ValueError('Invalid sample id/video/frame')
        seen.add(s['id'])
        if s.get('role') not in ('fit', 'validation'):
            raise ValueError('Each sample must declare fit or validation')
        if type(s.get('held', False)) is not bool:
            raise ValueError('held is true (the person holds the object in that frame) or false')
        if s.get('occluder_mask') and not s.get('mask'):
            raise ValueError('occluder_mask goes with the sample mask')
        for key in ('source', 'mask', 'occluder_mask'):
            if s.get(key):
                s[key] = path(s[key])
        if not s.get('source') and not videos[s['video']].get('video'):
            raise ValueError('Sample needs source image or source video')
    fit_videos = {s['video'] for s in r['samples'] if s['role'] == 'fit'}
    validation_videos = {s['video'] for s in r['samples'] if s['role'] == 'validation'}
    if not fit_videos or fit_videos & validation_videos:
        raise ValueError('Fit and validation videos must be disjoint, with at least one fit video')
    inherit = registered_only(r.get('registered_only', []), videos)
    if inherit & (fit_videos | validation_videos):
        raise ValueError('A video with samples is fitted or validated, not registered_only')
    if set(videos) != fit_videos | validation_videos | inherit:
        raise ValueError('Every registered video needs at least one explicit sample, '
                         'or a registered_only entry saying why none of its frames can be one')
    out, cached = operation(output, dict(kind='prepare', request=digest(r), files=records, code=code_records()))
    if cached:
        load_inputs(cached['inputs'])
        return cached
    boards = []
    for i, s in enumerate(r['samples']):
        source = cv2.imread(s['source']) if s.get('source') else image(videos[s['video']], s['frame'])
        if source is None:
            raise ValueError('Cannot read source image')
        s['size'] = list(source.shape[1::-1])
        if not s.get('source'):
            dest = out/f'source_{i:04d}.png'; cv2.imwrite(str(dest), source); s['source'] = str(dest); records.append(stamp(dest))
        K, C = clips[s['video']].camera(s['frame'], s['size'])
        s['K'], s['camera_shared'] = K.tolist(), C.tolist()
        # Box faces: support without face_axis/face_sign keeps the box's +z face; null (and contacts by
        # default) takes the box's thinnest axis and the face the camera sees.
        if s.get('support', {}).get('scene_box') and 'normal' not in s['support']:
            spec = s['support']
            s['support'] = {**box_support(r['scene'], spec['scene_box'], spec.get('face_axis', 2), spec.get('face_sign', 1),
                                          toward=C[:3, 3]), **{k: v for k, v in spec.items() if v is not None}}
        for j, spec in enumerate(s.get('contacts') or []):
            if spec.get('scene_box') and 'normal' not in spec:
                s['contacts'][j] = {**box_support(r['scene'], spec['scene_box'], spec.get('face_axis'), spec.get('face_sign'),
                                                  toward=C[:3, 3]), **{k: v for k, v in spec.items() if v is not None}}
        if 'pose_camera_source' in s:
            if 'pose_shared' in s:
                raise ValueError('Supply exactly one pose convention')
            p = rigid(s.pop('pose_camera_source'))
            p[:3, 3] *= clips[s['video']].scale
            s['pose_shared'] = (C @ p).tolist()
        rigid(s['pose_shared'])
        edge = s.pop('mask_edge', r.get('mask_edge'))  # a sample's false opts out of the request default
        if edge and (not s.get('mask') or np.shape(r.get('groups', {}).get(edge.get('group'))) != (2, 3)):
            raise ValueError('mask_edge needs the sample mask and a group of two model points')
        near = None  # pixels next to an occluder: the mask's outline there is the occluder's
        if s.get('mask'):
            mask = cv2.imread(s['mask'], 0)
            if mask is None or not mask.any():
                raise ValueError('Empty/missing target mask; choose another frame or correct segmentation')
            if mask.shape != source.shape[:2]:
                mask = cv2.resize(mask, tuple(s['size']), interpolation=cv2.INTER_NEAREST)
                dest = out/f'mask_{i:04d}.png'; cv2.imwrite(str(dest), mask); s['mask'] = str(dest); records.append(stamp(dest))
            if s.get('occluder_mask'):
                hidden = cv2.imread(s['occluder_mask'], 0)
                if hidden is None:
                    raise ValueError('Cannot read occluder_mask')
                if hidden.shape != source.shape[:2]:
                    hidden = cv2.resize(hidden, tuple(s['size']), interpolation=cv2.INTER_NEAREST)
                    dest = out/f'occluder_{i:04d}.png'; cv2.imwrite(str(dest), hidden); s['occluder_mask'] = str(dest); records.append(stamp(dest))
                near = cv2.dilate((hidden > 0).astype('uint8'), np.ones((7, 7), 'uint8')) > 0
            if s.pop('mask_bounds', False):
                m = mask > 0; y, x = np.where(m)
                bounds = [int(x.min()), int(y.min()), int(x.max()), int(y.max())]
                if near is not None:  # a side an occluder cuts is not the object's extent
                    cut = [(m & near)[:, bounds[0]].any(), (m & near)[bounds[1]].any(),
                           (m & near)[:, bounds[2]].any(), (m & near)[bounds[3]].any()]
                    bounds = [None if c else b for b, c in zip(bounds, cut)]
                if any(b is not None for b in bounds):
                    s.setdefault('features', []).append(dict(kind='extent', group='mesh', bounds=bounds, sigma=2., origin='automatic_mask_measurement'))
            if edge:
                angle, edge_pixels, rms = edge_axis(mask, edge.get('side', 'bottom'), float(edge.get('trim', .15)))
                s.setdefault('features', []).append(dict(
                    kind='axis', group=edge['group'], angle_deg=angle, directed=False, sigma=float(edge.get('sigma', 3.)),
                    weight=float(edge.get('weight', 1.)), fit_rms_px=rms, origin=f"automatic_mask_edge_{edge.get('side', 'bottom')}"))
        # Source board is a 2D annotation only. It never asserts actual viewing.
        canvas = source.copy()
        if s.get('mask'):
            m = cv2.imread(s['mask'], 0) > 0
            canvas[m] = (.65*canvas[m] + .35*np.array([0, 165, 255])).astype('uint8')
        if s.get('occluder_mask'):
            h = cv2.imread(s['occluder_mask'], 0) > 0
            canvas[h] = (.65*canvas[h] + .35*np.array([255, 90, 0])).astype('uint8')
        if s.get('support', {}).get('pixel') is not None:
            cv2.circle(canvas, tuple(np.rint(s['support']['pixel']).astype(int)), 5, (255, 0, 255), 2)
        caption = s['id']+' | source / mask + declared support' + ' (held)' * bool(s.get('held'))
        if s.get('occluder_mask'):
            caption += ' + occluder (blue)'
        for spec in s.get('contacts') or []:  # where the object touches the contact face, to check on the source
            if spec.get('pixel') is not None:
                cv2.circle(canvas, tuple(np.rint(spec['pixel']).astype(int)), 6, (255, 255, 0), 2)
            caption += f" + contact {spec.get('scene_box', 'plane')}"
        if edge:  # the measured edge line, to check that it follows the intended part
            for x, y in edge_pixels.astype(int):
                canvas[max(y-1, 0):y+2, max(x-1, 0):x+2] = (255, 255, 0)
            caption += f" + {edge.get('side', 'bottom')} edge {angle:.1f} deg"
        points = [uv for f in s.get('features', []) if f['kind'] == 'point' for uv in f.get('uv', [])]
        for uv in points:  # every image point the fit is asked to meet
            cv2.drawMarker(canvas, tuple(np.rint(uv).astype(int)), (0, 0, 255), cv2.MARKER_CROSS, 14, 2)
        if points:
            caption += f' + {len(points)} point' + 's' * (len(points) > 1)
        board = out/f'source_board_{i:04d}.jpg'
        pair = np.hstack([source, canvas]); cv2.putText(pair, caption, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 2)
        cv2.imwrite(str(board), pair)
        boards.append(dict(sample=s['id'], **stamp(board), source=stamp(s['source'])))
    r.update(schema='shared-object-scale-inputs/v1', input_files=records, source_boards=boards)
    for clip in clips.values():
        clip.close()
    write(out/'inputs.json', r)
    write(out/'source_review_template.json', dict(actually_viewed=False, reviewer='', samples=[dict(id=s['id'], decision='uncertain', support_confirmed=False, notes='') for s in r['samples']], images=boards))
    return finish(out, inputs=str(out/'inputs.json'), source_boards=len(boards), samples=len(r['samples']), next='View source boards; check masks, support assumptions and features before interpreting the numerical fit')


def load_inputs(path):
    p = Path(path).resolve(); r = read(p)
    if r.get('schema') != 'shared-object-scale-inputs/v1':
        raise ValueError('Run prepare first')
    check(r['input_files'])
    mesh = trimesh.load(r['mesh'], force='mesh', process=False)
    if not len(mesh.vertices) or not np.isfinite(mesh.vertices).all():
        raise ValueError('Invalid mesh')
    plugin = load_plugin(r['plugin'])[0] if r.get('plugin') else ScaleCorrection()
    return r, mesh, plugin


def code_records():
    from .. import corrections as core
    return [stamp(p) for p in sorted(Path(__file__).parent.glob('*.py'))] + [stamp(core.__file__)]


def result_rows(ctx, state, request, role=None):
    videos = {v['id']: v for v in request['videos']}; result = []
    for row, fr in zip(ctx.rows, state['frames']):
        a, T = similarity(videos[row['video']]['registration'])
        p, scale = source_pose(fr['pose_shared'], state['scale'], a, T)
        result.append(dict(id=row['id'], video=row['video'], frame=row['frame'], role=role or row['role'], held=bool(row.get('held')),
                           pose_shared=fr['pose_shared'].tolist(), pose_camera_shared=(np.linalg.inv(row['C']) @ fr['pose_shared']).tolist(),
                           pose_source=p.tolist(), source_scale=scale, source_to_shared_scale=a,
                           **(dict(contact_gaps=ctx.contact_gaps(state['scale'], fr['pose_shared'], row)) if row['planes'] else {})))
    return result


def context(request, mesh, samples, scale, free, seeds=None):
    rows = copy.deepcopy(samples)
    for s in rows:
        if seeds and s['id'] in seeds:  # a seeded pose is already on its support and contacts
            s['pose_shared'] = seeds[s['id']]['pose_shared']
            s.get('support', {}).pop('pixel', None)
            for c in s.get('contacts') or []:
                c.pop('pixel', None)
    return ScaleContext(mesh.vertices, rows, scale=scale, free_scale=free,
                        options=request.get('controls'), groups=request.get('groups'))


def numerical(inputs_path, output):
    r, mesh, plugin = load_inputs(inputs_path)
    spec = dict(kind='fit', inputs=stamp(inputs_path), code=code_records())
    out, cached = operation(output, spec)
    if cached:
        return cached
    ctx = context(r, mesh, [s for s in r['samples'] if s['role'] == 'fit'], r.get('initial_scale', 1.), True)
    result, best = fit(ctx, plugin, r.get('solver')); state = best['state']; gates = ctx.audit(state)
    outcome = result['outcome']
    report = dict(schema='shared-object-scale-result/v1', kind='fit', inputs=stamp(inputs_path),
                  shared_scale=state['scale'], units=r['units'], dimensions_shared_xyz=(mesh.extents*state['scale']).tolist(),
                  samples=result_rows(ctx, state, r), gates=gates, objective_before=result['baseline']['objective'],
                  objective_after=best['objective'], cost=best['cost'], seconds=result['seconds'], evaluations=result['evaluations'],
                  budget_exhausted=result['budget_exhausted'],
                  status='needs_visual_review' if all(gates.values()) and not blocked(outcome) else 'needs_revision',
                  solver_status=result['status'], **outcome,
                  visual_acceptance=False, scope='Sample poses only; no mesh or full trajectories modified')
    write(out/'result.json', report); write(out/'trace.json', result['trace'])
    write(out/'probes.json', result['probes'])
    for record in spec['code']:
        dest = out/'code'/Path(record['path']).name; dest.parent.mkdir(exist_ok=True)
        dest.write_bytes(Path(record['path']).read_bytes())
    check(r['input_files'])
    return finish(out, result=str(out/'result.json'), shared_scale=state['scale'], seconds=report['seconds'], status=report['status'],
                  selected=outcome['selected'], improved=outcome['improved'], rejected_candidates=len(outcome['rejected_candidates']))


def load_result(path):
    result = read(path)
    if result.get('schema') != 'shared-object-scale-result/v1':
        raise ValueError('Invalid scale result')
    check([result['inputs']]); request, mesh, plugin = load_inputs(result['inputs']['path'])
    return result, request, mesh, plugin


def frozen_sample(request, mesh, plugin, sample, scale, seeds):
    ctx = context(request, mesh, [sample], scale, False, seeds)
    settings = dict(max_evaluations=400, max_steps=24)
    settings.update(request.get('validation_solver', {}))
    result, best = fit(ctx, plugin, settings)
    return dict(**result_rows(ctx, best['state'], request)[0], gates=ctx.audit(best['state']),
                cost=best['cost'], objective=best['objective'], **result['outcome'], seconds=result['seconds'],
                evaluations=result['evaluations'], budget_exhausted=result['budget_exhausted'])


def validate(result_path, output, workers=4):
    result, r, mesh, plugin = load_result(result_path)
    out, cached = operation(output, dict(kind='validate', parent=stamp(result_path), workers=workers, code=code_records()))
    if cached:
        return cached
    if workers < 1:
        raise ValueError('workers must be positive')
    started = time.monotonic(); seeds = {s['id']: s for s in result['samples']}
    def one(sample):
        # Plugins may keep local scratch state, so do not share instances across threads.
        correction = load_plugin(r['plugin'])[0] if r.get('plugin') else ScaleCorrection()
        return frozen_sample(r, mesh, correction, sample, result['shared_scale'], seeds)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(one, r['samples']))
    failures = [s['id'] for s in rows if not all(s['gates'].values())]
    stuck = [s['id'] for s in rows if blocked(s)]
    report = dict(result, kind='validation', parent=stamp(result_path), samples=rows,
                  status='needs_revision' if failures or stuck or result['status'] == 'needs_revision'
                  or not all(result['gates'].values()) else 'needs_visual_review',
                  failed_samples=failures, blocked_samples=stuck, seconds=time.monotonic()-started,
                  scope='One shared scalar held fixed; each sample refits its own nuisance pose. Not full-trajectory validation.')
    check(r['input_files']); write(out/'result.json', report)
    return finish(out, result=str(out/'result.json'), shared_scale=report['shared_scale'], samples=len(rows), failed_samples=failures,
                  blocked_samples=stuck, seconds=report['seconds'], status=report['status'])


def profile(result_path, output, scales=None, workers=4):
    result, r, mesh, plugin = load_result(result_path)
    scales = scales or (result['shared_scale']*np.array([.94, .97, 1., 1.03, 1.06])).tolist()
    if len(set(scales)) < 3 or min(scales) <= 0 or not np.isfinite(scales).all() or workers < 1:
        raise ValueError('Need at least three distinct positive scales and positive workers')
    out, cached = operation(output, dict(kind='profile', parent=stamp(result_path), scales=scales, workers=workers, code=code_records()))
    if cached:
        return cached
    started = time.monotonic(); seeds = {s['id']: s for s in result['samples']}; rows = []
    samples = [s for s in r['samples'] if s['role'] == 'fit']
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for scale in sorted(scales):
            def one(sample):
                correction = load_plugin(r['plugin'])[0] if r.get('plugin') else ScaleCorrection()
                return frozen_sample(r, mesh, correction, sample, scale, seeds)
            items = list(pool.map(one, samples))
            rows.append(dict(scale=scale, cost=sum(x['cost'] for x in items), valid=all(all(x['gates'].values()) for x in items),
                             blocked=[x['id'] for x in items if blocked(x)], samples=items))
    costs = np.array([x['cost'] for x in rows]); best = int(costs.argmin())
    report = dict(parent=stamp(result_path), profiles=rows, boundary_minimum=best in (0, len(rows)-1),
                  relative_cost_span=float(np.ptp(costs)/max(1., costs.min())), seconds=time.monotonic()-started,
                  note='Sensitivity diagnostic, not confidence interval or visual acceptance; nuisance poses refit at every scale')
    check(r['input_files']); write(out/'profile.json', report)
    return finish(out, profile=str(out/'profile.json'), best_tested_scale=rows[best]['scale'], boundary_minimum=report['boundary_minimum'], relative_cost_span=report['relative_cost_span'], seconds=report['seconds'])


def extend(scale_path, request_path, output):
    """Add registered videos that no frame can sample to an exported shared scale: each takes S through its own
    registration (evidence registration_only). S, its fit and review, and the exported rows stay as they were.

    request: {"registered_only": [{"video", "why"}], and the videos' cameras as in prepare:
              "environment_manifest" or "videos": [{id, cameras, camera_size, registration}]}"""
    scale_path, request_path = Path(scale_path).resolve(), Path(request_path).resolve()
    base, r = read(scale_path), read(request_path)
    if base.get('schema') != 'shared-object-scale/v1':
        raise ValueError('Extend an exported shared-object-scale/v1')
    if r.get('environment_manifest'):
        manifest_path = Path(r['environment_manifest']).resolve(); manifest = read(manifest_path)
        if manifest.get('scene_group') != base['scene_group']:
            raise ValueError('The environment manifest must belong to the scale\'s scene group')
        rows = copy.deepcopy(manifest['videos'])
        for v in rows:
            for key in ('video', 'cameras', 'registration'):
                if isinstance(v.get(key), str) and not Path(v[key]).is_absolute():
                    v[key] = str(manifest_path.parent/v[key])
    else:
        rows = copy.deepcopy(r.get('videos', []))
    inherit = registered_only(r.get('registered_only', []), [v['id'] for v in rows])
    if not inherit or inherit & {v['video'] for v in base['videos']}:
        raise ValueError('Extend adds registered videos the export does not have yet')
    why = {row['video']: row['why'] for row in r['registered_only']}
    added = []
    for v in rows:
        if v['id'] in inherit:
            if isinstance(v['registration'], str):
                v['registration'] = read(v['registration'])
            if not registration_accepted(v['registration'], v['cameras']):
                raise ValueError('Register cameras to the shared environment before taking its scale: ' + v['id'])
            added.append(scale_row(v, base['shared_scale'], 'registration_only', why[v['id']]))
    out, cached = operation(output, dict(kind='extend', scale=stamp(scale_path), request=stamp(request_path)))
    if cached:
        return cached
    value = dict(base, videos=base['videos'] + added, extended=dict(base=stamp(scale_path), request=stamp(request_path)))
    write(out/'shared_scale.json', value)
    with (out/'per_video_scales.csv').open('w') as stream:
        writer = csv.writer(stream); writer.writerow(['video', 'source_to_shared_scale', 'source_mesh_scale', 'evidence'])
        writer.writerows([v['video'], v['source_to_shared_scale'], v['source_mesh_scale'], v.get('evidence', '')]
                         for v in value['videos'])
    return finish(out, shared_scale=str(out/'shared_scale.json'), added=sorted(inherit), status=value['status'])


def export(result_path, review_path, output, draft=False):
    result, request, mesh, plugin = load_result(result_path)
    if result['kind'] != 'validation':
        raise ValueError('Validate every video at fixed scale before export')
    evidence = read(review_path)
    if evidence['result'] != stamp(result_path):
        raise ValueError('Review belongs to another result')
    check(evidence['files'])
    covered = {s['id'] for s in result['samples']}
    complete = (covered == {s['id'] for s in request['samples']} and evidence['accepted']
                and result['status'] != 'needs_revision')
    if not complete and not draft:
        raise ValueError('Unresolved samples or review; repair or explicitly export a draft')
    out, cached = operation(output, dict(kind='export', result=stamp(result_path), review=stamp(review_path), draft=draft))
    if cached:
        return cached
    role = {s['video']: s['role'] for s in request['samples']}
    why = {row['video']: row['why'] for row in request.get('registered_only', [])}
    videos = [scale_row(v, result['shared_scale'], role.get(v['id'], 'registration_only'), why.get(v['id']))
              for v in request['videos']]
    value = dict(schema='shared-object-scale/v1', status='sampled_visual_acceptance' if complete else 'draft',
                 object_id=request['object_id'], scene_group=request['scene_group'], mesh=stamp(request['mesh']), scene=stamp(request['scene']),
                 shared_scale=result['shared_scale'], units=request['units'], dimensions_shared_xyz=result['dimensions_shared_xyz'],
                 equation='x_shared = a R x_source + t; source_mesh_scale = shared_scale / a', videos=videos,
                 result=stamp(result_path), review=stamp(review_path), mesh_modified=False, full_trajectories_modified=False,
                 scope=result['scope'], unresolved=evidence['unresolved'])
    write(out/'shared_scale.json', value)
    with (out/'per_video_scales.csv').open('w') as stream:
        writer = csv.writer(stream); writer.writerow(['video', 'source_to_shared_scale', 'source_mesh_scale'])
        writer.writerows([v['video'], v['source_to_shared_scale'], v['source_mesh_scale']] for v in videos)
    np.savez_compressed(out/'sample_poses.npz', ids=np.array([s['id'] for s in result['samples']]),
                        poses_shared=np.array([s['pose_shared'] for s in result['samples']]),
                        poses_source=np.array([s['pose_source'] for s in result['samples']]), shared_scale=result['shared_scale'])
    return finish(out, shared_scale=str(out/'shared_scale.json'), source_scales=str(out/'per_video_scales.csv'), status=value['status'])
