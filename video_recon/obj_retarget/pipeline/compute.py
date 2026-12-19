"""The main preparation's computing stages; the orchestrator runs each in a subprocess:

    python -B -m obj_retarget.pipeline compute BATCH STAGE --item ITEM --attempt DIR

Each calls the existing tools with what earlier stages accepted and writes DIR/outputs.json. Nothing here judges:
where a stage needs a judgment, a model stage before it made it and recorded it.
"""
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from .. import board_layout as rv
from .decisions import load, sha256
from .orchestrator import REPO, Run, read, write

SHEET_PANELS = 24  # thumbnails per whole-video sheet


def tool(*args, timeout=None):
    """Run a repository command with this python; its output is logged; the last JSON line it prints is returned."""
    command = [sys.executable, '-B', '-m', *map(str, args)]
    print('$', ' '.join(command), flush=True)
    env = dict(os.environ, PYTHONPATH=f"{REPO}{os.pathsep}{os.environ.get('PYTHONPATH', '')}")
    done = subprocess.run(command, cwd=str(REPO), env=env, capture_output=True, text=True, timeout=timeout)
    print(done.stdout[-6000:], done.stderr[-6000:], sep='\n', flush=True)
    if done.returncode:
        raise RuntimeError(f'{args[0]} {args[1]} exited with {done.returncode}')
    lines = done.stdout.strip().splitlines()
    for start in reversed([i for i, line in enumerate(lines) if line.startswith('{')]):   # the last JSON document,
        try:                                                                             # one line or indented
            return json.loads('\n'.join(lines[start:]))
        except json.JSONDecodeError:
            continue
    return {}


def sheet(video, path, panels=SHEET_PANELS):
    """Decode a video once: frame count, fps, size, black frames, and a sheet of every few frames (frame numbers on
    the panels). Returns the probe."""
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    declared = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))        # what the container says: checked against what decodes
    frames, black, size = [], [], None
    while True:
        ok, image = cap.read()
        if not ok:
            break
        size = size or list(image.shape[1::-1])
        if image.mean() < 6 and image.std() < 6:
            black.append(len(frames))
        frames.append(cv2.resize(image, (rv.PANEL, round(rv.PANEL * image.shape[0] / image.shape[1])), interpolation=cv2.INTER_AREA))
    cap.release()
    if not frames:
        return dict(video=str(video), frames=0)
    step = max(1, math.ceil(len(frames) / panels))
    picked = list(range(0, len(frames), step))
    if picked[-1] != len(frames) - 1:
        picked.append(len(frames) - 1)
    rv.grid([(frames[i], f'f{i}' + (' black' if i in black else '')) for i in picked], path,
            f'{Path(video).name}: {len(frames)} frames, every {step}', 6)
    return dict(video=str(video), frames=len(frames), declared_frames=declared, fps=fps, size=size, black=black,
                step=step, sheet=str(path), sheet_frames=picked)


def _check_runtime_readable(run, names, timeout_s=3.0):
    """Fail fast in <3s before launching heavy GPU workers if required model weights sit on an unresponsive FUSE mount."""
    from ..frontend.runtime import load_runtime
    rt_path = run.settings.get('runtime') or (REPO / 'configs' / 'workflow_runtime.json')
    rt = load_runtime(rt_path)
    need = dict(sam3=('checkpoint',), da3=('model',), human3r=('checkpoint',), moge3=('checkpoint',),
                human=('smplx_model',))
    unreadable = []
    for name in names:
        for key in need.get(name, ()):
            val = rt.get(name, {}).get(key)
            if not val:
                unreadable.append(f'{name}.{key}=<unset>')
                continue
            target = Path(val)
            probe_file = (target / 'config.json') if target.is_dir() else target
            r = subprocess.run(['timeout', '-k', '1', str(timeout_s), 'head', '-c', '64', str(probe_file)],
                               capture_output=True)
            if r.returncode != 0 or (probe_file.exists() and probe_file.is_file() and probe_file.stat().st_size > 0 and len(r.stdout) == 0):
                unreadable.append(f'{name}.{key}={probe_file} (0 bytes read within {timeout_s}s; rc={r.returncode})')
    if unreadable:
        raise FileNotFoundError('Required perception weights are unreadable: ' + '; '.join(unreadable))
    return str(rt_path)


def intake(run, item, folder):
    # the loop's own job started the Blender instance of its card only: the others are started here, so a card
    # without one is no failure (one that cannot be started is)
    from ..video_frames import stamped as make_stamped
    rt_args = ('--runtime', run.settings['runtime']) if run.settings.get('runtime') else ()
    doctor = tool('obj_retarget.batch', 'doctor', run.root, '--start-blender', *rt_args)
    write(folder / 'doctor.json', doctor)
    if doctor.get('status') != 'ready':
        raise RuntimeError('batch doctor: ' + '; '.join(map(str, doctor.get('problems', []))))
    videos = {}
    for v in run.videos():
        src = run.batch['videos'][v]['video']
        probe = sheet(src, folder / 'sheets' / f'{v}.jpg')
        if probe.get('frames', 0) > 0:
            probe['stamped'] = make_stamped(src, folder / 'stamped' / f'{v}.mp4')['video']
        videos[v] = probe
    write(folder / 'videos.json', videos)
    write(folder / 'outputs.json', dict(videos=str(folder / 'videos.json'), doctor=str(folder / 'doctor.json'),
                                        sheets={v: p['sheet'] for v, p in videos.items() if p.get('sheet')},
                                        stamped={v: p['stamped'] for v, p in videos.items() if p.get('stamped')}))


PROMPT_FREE = ('human3r', 'da3', 'moge3')        # the models that read the video alone; sam3 also reads the object's name


def models(run, item, folder):
    """The prompt-free models of every video, into the model cache (content-addressed: the video, the model, its
    settings), while the timeline and the object are being judged. perception asks for the same results with the same
    settings and finds them there: on a new video the depth model alone ran for half an hour after the object was
    named, with the cards idle before."""
    rt_path = _check_runtime_readable(run, (*PROMPT_FREE, 'human'))
    request = dict(models=list(PROMPT_FREE), fixed=[m for m in run.settings.get('fixed', []) if m in PROMPT_FREE],
                   runtime=rt_path,
                   gpu=dict(devices=[str(g) for g in run.batch['gpus']]),
                   videos=[dict(id=v, video=run.batch['videos'][v]['video']) for v in run.videos()])
    write(folder / 'request.json', request)
    result = tool('obj_retarget.batch_environment', 'precompute', folder / 'request.json', folder / 'precomputed')
    write(folder / 'outputs.json', dict(paths=result['paths'], request=str(folder / 'request.json')))


def perception(run, item, folder):
    rt_path = _check_runtime_readable(run, ('human3r', 'sam3', 'da3', 'moge3', 'human'))
    prompt = run.outputs('object')['object_prompt']
    request = dict(models=['human3r', 'sam3', 'da3', 'moge3'], fixed=run.settings.get('fixed', []),
                   runtime=rt_path,
                   gpu=dict(devices=[str(g) for g in run.batch['gpus']]),
                   videos=[dict(id=v, video=run.batch['videos'][v]['video'], moving_object_prompt=prompt) for v in run.videos()])
    write(folder / 'request.json', request)
    result = tool('obj_retarget.batch_environment', 'precompute', folder / 'request.json', folder / 'precomputed')
    write(folder / 'outputs.json', dict(paths=result['paths'], request=str(folder / 'request.json')))


def masks_apply(run, item, folder):
    """Every video's mask answer applied: keep/exclude through mask-review; reanchor by running SAM3 again for those
    videos (the other models come from the cache) and putting their new rows into the registry. Videos whose masks
    changed go back to their reviewer (outputs.json redo)."""
    from .accept import current_paths
    paths = current_paths(run)
    answers = {v: read(run.outputs('masks', v).get('answer')) for v in run.videos()}
    reviewed = [a for a in answers.values() if a.get('decision') in ('keep', 'exclude')]
    anchored = {v: a['anchors'] for v, a in answers.items() if a.get('decision') == 'reanchor'}
    if reviewed:
        write(folder / 'answers.json', reviewed)
        paths = tool('obj_retarget.batch_environment', 'mask-review', paths, folder / 'answers.json', folder / 'reviewed')['paths']
    if anchored:
        rt_path = _check_runtime_readable(run, ('sam3',))
        prompt = run.outputs('object')['object_prompt']
        request = dict(models=['human3r', 'sam3', 'da3', 'moge3'], fixed=['human3r', 'da3', 'moge3'],
                       runtime=rt_path,
                       gpu=dict(devices=[str(g) for g in run.batch['gpus']]),
                       videos=[dict(id=v, video=run.batch['videos'][v]['video'], moving_object_prompt=prompt, sam3_anchors=a)
                               for v, a in anchored.items()])
        write(folder / 'anchors_request.json', request)
        again = read(tool('obj_retarget.batch_environment', 'precompute', folder / 'anchors_request.json', folder / 'anchored')['paths'])
        state = read(paths)
        rows = {r['id']: r for r in again['videos']}
        state['videos'] = [rows.get(r['id'], r) for r in state['videos']]
        state['anchored_from'] = str(folder / 'anchored' / 'paths.json')
        paths = write(folder / 'paths.json', state)
    pending = [r['id'] for r in read(paths)['videos'] if r.get('mask_status') != 'reviewed_keep']
    write(folder / 'outputs.json', dict(paths=str(paths), redo=sorted(pending)))


def attach_scene(run, item, folder):
    """Frozen-assets P5: register ONLY the new videos' cameras onto the immutable frozen `scene.json`
    using read-only batch-0 anchors. Never fits or modifies the room geometry."""
    from ..batch_environment.frozen_attach import attach_videos_to_frozen_scene
    lock = run.frozen_lock()
    if not lock:
        raise ValueError('attach_scene requires pipeline.json frozen_assets')
    up = lock['upstream']
    new_videos = [dict(id=v, video=run.batch['videos'][v]['video']) for v in run.videos()]
    res = attach_videos_to_frozen_scene(
        frozen_scene_path=up['scene_json'],
        anchor_manifest_path=up['anchor_manifest'],
        precompute_paths=run.outputs('masks')['paths'],
        new_videos=new_videos,
        out_dir=folder / 'attach',
        expected_scene_sha256=up.get('scene_sha256'),
    )
    if not res['accepted_videos']:
        raise RuntimeError(f"Frozen scene registration failed for all videos: {res['failed_videos']}")
    write(folder / 'outputs.json', res)


def observations(run, item, folder):
    delivery, workflow = read(run.outputs('scene')['definition']), folder / 'workflow'
    active_vids = run.active_videos()
    rt_cfg = run.settings.get('runtime') or str(REPO / 'configs' / 'workflow_runtime.json')
    request = dict(precompute_paths=run.outputs('masks')['paths'], config=dict(
        interaction_mode='independent_video_v2', runtime=str(rt_cfg),
        gpu_devices=[str(g) for g in run.batch['gpus']], gpu_min_free_mb=18000, max_parallel_compute=8, moge_frame_stride=1,
        observation_depth=run.settings.get('observation_depth', 'moge3'),     # pipeline.json: 'moge3' or 'da3' (P6 depth)
        shared_environment=dict(scene=delivery['scene'], registrations=delivery['registrations']),
        videos=[dict(episode_id=v, video=run.batch['videos'][v]['video'], imports={}) for v in active_vids]))
    write(folder / 'config_request.json', request)
    tool('obj_retarget.video_task', 'prepare-config', folder / 'config_request.json', folder / 'config.json')
    tool('obj_retarget.workflow', '--root', workflow, 'create', '--config', folder / 'config.json')
    videos = read(run.outputs('intake')['videos'])
    for _ in range(3):  # prepare stops where the main preparation must act: the source overview comes from P1
        tool('obj_retarget.workflow', '--root', workflow, 'prepare')
        waiting = [v for v in active_vids if read(workflow / 'episodes' / v / 'state.json', {}).get('stages', {})
                   .get('source_overview', {}).get('status') != 'complete']
        if not waiting:
            break
        for v in waiting:
            tool('obj_retarget.workflow', '--root', workflow, 'provide', '--episode', v, '--stage', 'source_overview',
                 '--record', write(folder / 'overview' / f'{v}.json', overview(run, v, videos[v])))
    write(folder / 'outputs.json', dict(workflow=str(workflow), config=str(folder / 'config.json')))


def overview(run, video, probe):
    """The workflow's source overview of a video, from its accepted timeline (P1): what the reviewer saw (the sheet's
    frames) and what happens."""
    attempt = run.state['stages']['timeline']['items'][video]['attempts'][-1]
    records, _ = load(Path(attempt['dir']) / 'decisions')
    record = [r for r in records if r.get('point') == 'timeline'][-1]
    content = record['content']
    summary = '; '.join(f"f{s['frames'][0]}-{s['frames'][1]} {s['object']}" + (f" ({s['person']})" if s.get('person') else '')
                        for s in content['segments'])
    return dict(episode_id=video, frame_count=probe['frames'], viewed_ranges=[[f, f] for f in probe['sheet_frames']],
                target=content['object'], task_summary=summary[:900], actually_viewed=True,
                reviewer=record.get('decided_by', {}).get('agent', 'T1'), evidence=[dict(path=probe['sheet'], sha256=sha256(probe['sheet']))],
                source=dict(decision=record['id'], stage='timeline'))


def asset_edits(run):
    """(edits, decision file) of the reopen that last sent P7 back, when it carries edits; ([], None) otherwise (a
    plain reopen computes the asset again from the generated mesh)."""
    from .repair import unchanged_files
    reopened = run.state['stages'].get('asset', {}).get('reopened', [])
    path = Path(str(reopened[-1])) if reopened else None
    changed = unchanged_files(path) if path and path.is_file() else []
    if changed:                                     # what runs is what the review approved, or nothing
        raise RuntimeError('the approved edit no longer holds: ' + '; '.join(changed))
    rows = read(path, []) if path and path.is_file() else []
    edits = [e for r in (rows if isinstance(rows, list) else [rows])
             if r.get('kind') == 'reopen' and (r.get('target') or {}).get('stage') == 'asset' for e in r.get('edits') or []]
    return (edits, path) if edits else ([], None)


def previous_asset(run, item, folder):
    """outputs.json of the latest earlier P7 attempt that published an asset (None without one)."""
    for attempt in reversed(run.state['stages']['asset']['items'][item]['attempts']):
        here = Path(attempt.get('dir', ''))
        if here.resolve() != Path(folder).resolve() and (out := read(here / 'outputs.json', {})).get('asset'):
            return out
    return None


def asset_replay(run, item, folder, edits, decision):
    """P7 sent back with edits: a seeds review saw an opening the source shows and the mesh lacks, and wrote the
    request (asset_fit opening) into its reopen. The previous attempt's asset, its calibration kept, gets each edit in
    order, then its shared-size export and audit again. The review that requested an edit authorized it from the
    source; nobody has seen its board, so the next seeds review must open each board (accept.seeds_review checks it)."""
    from .repair import applied_base
    bound = applied_base(decision)              # an upstream repair names the attempt its review saw
    base = read(Path(bound) / 'outputs.json', {}) if bound else previous_asset(run, item, folder)
    if not base or not base.get('asset'):
        raise RuntimeError(f'P7 was sent back with edits ({decision}) but no earlier attempt published an asset to apply them to')
    current, applied, more = carve(folder, Path(base['asset']), edits, decision)
    boards = list(base.get('boards', [])) + more
    scene = run.outputs('scene')['scene']
    exported = tool('obj_retarget.asset_fit', 'export-scale', current, scene, folder / 'shared_scale')
    audit = tool('obj_retarget.asset_fit', 'audit', current, folder / 'audit', '--no-stability')
    # every opening the asset now has, the earlier rounds' too: each needs its board seen before the seeds are accepted
    # what the asset carries on through every version: its part plan, and the edits an earlier rebuild could not carry
    # (addressed once the review that sent this edit wrote its dropped_edits decision)
    addressed = any(r.get('point') == 'dropped_edits' for r in load(Path(decision).parent)[0])
    dropped = [dict(d, addressed_by=str(decision)) if addressed and not d.get('addressed_by') else d
               for d in base.get('dropped_edits') or []]
    write(folder / 'outputs.json', dict(asset=str(current), shared_scale=exported['shared_scale'], audit=audit['audit'],
                                        calibration=base.get('calibration'), acceptance=base.get('acceptance'),
                                        boards=boards, edits=list(base.get('edits') or []) + applied, base=base['asset'],
                                        decision=str(decision), dropped_edits=dropped,
                                        **({'plan_edit': base['plan_edit']} if base.get('plan_edit') else {})))


def carve(folder, current, edits, decision):
    """The opening edits of a reopen carved into the asset `current`, one after the other (each into the result of the
    one before): (the asset with all of them, the applied edits with their records and boards, the boards). The
    review that requested them saw the openings in the source; nobody has seen a board yet."""
    applied, boards = [], []
    for k, edit in enumerate(edits, 1):
        if edit.get('kind') != 'opening':
            raise ValueError(f"{decision}: unknown asset edit {edit.get('kind')!r} (opening)")
        out = folder / f'asset_edit_{k:02d}'
        result = tool('obj_retarget.asset_fit', 'opening', current, edit['request'], out, *opening_args(edit))
        record = Path(result['record'])
        write(record.with_name('authorization.json'), dict(
            schema='asset-opening-authorization/v1', record=str(record), record_sha256=sha256(record),
            requested_by=str(decision), visual_review=None,
            note='carved because the seeds review saw the opening in the source; nobody has looked at its board yet: '
                 'the next seeds review must open board.jpg and name it in its decision'))
        applied.append(dict(kind='opening', request=edit['request'], record=str(record), asset=result['asset'],
                            board=result['board']))
        boards.append(result['board'])
        current = out
    return current, applied, boards


def asset_fixed(run, item, folder, edits, decision):
    """P7 sent back with a reviewed shape and/or a calibration request: the asset's shape as the review saw it (the
    base asset's, or the shape edit's candidate made on exactly that base) is kept as it is, and only its one size and
    the poses are fitted again (asset_fit fixed-shape) under the request: the region it bears its weight on, the parts
    that never bear, how each still segment is held. Then colours and publication, as for a fresh asset; the openings
    the same reopen asks for after a calibration are carved into the published asset (its shape is the one their
    requests were written on: carve); then the shared-size export and the audit. The next seeds review opens the new
    boards (each edit carries one)."""
    from .repair import applied_base
    from ..asset_fit.scale_request import registration_path
    bound = applied_base(decision)                  # an upstream repair names the attempt its review saw
    base = read(Path(bound) / 'outputs.json', {}) if bound else previous_asset(run, item, folder)
    if not base or not base.get('asset'):
        raise RuntimeError(f'P7 was sent back with {[e["kind"] for e in edits]} ({decision}) but no earlier attempt published '
                           'an asset to keep the shape of')
    mesh = Path(base['asset']) / 'object' / 'mesh_centered.obj'
    shape = next((e for e in edits if e['kind'] == 'shape'), None)
    calibration = next((e for e in edits if e['kind'] == 'calibration'), None)
    if shape:
        if any(e.get('kind') == 'opening' for e in base.get('edits') or []):
            raise RuntimeError('the asset has openings: a shape edit goes on the asset before them, and each opening is then '
                               'requested again on the new shape (needs_rebase); not both in one round')
        from .decisions import shape_problems
        found = shape_problems('shape', shape)                 # at use too: the candidate and its review as approved
        if found:
            raise RuntimeError('the shape edit no longer holds: ' + '; '.join(found))
        record = read(shape['record'])
        if record.get('source_sha256') != sha256(mesh):
            raise RuntimeError(f"the shape was made on another mesh than this asset's ({mesh}): make it on that base")
        source = dict(mesh=str(mesh), sha256=sha256(mesh), patch_record=str(shape['record']))   # what its regions refer to
        mesh = Path(record['mesh'])
    if calibration and calibration.get('solution'):
        from .decisions import solution_problems
        found = solution_problems('calibration', calibration)       # at use too: the solution as the review saw it
        if found:
            raise RuntimeError('the calibration\'s solution no longer holds: ' + '; '.join(found))
    videos, manifest = read(run.outputs('intake')['videos']), read(run.outputs('scene')['manifest'])
    workflow, scene = Path(run.outputs('observations')['workflow']), run.outputs('scene')['scene']
    registration = {v['id']: registration_path(v, folder) for v in manifest['videos']}
    ids = [v for v in run.videos() if v in registration]
    task = write(folder / 'task.json', dict(
        schema='asset-fit-task/v1', object=run.outputs('object')['object_prompt'], mesh=str(mesh),
        **({'shape_source': source} if shape else {}),   # a request on the base mesh holds on this candidate
        canonical_rotation=np.eye(3).tolist(),      # the shape as it is, in the frame it has
        reference=_settings(run).get('reference') or manifest.get('reference') or ids[0],
        sources=[dict(id=v, video=videos[v]['video'], registration=registration[v],
                      observations=observations_of(workflow, v), supported=supported_frames(run, v),
                      timeline=timeline_path(run, v), **person_scale(workflow, v)) for v in ids]))
    fit = folder / 'fit'
    tool('obj_retarget.asset_fit', 'init', task, fit)
    calibrated = tool('obj_retarget.asset_fit', 'fixed-shape', fit, scene,
                      *(['--request', calibration['request']] if calibration else []),
                      *(['--solution', calibration['solution']] if calibration and calibration.get('solution') else []))
    colors = tool('obj_retarget.asset_fit', 'colors', calibrated['calibration'], fit / 'colors_v001', '--accept')
    published = folder / 'asset_v001'
    tool('obj_retarget.asset_fit', 'publish', fit, calibrated['acceptance'], published, '--shared-scale',
         '--colors', colors['acceptance'])
    current, carved, more = carve(folder, published, [e for e in edits if e.get('kind') == 'opening'], decision)
    exported = tool('obj_retarget.asset_fit', 'export-scale', current, scene, folder / 'shared_scale')
    audit = tool('obj_retarget.asset_fit', 'audit', current, folder / 'audit', '--no-stability')
    boards = read(calibrated['calibration'])['boards']
    applied = [dict(e, board=boards[-1] if boards else None)                   # its poses board: the next review opens it
               for e in edits if e.get('kind') != 'opening'] + carved
    write(folder / 'outputs.json', dict(
        asset=str(current), shared_scale=exported['shared_scale'], audit=audit['audit'],
        calibration=calibrated['calibration'], acceptance=calibrated['acceptance'], boards=boards + more,
        edits=list(base.get('edits') or []) + applied, base=base['asset'], decision=str(decision),
        dropped_edits=outstanding(run, item, folder, decision),
        **({'plan_edit': base['plan_edit']} if base.get('plan_edit') else {})))


def opening_args(edit):
    """asset_fit opening's settings of an opening edit (the body grid's step in the person's millimetres, when the
    review asks for a finer one than humanfit's default)."""
    return ['--settings', json.dumps(edit['settings'])] if edit.get('settings') else []


def person_scale(workflow, video):
    """{person_scale: the video's scene units per metre of the person} as P6 registered the body (its global scale),
    for the asset's checks in the person's millimetres; {} where the workflow has no body for the video."""
    state = read(Path(workflow) / 'episodes' / video / 'state.json', {})
    result = ((state.get('stages') or {}).get('human') or {}).get('result')
    path = read(result, {}).get('path') if result else None
    if not path or not Path(path).is_file():
        return {}
    with np.load(path, allow_pickle=False) as z:
        scale = float(z['global_scale']) if 'global_scale' in z.files else None
    return dict(person_scale=scale) if scale and np.isfinite(scale) and scale > 0 else {}


def _settings(run):
    return getattr(run, 'settings', None) or {}


def correct_args(run, plan_edit):
    """asset_fit correct's plan and settings: a seeds review that saw the parts wrong sends its plan (and a pose gate it
    justified) with its reopen; otherwise the batch's own plan, if any."""
    if plan_edit:
        return ['--plan', plan_edit['plan'], '--settings', json.dumps(plan_edit.get('settings') or {})]
    settings = _settings(run)
    return ['--plan', settings['plan']] if settings.get('plan') else []


def asset(run, item, folder):
    """P7: the generated mesh corrected from a few frames chosen automatically (asset_fit correct: its proportions and
    its one size in the shared scene), its part colours, the published asset at that size, its shared-size export
    and the audit. In frozen_assets mode, NEVER fits or modifies the canonical mesh; only computes new per-video
    source_mesh_scale records bound to the frozen asset's shared size."""
    if _settings(run).get('frozen_assets'):
        from ..asset_fit.publish import export_scale_for_registrations
        lock = run.frozen_lock()
        up = lock['upstream']
        frozen_asset = Path(up['asset_dir']).resolve()
        scene_out = run.outputs('scene')
        definition = read(scene_out['definition'])
        active_vids = run.active_videos()
        regs = {v: definition['registrations'][v] for v in active_vids if v in definition.get('registrations', {})}
        exported = export_scale_for_registrations(
            frozen_asset,
            scene_out['scene'],
            folder / 'shared_scale',
            regs,
            expected_mesh_sha256=up.get('canonical_mesh_sha256'),
        )
        # Preserve parent asset audit findings/boards so P9 seeds_review never crashes on missing `findings`
        parent_audit_cand = frozen_asset.parent / 'audit' / 'audit.json'
        if up.get('asset_audit') and Path(up['asset_audit']).is_file():
            parent_audit_cand = Path(up['asset_audit'])
        if parent_audit_cand.is_file():
            parent_audit = read(parent_audit_cand)
            audit_doc = dict(
                parent_audit,
                frozen_parent_asset=str(frozen_asset),
                mesh_sha256=exported['mesh_sha256'],
                attached_videos=sorted(regs),
            )
            audit_doc.setdefault('findings', [])
            audit_doc.setdefault('boards', [])
        else:
            audit_doc = dict(
                schema='asset-audit/v1',
                status='clean',
                findings=[],
                boards=[],
                frozen_parent_asset=str(frozen_asset),
                mesh_sha256=exported['mesh_sha256'],
                attached_videos=sorted(regs),
            )
        audit_path = write(folder / 'audit' / 'audit.json', audit_doc)
        reg_boards = list((scene_out.get('boards') or {}).values())
        write(folder / 'outputs.json', dict(
            asset=str(frozen_asset),
            shared_scale=exported['shared_scale'],
            audit=audit_path,
            calibration=str(frozen_asset / 'fit' / 'calibration.json'),
            acceptance=str(frozen_asset / 'fit' / 'review.json'),
            boards=reg_boards,
            frozen=True,
        ))
        return
    from ..asset_fit.scale_request import registration_path
    edits, decision = asset_edits(run)
    plan_edit = next((e for e in edits if e.get('kind') == 'plan'), None)
    if any(e.get('kind') in ('shape', 'calibration') for e in edits):
        return asset_fixed(run, item, folder, edits, decision)
    if edits and not plan_edit:
        return asset_replay(run, item, folder, edits, decision)
    mesh = run.outputs('mesh').get('mesh') or _settings(run).get('mesh')      # the mesh stage's (a given one, or redone)
    inherited, dropped = inherited_edits(run, item, folder, mesh)
    if edits:                                # the review's plan makes the asset: what it had is owed, never just gone
        dropped += [dict(e, why='the review sent a new part plan: ask for it again on the new asset if it still holds')
                    for e in inherited if e.get('kind') == 'opening']
        inherited = []
    dropped = outstanding(run, item, folder, decision) + dropped       # what earlier versions could not carry, still owed
    plan_edit = plan_edit or next((e for e in inherited if e.get('kind') == 'plan'), None)
    videos, manifest = read(run.outputs('intake')['videos']), read(run.outputs('scene')['manifest'])
    workflow, scene = Path(run.outputs('observations')['workflow']), run.outputs('scene')['scene']
    registration = {v['id']: registration_path(v, folder) for v in manifest['videos']}
    ids = [v for v in run.videos() if v in registration]
    task = write(folder / 'task.json', dict(
        schema='asset-fit-task/v1', object=run.outputs('object')['object_prompt'],
        mesh=mesh,
        reference=_settings(run).get('reference') or manifest.get('reference') or ids[0],
        sources=[dict(id=v, video=videos[v]['video'], registration=registration[v],
                      observations=observations_of(workflow, v), supported=supported_frames(run, v),
                      timeline=timeline_path(run, v), **person_scale(workflow, v))
                 for v in ids]))
    fit = folder / 'fit'
    tool('obj_retarget.asset_fit', 'init', task, fit)
    corrected = tool('obj_retarget.asset_fit', 'correct', fit, scene, *correct_args(run, plan_edit))
    colors = tool('obj_retarget.asset_fit', 'colors', corrected['calibration'], fit / 'colors_v001', '--accept')
    published = folder / 'asset_v001'
    tool('obj_retarget.asset_fit', 'publish', fit, corrected['acceptance'], published, '--shared-scale',
         '--colors', colors['acceptance'])
    current, applied, more = published, [], []
    for k, edit in enumerate([e for e in inherited if e.get('kind') == 'opening'], 1):   # the openings it had, again
        out = folder / f'asset_inherited_{k:02d}'
        try:
            result = tool('obj_retarget.asset_fit', 'opening', current, edit['request'], out, *opening_args(edit))
        except RuntimeError as error:                       # made on a mesh this one is not: its review must see it
            dropped.append(dict(edit, why=f'not carved again on the rebuilt asset: {error}'))
            continue
        record = Path(result['record'])
        write(record.with_name('authorization.json'), dict(
            schema='asset-opening-authorization/v1', record=str(record), record_sha256=sha256(record),
            requested_by=edit.get('record') or edit['request'], visual_review=None,
            note='carved again after an earlier stage was redone (the same request); the next seeds review must open '
                 'board.jpg and name it in its decision'))
        applied.append(dict(kind='opening', request=edit['request'], record=str(record), asset=result['asset'],
                            board=result['board'], inherited=True))
        more.append(result['board'])
        current = out
    exported = tool('obj_retarget.asset_fit', 'export-scale', current, scene, folder / 'shared_scale')
    audit = tool('obj_retarget.asset_fit', 'audit', current, folder / 'audit', '--no-stability')
    boards = read(corrected['calibration'])['boards'] + more
    write(folder / 'outputs.json', dict(asset=str(current), shared_scale=exported['shared_scale'], audit=audit['audit'],
                                        calibration=corrected['calibration'], acceptance=corrected['acceptance'],
                                        boards=boards, edits=applied, dropped_edits=dropped,
                                        **(dict(plan_edit=plan_edit, decision=str(decision)) if plan_edit else {})))


def outstanding(run, item, folder, decision):
    """The edits the previous asset could not carry (its dropped_edits), carried on: marked addressed when the review
    that sent this rebuild answered them (a dropped_edits decision next to its reopen), owed otherwise."""
    base = previous_asset(run, item, folder) or {}
    answered = bool(decision) and any(r.get('point') == 'dropped_edits' for r in load(Path(decision).parent)[0])
    return [dict(d, addressed_by=str(decision)) if answered and not d.get('addressed_by') else d
            for d in base.get('dropped_edits') or []]


def inherited_edits(run, item, folder, mesh):
    """An earlier stage was redone and P7 computes the asset again: (the edits the asset had, the ones that cannot
    carry). Its part plan and openings carry when the mesh is the one they were made on; with a redone mesh they are
    all dropped, and the seeds review must say what becomes of each (accept.seeds_review)."""
    base = previous_asset(run, item, folder)
    if not base:
        return [], []
    had = ([base['plan_edit']] if base.get('plan_edit') else []) + [e for e in base.get('edits') or [] if e.get('kind') == 'opening']
    # a shape or a calibration was fitted on that asset's poses and scene: the fresh asset is fitted anew, so they are
    # owed (the review asks again on the new asset when they still hold), never silently gone
    fixed = [dict(e, why='an earlier stage was redone and the asset computed afresh: a shape or calibration edit is not '
                         'replayed on it; ask for it again on the new asset if it still holds')
             for e in base.get('edits') or [] if e.get('kind') in ('shape', 'calibration')]
    task = read(Path(base['asset']).parent / 'task.json', {}) or read(Path(base.get('calibration', '')).parent.parent / 'task.json', {})
    if had and task.get('mesh') and Path(task['mesh']).resolve() != Path(mesh).resolve():
        return [], [dict(e, why='the mesh was redone since this edit') for e in had] + fixed
    return had, fixed


def supported_frames(run, video):
    """[a, b] frame ranges where the accepted timeline (P1) has the object on a surface: resting, or touched while it
    touches one (never held up). The asset's rests may be touched there (asset_fit survey.static_sets)."""
    attempt = run.state['stages']['timeline']['items'][video]['attempts'][-1]
    records, _ = load(Path(attempt['dir']) / 'decisions')
    record = [r for r in records if r.get('point') == 'timeline'][-1]
    return [[int(f) for f in s['frames']] for s in record['content']['segments'] if s.get('object') in ('rest', 'contact')]


def timeline_path(run, video):
    """The accepted P1 states as evidence, before projecting them to a support-only flag."""
    attempt = run.state['stages']['timeline']['items'][video]['attempts'][-1]
    root = Path(attempt['dir']) / 'decisions'
    paths = []
    for path in sorted(root.glob('*.json')):
        value = read(path)
        if any(r.get('point') == 'timeline' for r in (value if isinstance(value, list) else [value])):
            paths.append(path)
    if not paths:
        raise ValueError('expected an accepted timeline decision')
    return str(paths[-1].resolve())


def observations_of(workflow, video):
    """The observations P6 built for a video, as its workflow recorded them (MoGe's depth on the scene, or DA3's with
    the workflow config's observation_depth da3)."""
    state = read(Path(workflow) / 'episodes' / video / 'state.json')
    return read(state['stages']['observations']['result'])['path']


def seeds_kinematics_override(run):
    """Latest reopen decision targeting `seeds` carrying `kinematics_override` (None if absent)."""
    entry = run.state['stages'].get('seeds', {})
    for reason in reversed(entry.get('reopened') or []):
        if not Path(reason).is_file():
            continue
        rows = read(reason, [])
        for r in (rows if isinstance(rows, list) else [rows]):
            if r.get('kind') == 'reopen' and (r.get('target') or {}).get('stage') == 'seeds':
                ov = r.get('kinematics_override') or (r.get('content') or {}).get('kinematics_override')
                if isinstance(ov, dict) and ov:
                    return ov
    return None


def seeds(run, item, folder):
    workflow, scale = run.outputs('observations')['workflow'], run.outputs('asset')
    active_vids = run.active_videos()
    tool('obj_retarget.workflow', '--root', workflow, 'set-scale', '--scale', scale['shared_scale'])
    tool('obj_retarget.workflow', '--root', workflow, 'prepare')
    tool('obj_retarget.batch', 'collect', run.root, '--workflow', workflow, '--asset', scale['asset'])
    depth_args = ['--videos', ','.join(active_vids)] if active_vids != run.videos() else []
    depth = tool('obj_retarget.batch', 'depth', run.root, *depth_args)
    failed_seeds = depth.get('failed') or {}
    if failed_seeds and not _settings(run).get('frozen_assets'):
        raise RuntimeError('MoGe depth and seeds failed for ' + ', '.join(f'{v} ({e})' for v, e in failed_seeds.items()))
    batch = read(run.root / 'batch.json')
    handoffs = {}
    for v in active_vids:
        if v in failed_seeds:
            continue
        h_path = batch['videos'][v].get('handoff')
        if not h_path or not Path(h_path).is_file():
            failed_seeds[v] = 'missing handoff after depth'
            continue
        h_doc = read(h_path)
        if h_doc.get('observations', {}).get('depth', {}).get('source') != 'moge3':
            failed_seeds[v] = 'handoff depth source is not moge3'
            continue
        if not (Path(h_path).parent / 'seed_board' / 'board.jpg').is_file():
            failed_seeds[v] = 'missing seed_board/board.jpg'
            continue
        handoffs[v] = h_path
    if not handoffs:
        raise RuntimeError(f"MoGe depth and seeds failed for all videos: {failed_seeds}")

    # Automatic single-rigid-body kinematic DOF discovery (free vs 1-DoF hinge vs 1-DoF slide)
    # guided by P1 visual kinematics_hint (and any T2 seeds_review override). Projects & recovers
    # 1-DoF seeds across all videos before seeds_review inspects boards.
    obj_out = run.outputs('object') or {}
    kin_hint = obj_out.get('kinematics_hint')
    kin_override = seeds_kinematics_override(run)
    scene_path = run.outputs('scene')['scene']
    from ..kinematics import discover_and_apply_batch_kinematics
    kin_res = discover_and_apply_batch_kinematics(
        run.root,
        handoffs,
        scale['asset'],
        scale['shared_scale'],
        scene_path,
        folder / 'kinematics',
        hint=kin_hint,
        override=kin_override,
    )

    boards = [str(Path(h).parent / 'seed_board' / 'board.jpg') for h in handoffs.values()]
    alike = [str(b) for h in handoffs.values() if (b := Path(h).parent / 'fp_sam' / 'alike_turns.jpg').is_file()]
    from .accept import tracking
    write(folder / 'outputs.json', dict(handoffs=handoffs, accepted_videos=sorted(handoffs),
                                        seed_boards=boards, alike_boards=alike,
                                        failed_seeds=failed_seeds,
                                        kinematics=kin_res['kinematics'],
                                        kinematics_board=kin_res['board'],
                                        kinematics_dof_type=kin_res['dof_type'],
                                        kinematics_source=kin_res['source'],
                                        seed_recovery=kin_res.get('seed_recovery') or {},
                                        tracking={v: tracking(read(h)) for v, h in handoffs.items()},
                                        board=side_by_side(boards, folder / 'seeds.jpg')))


def side_by_side(boards, path, width=600, per_row=4):
    """Every video's seed board, small, on one sheet: for the errors many videos share."""
    panels = []
    for board in boards:
        image = cv2.imread(board)
        if image is not None:
            panels.append((cv2.resize(image, (width, round(width * image.shape[0] / image.shape[1])), interpolation=cv2.INTER_AREA),
                           Path(board).parent.parent.name))
    h = max(p.shape[0] for p, _ in panels)
    panels = [(np.pad(p, ((0, h - p.shape[0]), (0, 0), (0, 0)), constant_values=255), label) for p, label in panels]
    return rv.grid(panels, path, 'seed boards of every video (source | overlay | mesh at a few frames)', per_row)


def delivery(run, item, folder):
    active_vids = run.active_videos()
    p_args = ['--videos', ','.join(active_vids)] if active_vids != run.videos() else []
    tool('obj_retarget.batch', 'prompts', run.root, *p_args)
    write(folder / 'outputs.json', dict(launch=str(run.root / 'prompts' / 'LAUNCH.md'), report=report(run)))


def report(run):
    """BATCH/pipeline/report.md: every stage, its attempts and time, its summary and its decisions."""
    lines = [f'# 主准备报告：{run.root.name}', '']
    for sid in run.order:
        stage, entry = run.stages[sid], run.state['stages'].get(sid, {})
        lines += [f'## {stage.title}（{sid}）', '']
        for item, record in entry.get('items', {}).items():
            attempts = record['attempts']
            if not attempts:
                continue
            last = attempts[-1]
            minutes = (last.get('finished', time.time()) - attempts[0]['started']) / 60
            lines.append(f"- {item}：{record['status']}，{len(attempts)} 次尝试，{minutes:.0f} 分钟")
            summary = read(Path(last['dir']) / 'summary.json')
            if summary:
                lines.append('  - 摘要：' + json.dumps(summary, ensure_ascii=False)[:1200])
            records, _ = load(Path(last['dir']) / 'decisions')
            for r in records:
                verdict = r.get('choice', r.get('verdict', ''))
                lines.append(f"  - 决策 {r['id']}（{r['kind']}）：{verdict} — {str(r.get('reason', ''))[:300]}")
        lines.append('')
    if run.state.get('warnings'):
        lines += ['## 提醒', ''] + [f'- {w}' for w in run.state['warnings']]
    path = run.folder / 'report.md'
    path.write_text('\n'.join(lines) + '\n')
    return str(path)


STEPS = dict(intake=intake, models=models, perception=perception, masks_apply=masks_apply, attach_scene=attach_scene,
             observations=observations, asset=asset, seeds=seeds, delivery=delivery)


def main(batch, step, item, attempt):
    folder = Path(attempt)
    write(folder / 'worker.json', dict(pid=os.getpid(), at=time.time()))   # before anything: a loop that stopped finds it
    code = 1
    try:
        STEPS[step](Run(batch), item, folder)
        code = 0
    finally:
        write(folder / 'exit.json', dict(code=code, at=time.time()))
    return code
