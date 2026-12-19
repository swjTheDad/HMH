"""A complete, reviewable motion candidate on a pinned object trajectory."""

from pathlib import Path

import numpy as np

from ..workflow.io import read, write
from ..workflow.validation import motion
from .contract import bound
from .session import load, result


# Spend the first pass on one layout. Preserve the lines, occlusion evidence and feasibility checks.
HAND_OPTIONS = dict(after_close=False, branches=False, grip_seeds=1, place_steps=200, replace_steps=80,
                    close_steps=320, carry_steps=120, template_free_steps=100, contact_rounds=1,
                    contact_steps=80, rigid_wrist_realign=False)
FROZEN_MOTION = ('scale', 'intrinsics', 'camera_to_world', 'frame_ids', 'fps')


def same_object_motion(first, second):
    """Source-timed exports may wrap the native poses with additional metadata."""
    if Path(first).resolve() == Path(second).resolve():
        return True
    with np.load(first, allow_pickle=False) as a, np.load(second, allow_pickle=False) as b:
        return all(name in a and name in b and np.array_equal(a[name], b[name])
                   for name in (*FROZEN_MOTION, 'poses_camera', 'poses_world'))


def working_object(root, path=None):
    """Validate a native trajectory against this exact source, mesh, camera, scale and timeline."""
    from ..humanfit.clip import object_session

    state = load(root)
    registered = result(root, 'object') if state['stages'].get('object', {}).get('status') == 'complete' else None
    if not path:
        if registered:
            return registered
        raise ValueError('Supply the working object_motion from a completed object solve')
    path = str(Path(path).resolve())
    if registered and str(Path(registered['motion']).resolve()) == path:
        return registered
    h = read(Path(root) / 'input.json')
    native = read(object_session(path) / 'session.json')['frozen']
    for name in ('video', 'mesh', 'observations', 'scene'):
        if native[name]['sha256'] != h['frozen'][name]['sha256']:
            raise ValueError(f'Working object uses another {name}')
    z = motion(path, h['frames']['frame_count'])
    with np.load(h['object_seed']['path'], allow_pickle=False) as seed:
        for name in FROZEN_MOTION:
            if not np.array_equal(z[name], seed[name]):
                raise ValueError(f'Working object changed frozen {name}')
    return dict(motion=path)


def bench_sources(root, bench):
    sources = read(Path(bench) / 'keys.json')['sources']
    if Path(sources['session']).resolve() != Path(root).resolve():
        raise ValueError('Handseq bench belongs to another video session')
    return sources


def bind_tracks(directory, hands, obj, body):
    paths = [p for hand in hands.values() for p in (hand['track'], Path(hand['track']).with_suffix('.json'))]
    write(Path(directory) / 'handseq_plan.json', dict(id='working_plan', status='working_candidate',
          object=bound(obj), body_only=bound(body), paths=[bound(path) for path in paths]))


def inputs(root, options):
    """Inputs that the operation cache must bind, including a prepared bench, draft, or fit."""
    from ..humanfit.handseq.reuse import named_files, problem_files
    from .operations import body_only_motion

    if options.get('run'):
        fit = Path(options['run'])
        summary_path = fit / 'summary.json' if (fit / 'summary.json').is_file() else fit / 'fit_checkpoint.json'
        summary = read(summary_path)
        sources = summary['clip']['sources']
        from ..humanfit.pipeline import REPAIR_FILES
        files = [summary_path, *(fit / p for p in (*REPAIR_FILES, 'audit.json', 'anchors.npz')
                                 if (fit / p).is_file())]
        if (saved := fit.parent / 'first_preview.json').is_file():
            files.extend((saved,Path(read(saved)['video']['path'])))
        files.extend(named_files(summary.get('hand_tracks', [])))
        files.extend(p.with_suffix('.json') for p in map(Path, list(files)) if p.suffix == '.npz' and p.with_suffix('.json').is_file())
        return [sources['object_motion'], *files]
    if options.get('bench'):
        bench = Path(options['bench'])
        sources = bench_sources(root, bench)
        readings = options.get('readings') or Path(sources['body_only']).parent / 'dense/prediction/anyhand_result.json'
        evidence = [p for key in ('source_annotation', 'source_region_map') if options.get(key)
                    for p in named_files(read(options[key]))]
        return [bench / 'keys.json', *problem_files(bench, sources, readings), *evidence]
    obj_motion = working_object(root, options.get('object_motion'))['motion']
    if options.get('draft') or not options.get('hand_tracks'):
        body = options.get('body_only') or body_only_motion(root) or result(root, 'baseline')['motion']
        return [obj_motion, body]
    return [obj_motion]


def _build_draft_run(root, h, out, obj, body_motion_path, options):
    """Assemble an immediate whole-clip joint draft (`human + hands + object + scene`) from saved `baseline`/`body_only`
    meshes and a working `object_motion` without waiting on or blocking on new SMPL-X optimization."""
    from shutil import copyfile
    import tempfile
    from ..contact_audit.native import final_claims
    from ..humanfit.anchors import draft_anchors
    from ..humanfit.boards import Scene
    from ..humanfit.body import load_body_or_archived
    from ..humanfit.clip import Clip
    from ..humanfit.regions import Regions

    fit = out / 'run'
    fit.mkdir(parents=True, exist_ok=True)
    copyfile(body_motion_path, fit / 'motion.npz')
    write(fit / 'keys.json', dict(keys=[]))
    with np.load(fit / 'motion.npz', allow_pickle=False) as z:
        motion_data = dict(z)
    with np.load(obj['motion'], allow_pickle=False) as oz:
        object_scale = float(oz['scale'])
    with tempfile.TemporaryDirectory(prefix='draft_preview_') as tmp:
        clip = Clip.from_session(root, obj['motion'], Path(tmp) / 'scene', need_keypoints=False)
        clip.valid = motion_data.get('human_valid', clip.valid)
        if 'shape' in motion_data:
            clip.betas = motion_data['shape'][0]
        body = load_body_or_archived(clip, motion_data)
        draft_anchors(fit / 'anchors.npz', clip, motion_data, object_scale, body)
        scene = Scene(clip, body, motion_data)
        regions = Regions(clip.object_vertices, clip.object_faces, float(motion_data['global_scale']))
        claims, claim_settings = final_claims(scene, motion_data, regions)
    findings = []
    for side in ('left', 'right'):
        deep = [c['span'][0] for c in claims if c['side'] == side and c.get('penetration_mm', 0.) > 12.]
        if len(deep) >= 3:
            findings.append(dict(id=f'draft_penetration_{side}:{deep[0]}-{deep[-1]}', tier='contact',
                                 route='inspect hand-object overlap and object face orientation on these frames'))
    audit = dict(
        status='draft_preview',
        findings=findings,
        stats=dict(
            contact_frames={s: sum(1 for c in claims if c['side'] == s and c.get('contact') is True) for s in ('left', 'right')},
            max_penetration_mm={s: round(max((c.get('penetration_mm', 0.) for c in claims if c['side'] == s), default=0.), 2)
                                for s in ('left', 'right')},
            facing_counts={s: {v: sum(1 for c in claims if c['side'] == s and c.get('facing') == v) for v in ('palm', 'back')}
                           for s in ('left', 'right')},
            occlusion_counts={s: {v: sum(1 for c in claims if c['side'] == s and c.get('occlusion_order') == v)
                                  for v in ('hand_in_front', 'object_in_front')} for s in ('left', 'right')},
            settings=claim_settings,
        ),
    )
    write(fit / 'audit.json', audit)
    summary = dict(
        mode='draft',
        clip=dict(sources=dict(session=str(Path(root).resolve()), object_motion=str(Path(obj['motion']).resolve()),
                               mesh=str(Path(h['asset']['mesh']).resolve()), parts=False)),
        object_binding=bound(obj['motion']),
        options=dict(body_only=str(Path(body_motion_path).resolve()), draft=True),
        feasibility=dict(solved=False, mode='whole_clip_draft'),
        boards=[],
        fit=dict(size=1.0),
    )
    write(fit / 'summary.json', summary)
    return fit, summary


def run(root, h, out, options):
    from ..humanfit import pipeline
    from .delivery import draw_video, render, timeline
    from .operations import body_only_motion, humanfit_summary

    video = None
    if options.get('run'):
        fit = Path(options['run']).resolve()
        finished = (fit / 'summary.json').is_file()
        report = read(fit / ('summary.json' if finished else 'fit_checkpoint.json'))
        src = report['clip']['sources']
        if Path(src['session']).resolve() != Path(root).resolve():
            raise ValueError('The fit belongs to another video session')
        obj = working_object(root, src['object_motion'])
        stages = {}
        audit = report.get('review') or {}
        if not finished or any(audit.get(k) != v for k, v in pipeline.review_stamp(fit).items()):
            from shutil import copyfile
            from .contract import verify
            source, fit = fit, out / 'run'
            fit.mkdir()
            for name in pipeline.REPAIR_FILES:
                if (source / name).is_file():
                    copyfile(source / name, fit / name)
            if (saved := source.parent / 'first_preview.json').is_file():
                receipt = read(saved)
                for ref in ('object_motion', 'motion', 'video'):
                    verify(receipt[ref])
                if receipt['motion'] != bound(source / 'motion.npz') or receipt['object_motion'] != bound(obj['motion']):
                    raise ValueError('The saved preview belongs to another fit or object')
                video = receipt['video']
            write(fit / 'summary.json', report)
            report = pipeline.reaudit(fit)
    elif options.get('draft') or (not options.get('bench') and not options.get('hand_tracks')):
        obj = working_object(root, options.get('object_motion'))
        body = options.get('body_only') or body_only_motion(root) or result(root, 'baseline')['motion']
        fit, report = _build_draft_run(root, h, out, obj, body, options)
        path = out / 'first_result.mp4'
        checked = draw_video(fit, path, timeline(h['video']['path']), layout='comparison',
                             title=options.get('title') or 'EARLY JOINT DRAFT')
        video = bound(path)
        write(out / 'first_preview.json', dict(status='working_preview', mode='draft', video=video, run=str(fit),
              object_motion=bound(obj['motion']), motion=bound(fit / 'motion.npz'), frames=checked['frames']))
        stages = dict(draft=True, body_source=str(body))
    else:
        stages = {}
        if options.get('bench'):
            from ..contact_audit.hooks import before_solve
            from ..humanfit.handseq.run import solve
            from ..humanfit.keys import open_bench

            bench = options['bench']
            src = bench_sources(root, bench)
            obj = working_object(root, src['object'])
            body = src['body_only']
            lines = options['lines']
            lines = read(lines) if isinstance(lines, str) else lines
            if not isinstance(lines, list) or not lines:
                raise ValueError('Give one nonempty list of hand lines for the working plan')
            lines_path = out / 'lines.json'
            write(lines_path, lines)
            tracks = out / 'tracks'
            prepared = open_bench(bench)
            source_check = dict(status='unassessed_working_preview')
            if options.get('source_annotation'):
                source_check = before_solve(prepared[1], lines_path, out / 'source_plan', options['source_annotation'],
                                           options.get('source_region_map'), report_only=True)
            write(out / 'source_check.json', source_check)
            hand_options = {**HAND_OPTIONS, **options.get('hand_options', {}), 'beside': False}
            hands = solve(bench, lines_path, tracks, options=hand_options, readings=options.get('readings'),
                          prepared_bench=prepared, check_source=False)
            bind_tracks(tracks, hands, obj['motion'], body)
            stages = dict(hand_tracks=str(tracks), source_check=str(out / 'source_check.json'))
        else:
            obj = working_object(root, options.get('object_motion'))
            body, tracks = options['body_only'], options['hand_tracks']
        fit = out / 'run'
        fit_options = dict(options.get('fit_options', {}), body_only=str(body), hand_tracks=str(tracks))
        if 'bench' in options:
            fit_options.setdefault('separation', False)
            fit_options.setdefault('scale', {'iterations': 150})
            fit_options.setdefault('fit', {'iterations': 240, 'place_iterations': 120})
        def save_first_video(run, summary):
            nonlocal video
            path = out / 'first_result.mp4'
            checked = draw_video(run, path, timeline(h['video']['path']), layout='comparison',
                                 title='WORKING JOINT PREVIEW', summary_path=summary)
            video = bound(path)
            write(out / 'first_preview.json', dict(status='working_preview', video=video, run=str(run),
                  object_motion=bound(obj['motion']), motion=bound(run / 'motion.npz'), frames=checked['frames']))

        report = pipeline.run(fit, root, obj['motion'], fit_options, on_fit=save_first_video)
        if report.get('object_proposal'):
            raise ValueError('Audit the proposed object in the object stage, then make a new joint preview')
    motion(fit / 'motion.npz', h['frames']['frame_count'], human=True)
    fit_result = humanfit_summary(report, fit)
    title = options.get('title') or ('EARLY JOINT DRAFT' if stages.get('draft') else 'WORKING JOINT PREVIEW')
    output = render(root, h, fit_result, out / 'media', dict(layout='comparison', title=title),
                    working_object=obj, working_video=video)
    return dict(fit_result, **stages, **output, status='working_preview', object_motion=obj['motion'],
                object_registered=bool(obj.get('definition')))


def _resolve_candidate_spec(root, spec, default_body):
    """Resolve a candidate specification (`run` dir, `manifest.json`, `media` dir, or `object_motion.npz` / object run dir)
    into `(label, human_motion_path, object_motion_path)`."""
    p = Path(spec).resolve()
    if p.is_file() and p.name == 'manifest.json':
        m = read(p)
        return p.parent.parent.name, m['motion']['path'], m['object_motion']['path']
    if p.is_dir() and (p / 'manifest.json').is_file():
        m = read(p / 'manifest.json')
        return p.parent.name, m['motion']['path'], m['object_motion']['path']
    if p.is_dir() and (p / 'media' / 'manifest.json').is_file():
        m = read(p / 'media' / 'manifest.json')
        return p.name, m['motion']['path'], m['object_motion']['path']
    if p.is_dir() and (p / 'summary.json').is_file() and (p / 'motion.npz').is_file():
        s = read(p / 'summary.json')
        return p.parent.name if p.name == 'run' else p.name, str(p / 'motion.npz'), s['clip']['sources']['object_motion']
    if p.is_dir() and (p / 'object_motion.npz').is_file():
        return p.name, default_body, str(p / 'object_motion.npz')
    if p.is_file() and p.suffix == '.npz':
        return p.parent.name, default_body, str(p)
    raise ValueError(f'Cannot resolve joint candidate {spec!r}: pass a preview/humanfit dir, manifest.json, or object_motion.npz')


def compare_inputs(root, options):
    from .operations import body_only_motion
    default_body = options.get('body_only') or body_only_motion(root) or result(root, 'baseline')['motion']
    _, ha, oa = _resolve_candidate_spec(root, options['a'], default_body)
    _, hb, ob = _resolve_candidate_spec(root, options['b'], default_body)
    return [ha, oa, hb, ob]


def compare_candidates(root, h, out, options, device='cuda'):
    """Render two joint (or object + human) candidates side-by-side in the identical source camera (`SOURCE | A | B`),
    retimed to true source PTS, with key-frame freeze boards and contact/facing/occlusion metrics."""
    import shutil
    import subprocess
    import tempfile
    import cv2
    from ..contact_audit.native import final_claims
    from ..humanfit.boards import Scene
    from ..humanfit.body import load_body_or_archived
    from ..humanfit.clip import Clip
    from ..humanfit.regions import Regions
    from ..humanfit.render import render as rasterize
    from ..humanfit.video import comparison_box, tag
    from .delivery import retime, timeline
    from .operations import body_only_motion

    default_body = options.get('body_only') or body_only_motion(root) or result(root, 'baseline')['motion']
    label_a, human_a, obj_a = _resolve_candidate_spec(root, options['a'], default_body)
    label_b, human_b, obj_b = _resolve_candidate_spec(root, options['b'], default_body)
    label_a = options.get('label_a') or f'A: {label_a}'
    label_b = options.get('label_b') or f'B: {label_b}'
    working_object(root, obj_a)
    working_object(root, obj_b)
    n = h['frames']['frame_count']
    interval = options.get('interval') or [0, n - 1]
    a0, b0 = max(0, int(interval[0])), min(n - 1, int(interval[1]))
    if a0 > b0:
        raise ValueError('Invalid comparison interval')

    tmp = Path(tempfile.mkdtemp(prefix='joint_compare_'))
    try:
        scenes, metrics = [], {}
        for tag_key, lbl, h_path, o_path in (('a', label_a, human_a, obj_a), ('b', label_b, human_b, obj_b)):
            clip = Clip.from_session(root, o_path, tmp / f'scene_{tag_key}', need_keypoints=False)
            with np.load(h_path, allow_pickle=False) as z:
                m_data = dict(z)
            clip.valid = m_data.get('human_valid', clip.valid)
            if 'shape' in m_data:
                clip.betas = m_data['shape'][0]
            body = load_body_or_archived(clip, m_data, device)
            sc = Scene(clip, body, m_data)
            regions = Regions(clip.object_vertices, clip.object_faces, float(m_data['global_scale']))
            claims, _ = final_claims(sc, m_data, regions)
            win_claims = [c for c in claims if a0 <= c['span'][0] <= b0]
            metrics[tag_key] = dict(
                label=lbl,
                human_motion=h_path,
                object_motion=o_path,
                interval=[a0, b0],
                contact_frames={s: sum(1 for c in win_claims if c['side'] == s and c.get('contact') is True) for s in ('left', 'right')},
                max_penetration_mm={s: round(max((c.get('penetration_mm', 0.) for c in win_claims if c['side'] == s), default=0.), 2)
                                    for s in ('left', 'right')},
                facing={s: {v: sum(1 for c in win_claims if c['side'] == s and c.get('facing') == v) for v in ('palm', 'back')}
                        for s in ('left', 'right')},
                occlusion_order={s: {v: sum(1 for c in win_claims if c['side'] == s and c.get('occlusion_order') == v)
                                     for v in ('hand_in_front', 'object_in_front')} for s in ('left', 'right')},
            )
            scenes.append((lbl, sc))

        box = comparison_box(scenes[0][1].clip)
        x0, y0 = box[0]; x1, y1 = box[1]
        extent = box[1] - box[0]
        zoom = min(520 / max(extent[0], 1), 480 / max(extent[1], 1))
        size = tuple(map(int, np.maximum(2, np.rint(extent * zoom) // 2 * 2)))
        colors = dict(left=(.99, .56, .21), right=(.77, .35, .90))
        sample_frames = options.get('frames')
        if not sample_frames:
            sample_frames = np.unique(np.linspace(a0, b0, min(8, b0 - a0 + 1)).round().astype(int)).tolist()
        sample_set = {int(f) for f in sample_frames if 0 <= int(f) < n}
        board_rows = []
        source_ts = timeline(h['video']['path'])
        from fractions import Fraction
        tb = float(Fraction(*source_ts['time_base']))
        pts = source_ts['pts']

        frames_jpg = tmp / 'frames'
        frames_jpg.mkdir()
        for f in range(n):
            sc0 = scenes[0][1]
            full_size = np.asarray(sc0.clip.frame_size)
            K = sc0.clip.K[f].copy()
            K[:2] *= (full_size / np.asarray(sc0.clip.size))[:, None]
            K[:2, 2] -= box[0]
            K[:2] *= (np.asarray(size) / extent)[:, None]
            src_crop = cv2.resize(sc0.frame(f)[y0:y1, x0:x1], size)
            panels = [tag(src_crop, f'SOURCE  f{f} ({(int(pts[f]) - int(pts[0])) * tb:.2f}s)')]
            for lbl, sc in scenes:
                rendered = rasterize(sc.meshes(f, floor=True, hand_colors=colors), K, np.eye(3), np.zeros(3), size, device=device)
                sc._frames.pop(f, None)
                panels.append(tag(rendered, f'{lbl}  (L orange / R violet / obj green)'[:56]))
            row_im = np.concatenate(panels, axis=1)
            cv2.imwrite(str(frames_jpg / f'{f:06d}.jpg'), row_im, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if f in sample_set:
                board_rows.append(row_im)

        raw_mp4 = tmp / 'compare.raw.mp4'
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', f'{source_ts["fps"]:.6f}', '-i', str(frames_jpg / '%06d.jpg'),
                        '-c:v', 'libx264', '-threads', '4', '-pix_fmt', 'yuv420p', '-crf', '20',
                        '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', str(raw_mp4)], check=True)
        out_mp4 = out / 'compare.mp4'
        checked = retime(raw_mp4, out_mp4, source_ts)
        board_path = out / 'compare_board.jpg'
        if board_rows:
            cv2.imwrite(str(board_path), np.concatenate(board_rows, axis=0), [cv2.IMWRITE_JPEG_QUALITY, 92])
        write(out / 'metrics.json', metrics)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return dict(
        video=bound(out_mp4),
        board=bound(board_path) if board_path.is_file() else None,
        frames_checked=checked['frames'],
        sample_frames=sorted(sample_set),
        metrics=metrics,
        next='Inspect compare.mp4 and compare_board.jpg against exported source frames; retain the semantically faithful candidate.',
    )


def recent(root):
    """Working outputs remain discoverable after the worker resumes."""
    root = Path(root)
    fully_exported = set(root.glob('operations/*/media/manifest.json'))
    first = [p for p in root.glob('operations/*/first_preview.json') if p.parent/'media'/'manifest.json' not in fully_exported]
    rows = sorted([*fully_exported,*first], key=lambda p: p.stat().st_mtime_ns, reverse=True)
    out = []
    for path in rows:
        row = read(path)
        if row.get('status') == 'working_preview':
            if path.name == 'first_preview.json':
                out.append(dict(checkpoint=str(path), video=row['video']['path'], run=row['run'], status='awaiting_mesh_audit'))
            else:
                out.append(dict(manifest=str(path), video=row['videos']['result']['path'], run=row['humanfit_run'],
                                object_motion=row['object_motion']['path'], object_registered=row['object_registered']))
            if len(out) == 3:
                break
    return out
