"""The sequence solver on a clip: each hand over its agent-written lines (plus PAD frames either side), written as
HandTrack v1 files for the downstream fit (`humanfit run --options '{"hand_tracks": [...]}'`) with a health record.

LINES.json: [{"span": [a, b], "hand": "left", "contact": "...", "motion": "surface", "facing": "back", "why": "..."}, ...]
(spec.py). The record (OUT/report.json) holds per hand: the front/behind decision, the carried hidden stretches (with
any conflict between a carried wrist and the body's), and per segment the contact gaps, the deepest entry, the opposition
met and the image residual. OUT/candidates/<side>@<candidate>.npz keep every finished candidate for `handseq check`; OUT
holds no other npz, so OUT itself can be given as hand_tracks."""
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import measure as MS
from . import scene as SC
from . import solver as S
from . import spec as SP

PAD = 15            # reference frames (1/30 s, units.py) solved on either side of a hand's lines
VIDEO = dict(seen_choice=1., after_close=True, carry=True, hold_still_mm=3., w_facing=1., rows_per_joint=True, keep_candidates=True, grip_seeds=9,
             spin_free_deg=12., hold_mm=6., arm_ik=True, w_reach=1., touch_share=.25, feasibility=True, feasible_first=True,
             contact_rounds=3, branches=True, forearm=True, w_template=1., template_ctrl_frames=15, template_free_steps=300,
             oppose_robust=2., w_cross=4., flesh_worst=1., w_face=.5, w_wrench=2.)
# for clips with a person: the hand seen over the object counts in the side choice; front/behind is decided on the
# finished hands; hidden stretches carry the grip seen at their ends; holds move little on the object; an agent's
# facing holds; every finger joint moves smoothly by itself; every finished candidate is kept for the checks; the hand
# turns no faster than about 12 deg a frame (360 deg/s at 30 fps) without paying for it; a hold's contact patches stay
# within about 6 mm of their place over the whole hold; the wrist's range is judged against the forearm from the body's
# shoulder to the solved wrist, and the wrist stays within the arm's reach of the shoulder; a surface contact pulls its
# nearest quarter onto the region, as the whole-body fit and its audit do; every finished candidate is judged by the
# audit's ruler (judge) and the candidates are compared within the best verdict (a failing one never wins over a
# feasible one on its image alone); the delivered hand's verdict is recorded; a required contact left off its region
# weighs more there and the hand closes on (hold_contacts), except where the wrist would go past what the audit allows
# (then the line and the arm disagree: reported, not forced); a union region is solved per alternative too and each
# solved hand is judged against the forearm seen in the image (both reported to the agent as flags); every hold is one
# grip: its template on the object plus a smooth residual on control points half a second apart (no frame of its own,
# so nothing jitters and nothing adds up), made once the hand has settled on the object unbound, a hold's frames turned
# past 60 deg on the object (a reader's flip) put back on the grip first; a named opposition grows as a Cauchy kernel
# (a squeeze the image does not allow stops pulling the hand away: the line off the image is reported, not forced).


def health(scene, solver, spec, measured):
    """Per segment, by the whole-body audit's ruler (measure.py on the exported track): each contact part's gap to its
    region (median over the frames, person mm; the patch's nearest quarter) and the worst frames' (gap_p90), the skin's
    deepest point in the object, the object in the flesh, the frames with a finger through it; and the opposition met
    (share of frames), the image residual (share of the hand's size), the readings used."""
    with torch.no_grad():
        e = solver.terms('close')
        _, uv = solver.camera(solver.posed()[4][:, S.OPENPOSE])
    res = (uv - solver.uv).norm(dim=-1).mean(-1) / torch.as_tensor(solver.ev['px'], device=uv.device, dtype=uv.dtype)
    out = []
    for seg in spec.segments:
        a, b = seg['span']
        first, last = int(scene.frames[a]), int(scene.frames[b])
        m = MS.summary(measured, first, last)
        oppose = float((e['oppose'][a:b + 1] < 1.).float().mean()) if 'oppose' in e else None
        has = solver.has[a:b + 1]
        out.append(dict(span=[first, last], gap_mm=m['gap_mm'], gap_p90=m['gap_p90'], deepest_mm=m['skin_mm'],
                        flesh_mm=m['flesh_mm'], crossing_frames=m['crossing_frames'],
                        oppose_met=None if oppose is None else round(oppose, 2),
                        image_share=round(float(res[a:b + 1][has].median()) if bool(has.any()) else -1, 3),
                        readings=int(has.sum())))
    return out


def judge(m, frames):
    """A finished hand's verdict by the whole-body audit's ruler (measure.py) and its tolerances over the given (contact)
    frames. A frame fails where a contact lies farther than deep_mm off its region, the skin is deeper than deep_mm in the
    object or the object deeper in the flesh, or a finger goes through it; it is borderline past the soft limits (the
    contact gap, penetration_mm, swallow_mm). The hand fails with failing frames in max(3, a tenth) of them, is borderline
    with any failing frame or a tenth borderline, else passes. Returns dict(verdict, frames, failing, borderline,
    conflicts: the failing runs [first, last, what])."""
    from ..audit import TOLERANCES as TOL
    k = np.isin(m['frames'], frames)
    g = m['gap_mm']
    gap = np.where(np.isfinite(g), g, -np.inf).max(1) if g.shape[1] else np.full(len(k), -np.inf)
    flesh = np.nan_to_num(m['flesh_mm'], nan=0.)
    why = dict(gap=gap > TOL['deep_mm'], skin=m['skin_mm'] > TOL['deep_mm'], flesh=flesh > TOL['deep_mm'], through=m['crossing'] > 0)
    fail = np.logical_or.reduce(list(why.values())) & k
    border = ((gap > MS.LIMITS['gap_mm']) | (m['skin_mm'] > TOL['penetration_mm']) | (flesh > TOL['swallow_mm'])) & k & ~fail
    n = int(k.sum())
    verdict = 'fail' if fail.sum() >= max(3, .1 * n) else 'border' if fail.any() or border.sum() >= .1 * n else 'pass'
    conflicts, t = [], 0
    while t < len(fail):
        if fail[t]:
            e = t
            while e + 1 < len(fail) and fail[e + 1]:
                e += 1
            what = [x for x, w in why.items() if w[t:e + 1].any()]
            conflicts.append([int(m['frames'][t]), int(m['frames'][e]), ','.join(what)])
            t = e
        t += 1
    return dict(verdict=verdict, frames=n, failing=int(fail.sum()), borderline=int(border.sum()), conflicts=conflicts[:8])


def feasibility(bench, side, scene, mesh, object_scale, device):
    """solve's `feasible` for one hand: a finished candidate exported (a scratch HandTrack) and judged over its contact
    frames by the audit's own ruler (judge)."""
    import tempfile

    def verdict(solver, spec):
        with tempfile.TemporaryDirectory() as tmp:
            path = SC.export(Path(tmp) / side, scene, solver, spec, {}, mesh, object_scale)
            result = MS.feasibility(bench, side, path, solver)
        return dict(verdict='border' if result['verdict'] == 'insufficient' else result['verdict'],
                    coverage=result.get('coverage', {}),
                    frames=len(result['frames']), failing=len(result['failed_frames']),
                    borderline=len(result['unknown_frames']), assessment=result,
                    conflicts=[c for check in result['checks'].values() for c in check['conflicts']])
    return verdict


def alternatives(region):
    """The alternatives of a region expression (',' or '|' between them, regions.points_of's union)."""
    from ..pixel_regions import alternatives as groups
    return ['&'.join(group) for group in groups(region) if all(group)]


def branch_segments(segments, limit=3):
    """The agent's lines as written, then each union region narrowed to one alternative: branch k takes every union's
    k-th alternative (its last when it has fewer), so a hold left between two faces is solved on each face in turn and
    the same choice runs through every line naming that union. Returns [(label, segments)]."""
    unions = sorted({c['region'] for seg in segments for c in seg['contacts'] if len(alternatives(c['region'])) > 1})
    out = [('as written', segments)]
    if not unions:
        return out
    for k in range(min(max(len(alternatives(u)) for u in unions), limit)):
        pick = {u: alternatives(u)[min(k, len(alternatives(u)) - 1)] for u in unions}
        narrowed = [dict(seg, contacts=[dict(c, region=pick.get(c['region'], c['region'])) for c in seg['contacts']])
                    for seg in segments]
        out.append((' + '.join(sorted(set(pick.values()))), narrowed))
    return out


def forearm_observations(bench, side, a, b, object_masks=None):
    """Independent source pixels shared by the optimizer and the post-fit check."""
    from ..keypoints import consistent_sides
    from . import forearm as FA
    file = Path(bench.sources['body_only']).parent / 'keypoints.npz'
    if not file.is_file():
        return None
    with np.load(file, allow_pickle=False) as z:
        kp, score = consistent_sides(z['keypoints'], z['scores'])
    masks = SC.object_masks(bench, a, b) if object_masks is None else object_masks
    return FA.observe(kp[a:b + 1], score[a:b + 1], bench.people[a:b + 1], masks, side)


def forearm_judge(scene, observed):
    from .forearm import evaluate
    from .mesh_review import wrist_samples
    arm, hand = scene.arm or {}, scene.hand

    def judge_arm(solver, spec):
        r = solver.result()
        res = evaluate(observed, r['p'], r['R'], scene.pose, scene.K, shoulder=arm.get('shoulder'),
                       elbow=arm.get('elbow'), upper=arm.get('upper'), lower=arm.get('lower'),
                       wrist_axes=hand.wrist_axes.cpu().numpy(), wrist_limits=hand.wrist_limits.cpu().numpy(),
                       scale_s=scene.s)
        on = spec.contact_frames(scene.T)
        status, prior = res['status'][on], res['prior_status'][on]
        return dict(frames=int(on.sum()), conflict=int((status == 'conflict').sum()), compatible=int((status == 'compatible').sum()),
                    unknown=int((status == 'unknown').sum()), prior_conflict=int((prior == 'conflict').sum()),
                    conflict_frames=scene.frames[on][status == 'conflict'].astype(int).tolist(),
                    observed_frames=scene.frames[res['status'] != 'unknown'].astype(int).tolist(),
                    path_conflict_frames=scene.frames[res['status'] == 'conflict'].astype(int).tolist(),
                    samples=wrist_samples(scene.frames, observed, res, scene.K))
    return judge_arm


def load_start(path, frames, *, side=None, object_motion=None, scale_s=None):
    """A start for the solver (solve's `start`) from an npz with frame_ids, rotation, position, rows (a candidate, a stage,
    an earlier solve of the same bench) on the scene's frames; a frame it lacks takes its nearest frame's."""
    metadata = Path(path).with_suffix('.json')
    if metadata.is_file():
        meta = json.loads(metadata.read_text())
        if meta.get('schema') == 'handseq-seed/v1':
            if not meta.get('usable_initial'):
                raise ValueError('failed workbench conversion is diagnostic, not an initializer')
            if side is not None and meta['side'] != side:
                raise ValueError('workbench seed belongs to the other hand')
            if object_motion is not None and Path(meta['object_motion']).resolve() != Path(object_motion).resolve():
                raise ValueError('workbench seed uses another object trajectory')
            if scale_s is not None and not np.isclose(meta['scale_s'], scale_s):
                raise ValueError('workbench seed uses another body scale')
    with np.load(path, allow_pickle=False) as z:
        ids, R, p, rows = z['frame_ids'], z['rotation'], z['position'], z['rows']
    k = np.abs(np.asarray(frames)[:, None] - np.asarray(ids)[None]).argmin(1)
    return dict(R=R[k], p=p[k], rows=rows[k])


def import_key(bench_dir, key_name, out_dir, first, last, fallback=None, device='cuda'):
    """Export a saved workbench hand as a native, explicitly unsolved initializer.

    A failed conversion is saved under candidates only. A fallback must pass the
    same current-key checks. Seeds carry object/scale provenance and never claim
    that a time interval has been fitted or verified from a single key.
    """
    from ..keys import open_bench
    from ..keys import read
    import hashlib
    _, bench = open_bench(bench_dir, device)
    if not 0 <= first <= last < len(bench.K):
        raise ValueError('seed interval must lie inside the bench')
    hand = bench.hand(key_name)
    state_path = Path(bench_dir) / key_name / 'state.json'
    hand.restore(read(state_path))
    previous = None
    if fallback is not None:
        start = load_start(fallback, [hand.key['frame']], side=hand.key['side'],
                           object_motion=bench.sources['object'], scale_s=bench.s)
        previous = (start['rows'][0], start['R'][0], start['p'][0])
    rows, R, p, metrics = hand.to_grip(previous)
    assessment = metrics['feasibility']
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    usable = assessment['verdict'] != 'fail'
    target = out if usable else out / 'candidates'
    target.mkdir(exist_ok=True)
    path = target / f'{hand.key["side"]}.npz'
    frames = np.arange(first, last + 1)
    array = lambda x: x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
    np.savez_compressed(path, frame_ids=frames,
                        rows=np.repeat(array(rows)[None], len(frames), axis=0),
                        rotation=np.repeat(array(R)[None], len(frames), axis=0),
                        position=np.repeat(array(p)[None], len(frames), axis=0))
    report = dict(schema='handseq-seed/v1', solved=False, usable_initial=usable, key=key_name,
                  side=hand.key['side'], frames=[first, last], scale_s=bench.s, seed=str(path),
                  object_motion=bench.sources['object'],
                  state_sha256=hashlib.sha256(state_path.read_bytes()).hexdigest(), conversion=metrics,
                  note='Constant object-frame initializer; the sequence still needs solving and checking.')
    path.with_suffix('.json').write_text(json.dumps(report, indent=1))
    (out / 'import.json').write_text(json.dumps(report, indent=1))
    return report


def turn(bench_dir, solve_dir, out_dir, side, first, last, deg, about='surface', device='cuda'):
    """A start for `solve --start` where a hand's turn on the object is wrong and its readings cannot set it (hidden,
    mirrored, a palm flat on a face where any spin fits): the solve's `side` hand turned by `deg` over frames
    first..last, about its palm's centre, round the object's outward normal under the palm (about='surface': the palm
    stays on that face) or round the camera's ray through the palm (about='camera'); + is clockwise as the camera sees
    it either way. OUT_DIR/<side>.npz is the solve's track with those frames turned (the other hand's track copied, so
    review draws both); OUT_DIR/turn.json says what was done. Look at it with review, then solve with
    --start <side>=OUT_DIR/<side>.npz --mode refine: the lines' contacts and every check apply as before."""
    import shutil
    from ..hands import PALM_POINTS
    from ..keys import open_bench
    from pytorch3d.transforms import axis_angle_to_matrix
    if about not in ('surface', 'camera'):
        raise ValueError("turn: about is 'surface' or 'camera'")
    solve_dir, out_dir = Path(solve_dir), Path(out_dir)
    if out_dir.resolve() == solve_dir.resolve():
        raise ValueError('turn: write into a new folder (the solve stays as it is)')
    out_dir.mkdir(parents=True, exist_ok=True)
    _, bench = open_bench(bench_dir, device)
    with np.load(solve_dir / f'{side}.npz', allow_pickle=False) as z:
        track = {k: np.array(z[k]) for k in z.files}
    ids = track['frame_ids']
    sel = (ids >= first) & (ids <= last)
    if not sel.any():
        raise ValueError(f'turn: the {side} track has no frame in {first}..{last}')
    f32 = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)
    with torch.no_grad():
        _, j = bench.body.hands[side].place(f32(track['rows'][sel]), f32(track['rotation'][sel]), f32(track['position'][sel]), bench.s)
    centre = j[:, S.OPENPOSE][:, PALM_POINTS].mean(1).cpu().numpy().astype(float)          # object frame
    poses = np.asarray(bench.poses, float)[ids[sel]]
    camera = -np.einsum('fji,fj->fi', poses[:, :3, :3], poses[:, :3, 3])               # the camera's centre, object frame
    ray = centre - camera
    ray /= np.linalg.norm(ray, axis=1, keepdims=True)
    if about == 'surface':                 # one axis on the object: the face under the palm where it lies closest
        points = np.asarray(bench.geo.surface(20000), float)
        from scipy.spatial import cKDTree
        gap, index = cKDTree(points).query(centre)
        k = int(np.argmin(gap))
        normal = np.asarray(bench.geo.normal(points[index[k]][None]), float)[0]
        normal /= np.linalg.norm(normal)
        normal *= 1. if normal @ np.median(ray, 0) >= 0 else -1.      # + clockwise as the camera sees it
        axis = np.broadcast_to(normal, ray.shape).copy()
        face = dict(frame=int(ids[sel][k]), palm_gap=round(float(gap[k] / bench.s * 1000), 1), unit='mm')
    else:
        axis, face = ray, None
    spin = axis_angle_to_matrix(f32(np.deg2rad(deg) * axis)).cpu().numpy().astype(float)
    R, p = track['rotation'][sel].astype(float), track['position'][sel].astype(float)
    track['rotation'][sel] = np.einsum('fij,fjk->fik', spin, R)
    track['position'][sel] = np.einsum('fij,fj->fi', spin, p - centre) + centre
    np.savez_compressed(out_dir / f'{side}.npz', **track)
    for name in (f'{side}.json',) + tuple(f'{o}.{e}' for o in ('left', 'right') if o != side for e in ('npz', 'json')):
        if (solve_dir / name).is_file():
            shutil.copy2(solve_dir / name, out_dir / name)
    record = dict(op='turn', solve=str(solve_dir), side=side, frames=[int(first), int(last)], turned=int(sel.sum()),
                  deg=float(deg), about=about, face=face, axis_spread_deg=round(float(np.degrees(np.arccos(np.clip(
                      np.einsum('fi,i->f', axis, axis.mean(0) / np.linalg.norm(axis.mean(0))), -1, 1))).max()), 1),
                  next=f'review {out_dir} --hand {side} --first {first} --last {last}; then solve --start '
                       f'{side}={out_dir / (side + ".npz")} --mode refine')
    (out_dir / 'turn.json').write_text(json.dumps(record, indent=1))
    return record


def hold_consistency(scene, solver, spec, fps):
    """Per hold line, whether one fixed palm on the object agrees with the image over time (hold_consistency.assess:
    'feasible', 'ambiguous' or 'incompatible', the last with its interval and reasons): a declared hold the image keeps
    sliding or leaving and coming back. A report for the agent (checks: hold_incompatible); the solve is not changed.
    Its own failure is recorded, never raised."""
    from .hold_consistency import assess_scene
    try:
        report, _ = assess_scene(scene, solver.result(), spec.segments, np.asarray(scene.frames, float) / fps)
    except Exception as e:                                         # noqa: BLE001  (a diagnostic, not the solve)
        return dict(error=f'{type(e).__name__}: {e}')
    events = []
    for ev in report['events']:
        a, b = ev['span_index']
        spans = [x['interval']['span_index'] for x in ev['sources'] if isinstance(x.get('interval'), dict)]
        events.append(dict(segment=int(ev['event_id']), frames=[int(scene.frames[a]), int(scene.frames[b - 1])], state=ev['state'],
                           confidence=round(float(ev['confidence']), 2), reasons=ev['reasons'] + sorted(
                               {r for x in ev['sources'] for r in x.get('reasons', [])}),
                           conflict=[[int(scene.frames[i]), int(scene.frames[j - 1])] for i, j in spans]))
    return dict(events=events)


def branch_rank(t):
    """Branches compared: unified candidate_rank (verdict tier, severe penetration/crossing frames, total failing +
    forearm-conflict frames, borderline frames, then 2D evidence_score); the agent's own lines win ties."""
    entry = t[0]
    return S.candidate_rank(entry.get('feasible'), entry['score'], entry.get('forearm', {}).get('conflict', 0))


def other_hand(side, bench_dir, lines_path, out_dir, options, object_masks, readings, starts, mode, log):
    """The solve of one hand started as a process of its own on another card of the batch, when one is free
    (batch.gpus.spare): (process, the card's hold to release, its log), or None. The two hands of a clip are separate
    problems (each reads the object, the body-only pass and its own readings, never the other hand's solution), and
    solved one after the other on one card the second waited for the first: four to eleven minutes a hand."""
    import os
    import subprocess
    from ...batch.gpus import spare
    from ...workflow.processes import module_command
    hold = spare()
    card = hold.__enter__()
    if card is None:
        hold.__exit__(None, None, None)
        return None
    extra = ['--hand', side] + (['--options', json.dumps(options)] if options else []) + (['--object-masks'] if object_masks else []) \
        + (['--readings', str(readings)] if readings else []) + ['--mode', mode] \
        + [x for k, v in (starts or {}).items() for x in ('--start', f'{k}={v}')]
    stream = open(Path(out_dir) / f'solve.{side}.log', 'w')
    process = subprocess.Popen(module_command('obj_retarget.humanfit.handseq', 'solve', bench_dir, lines_path, out_dir, *extra),
                               env={**os.environ, **card}, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
    log(side, f"solved beside the other hand, on card {card['OBJ_RETARGET_GPU_INDEX']}")
    return process, hold, stream


def solve(bench_dir, lines_path, out_dir, options=None, object_masks=False, log=print, device='cuda', readings=None,
          starts=None, mode='full', source_annotation=None, source_region_map=None, source_adjudication=None, hand=None,
          *, prepared_bench=None, check_source=True, reuse_inputs=None, reuse_only=()):
    """Every hand the lines name, solved and written to OUT_DIR (<side>.npz/.json, report.json); readings: the dense
    readings' file (default: the body-only pass's); starts: {side: npz} hands to begin from (load_start; the solver's
    `start`, with `mode` full / refine / replay). A hand whose problem an earlier solve of this bench already solved
    takes that solution (reuse.py; option `reuse: false` solves regardless). With lines for both hands and another
    card of the batch free, the second hand is solved beside the first (other_hand; option `beside: false` solves them
    in turn): the same files either way. hand: only that hand, its record in OUT_DIR/report.<hand>.json (what the
    process beside writes; no source snapshot, no report.json). Returns the report."""
    from ..clip import object_session
    from ..keys import open_bench, read
    from ...workflow.io import write
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    record_k, bench = prepared_bench or open_bench(bench_dir, device)
    from .. import units
    clip_fps = units.fps_of(bench)                          # the options are per reference frame: this clip's frames
    o = units.at_rate({**S.O, **VIDEO, **(options or {})}, clip_fps, S.TIME)   # options override the preset
    o.setdefault('rigid_wrist_realign', mode != 'replay')
    pad = units.frames(PAD, clip_fps)
    if hand is None and check_source:
        from ...contact_audit.hooks import before_solve
        before_solve(bench, lines_path, out_dir, source_annotation, source_region_map, source_adjudication)
    src = record_k['sources']
    mesh = read(object_session(src['object']) / 'session.json')['frozen']['mesh']['path']
    with np.load(src['object'], allow_pickle=False) as z:
        object_scale = float(z['scale'])
        fps = float(z['fps']) if 'fps' in z.files else clip_fps
    lines = json.loads(Path(lines_path).read_text())
    n = len(bench.K)
    report = {}
    from . import reuse
    reading_path = SC.readings_file(bench, readings)
    inputs = reuse_inputs if reuse_inputs is not None else reuse.context(bench_dir, src, reading_path, object_masks,
                                                                        device=device)
    asked = {k: v for k, v in o.items() if k not in ('reuse', 'beside')}   # how a solution is come by is not the problem
    named = [side for side in ('left', 'right') if any(l['hand'] == side for l in lines)]
    apart = None
    if hand is None and len(named) == 2 and not reuse_only and o.get('beside', True):
        apart = other_hand(named[1], bench_dir, lines_path, out_dir, options, object_masks, readings, starts, mode, log)
    for side in ('left', 'right'):
        mine = [l for l in lines if l['hand'] == side]
        if not mine or (hand is not None and side != hand) or (apart is not None and side == named[1]):
            continue
        t0 = time.time()
        progress = out_dir / f'progress.{side}.json'
        write(progress, dict(side=side, status='running', started_at=t0))
        a = max(0, min(l['span'][0] for l in mine) - pad)
        b = min(n - 1, max(l['span'][1] for l in mine) + pad)
        segments = []
        for line in mine:
            seg = SP.compile_line(line)
            seg['span'] = [seg['span'][0] - a, seg['span'][1] - a]
            segments.append(seg)
            log(side, SP.describe(dict(seg, span=line['span'])))
        # the same problem as an earlier solve of this bench (the other hand's lines changed, or only this hand's words):
        # its solution is taken, not computed again (reuse.py)
        problem = reuse.key(bench_dir, src, side, (a, b), segments, asked, start=(starts or {}).get(side), mode=mode,
                            inputs=inputs)
        taken = reuse.take(bench_dir, problem, out_dir, side, mine) if o.get('reuse', True) else None
        if taken:
            report[side] = taken
            write(out_dir / f'report.{side}.json',taken)
            write(progress,dict(side=side,status='reused',started_at=t0,finished_at=time.time(),track=taken['track'],
                                reused_from=taken['reused_from']))
            log(side, f"the same problem as in {taken['reused_from']}: its solution taken")
            continue
        if side in reuse_only:
            raise ValueError(f'The completed {side} hand is missing from the solve cache. '
                             'Retry the plan comparison to rebuild the cache within budget.')
        scene, masks, why = SC.scene_for(bench, side, a, b, name=side, readings=readings)
        SC.add_regions(scene, segments)
        if o.get('w_wrench', 0.) > 0:
            from .mechanics import build_wrench_target
            scene.wrench_target = build_wrench_target(bench, side, a, b, lines, fps, scene.device)
        objmasks = SC.object_masks(bench, a, b) if object_masks else None
        start = load_start(starts[side], scene.frames, side=side, object_motion=src['object'], scale_s=bench.s) if starts and side in starts else None
        if mode != 'full' and start is None:
            raise ValueError(f'mode {mode!r}: the {side} hand has lines but no start')
        feasible = feasibility(bench, side, scene, mesh, object_scale, device) if o.get('feasibility', True) else None
        arm = observed = None
        if o.get('forearm') or o.get('rigid_wrist_realign'):
            from .forearm import WristProjection
            observed = forearm_observations(bench, side, a, b, objmasks)
            if observed is not None:
                arm = forearm_judge(scene, observed)
                if o.get('forearm') and (observed['wrist_visible'].any() or observed['line_visible'].any()):
                    scene.wrist_projection = WristProjection(observed, scene.device)
        variants = branch_segments(segments) if o.get('branches') else [('as written', segments)]
        shared = S.problem(scene, o, masks, objmasks, fallback=start)
        tried = []
        for label, segs in variants:                       # a union region: each alternative solved, then compared
            write(progress,dict(side=side,status='running',started_at=t0,branch=label,branches=len(variants)))
            SC.add_regions(scene, segs)
            sv, sp, rec = S.solve(scene, spec=S.Spec(segs, text=json.dumps(mine)), o=o, masks=masks, objmasks=objmasks,
                                  log=lambda *x, **k: None, start=start, mode=mode, feasible=feasible, shared=shared)
            entry = dict(branch=label)
            if 'feasible' in rec:
                entry['feasible'] = {k: rec['feasible'][k] for k in ('verdict', 'failing', 'borderline', 'frames')}
            if arm is not None:
                rec['forearm'] = entry['forearm'] = arm(sv, sp)
            tried.append((entry, sv, sp, rec))
        skip = S.common_skip([t[1] for t in tried])          # one reading set for every branch's score
        for entry, sv, _, _ in tried:
            entry['score'] = round(float(S.evidence_score(sv, skip).sum()), 1)
        solver, spec, record = min(tried, key=branch_rank)[1:]
        if len(tried) > 1:
            record['branches'] = [t[0] for t in tried]
            record['branch'] = min(tried, key=branch_rank)[0]['branch']
        if start is not None:
            record['start'] = dict(path=str(starts[side]), mode=mode)
        record['opposing_hold_frames'] = sorted({int(f) for segment in spec.segments
            if segment.get('still') and segment.get('oppose')
            for f in scene.frames[segment['span'][0]:segment['span'][1] + 1]})
        if o.get('rigid_wrist_realign'):
            from .wrist_realign import realign
            before = record.get('feasible', {}).get('assessment', {})
            pose, record['rigid_wrist_realign'] = realign(scene, solver, spec, observed, assessment=before)
            if pose is not None:
                S._keep(record, 'before_wrist_realign', solver, o)
                before_arm = record.get('forearm')
                solver.output_wrist = solver.f32(pose['R']), solver.f32(pose['p'])
                with torch.no_grad():
                    solver.refresh(solver.posed()[3])
                S._keep(record, 'wrist_realign', solver, o)
                if feasible is not None:
                    after = feasible(solver, spec)
                    record['before_wrist_realign_feasibility'] = record.get('feasible')
                    old = before.get('checks', {}).get('wrist', {}).get('failed_frames', [])
                    new = after['assessment']['checks']['wrist']['failed_frames']
                    if set(new) - set(old):
                        solver.output_wrist = None
                        with torch.no_grad():
                            solver.refresh(solver.posed()[3])
                        record.get('_stages', {}).pop('wrist_realign', None)
                        record['rigid_wrist_realign'].update(status='rejected_final_wrist_range',
                            new_wrist_range_failures=sorted(set(new) - set(old)), proposal_assessment=after['assessment'])
                    else:
                        record['feasible'] = after
                        if after['verdict'] != 'fail':
                            record.pop('no_feasible', None)
                record['before_wrist_realign_forearm'] = before_arm
                record['forearm'] = arm(solver, spec)
                record['holds'] = solver.template_report()
                record['line_cost'] = solver.line_cost(spec)
        (out_dir / 'candidates').mkdir(exist_ok=True)
        for label, c in record.pop('_cands', {}).items():
            np.savez_compressed(out_dir / 'candidates' / f"{side}@{label.replace('/', '-')}.npz", frame_ids=np.asarray(scene.frames),
                                rows=c['rows'], rotation=c['R'], position=c['p'])
        stages = record.pop('_stages', {})               # keep_stages: the hand after every stage (for locating a fault)
        if stages:
            (out_dir / 'stages').mkdir(exist_ok=True)
            for name, c in stages.items():
                np.savez_compressed(out_dir / 'stages' / f'{side}@{name}.npz', frame_ids=np.asarray(scene.frames),
                                    rows=c['rows'], rotation=c['R'], position=c['p'])
        if getattr(solver, 'seed_records', None):
            from .multistart import boards
            boards(bench, side, solver.seed_records, out_dir / 'candidates')
            record['wrist_seeds'] = solver.seed_records
        record['readings'] = why
        record['hold_consistency'] = hold_consistency(scene, solver, spec, fps)
        path = SC.export(out_dir / side, scene, solver, spec, record, mesh, object_scale)
        record['health'] = health(scene, solver, spec, MS.measure(bench, side, path, device))
        SC.export(out_dir / side, scene, solver, spec, record, mesh, object_scale)          # the record with its health
        report[side] = dict(record, track=str(path), problem=problem, seconds=round(time.time() - t0, 1))
        write(out_dir / f'report.{side}.json',report[side])
        write(progress,dict(side=side,status='finished',started_at=t0,finished_at=time.time(),track=str(path),
                            seconds=report[side]['seconds']))
        if o.get('reuse', True):
            reuse.publish(bench_dir, problem, out_dir, side, report[side])
        log(side, json.dumps(dict(chosen=record.get('chosen'), carried=record.get('carried'), health=record['health'], readings=why),
                             default=float))
    if hand is not None:                                   # one hand, for the solve that asked (other_hand)
        (out_dir / f'report.{hand}.json').write_text(json.dumps(report.get(hand), indent=1, default=float))
        return report
    if apart is not None:
        process, hold, stream = apart
        code = process.wait()
        stream.close(); hold.__exit__(None, None, None)
        side = named[1]
        if code:
            raise RuntimeError(f'the {side} hand, solved beside the other, failed: see {out_dir / f"solve.{side}.log"} '
                               '(option "beside": false solves both in turn)')
        report[side] = json.loads((out_dir / f'report.{side}.json').read_text())
        report = {k: report[k] for k in ('left', 'right') if k in report}
    (out_dir / 'report.json').write_text(json.dumps(dict(bench=str(bench_dir), lines=str(lines_path), options=options or {},
                                                         starts={k: str(v) for k, v in (starts or {}).items()}, mode=mode,
                                                         readings=str(SC.readings_file(bench, readings)), hands=report),
                                                    indent=1, default=float))
    return report
