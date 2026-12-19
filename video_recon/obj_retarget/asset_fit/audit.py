"""Audit of a published asset from general angles, before anyone compares it with another run.
Every check is a measurement with the plan's gates; findings name the part or samples, the
numbers and the change to make. A finding that cannot be fixed in the asset (a video whose
registration disagrees with the scene, say) is listed in a limitations file with its reason
and evidence; the audit then reports it as a limitation instead of an open finding.

- coverage: parts hands or supports touch that the plan left out, and stretches of the axis no
  part covers, are measured now at the published mesh and the verify-pass poses, as rods where
  thin and chords where wide. A change the gates would make there is a finding: the plan missed
  a part whose size is wrong.
- settled: every planned part settled in the verify pass (no unsettled or blocked part), and was
  measured there: a part the videos disagree on, or without enough evidence, is kept as generated.
- evidence: every direction of an interaction part was seen side-on by some set; a direction no set
  measures keeps its generated size.
- scale (assets with a shared size): the shared_object_scale audit of the export's result
  (statics, lean, evidence, stability).
- pose/state: material-identity ambiguity and unknown motion, routed to P9 with their boards.
- alignment: absolute visible holdout IoU, independently of relative improvement.
- static_physics: complete-mesh height over finite support tops, and whether exported
  contacts are at the lowest geometry (a thin support slab's box distance is insufficient).
- outline: where the published mesh's outline leaves the image although the rest fits (outline.py): a part sized or
  placed wrong that the whole-silhouette IoU hides, routed to P9 with its board.
- size: what the one size rests on (size_basis.py): no fitted frame touches a known surface (`size-basis`: the size is
  the depth map's), the frames that touch one do not fit the image (`size-basis-image`: the size-only fallback's
  frame, a rest posed wrong), or the videos' contacts disagree with no majority (`size-no-consensus`).
- proportions: a section the fit would change but could not verify (`proportion-unverified:<section>`, with the
  factor the images asked for) keeps its generated size; the review decides with the boards.
`covered` in the report says what each check looked at, so "clean" never means "not looked at".
"""
from pathlib import Path
import json

import numpy as np

from ..object_refinement.storage import sha
from . import calibrate, normals, show
from .poses import record_sets
from .sets import mesh_of, observation_slices, tracks
from .task import load, read, write

THIN = 2.  # a stretch is measured as a rod when its section is at most THIN x the plan's thinnest rod section
# IoU < 2/3 means over a third of the visible union is unmatched (symmetric
# difference). This is a general triage threshold for P9, not a detection score
# or a publication gate, and is independent of improvement over the old fit.
MIN_HOLDOUT_IOU = 2 / 3
P9_POSE_ROUTE = ('P9 seeds_review: open the source/overlay and alternative boards; resolve identity with '
                 'landmarks -> supported solution or a calibration edit, then rebuild the asset')


def pose_findings(record):
    """Reviewable physical-state uncertainty and absolute held-out image mismatch."""
    findings = []
    pose_audit = record.get('static_pose_audit') or {}
    for group in pose_audit.get('ambiguous', []):
        boards = [p for p in record.get('boards', []) if Path(p).name == f'{group}_alternatives.jpg']
        findings.append(dict(id=f'pose-ambiguity:{group}', angle='pose', severity='high', group=group, boards=boards,
                             message='Near-equal whole-group fits place material points differently; the best branch '
                                     'was published provisionally for P9 review', route=P9_POSE_ROUTE))
    sets = record.get('sets', [])
    grouping = record.get('static_groups') or {}
    groups = read(grouping['path']).get('groups', []) if grouping.get('path') and Path(grouping['path']).is_file() else []
    sources = {s['source'] for s in sets if s.get('physical_status') == 'unknown'} | {
        g['source'] for g in groups if g['status'] == 'unknown'}
    for source in sorted(sources):
        unknown = [g for g in groups if g['source'] == source and g['status'] == 'unknown']
        samples = [s for s in sets if s['source'] == source and s.get('physical_status') == 'unknown']
        relevant = [g for g in groups if g['source'] == source and
                    (g in unknown or any(s.get('physical_interval') == g['frames'] for s in samples))]
        boards = [p for p in record.get('boards', []) if any(Path(p).name == f"{g['id']}_motion.jpg" for g in relevant)]
        findings.append(dict(id=f'motion-unknown:{source}', angle='evidence', severity='medium', source=source,
                             groups=[g['id'] for g in relevant], sets=[s['id'] for s in samples], boards=boards,
                             message='Motion evidence is insufficient; survey rests retain their independent poses '
                                     'and support constraints, without a cross-sample pose tie',
                             route='P9 seeds_review: inspect motion/coverage boards; use evidenced join/split/review '
                                   'edits if stillness can be established'))
    for sid, row in (record.get('set_agreement') or {}).items():
        iou = (row.get('calibrated') or {}).get('iou')
        if row.get('role') == 'holdout' and iou is not None and iou < MIN_HOLDOUT_IOU:
            findings.append(dict(id=f'holdout-absolute:{sid}', angle='alignment', severity='high', set=sid,
                                 iou=iou, minimum_iou=MIN_HOLDOUT_IOU,
                                 message='Held-out visible silhouette IoU is below the absolute review floor, '
                                         'regardless of improvement over initialization',
                                 boards=[p for p in record.get('boards', []) if Path(p).name.startswith('poses_')],
                                 route=P9_POSE_ROUTE))
    path = pose_audit.get('record')
    if path and Path(path).is_file():
        for group in read(path).get('groups', []):
            holdout = (group.get('splits') or {}).get('holdout') or {}
            iou = holdout.get('median_iou')
            if iou is not None and iou < MIN_HOLDOUT_IOU:
                findings.append(dict(id=f"holdout-absolute-group:{group['id']}", angle='alignment', severity='high',
                                     group=group['id'], iou=iou, minimum_iou=MIN_HOLDOUT_IOU,
                                     boards=[group['board']] if group.get('board') else [],
                                     message='The group holdout median silhouette IoU is below the absolute review floor',
                                     route=P9_POSE_ROUTE))
    return findings


def steady_span(vertices, axis, lo, hi, tolerance=.1, trim=.1):
    """The longest run of [lo, hi] (fractions along the axis) whose section extents vary by at
    most `tolerance` (largest over smallest), trimmed at both ends: a rod's measurable span."""
    from ..shape_patch.profile import table
    rows = [r for r in table(np.asarray(vertices), axis, step=.005) if lo <= r['t'] < hi]
    others = [k for k in range(3) if k != axis]
    ext = np.array([[r[f'extent_{k}'] for k in others] for r in rows])
    best = (0, 0)
    for i in range(len(rows)):
        for j in range(i + 1, len(rows) + 1):
            if np.any(ext[i:j].max(0) > (1 + tolerance) * ext[i:j].min(0)):
                break
            if j - i > best[1] - best[0]:
                best = (i, j)
    if best[1] - best[0] < 4:  # no steady stretch: the middle of the range
        return [round(lo + .2 * (hi - lo), 3), round(hi - .2 * (hi - lo), 3)]
    a, b = rows[best[0]]['t'], rows[best[1] - 1]['t'] + .005
    return [round(a + trim * (b - a), 3), round(b - trim * (b - a), 3)]


def coverage_parts(plan, vertices):
    """Audit parts: omitted parts hands or supports touch, and uncovered stretches longer than 5 %."""
    axis = plan.get('axis', 2)
    from ..shape_patch.profile import table
    rows = table(np.asarray(vertices), axis, step=.01)
    others = [k for k in range(3) if k != axis]
    width = lambda lo, hi: max((max(r[f'extent_{k}'] for k in others) for r in rows if lo <= r['t'] < hi), default=0.)
    rods = [p for p in plan['parts'] if p['measure'] == 'rod']
    thin = THIN * min((width(*p.get('span', p['range'])) for p in rods), default=.03)
    wanted = [dict(name=p['name'], range=p['range'], interaction=True, why=p.get('why', ''))
              for p in plan.get('omitted', []) if p.get('interaction')]
    covered = sorted([p['range'] for p in plan['parts']] + [p['range'] for p in plan.get('omitted', [])])
    edge = 0.
    for a, b in covered + [[1., 1.]]:
        if a - edge >= .05:
            wanted.append(dict(name=f'uncovered_{edge:.2f}_{a:.2f}', range=[round(edge, 3), round(a, 3)], interaction=False, why=''))
        edge = max(edge, b)
    parts = []
    for w in wanted:
        lo, hi = w['range']
        if width(lo, hi) <= thin:
            parts.append(dict(name=w['name'], range=w['range'], measure='rod', span=steady_span(vertices, axis, lo, hi),
                              section='fit', interaction=w['interaction'], omitted_because=w['why']))
        else:
            parts.append(dict(name=w['name'], range=w['range'], measure='chords', directions=others, anchor=[.5, .5, .5],
                              unmeasured='keep', interaction=w['interaction'], omitted_because=w['why']))
    return parts


def split_limitations(findings, limited):
    """(open findings, findings recorded as limitations with their reason); limited: {finding id: reason}."""
    if any(not str(reason).strip() for reason in limited.values()):
        raise ValueError('every limitation needs its reason and evidence')
    unknown = set(limited) - {f['id'] for f in findings}
    if unknown:
        raise ValueError('limitations name no current finding: ' + ', '.join(sorted(unknown)))
    return ([f for f in findings if f['id'] not in limited],
            [dict(f, reason=limited[f['id']]) for f in findings if f['id'] in limited])


def scene_findings(record, plan):
    """Findings of a scene fit: sections of touched parts the videos did not decide (they keep the generated
    size), sets whose poses show other faces than the video, and videos whose rests imply another size than the
    shared one (their registration or sets are off)."""
    from .scene_fit import unverified_changes
    findings = pose_findings(record)
    wanted = {w['name']: w for w in unverified_changes(record['decisions'], plan, dict(calibrate.GATES, **plan.get('gates', {})))}
    for name, w in wanted.items():
        findings.append(dict(
            id=f'proportion-unverified:{name}', angle='evidence', severity='medium', part=w['part'], verdict=w['verdict'],
            value=w['value'], range=[w['lo'], w['hi']], fits=w['fits'], reason=w['reason'],
            boards=[p for p in record.get('boards', []) if Path(p).name in ('decisions.jpg', 'shape.jpg')],
            message=(f"{name}: the fit would change it x{w['value']:.3f}" + (
                f" (x{w['lo']:.3f}-{w['hi']:.3f} over {w['fits']} fits)" if w['fits'] > 1 else ' (one fit, nothing to check it against)') +
                     f" but could not verify it ({w['verdict']}); it keeps its generated size"),
            route='P9 seeds_review: open decisions.jpg, shape.jpg and the pose boards. When the images show that section '
                  'off the way the fit says: a plan edit (that part\'s own gates, with the reason), or a shape edit '
                  'measured from structure points (asset_fit landmarks). When they do not, or the views cannot tell, '
                  'record it as a limitation with the boards'))
    for name, row in record['decisions'].items():
        part = next((x for x in plan['parts'] if x['name'] == name.split('.')[0]), {})
        if name not in wanted and part.get('interaction') and row['verdict'] in ('insufficient', 'unverified', 'unstable',
                                                                               'outside_bounds'):
            findings.append(dict(id=f'evidence:{name}', angle='evidence', severity='medium', part=part['name'],
                                 verdict=row['verdict'], reason=row['reason'],
                                 message=f"{name}: the videos did not decide it ({row['verdict']}); it keeps its generated size",
                                 route='add sets that show that side (rests, sharp frames), review their poses and run '
                                       'scene-fit again; otherwise record it as a limitation with decisions.jpg'))
    edges = record.get('mask_edges') or {}
    for video in edges.get('odd', []):
        findings.append(dict(id=f'masks:{video}', angle='evidence', severity='medium', source=video,
                             offset=edges['per_video'][video], median=edges['median'],
                             message=f"{video}: its masks' boundary lies {edges['per_video'][video]:+.2f} px from the "
                                     f"object's colour edge, the videos' median {edges['median']:+.2f} px",
                             route='open its pose boards: a mask that takes in a shadow or misses an edge is reviewed '
                                   'again in the mask stage'))
    left_out = set(record.get('misfaced') or [])
    for sid, row in (record.get('set_agreement') or {}).items():
        share = row['calibrated'].get('faces_wrong')
        if sid in left_out or (share is not None and share > normals.WRONG_POSE):
            findings.append(dict(id=f'faces:{sid}', angle='evidence', severity='medium' if sid in left_out else 'high',
                                 set=sid, share=share,
                                 message=f"{sid}: {'many' if share is None else f'{share:.0%}'} of its object pixels are "
                                         'on a wrong face (normal maps): its pose shows other faces than the video' +
                                         (', so the fit left it out' if sid in left_out else ', so it measures the wrong sections'),
                                 route='open its faces panel on poses_NN.jpg; pose it again (poses with the normal maps, '
                                       'or another choice) or drop it (pose review ok: false), then run scene-fit again'))
    for video in record['size']['disagree']:
        findings.append(dict(id=f'registration:{video}', angle='scale', severity='high', source=video,
                             message=f'{video}: the size its rests imply disagrees with the shared size; its registration '
                                     'or its rest poses are off (the object did not change for it)',
                             route='check its registration in the scene stage (reopen it for this video) and its rest poses'))
    return findings


def unsettled(record, plan):
    """Findings of the verify pass: parts it would still change or could not measure, and directions of
    interaction parts no set saw side-on. A scene fit's: scene_findings."""
    if record.get('schema') == 'asset-fit-scene-fit/v1':
        return scene_findings(record, plan)
    findings = []
    verified = (record.get('passes') or [{}])[-1].get('parts', {})
    for name, verdict in (record.get('verify') or {}).items():
        part = next((x for x in plan['parts'] if x['name'] == name), {})
        if verdict in ('change', 'outside_bounds'):
            findings.append(dict(id=f'settled:{name}', angle='settled', severity='high', part=name, verdict=verdict,
                                 message=f'{name}: the verify pass would still change it ({calibrate.VERIFY_LABELS[verdict]})',
                                 route='a further round: poses with the calibrated mesh (poses --mesh), a fresh pose review, '
                                       'calibrate; a blocked part needs its own gates in the plan, with the reason'))
        elif verdict in ('disagree', 'insufficient'):
            findings.append(dict(id=f'settled:{name}', angle='settled', severity='high' if part.get('interaction') else 'medium',
                                 part=name, verdict=verdict, reason=verified.get(name, {}).get('reason'),
                                 message=f'{name}: the verify pass did not measure it ({calibrate.VERIFY_LABELS[verdict]}); '
                                         'it keeps its generated size',
                                 route='open its boards: outlier videos whose pose or mask is off are fixed in the pose review '
                                       'and calibrated again; if no view measures it, record that as a limitation with the boards'))
        for direction, d in (verified.get(name, {}).get('directions') or {}).items():
            if part.get('interaction') and d.get('verdict') == 'insufficient':
                findings.append(dict(id=f'evidence:{name}:{direction}', angle='evidence', severity='medium', part=name,
                                     direction=int(direction), sets=d.get('sets', 0),
                                     message=f'{name} is touched (interaction), but no set sees direction {direction} of it '
                                             'side-on: its size there is the generated one',
                                     route='add frames or videos that show that side and calibrate again; otherwise record it '
                                           'as a limitation'))
    return findings


def edited_from(info, published, current):
    """True when the asset's edits (asset.json "edits": asset_fit opening records, in order) lead from the mesh the
    calibration published to the current one: each record's base is the mesh before it, its new mesh the next. The
    calibration and colours stay the evidence of the published mesh; the records are the evidence of each edit."""
    mesh = published
    for edit in info.get('edits') or []:
        path = Path(edit.get('record', ''))
        if not path.is_file():
            return False
        record = read(path)
        if record.get('base', {}).get('mesh_sha256') != mesh or not record.get('ok'):
            return False
        mesh = record.get('new', {}).get('mesh_sha256')
    return bool(info.get('edits')) and mesh == current


def covered(record, sets, physics, misfit, basis):
    """What each check looked at: a check with nothing to look at returns no finding, and the report must not read as
    if it had passed."""
    decisions = record.get('decisions') or {}
    agreement = record.get('set_agreement') or {}
    return dict(
        size=dict(verdict=basis['verdict'], source=basis['source'], basis=basis['basis']) if basis else None,
        proportions={name: dict(verdict=row['verdict'], by=row.get('by', 'video'), fits=len(row.get('fits') or []))
                     for name, row in decisions.items()},
        proportions_not_measured={k: v for k, v in (record.get('sections') or {}).items() if v != 'measured'},
        static_rests=dict(checked=sum(bool(s.get('measured')) for s in physics.get('samples', [])),
                          sets=[s.get('set') for s in physics.get('samples', [])]),
        outline=dict(sets=len(misfit.get('rows', []))),
        holdout=dict(sets=sorted(k for k, v in agreement.items() if v.get('role') == 'holdout')),
        still_sets=sum(s.get('kind') == 'static' for s in sets), moving_sets=sum(s.get('kind') != 'static' for s in sets))


def audit(asset_dir, out, scale_audit=None, workers=4, stability=True, limitations=None):
    """limitations: JSON {finding id: reason with its evidence} of findings recorded as limitations."""
    asset_dir, out = Path(asset_dir).resolve(), Path(out)
    if out.exists():
        raise ValueError(f'{out} exists; use a new folder')
    out.mkdir(parents=True)
    info = read(asset_dir / 'object' / 'asset.json')
    record = read(asset_dir / 'fit' / 'calibration.json')
    plan = record['plan_content']; axis = plan.get('axis', 2)
    gates = dict(calibrate.GATES, **plan.get('gates', {}))
    findings = unsettled(record, plan)
    # coverage: measure what the plan left out, at the published mesh and the verify-pass poses
    task = load(Path(record['task']).parent)
    sets = record_sets(record)
    mesh = mesh_of(asset_dir / 'object' / 'mesh_centered.obj')
    current = sha(asset_dir / 'object' / 'mesh_centered.obj')
    if current != record['published_sha256'] and not edited_from(info, record['published_sha256'], current):
        raise ValueError('the published mesh changed after publish (and no chain of asset edits leads to it)')
    fits = {src: dict(scale=record['scales'][src], poses={k: np.asarray(p) for k, p in poses.items()})
            for src, poses in record['poses'].items()}
    measured_sets = [s for s in sets if s.get('role', 'fit') == 'fit' and s['source'] in fits]
    extra = coverage_parts(plan, mesh.vertices)
    from . import size_basis, static_audit
    physics = static_audit.run(record, task, sets, mesh, out / 'static_physics', current)
    findings += physics['findings']
    coverage, boards = {}, list(physics['boards'])
    from . import outline
    misfit = outline.run(record, task, sets, mesh, out / 'outline')     # a part off the image while the rest fits
    findings += misfit['findings']
    boards += misfit['boards']
    # what the size rests on, judged with the misfits just measured on this very mesh
    basis = size_basis.of(record, outline={r['set']: r['share'] for r in misfit['rows']}, refresh=True)
    findings += size_basis.findings(basis, [p for p in record.get('boards', []) if Path(p).name.startswith('poses_')])
    boards += [p for f in findings for p in f.get('boards', []) if p not in boards]
    if extra:
        print('coverage: parts the plan left out', flush=True)
        trs = tracks(task, measured_sets, mesh, fits, observation_slices(task, sets))
        coverage, rod_rows = calibrate.measure(dict(plan, parts=extra), trs, axis, gates)
        for part in extra:
            result = coverage[part['name']]
            if rod_rows.get(part['name']):
                boards += show.rod_boards(out, part['name'], rod_rows[part['name']], trs, 'published mesh')
            if result['verdict'] in ('change', 'outside_bounds', 'disagree'):
                kind = 'rod' if part['measure'] == 'rod' else 'chords'
                suggestion = {k: part[k] for k in ('range', 'measure', 'span', 'section', 'directions', 'anchor', 'interaction') if k in part}
                findings.append(dict(
                    id=f'coverage:{part["name"]}', angle='coverage', severity='high' if part['interaction'] else 'medium',
                    part=part['name'], verdict=result['verdict'], reason=result['reason'], plan_entry=suggestion,
                    omitted_because=part['omitted_because'],
                    message=f"{part['name']} {part['range']} was not measured by the plan; measured now as a {kind}: {result['reason']}",
                    route=f"add it to the plan as a {kind} ({json.dumps(suggestion)}; check the span on the profile), calibrate "
                          'again into a new name and publish a new version' + (
                              '; the gates refused the change: give the part its own gates with the reason if the '
                              'boards support it' if result['verdict'] == 'outside_bounds' else '')))
    scale = None
    if info.get('shared'):
        shared = read(info['shared']['export']['path'])
        if scale_audit is None:
            from ..shared_object_scale.audit import audit as scale_run
            print('scale: shared_object_scale audit of the export', flush=True)
            scale_audit = scale_run(shared['result']['path'], out / 'scale', workers, stability)['audit']
        scale = read(scale_audit)
        if scale['result']['path'] != shared['result']['path']:
            raise ValueError('the scale audit is of another result than this asset was shared from')
        findings += [dict(f, id='scale/' + f['id']) for f in scale['findings']]
        boards += scale['boards']
    findings, recorded = split_limitations(findings, read(limitations) if limitations else {})
    report = dict(schema='asset-fit-audit/v1', asset=str(asset_dir), mesh_sha256=record['published_sha256'],
                  plan=plan, coverage={p['name']: dict(part=p, **{k: v for k, v in coverage[p['name']].items() if k in (
                      'verdict', 'reason', 'target_section_ratios', 'current_section_ratios', 'gain_interval_90', 'directions')})
                                       for p in extra} if coverage else {},
                  scale_audit=str(scale_audit) if scale_audit else None, static_physics=physics,
                  outline=dict(record=misfit['record'], median_share=misfit['median_share'], threshold=outline.MISFIT),
                  size_basis=basis, covered=covered(record, sets, physics, misfit, basis),
                  findings=findings, limitations=recorded,
                  status='findings' if findings else 'clean_with_limitations' if recorded else 'clean',
                  boards=[str(b) for b in boards])
    path = write(out / 'audit.json', json.loads(json.dumps(report, default=lambda x: np.asarray(x).tolist())))
    return dict(audit=str(path), status=report['status'], findings=[f['id'] for f in findings],
                limitations=[f['id'] for f in recorded], boards=len(boards),
                next='each finding says what to change; fix, publish a new version and audit it again' if findings else
                'ready for the trajectory stage' + (' with the recorded limitations' if recorded else ''))
