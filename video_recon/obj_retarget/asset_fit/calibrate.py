"""Calibrate the canonical mesh's parts on the reviewed set poses: measure, gate, edit, re-pose,
until no part changes by min_change. No trajectory is read.

Plan (schema asset-fit-plan/v1):
  {"axis": 2,
   "parts": [{"name": "handle", "range": [A, B], "measure": "rod", "span": [A2, B2], "section": "fit",
              "interaction": true},
             {"name": "blade", "range": [C, D], "measure": "chords", "directions": [0, 1],
              "anchor": [.5, .5, 0], "unmeasured": "keep", "interaction": true}],
   "gates": {"min_sources": 3, "min_sets": 4, "max_spread": .1, "min_change": .03,
             "interaction_min_change": .02, "bounds": [.7, 1.3]}}
A part may carry its own "gates" (overriding the plan's) and should then say why.

Each set is one view, so evidence is aggregated per set, then per video. A rod's section
is the ellipse whose width over the viewing angle around the rod fits the sets
("section": "fit"; an axis never seen side-on keeps the mesh's aspect) or one diameter
("round"); every video's median residual against that model must agree within
max_spread for all but a third of the videos, and those outliers are left out of the
section (it is fit again without them). A chord part takes the median over
videos of the per-video observed/mesh chord ratio along each listed direction, with the
same agreement test. A part changes only with at least min_sets sets from min_sources
videos, a change of at least min_change (interaction parts: interaction_min_change, since
hands meet them), inside bounds, and significant: the 5-95 % interval over videos
resampled with replacement must exclude no change. Edits come from the reviewed poses
only; a verify pass re-poses with the edited mesh and measures again without editing.
"""
from pathlib import Path

import numpy as np
import trimesh

from ..object_refinement.storage import sha
from ..shape_patch import chords, deform, rods
from ..shape_patch.plan import gate
from . import show
from .poses import accepted
from .sets import agreement, agreement_at, fit_sets, mesh_of, observation_slices, tracks
from .task import load, read, template, write

GATES = dict(min_sources=3, min_sets=4, max_spread=.1, min_change=.03, interaction_min_change=.02, bounds=(.7, 1.3))
# Verdicts of a part that does not change, most pressing first: a change the gates refused,
# conflicting videos, an unproven change, a change too small to make, too little evidence.
PRESSING =('outside_bounds', 'disagree', 'not_significant', 'below_min_change', 'insufficient')
VERIFY_LABELS = dict(change='UNSETTLED, would change', outside_bounds='BLOCKED, change outside bounds',
                     disagree='videos disagree', not_significant='settled (not significant)',
                     below_min_change='settled', insufficient='not enough evidence')


def half_angle_mean(degrees):
    """Mean of angles defined modulo 180 degrees."""
    a = np.radians(2 * np.asarray(degrees, float))
    return float(np.degrees(np.arctan2(np.sin(a).mean(), np.cos(a).mean())) / 2 % 180)


def ellipse_width(diameters, phi_deg):
    phi = np.radians(phi_deg)
    return float(np.sqrt((diameters[0] * np.cos(phi)) ** 2 + (diameters[1] * np.sin(phi)) ** 2))


def residuals(points, model, gates):
    """Per-video median residual (measured / model) and the shared gate on it: (ok, verdict, reason, per_source)."""
    per_source = {}
    for p in points:
        per_source.setdefault(p['source'], []).append(p['d'] / model(p['phi']))
    per_source = {s: dict(samples=len(v), value=float(np.median(v))) for s, v in per_source.items()}
    _, reason, verdict = gate(per_source, 1., dict(gates, min_samples=1, min_change=0.), allow_shape=True)
    return verdict not in ('disagree', 'insufficient'), verdict, reason, per_source


def interval(by_source, estimate, n=400, seed=0):
    """5-95 % interval of estimate(list of per-video items) over videos resampled with replacement."""
    rng, keys = np.random.default_rng(seed), list(by_source)
    values = [estimate([by_source[keys[j]] for j in rng.integers(len(keys), size=len(keys))]) for _ in range(n)]
    return np.percentile(np.asarray(values, float), [5, 95], axis=0)


def section(points, part, current):
    """Adopted rod section (diameter / length per other axis) from per-set points, and how."""
    fit = rods.fit_section([(p['phi'], p['d']) for p in points]) if part.get('section', 'fit') == 'fit' else None
    if fit and all(fit['observed']):
        return fit['diameters'], 'elliptic fit over the viewing angle', fit
    if part.get('section') == 'round':
        d = float(np.median([p['d'] for p in points]))
        return [d, d], 'round section', fit
    g = float(np.median([p['mesh_ratio'] for p in points]))  # the mesh's own aspect, one gain
    how = 'mesh aspect kept' + (f" (axis {['first', 'second'][fit['observed'].index(False)]} never seen side-on)"
                                if fit and any(fit['observed']) else '')
    return [c * g for c in current], how, fit


def measure_rod(part, trs, axis, gates, min_change):
    span = part.get('span', part['range'])
    current = rods.Rod(trs[0].vertices, axis, span).section_ratios()
    points, rows_all = [], []
    for track in trs:
        by_set = {}
        for r in rods.samples(track, rods.Rod(track.vertices, axis, span)):
            r['set'], r['session'] = track.set_of[r['index']], track.session
            by_set.setdefault(r['set'], []).append(r)
            rows_all.append(r)
        for sid, rs in by_set.items():
            points.append(dict(set=sid, source=track.session, samples=len(rs),
                               phi=round(half_angle_mean([r['phi_deg'] for r in rs]), 2),
                               d=float(np.median([r['diameter_ratio'] for r in rs])),
                               mesh_ratio=float(np.median([r['ratio'] for r in rs]))))
    result = dict(kind='rod', span=span, current_section_ratios=current, sets=points)

    def decided(verdict, note, op=None):
        result['verdict'] = verdict
        return result, op, rows_all, note
    sources = {p['source'] for p in points}
    if len(points) < gates['min_sets'] or len(sources) < min(gates['min_sources'], len(trs)):
        return decided('insufficient', f"{len(points)} sets from {len(sources)} videos measured "
                                       f"(need {gates['min_sets']} sets, {gates['min_sources']} videos)")
    target, how, fit = section(points, part, current)
    ok, verdict, reason, per_source = residuals(points, lambda phi: ellipse_width(target, phi), gates)
    # Up to a third of the videos may disagree (outliers), but they must not shape the section:
    # fit it again without them and judge every video against that.
    median = float(np.median([r['value'] for r in per_source.values()]))
    outliers = sorted(s for s, r in per_source.items() if abs(r['value'] / median - 1) > gates['max_spread']) if ok else []
    if outliers:
        points = [p for p in points if p['source'] not in outliers]
        sources -= set(outliers)
        if len(points) < gates['min_sets'] or len(sources) < min(gates['min_sources'], len(trs)):
            return decided('insufficient', f"{len(points)} sets from {len(sources)} videos left without the outliers "
                                           f"{', '.join(outliers)} (need {gates['min_sets']} sets, {gates['min_sources']} videos)")
        target, how, fit = section(points, part, current)
        ok, verdict, reason, per_source = residuals(result['sets'], lambda phi: ellipse_width(target, phi), gates)
    result.update(section_fit=fit, target_section_ratios=[float(x) for x in target], residual_per_source=per_source,
                  outliers_left_out=outliers)
    gains = np.array(target) / np.array(current)
    by_source = {s: [p for p in points if p['source'] == s] for s in sources}
    lo, hi = interval(by_source, lambda pick: np.array(section(sum(pick, []), part, current)[0]) / current)
    result['gain_interval_90'] = [lo.tolist(), hi.tolist()]
    note = (f"{how}; section x{np.round(gains, 3).tolist()} (90 % over videos {np.round(lo, 3).tolist()}-"
            f"{np.round(hi, 3).tolist()}); residuals: {reason}"
            + (f"; left out of the section: {', '.join(outliers)}" if outliers else ''))
    if not ok:
        return decided(verdict, note)
    if np.all(np.abs(gains - 1) < min_change):
        return decided('below_min_change', 'below min_change: ' + note)
    if np.all((lo <= 1) & (hi >= 1)):
        return decided('not_significant', 'not significant: ' + note)
    if np.any(gains < gates['bounds'][0]) or np.any(gains > gates['bounds'][1]):
        return decided('outside_bounds', 'outside bounds: ' + note)
    op = dict(op='radial', axis=axis, range=part['range'], section_ratios=[float(x) for x in target], reference=span,
              max_radius=part.get('max_radius', 1.6), blend=part.get('blend', .01))
    return decided('change', note, op)


def measure_chords(part, trs, axis, gates, min_change):
    result, factors, measured, reasons = dict(kind='chords', directions={}), [1., 1., 1.], [], []
    for d in part['directions']:
        per_source, n_sets = {}, 0
        for track in trs:  # every video counts towards min_sources, measured or not
            by_set = {}
            for r in chords.samples(track, axis, part['range'], d):
                by_set.setdefault(track.set_of[r['index']], []).append(r['ratio'])
            values = [float(np.median(v)) for v in by_set.values()]
            n_sets += len(values)
            per_source[track.session] = dict(samples=len(values), value=float(np.median(values)) if values else None)
        entry = result['directions'][str(d)] = dict(per_source=per_source, sets=n_sets)
        if n_sets < gates['min_sets']:
            reasons.append(f'direction {d}: only {n_sets} sets see it side-on')
            entry['verdict'] = 'insufficient'
            continue
        value, reason, verdict = gate(per_source, 1., dict(gates, min_samples=1, min_change=min_change))
        if value is not None:
            lo, hi = interval({s: v['value'] for s, v in per_source.items() if v['value'] is not None}, np.median)
            entry['interval_90'] = [float(lo), float(hi)]
            reason += f', 90 % over videos {lo:.3f}-{hi:.3f}'
            if lo <= 1 <= hi:
                value, reason, verdict = None, 'not significant: ' + reason, 'not_significant'
        entry['verdict'] = verdict
        reasons.append(f'direction {d}: {reason}')
        if value is not None:
            factors[d] = value
            measured.append(d)
    if not measured:
        # The part's verdict is its most pressing direction's: a refused change before missing evidence.
        verdicts = [e['verdict'] for e in result['directions'].values()]
        result['verdict'] = next((v for v in PRESSING if v in verdicts), 'insufficient')
        return result, None, '; '.join(reasons)
    if part.get('unmeasured', 'keep') == 'uniform':
        mean = float(np.exp(np.mean(np.log([factors[d] for d in measured]))))
        factors = [factors[d] if d in measured else mean for d in range(3)]
    op = dict(op='scale', axis=axis, range=part['range'], factors=[float(f) for f in factors],
              anchor=part.get('anchor', [.5, .5, .5]), blend=part.get('blend', .006))
    result['verdict'] = 'change'
    return result, op, '; '.join(reasons)


def check_plan(plan):
    names = [p['name'] for p in plan['parts']]
    if len(set(names)) != len(names):
        raise ValueError('part names must be unique')
    for p in plan['parts']:
        if p['measure'] not in ('rod', 'chords'):
            raise ValueError(f"{p['name']}: measure must be rod or chords")
        if not 0 <= p['range'][0] < p['range'][1] <= 1:
            raise ValueError(f"{p['name']}: range must be fractions 0 <= lo < hi <= 1")
        if p['measure'] == 'chords' and plan.get('axis', 2) in p['directions']:
            raise ValueError(f"{p['name']}: chords measure across the axis, not along it")


def measure(plan, trs, axis, gates):
    """One measuring pass over every part: {name: result with op and reason}, rod rows by part."""
    parts, rod_rows = {}, {}
    for part in plan['parts']:
        pg = dict(gates, **part.get('gates', {}))  # a part may override gates, with its reason in the plan
        min_change = pg['interaction_min_change'] if part.get('interaction') else pg['min_change']
        if part['measure'] == 'rod':
            result, op, rows, reason = measure_rod(part, trs, axis, pg, min_change)
            rod_rows[part['name']] = rows
        else:
            result, op, reason = measure_chords(part, trs, axis, pg, min_change)
        parts[part['name']] = dict(result, op=op, reason=reason, interaction=bool(part.get('interaction')))
        print(f"  {part['name']}: {'EDIT' if op else 'keep'} - {reason}", flush=True)
    return parts, rod_rows


def calibrate(out, poses_review, plan_path, name='calibration_v001', from_generated=False):
    """Edit from the reviewed poses, then verify: re-pose with the edited mesh and measure again.

    Only the first pass edits. Re-posing moves every video's measurements together a little,
    so chasing the second pass drifts; a part it would still change is reported unsettled,
    and a further round goes through a fresh pose review (poses --mesh).

    The edits apply to the mesh the poses were fit with, or (from_generated) to the generated
    mesh: poses are rigid transforms in the same canonical frame, so the best reviewed poses
    of a later round can calibrate the generated mesh in one pass, without carrying what an
    earlier round inferred from worse poses (an axis it only seemed to see, for example).
    """
    out = Path(out)
    task, plan = load(out), read(plan_path)
    check_plan(plan)
    target = out / name
    if target.exists():
        raise ValueError(f'{target} exists; use a new name')
    target.mkdir(parents=True)
    axis, gates = plan.get('axis', 2), dict(GATES, **plan.get('gates', {}))
    sets, fits, pose_record = accepted(poses_review)
    start = pose_record['mesh']  # the generated mesh, or an earlier calibration's mesh (next round)
    if pose_record['mesh_sha256'] != sha(start):
        raise ValueError(f'{start} changed after the poses were fit')
    earlier, start_record, poses_mesh = [], None, start
    if start != task['canonical_mesh']:
        start_record = str(Path(start).parent / 'calibration.json')
        previous = read(start_record)
        if previous['mesh_sha256'] != pose_record['mesh_sha256'] or previous['canonical_sha256'] != sha(task['canonical_mesh']):
            raise ValueError('the poses mesh is not a calibration of this task')
        earlier = previous['ops_from_generated']
        if from_generated:
            start, start_record, earlier = task['canonical_mesh'], None, []
    measured_sets = [s for s in sets if s.get('role', 'fit') == 'fit']
    generated, mesh0 = mesh_of(task['canonical_mesh']), mesh_of(start)
    slices = observation_slices(task, sets)
    baseline = agreement_at(task, sets, mesh0, fits, slices)  # the start mesh at the reviewed poses
    print('edit pass: reviewed poses', flush=True)
    parts, _ = measure(plan, tracks(task, measured_sets, mesh0, fits, slices), axis, gates)
    ops_all = [p['op'] for p in parts.values() if p['op']]
    vertices, reports = deform.apply(np.asarray(mesh0.vertices), ops_all)
    mesh = trimesh.Trimesh(vertices, mesh0.faces, process=False)
    history = [dict(iteration=0, scales={k: v['scale'] for k, v in fits.items()}, parts=parts, ops=ops_all, reports=reports)]
    print('verify pass: poses with the edited mesh', flush=True)
    fits = fit_sets(task, sets, mesh, slices, fits)
    check, rod_rows = measure(plan, tracks(task, measured_sets, mesh, fits, slices), axis, gates)
    unsettled = [n for n, p in check.items() if p['op']]
    blocked = [n for n, p in check.items() if p['verdict'] == 'outside_bounds']  # never silently "settled"
    verify = {n: p['verdict'] for n, p in check.items()}
    for p in check.values():
        p['proposed'], p['op'] = p['op'], None  # the verify pass reports, never edits
    history.append(dict(iteration=1, scales={k: v['scale'] for k, v in fits.items()}, parts=check, ops=[]))
    final_mesh = deform.save_like(task['canonical_mesh'], target / 'mesh_centered.obj', np.asarray(mesh.vertices))
    before, after = baseline, agreement(fits)
    board_paths = boards(target, task, sets, measured_sets, plan, generated, mesh, fits, slices, history, rod_rows,
                         before, after)
    roles = {s['id']: s.get('role', 'fit') for s in sets}
    record = write(target / 'calibration.json', dict(
        schema='asset-fit-calibration/v1', task=str(out / 'task.json'), poses_review=str(Path(poses_review).resolve()),
        poses_review_sha256=sha(poses_review), plan=str(Path(plan_path).resolve()), plan_content=plan, gates=gates,
        canonical_mesh=task['canonical_mesh'], canonical_sha256=sha(task['canonical_mesh']),
        poses_mesh=poses_mesh, start_mesh=start, start_calibration=start_record, mesh=final_mesh, mesh_sha256=sha(final_mesh), ops=ops_all,
        ops_from_generated=earlier + ops_all, passes=history, unsettled=unsettled, blocked=blocked, verify=verify,
        scales={k: v['scale'] for k, v in fits.items()}, reference=task['reference'],
        poses={k: {sid: np.asarray(p).tolist() for sid, p in v['poses'].items()} for k, v in fits.items()},
        set_agreement={sid: dict(start=before.get(sid), calibrated=after.get(sid), role=roles[sid]) for sid in after},
        registration_scale=registration_scales(task, fits),
        extents_generated=np.ptp(generated.vertices, 0).tolist(), extents_start=np.ptp(mesh0.vertices, 0).tolist(),
        extents_after=np.ptp(mesh.vertices, 0).tolist(),
        boards=board_paths))
    write(target / 'review.template.json', template(
        record, schema='asset-fit-review/v1',
        parts={p['name']: dict(agree=None, note='') for p in plan['parts']}, poses_ok=None, decision='accept | reject',
        note='', notes='For every part say whether the boards agree with its decision (agree true/false, note required '
                       'for interaction parts). poses_ok: the calibrated outlines sit on the object in every set.'))
    return dict(calibration=record, boards=board_paths, ops=len(ops_all), unsettled=unsettled, blocked=blocked, verify=verify,
                next=('blocked parts: the gates refused a change; if the boards support it, give the part its own gates '
                      'with the reason in a new plan. ' if blocked else '')
                + 'open every board and calibration.json, fill a copy of review.template.json, then publish')


def boards(target, task, sets, measured_sets, plan, mesh0, mesh, fits, slices, history, rod_rows, before, after):
    """mesh0: the generated mesh (magenta); before/after: set agreement at the start and the end."""
    meshes = [('magenta = generated', mesh0.vertices, show.MAGENTA), ('blue = calibrated', mesh.vertices, show.BLUE)]
    labels = {sid: f"{before[sid]['contour_px']:.1f}->{after[sid]['contour_px']:.1f}px" for sid in after}
    paths = [shape_summary(target / 'shape.jpg', plan, mesh0, mesh, history, before, after, sets)]
    paths += show.pose_boards(target, 'poses', task, sets, meshes, mesh, fits, slices, labels)
    paths += show.part_boards(target, plan, task, sets, meshes, mesh, fits, slices)
    trs = tracks(task, measured_sets, mesh, fits, slices)
    for part in plan['parts']:
        rows = rod_rows.get(part['name'])
        if rows:  # widths and mesh edges as measured in the verify pass
            paths += show.rod_boards(target, part['name'], rows, trs, 'calibrated mesh (verify pass)')
            last = history[-1]['parts'][part['name']]
            span = part.get('span', part['range'])
            paths.append(show.section_plot(
                target / f"section_{part['name']}.jpg", part['name'], last['sets'],
                rods.Rod(np.asarray(mesh0.vertices), plan.get('axis', 2), span).section_ratios(), last.get('section_fit'),
                rods.Rod(np.asarray(mesh.vertices), plan.get('axis', 2), span).section_ratios()))
    return paths


def shape_summary(path, plan, mesh0, mesh, history, before, after, sets):
    lines = []
    for part in plan['parts']:
        flag = ' [interaction]' if part.get('interaction') else ''
        lines.append(f"{part['name']}{flag} {part['measure']} {part['range']}:")
        edit, check = history[0]['parts'][part['name']], history[1]['parts'][part['name']]
        lines.append(f"  edit: {'EDIT' if edit['op'] else 'keep'} {edit['reason']}")
        lines.append(f"  verify: {VERIFY_LABELS[check['verdict']]} - {check['reason']}")
    ext0, ext1 = np.ptp(mesh0.vertices, 0), np.ptp(mesh.vertices, 0)
    lines.append('extent ratio after/before: ' + ' '.join(f'{a / b:.3f}' for a, b in zip(ext1, ext0)))
    fit_ids = {s['id'] for s in sets if s.get('role', 'fit') == 'fit'}
    for role, ids in (('fit', fit_ids), ('holdout', {s['id'] for s in sets} - fit_ids)):
        ids = [i for i in ids if i in before and i in after]
        if ids:
            med = lambda d, key: float(np.median([d[i][key] for i in ids]))
            lines.append(f"{role} sets ({len(ids)}): median contour {med(before, 'contour_px'):.2f} -> "
                         f"{med(after, 'contour_px'):.2f} px, IoU {med(before, 'iou'):.3f} -> {med(after, 'iou'):.3f}")
    return show.shape_board(path, np.asarray(mesh0.vertices), np.asarray(mesh.vertices), np.asarray(mesh0.faces),
                            plan.get('axis', 2), plan['parts'], lines)


def registration_scales(task, fits):
    """Object size in each video's registered task world: a consistency check of the scales."""
    rows = {}
    for source in task['sources']:
        if source.get('registration') and source['id'] in fits:
            rows[source['id']] = fits[source['id']]['scale'] * float(read(source['registration'])['source_to_task_scale'])
    if not rows:
        return None
    values = np.array(list(rows.values()))
    return dict(per_source=rows, median=float(np.median(values)), spread=float(np.ptp(values) / np.median(values)))
