"""Budgeted evaluation of complete hand plans against the same bench."""
from pathlib import Path
from time import monotonic

import numpy as np

from ...contact_audit import hooks
from ...video_task.contract import bound
from ...workflow.io import read, write
from . import plans
from .mesh_review import PENDING, deferred
from .spec import SIDES, intent


def signatures(plan):
    import json
    return {s: json.dumps([intent(x) for x in plans.by_hand(plan['lines'], s)], sort_keys=True)
            for s in SIDES if plans.by_hand(plan['lines'], s)}


def intervals(frames):
    out = []
    for f in sorted(set(frames)):
        if out and f == out[-1][1] + 1:
            out[-1][1] = f
        else:
            out.append([f, f])
    return out


def hand_result(entry):
    from ..handtrack_audit import conflict_summary
    judged = entry.get('feasible', {}).get('assessment', {})
    failures = {}
    for name, check in judged.get('checks', {}).items():
        stretches = intervals(check['failed_frames'])
        if stretches:
            a, b = max(stretches, key=lambda r: r[1] - r[0])
            failures[name] = dict(longest=[a, b], frames=len(check['failed_frames']),
                                  conflicts=conflict_summary(dict(checks={name: check}), a, b))
    arm = entry.get('forearm', {})
    seeds = [dict(depth=c['candidate'], **seed) for c in entry.get('after_close', [])
             for seed in c.get('wrist_seeds', [])]
    if not seeds:
        seeds = entry.get('wrist_seeds', [])
    return dict(verdict=judged.get('verdict', 'insufficient'), failed_frames=judged.get('failed_frames', []),
                coverage=judged.get('coverage', {}), unmeasured=judged.get('unmeasured', []),
                failures=failures, suggestions=judged.get('suggestions', []), health=entry.get('health', []),
                opposition=judged.get('checks', {}).get('opposition', {}).get('pairs', []),
                forearm=arm, forearm_conflicts=intervals(arm.get('conflict_frames', [])),
                wrist_realign=entry.get('rigid_wrist_realign'),
                deferred_image_frames=deferred(entry),
                hold_consistency=entry.get('hold_consistency', {}),
                chosen_depth=entry.get('chosen'), region_branches=entry.get('branches', []),
                seeds=[{k: v for k, v in s.items() if k not in ('rows', 'poses')} for s in seeds],
                seconds=entry['seconds'], reused_from=entry.get('reused_from'), track=entry['track'])


def status(hands):
    verdicts = [h['verdict'] for h in hands.values()]
    if any(h.get('forearm', {}).get('conflict_frames') for h in hands.values()):
        return 'refinement_failed'
    if 'fail' in verdicts:
        if all(h['verdict'] == 'pass' or h.get('deferred_image_frames') for h in hands.values()):
            return PENDING
        return 'refinement_failed'
    if not verdicts or 'insufficient' in verdicts:
        return 'insufficient'
    return 'feasible'


def adjacent_failures(hands, baseline, span):
    """Locate new verified failures on the unchanged side of an event boundary."""
    out = {}
    for side, hand in hands.items():
        a = baseline.get(side, {}).get('feasible', {}).get('assessment', {})
        b = hand.get('feasible', {}).get('assessment', {})
        for check in a.get('checks', {}).keys() & b.get('checks', {}).keys():
            passed = {f for f, state in zip(a['frames'], a['checks'][check]['status']) if state == 'pass'}
            failed = {f for f in b['checks'][check]['failed_frames'] if not span[0] <= f <= span[1]}
            if passed & failed:
                out.setdefault(side, {})[check] = intervals(passed & failed)
    return out


def score(rows, bench):
    """Compare visible forearm and wrist continuity over common frames of each hand."""
    from ..units import fps_of
    trajectory = {}
    common, observed = {}, {}
    for row in rows:
        for side, entry in row['hands'].items():
            with np.load(entry['track'], allow_pickle=False) as z:
                f, p = z['frame_ids'], z['position']
                pose = bench.poses[f]
                wrist = np.einsum('nij,nj->ni', pose[:, :3, :3], p) + pose[:, :3, 3]
            # Speed changes are taken in the same camera frame and at the same source times.
            trajectory[row['id'], side] = {int(k): float(v) for k, v in zip(
                f[1:-1], np.linalg.norm(np.diff(wrist, n=2, axis=0), axis=1) * (fps_of(bench) / 30.) ** 2
                * 1000 / bench.s)}
            frames = set(trajectory[row['id'], side])
            common[side] = common.get(side, frames) & frames
            seen = set(entry['forearm'].get('observed_frames', []))
            observed[side] = observed.get(side, seen) & seen
    for row in rows:
        bad, jitter = 0, []
        for side, hand in row['hands'].items():
            bad += len(observed[side] & set(hand['forearm'].get('path_conflict_frames', [])))
            jitter.extend(trajectory[row['id'], side][f] for f in common[side])
        row['ranking'] = dict(forearm_conflicts=bad, common_visible_forearm_samples=sum(map(len, observed.values())),
                             wrist_acceleration_p90_mm=round(float(np.percentile(jitter, 90)), 4) if jitter else None,
                             common_wrist_samples=len(jitter))
    return min(rows, key=lambda r: (r['ranking']['forearm_conflicts'],
                                   sum(len(h.get('deferred_image_frames', ())) for h in r['hands'].values()),
                                   r['ranking']['wrist_acceleration_p90_mm'] or 0.))


def solve(bench_dir, value, output, *, max_candidates=2, extra_hand_solves=2, device='cuda',
          source_annotation=None, source_region_map=None, **settings):
    from ..keys import open_bench
    from .run import solve as solve_lines
    from . import reuse, scene
    from ...contact_audit.native import handseq_claims

    if type(max_candidates) is not int or not 0 <= max_candidates <= 4:
        raise ValueError('max_candidates must be between 0 and 4')
    if type(extra_hand_solves) is not int or not 0 <= extra_hand_solves <= 8:
        raise ValueError('extra_hand_solves must be between 0 and 8')
    if settings.get('source_adjudication') or settings.get('hand') or (settings.get('options') or {}).get('reuse') is False:
        raise ValueError('Candidate sets use whole plans, the shared hand cache and direct source observations')
    if settings.get('mode', 'full') == 'replay':
        # A replay measures an existing start. It cannot establish recovery by refinement.
        raise ValueError('Use full or refine for candidate comparison. Replay a single measured start with handseq solve.')
    record, bench = prepared = open_bench(bench_dir, device)
    reading_path = scene.readings_file(bench, settings.get('readings'))
    object_masks = settings.get('object_masks', False)
    shared_inputs = reuse.context(bench_dir, record['sources'], reading_path, object_masks, device=device)
    planset = plans.expand(value, len(bench.K))
    output = Path(output)
    source = dict(annotation=source_annotation, region_map=source_region_map, report_only=True)
    used, evaluations, native = set(), [], {}
    attempted, extra_used = 0, 0
    problem = {k: bound(record['sources'][k]) for k in ('object', 'body_only')}
    for plan in planset:
        started = monotonic()
        name = plan['id']
        directory = output / name
        row = plans.describe(plan)
        row.update(adopted=False, hands={})
        evaluations.append(row)
        keys = set(signatures(plan).items())
        if name != 'baseline' and not plan['changed_hands']:
            row.update(status='same_plan', reason='The compiled plan matches the baseline.')
            continue
        if any(keys == previous for previous in native.values()):
            row.update(status='same_plan', reason='The compiled plan matches a plan already evaluated.')
            continue
        cost = len(keys - used)
        if name != 'baseline' and (attempted >= max_candidates or extra_used + cost > extra_hand_solves):
            row.update(status='budget_skipped', reason='Candidate or hand-solve budget was exhausted.')
            continue

        lines, track = directory / 'lines.json', directory / 'track'
        write(lines, plan['lines'])
        row['lines'] = str(lines)
        row['source'] = hooks.before_solve(bench, lines, directory / 'source_plan', **source)
        if row['source'].get('findings'):
            row.update(status='source_conflict', reason='Independent source observations contradict this plan.',
                       wall_seconds=monotonic() - started)
            continue
        if name != 'baseline':
            attempted += 1
            extra_used += cost
        try:
            hands = solve_lines(bench_dir, lines, track, device=device, prepared_bench=prepared, check_source=False,
                                reuse_inputs=shared_inputs, reuse_only={s for s, _ in keys & used}, **settings)
        except ValueError as exc:
            row.update(status='execution_error', reason=str(exc), wall_seconds=monotonic() - started)
            continue
        used.update(keys)
        native[name] = keys
        files = [path for h in hands.values() for path in (h['track'], Path(h['track']).with_suffix('.json'))]
        if source_annotation and hands:
            claims = handseq_claims(bench, {side: result['track'] for side, result in hands.items()},
                                    source_annotation, source_region_map)
            row['source_result'] = hooks.before_solve(bench, lines, directory / 'source_result', claims=claims, inputs=files, **source)
        measured = {side: hand_result(result) for side, result in hands.items()}
        numerical_status = status(measured)
        row.update(hands=measured, report=str(track / 'report.json'), track_dir=str(track),
                   wall_seconds=monotonic() - started, status=numerical_status, geometry_status=numerical_status)
        if name == 'baseline':
            base_hands = hands
        elif 'baseline' in native:
            row['adjacent_regressions'] = adjacent_failures(hands, base_hands, plan['span'])
        row['reason'] = {
            'refinement_failed': 'At least one finished hand failed its strict checks.',
            'insufficient': 'The finished checks did not establish feasibility for every hand in the plan.',
            'feasible': 'Every hand passed its strict checks.',
            PENDING: 'The wrist and physical checks pass. Reproject the original disputed hand observations on the final mesh.',
        }[row['status']]
        if row.get('source_result', {}).get('findings'):
            row.update(status='source_conflict', reason='Independent source observations contradict the finished tracks.')
        elif row['status'] in ('feasible', PENDING) and row.get('adjacent_regressions'):
            row.update(status='adjacent_regression', reason='The edit introduces a failure outside its interval.')
        if hands:
            write(track / 'handseq_plan.json', dict(id=name, status=row['status'], **problem,
                                                  paths=[bound(path) for path in files]))

    if reuse.context(bench_dir, record['sources'], reading_path, object_masks, code_id=shared_inputs['code'],
                     device=device) != shared_inputs:
        raise ValueError('The bench changed during the comparison. Use a fresh bench and operation ID.')
    viable = [r for r in evaluations if r['status'] == 'feasible']
    pending = [r for r in evaluations if r['status'] == PENDING]
    pool = viable or pending
    winner = score(pool, bench) if pool else None
    if winner:
        reason = ('Selected one whole plan for final mesh review. Its recorded image failures remain open.'
                  if winner['status'] == PENDING else
                  'Feasible plan with the fewest comparable visible forearm conflicts, then the most continuous wrist path.')
        winner.update(adopted=winner['status'] == 'feasible', selected_for_fit=True, selection_reason=reason)
    for row in pool:
        if row is not winner:
            row['selection_reason'] = 'The nominated plan ranked at least as well on the common frames.'
    overall = ((PENDING if winner['status'] == PENDING else 'candidate_ready') if winner
               else 'no_feasible_plan_within_budget' if native else
               'no_plan_executed')
    assessed = [r.get('source_result', r['source']) for r in evaluations if 'source' in r]
    if any(check.get('findings') for check in assessed):
        evidence = 'source_contradictions'
    elif len(pool) > 1 or (source_annotation and len(assessed) > 1):
        evidence = 'source_cannot_distinguish'
    elif any(check['status'] == 'no_measured_contradiction' for check in assessed):
        evidence = 'assessed_source_samples'
    else:
        evidence = 'source_unassessed'
    manifest = dict(status=overall, source_discrimination=evidence, selected=winner['id'] if winner else None,
                    budget=dict(max_candidates=max_candidates, extra_hand_solves=extra_hand_solves,
                                alternatives_run=attempted, extra_problems_planned=extra_used),
                    hand_solves=sum(not h['reused_from'] for r in evaluations for h in r['hands'].values()),
                    hand_compute_seconds=round(sum(h['seconds'] for r in evaluations for h in r['hands'].values()), 2),
                    **problem, plans=evaluations)
    manifest['boards'] = comparison_boards(bench, output, evaluations)
    path = output / 'comparison.json'
    write(path, manifest)
    return dict(status=overall, selected=manifest['selected'], hand_tracks=winner['track_dir'] if winner else None,
                lines=winner['lines'] if winner else None, candidate_comparison=str(path), boards=manifest['boards'],
                diagnostic_tracks={r['id']: r['track_dir'] for r in evaluations if 'track_dir' in r and r is not winner},
                plans=[{k: r[k] for k in ('id', 'status', 'reason', 'changed_hands')} for r in evaluations],
                next=('Review the source and boards, then run humanfit once with these hand_tracks and the same body_only. '
                      'Read the final mesh review for the original disputed samples.' if overall == PENDING else
                      'Open the comparative review boards and the source before adopting a complete plan.') if winner else
                'Read the failed relations, intervals and suggested edits in candidate_comparison. '
                'Change a contact hypothesis or verify a shared upstream conflict before allocating another solve.')


def comparison_boards(bench, output, evaluations):
    from .boards import compare_plans
    rendered = [r for r in evaluations if r.get('hands')]
    boards = []
    for side in SIDES:
        rows = [r for r in rendered if side in r['hands']]
        candidates = [r for r in rows if side in r['changed_hands']]
        if not rows:
            continue
        # A common frame inside the edited interaction makes comparisons interpretable.
        span = (candidates[0]['span'] if candidates else
                next((x['span'] for x in rows[0]['compiled'] if x['hand'] == side), None))
        if span:
            evidence = candidates[0]['evidence']['source_frames'] if candidates else []
            inside = sorted(f for f in evidence if span[0] <= f <= span[1])
            frame = inside[len(inside) // 2] if inside else (span[0] + span[1]) // 2
            path = output / f'{side}_comparison.jpg'
            if compare_plans(bench, side, frame, [(r['id'], r['hands'][side]['track'], r['status']) for r in rows], path):
                boards.append(str(path))
    return boards
