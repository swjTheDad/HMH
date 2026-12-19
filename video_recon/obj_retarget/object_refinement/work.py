"""Small durable decisions around the existing object tools.

Numerical diagnostics suggest where to look. Only an actual viewed decision
selects a trajectory or resolves an issue; the newest run is never the best
merely because it exists.
"""
from pathlib import Path
import time
from ..workflow.io import read, write, locked
from .storage import sha, digest, evidence


def binding(path):
    return dict(path=str(Path(path).resolve()), sha256=sha(path))


def load(root):
    path = Path(root)/'work.json'
    if not path.exists():
        return dict(schema='object-work/v1', baseline=None, best=None, issues={}, events=[])
    value = read(path)
    for key in ('baseline', 'best'):
        row = value.get(key)
        if row and sha(row['motion']['path']) != row['motion']['sha256']:
            raise ValueError('Selected '+key+' motion changed')
    return value


def packet_frames(packet):
    return {int(f) for m in packet['members'] for f in m.get('frames', [m.get('frame')]) if f is not None}


def viewed(root, request):
    from ..look.packet import answer_with_look
    answer_with_look(request)                    # the images a look bound count as viewed (docs/LOOK.md)
    path = Path(request['packet']).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError('Decision packet belongs to another session')
    if request.get('packet_sha256') != sha(path):
        raise ValueError('Decision packet changed')
    p = read(path)
    evidence(dict(request, evidence=p['members']))
    if set(request.get('viewed_images', [])) != {r['path'] for r in p['members']}:
        raise ValueError('Inspect all images in this decision packet')
    if sha(Path(p['run'])/'object_motion.npz') != p['motion_sha256']:
        raise ValueError('Decision motion changed')
    return p


def observe(root, request):
    """Record observed facts separately from explanations and proposed actions."""
    from .session import inputs
    s, _ = inputs(root)
    r = read(request) if isinstance(request, (str, Path)) else request
    p = viewed(root, r)
    if not r.get('issues'):
        raise ValueError('Supply observed issues')
    with locked(Path(root)/'work.lock'):
        w = load(root)
        if (w['best'] and p['motion_sha256'] != w['best']['motion']['sha256']
                and p.get('best_motion') != w['best']['motion']):
            raise ValueError('Diagnose the current best, not a superseded trial')
        for row in r['issues']:
            key = row['id']
            if not isinstance(key, str) or not key.replace('_', '').isalnum():
                raise ValueError('Use a short issue identifier')
            a, b = row['interval']
            frames = packet_frames(p)
            if (type(a) is not int or type(b) is not int or not 0 <= a <= b < s['summary']['frames']
                    or not any(a <= f <= b for f in frames)):
                raise ValueError('Issue needs viewed evidence in its interval')
            if row.get('status', 'open') not in ('open', 'uncertain', 'asset_limit'):
                raise ValueError('Resolve an issue only when selecting a viewed result')
            for field in ('observation', 'hypothesis', 'next_action', 'preserve'):
                if not str(row.get(field, '')).strip():
                    raise ValueError('Explain '+field)
            old = w['issues'].get(key, {})
            w['issues'][key] = dict(row, status=row.get('status', 'open'),
                priority=int(row.get('priority', 1)), revision=old.get('revision', 0)+1,
                rejected_trials=old.get('rejected_trials',0) if old.get('evidence')==binding(r['packet']) else 0,
                evidence=binding(r['packet']), observed_motion=p['motion_sha256'])
        w['events'].append(dict(kind='observe', time=time.time(), request=r))
        write(Path(root)/'work.json', w)
    return next_step(root)


def select(root, request):
    """Keep/adopt an explicitly compared result without claiming final acceptance."""
    from .session import inputs
    from .review import resolve_run
    _, paths = inputs(root)
    r = read(request) if isinstance(request, (str, Path)) else request
    p = viewed(root, r)
    run = resolve_run(root, p['run'])
    if r.get('decision') not in ('adopt', 'reject'):
        raise ValueError('Choose adopt or reject')
    for field in ('reason', 'preservation_check'):
        if not str(r.get(field, '')).strip():
            raise ValueError('Explain '+field)
    with locked(Path(root)/'work.lock'):
        w = load(root)
        best = w['best']
        if best and p.get('best_motion') != best['motion']:
            raise ValueError('Compare against the current best before selecting')
        ids = r.get('issues', [])
        if any(key not in w['issues'] for key in ids):
            raise ValueError('Unknown issue')
        resolved = r.get('resolved', [])
        if not set(resolved) <= set(ids):
            raise ValueError('Resolved issues must belong to this trial')
        if r['decision'] == 'adopt':
            report = read(run/'report.json')
            if (read(run/'environment_audit.json')['failed_frames']
                    or any(x['kind'] != 'source' for x in report.get('rejections', []))):
                raise ValueError('Physical/temporal/edit failures cannot become the best')
            if w['baseline'] and report.get('temporal_after'):
                changes=temporal_regressions(w['baseline']['motion']['path'],run/'object_motion.npz',
                    report['temporal_after']['object_extent'],read(paths['states']).get('cuts',[]))
                if changes:
                    raise ValueError('New temporal anomalies versus the fixed baseline: '+str(changes))
            if report.get('source_review_required') and not r.get('source_tradeoff', '').strip():
                raise ValueError('Explain source regressions; a metric alone never selects a result')
            for key in resolved:
                a, b = w['issues'][key]['interval']
                # Both boundaries and an interior observation protect against
                # closing a whole temporal problem after seeing a single key.
                frames = packet_frames(p)
                if not {a, b} <= frames or (b-a > 1 and not any(a < f < b for f in frames)):
                    raise ValueError('Inspect issue boundaries and interior before resolving')
                w['issues'][key].update(status='resolved', resolution=r['reason'],
                    resolved_motion=p['motion_sha256'], evidence=binding(r['packet']))
            selected = dict(run=str(run), motion=binding(run/'object_motion.npz'),
                            decision=binding(r['packet']))
            if w['baseline'] is None:
                if ids or resolved:
                    raise ValueError('Select the baseline before working through issues')
                w['baseline'] = selected
            w['best'] = selected
        else:                       # also the first run, when it cannot be the baseline (a physical failure, say)
            if resolved:
                raise ValueError('A rejected result cannot resolve issues')
            for key in ids:
                w['issues'][key]['rejected_trials'] += 1
        w['events'].append(dict(kind='select', time=time.time(), run=str(run), request=r))
        write(Path(root)/'work.json', w)
    return next_step(root)


def temporal_regressions(reference, candidate, extent, cuts=(), reach=2):
    """Changing solver initialization must not erase a rejected temporal defect. An anomaly within `reach` frames of
    one the reference has is that one moved, not a new one: otherwise a candidate is refused for a frame next to the
    baseline's own anomaly while its correction eases smoothly into its neighbours."""
    import numpy as np
    from ..workflow.object_continuity import anomaly_flags,DEFAULTS
    with np.load(reference,allow_pickle=False) as z:
        before=anomaly_flags(z['camera_to_world']@z['poses_camera'],extent,DEFAULTS,float(z['fps']) if 'fps' in z.files else None)
    with np.load(candidate,allow_pickle=False) as z:
        after=anomaly_flags(z['camera_to_world']@z['poses_camera'],extent,DEFAULTS,float(z['fps']) if 'fps' in z.files else None)
    near=before.copy()
    for f in np.flatnonzero(before):near[max(0,f-reach):f+reach+1]=True
    new=after&~near
    for f in cuts:new[max(0,f-2):min(len(new),f+2)]=False
    return np.flatnonzero(new).tolist()


def assert_ready(root, run):
    """A final pass cannot hide known unresolved observations in limitations."""
    if not (Path(root)/'work.json').exists():
        session=Path(root)/'session.json'
        if session.exists() and read(session).get('workflow')=='guided_v2':
            raise ValueError('Guided session is missing its decision ledger')
        return
    w = load(root)
    if not w['best'] or Path(w['best']['run']).resolve() != Path(run).resolve():
        raise ValueError('Final review must use the explicitly selected best')
    unresolved = [k for k, v in w['issues'].items() if v['status'] != 'resolved']
    if unresolved:
        raise ValueError('Unresolved object issues: '+', '.join(unresolved))
    from .audit import latest
    audit = latest(root, run)
    if audit is None or audit['status'] == 'findings':
        raise ValueError('Audit the selected best first (object_refinement audit) and fix or record its findings')


def next_step(root):
    from .session import inputs
    s, p = inputs(root)
    w = load(root)
    rows = sorted((dict(id=k, **{f: v[f] for f in
        ('interval', 'status', 'observation', 'hypothesis', 'next_action', 'preserve', 'priority', 'rejected_trials')})
        for k, v in w['issues'].items() if v['status'] != 'resolved'),
        key=lambda x: (x['priority'], x['interval'][0]))
    result = dict(session=str(Path(root).resolve()), baseline=w['baseline'], best=w['best'],
                  open_issues=len(rows), queue=rows[:4], decision_count=len(w['events']),
                  ledger=str(Path(root)/'work.json'), visual_answers_supplied_by_tool=False,
                  complete=False, continue_required=True)
    if not w['best'] and p.get('tracking_diagnostics'):
        from .diagnostics import tracking_windows
        windows=tracking_windows(read(p['tracking_diagnostics']))
        result['upstream_diagnostics']=dict(window_count=len(windows),windows=windows[:6],
            note='Numerical FP evidence only; tracked is not visual acceptance')
    if w['best']:
        report=read(Path(w['best']['run'])/'report.json')
        windows=report.get('review_windows',[])
        result['diagnostics']=dict(source_review_required=report.get('source_review_required',False),
            window_count=len(windows),windows=[{k:v for k,v in row.items() if k!='frames'} for row in windows[:3]],
            note='Viewing prompts, not visual verdicts')
        result['branch_identity']=report.get('branch_identity')
    else:
        result['branch_identity']=s['summary'].get('branch_identity')
    limits=[dict(id=k,interval=v['interval'],observation=v['observation'])
            for k,v in w['issues'].items() if v['status']=='asset_limit']
    result.update(asset_limit_count=len(limits),asset_limits=limits[:4])
    if not w['best']:
        runs=sorted((Path(root)/'runs').glob('*/result.json'),key=lambda f:f.stat().st_mtime_ns)
        if runs:
            result.update(next='Compare an existing completed run and select the starting best; do not repeat baseline solve',
                          compare_request=dict(run=str(runs[-1].parent),frames=[0,s['summary']['frames']//2,s['summary']['frames']-1]))
        else:
            result.update(next='solve once, compare source/raw/baseline, then select the starting best',
                          solve_request=dict(id='baseline', options={}))
    elif rows:
        row = rows[0]; a, b = row['interval']
        result.update(next='reobserve with new evidence before more candidates' if row['rejected_trials'] >= 2
                      else row['next_action'],
                      compare_request=dict(run=w['best']['run'], frames=sorted({a, (a+b)//2, b})),
                      candidate_policy='Use an observed control direction and current plus two alternatives; expand only after viewing.')
    else:
        from .audit import latest
        audit=latest(root,w['best']['run'])
        result['audit']=audit and dict(path=audit['path'],status=audit['status'],findings=[f['id'] for f in audit['findings']][:6])
        if audit is None or audit['status']=='findings':
            # The source camera cannot show how far each part is: the audit measures depth, lean and statics.
            result.update(next='audit the selected best' if audit is None else
                          'work through the audit findings (each names its change), select the result and audit it again',
                          audit_request=dict(session=str(Path(root).resolve()),run=w['best']['run']))
            return result
        result.update(next='Inspect the complete selected trajectory; repair every observed defect, then detail review/export/timeline review')
        # A report, rejected candidate, or exhausted trial budget is never a
        # completion condition. Only a passing audit and a current passing native timeline review are.
        from .timeline_review import validate
        run=Path(w['best']['run'])
        for review in sorted((run/'timeline_reviews').glob('*.json')):
            answer=read(review)
            if answer.get('decision')!='pass':continue
            definition=answer.get('definition',{}).get('path')
            if not definition:continue
            try:validate(definition,answer)
            except (ValueError,OSError,KeyError):continue
            if Path(read(definition)['run']).resolve()!=run.resolve():continue
            result.update(complete=True,continue_required=False,
                          completion_review=binding(review),
                          next='Current selected trajectory passed full timeline review')
            break
    return result


def references(root, paths):
    result = dict(raw_seed=paths['motion'])
    if (Path(root)/'work.json').exists():
        w = load(root)
        if w['baseline']:
            result['baseline'] = w['baseline']['motion']['path']
    return result


def cumulative(source, root, paths, rows, confidence, options, cuts):
    """The immutable raw seed/baseline survive every later initialization."""
    import numpy as np
    from .diagnostics import silhouette_warnings
    checks = {}; windows = {}
    for name, path in references(root, paths).items():
        with np.load(path, allow_pickle=False) as z:
            before = source.evaluate(z['poses_camera'])
        warning = silhouette_warnings(before, rows, confidence, options, cuts)
        checks[name] = dict(reference=binding(path), **warning)
        for row in warning['windows']:
            key = tuple(row['interval'])
            windows.setdefault(key, dict(row, references=[]))['references'].append(name)
    return checks, list(windows.values())
