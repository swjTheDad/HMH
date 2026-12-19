"""Commands of the staged pipeline (see the package docstring)."""
import argparse
import json
import sys
import time
from pathlib import Path

from . import __doc__ as DOC
from .orchestrator import Run, write
from .spec import AGY_STAGE_AGENTS, AGY_TIERS, AGY_VIDEO, CLAUDE_TIERS, CODEX_VIDEO, CONCURRENCY, MAIN_PREP, TIERS

PRESETS = dict(agy=AGY_TIERS, codex=TIERS, claude=CLAUDE_TIERS)
VIDEO_PRESETS = dict(codex=CODEX_VIDEO, agy=AGY_VIDEO, claude=CLAUDE_TIERS['TV'])


def init(batch, fixed=(), mesh=None, measured=None, backend='agy', legs=None, video_backend=None, frozen_assets=None):
    root = Path(batch).resolve()
    if not (root / 'batch.json').is_file():
        raise ValueError(f'{root}: not a batch (batch new first)')
    path = root / 'pipeline' / 'pipeline.json'
    if path.exists():
        raise ValueError(f'{path} exists; a new run is a new batch')
    for p in (mesh, measured, frozen_assets):
        if p and not Path(p).is_file():
            raise ValueError(f'{p} missing')
    if backend not in PRESETS:
        raise ValueError(f'unknown backend {backend!r}; choose from {tuple(PRESETS)}')
    v_backend = video_backend or ('claude' if backend == 'claude' else 'codex')
    if v_backend not in VIDEO_PRESETS:
        raise ValueError(f'unknown video_backend {v_backend!r}; choose from {tuple(VIDEO_PRESETS)}')
    tiers = {k: dict(v) for k, v in PRESETS[backend].items()}
    tiers['TV'] = dict(VIDEO_PRESETS[v_backend])
    stage_agents = dict(AGY_STAGE_AGENTS) if v_backend == 'agy' else {}
    use_legs = True if legs is None else bool(legs)
    payload = dict(schema='pipeline/v1', task='main_prep', stages=[s.id for s in MAIN_PREP], tiers=tiers, stage_agents=stage_agents,
                   concurrency=CONCURRENCY, fixed=list(fixed), mesh=str(Path(mesh).resolve()) if mesh else None,
                   measured=str(Path(measured).resolve()) if measured else None,
                   frozen_assets=str(Path(frozen_assets).resolve()) if frozen_assets else None,
                   created=time.time())
    if use_legs:
        payload['context'] = dict(legs=True, budget=400_000, stop=750_000)
    write(path, payload)
    return dict(pipeline=str(path), next=f'start the loop: {root}/main/job.sh start pipeline -- python -B -m obj_retarget.pipeline run {root}')


def status(batch):
    from .supervision import runtime
    run = Run(batch)
    rows = []
    for sid in run.order:
        entry = run.state['stages'].get(sid)
        if not entry:
            rows.append(dict(stage=sid, status='waiting'))
            continue
        counts = {}
        for record in entry['items'].values():
            counts[record['status']] = counts.get(record['status'], 0) + 1
        if entry.get('apply'):
            counts['apply:' + entry['apply']['status']] = 1
        minutes = (time.time() - entry['started']) / 60 if entry.get('started') else 0
        rows.append(dict(stage=sid, title=run.stages[sid].title, items=counts, minutes=round(minutes)))
        on = {item: f"{record['attempts'][-1]['leg']} (session {record['attempts'][-1]['legs'][-1]['sessions']})"
              for item, record in entry['items'].items()
              if record['status'] == 'running' and record['attempts'] and record['attempts'][-1].get('leg')}
        if on:
            rows[-1]['legs'] = on                  # a task made of legs: where each running item is
    cases = {c['id']: dict(video=c['video'], status=c['status'], issues=c['issues'], edits=c['edits'],
                           **({'waiting_for': c['waiting_for']} if c.get('waiting_for') else {}))
             for c in run.state.get('repairs', {}).values()}
    return dict(batch=str(run.root), runtime=runtime(run), stages=rows, repairs=cases, warnings=run.state.get('warnings', []),
                finished=run.state.get('finished'))


def usage(batch, sessions=False):
    """What the batch's model tasks spent, per stage and backend: agents.usage of every process's event log (a
    process that reported nothing is counted under unreported). sessions: also every process's cost profile
    (sessions.profile: requests, context size, cache rewrites), the ones over budget or with rewrites flagged, and
    every video's background computations by kind with the minutes that ran a kind again (sessions.compute)."""
    from . import agents
    run, rows = Run(batch), {}
    for log in sorted(run.folder.glob('stages/*/*/*/agent/events_*.jsonl')) + \
            sorted(run.folder.glob('stages/*/*/*/audit/agent/events_*.jsonl')):
        launch = log.with_name(log.name.replace('events_', 'launch_').replace('.jsonl', '.json'))
        backend = (json.loads(launch.read_text()) if launch.is_file() else {}).get('backend', 'codex')
        stage = log.relative_to(run.folder / 'stages').parts[0] + ('/audit' if log.parent.parent.name == 'audit' else '')
        row = rows.setdefault(stage, {}).setdefault(backend, dict(processes=0, unreported=0))
        spent = agents.usage(log, backend)
        row['processes'] += 1
        row['unreported'] += spent is None
        for key, value in (spent or {}).items():
            if key != 'backend':
                row[key] = None if value is None or row.get(key, 0) is None else round(row.get(key, 0) + value, 6)
    total = {}
    for backends in rows.values():
        for backend, row in backends.items():
            into = total.setdefault(backend, {})
            for key, value in row.items():
                into[key] = None if value is None or into.get(key, 0) is None else round(into.get(key, 0) + value, 6)
    out = dict(batch=str(run.root), stages=rows, total=total,
               note='input includes cache reads and writes; cost_usd only from Claude Code (null for Codex)')
    if sessions:
        from . import legs
        from .repair import current_session
        from .sessions import compute, listing
        out['sessions'] = listing(run.folder, legs.limits(run.settings)[0])
        out['flagged'] = [f"{r['stage']}/{r['item']}/{r['attempt']} process {r['process']}: {'; '.join(r['flags'])}"
                          for r in out['sessions'] if r.get('flags')]
        # each video's background computations: minutes by kind, and how many of them ran a kind again
        out['compute'] = {v: compute(current_session(run.root, v)[0].parent) for v in run.videos()}
    return out


def check_review(batch, case):
    from .repair import review_problems
    run = Run(batch)
    value = run.state.get('repairs', {}).get(case)
    if not value or not value['attempts']:
        raise ValueError(f'{case}: no upstream review of it has started')
    found, resolution = review_problems(run, value, value['attempts'][-1])
    return dict(case=case, ok=not found, missing=found, choice=(resolution or {}).get('choice'))


def check(batch, stage, item):
    """What the item's current attempt still lacks: of the stage's acceptance, or, for a task made of legs before its
    last one, of the leg it is on (what its session is asked to finish)."""
    from . import legs
    from .accept import problems
    run = Run(batch)
    record = run.entry(stage)['items'][item]
    if not record['attempts']:
        raise ValueError(f'{stage}/{item} has not started')
    attempt = record['attempts'][-1]
    leg = run.open_leg(stage, item, attempt)
    if leg:
        found = legs.gaps(run, stage, item, leg)
        return dict(stage=stage, item=item, leg=leg.id, ok=not found, missing=found,
                    then='这一段齐了：更新 notes 后结束本轮，流水线开下一段的会话' if not found else None)
    found = problems(run, run.stages[stage], item, attempt)
    return dict(stage=stage, item=item, ok=not found, missing=found)


def retry(batch, recheck=()):
    changed = Run(batch).retry(recheck)
    return dict(changed=changed, next=f'start the loop again with the batch job.sh (a new job name): pipeline run {batch}')


def frames(video, out, numbers):
    import cv2
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    wanted, cap, i, written = set(numbers), cv2.VideoCapture(str(video)), 0, []
    while wanted:
        ok, image = cap.read()
        if not ok:
            break
        if i in wanted:
            cv2.imwrite(str(out / f'{i:06d}.png'), image)
            written.append(str(out / f'{i:06d}.png'))
            wanted.discard(i)
        i += 1
    cap.release()
    return dict(frames=written, missing=sorted(wanted))


def main():
    parser = argparse.ArgumentParser(description=DOC, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    c = sub.add_parser('init'); c.add_argument('batch'); c.add_argument('--fixed', default='')
    c.add_argument('--mesh'); c.add_argument('--measured', help='measured lengths of the object (shared_object_scale.metric)')
    c.add_argument('--frozen-assets', help='path to frozen_assets/lock.json for incremental expansion onto frozen scene+asset')
    c.add_argument('--backend', default='agy', choices=('agy', 'codex', 'claude'))
    c.add_argument('--video-backend', choices=('codex', 'agy', 'claude'),
                   help='backend for P11 per-video post-processing (TV); defaults to codex (HMH_SOL_MODEL)')
    c.add_argument('--no-legs', action='store_true')
    c = sub.add_parser('run'); c.add_argument('batch'); c.add_argument('--every', type=float, default=5)
    c = sub.add_parser('status'); c.add_argument('batch')
    c = sub.add_parser('watch', help='notify an external supervisor only on errors, unresolved blockers or completion')
    c.add_argument('batch'); c.add_argument('--every', type=float, default=10)
    c.add_argument('--once', action='store_true')
    c.add_argument('--stale-after', type=float, default=0, help='optional coordinator heartbeat timeout in seconds; 0 disables')
    c.add_argument('--notify', nargs=argparse.REMAINDER, required=True, help='receiver argv; event JSON is passed on stdin')
    c = sub.add_parser('usage'); c.add_argument('batch')
    c.add_argument('--sessions', action='store_true', help="each session's requests, context size and cache rewrites")
    c = sub.add_parser('retry'); c.add_argument('batch'); c.add_argument('--recheck', nargs='*', default=[])
    c = sub.add_parser('check'); c.add_argument('batch'); c.add_argument('stage'); c.add_argument('--item', default='batch')
    c = sub.add_parser('check-review'); c.add_argument('batch'); c.add_argument('case')
    c = sub.add_parser('compute'); c.add_argument('batch'); c.add_argument('step'); c.add_argument('--item', default='batch')
    c.add_argument('--attempt', required=True)
    c = sub.add_parser('frames'); c.add_argument('video'); c.add_argument('out'); c.add_argument('--frames', type=int, nargs='+', required=True)
    c = sub.add_parser('compare'); c.add_argument('a'); c.add_argument('b'); c.add_argument('out')
    a = parser.parse_args()
    if a.command == 'init':
        result = init(a.batch, [m for m in a.fixed.split(',') if m], a.mesh, a.measured, a.backend,
                      False if a.no_legs else None, a.video_backend, a.frozen_assets)
    elif a.command == 'run':
        result = dict(failed=Run(a.batch).loop(a.every))
    elif a.command == 'status':
        result = status(a.batch)
    elif a.command == 'watch':
        from .supervision import watch
        result = watch(a.batch, a.notify, a.every, a.once, a.stale_after)
    elif a.command == 'usage':
        result = usage(a.batch, a.sessions)
    elif a.command == 'retry':
        result = retry(a.batch, a.recheck)
    elif a.command == 'check':
        result = check(a.batch, a.stage, a.item)
    elif a.command == 'check-review':
        result = check_review(a.batch, a.case)
    elif a.command == 'compute':
        from .compute import main as compute
        sys.exit(compute(a.batch, a.step, a.item, a.attempt))
    elif a.command == 'frames':
        result = frames(a.video, a.out, a.frames)
    else:
        from .compare import compare
        result = compare(a.a, a.b, a.out)
    print(json.dumps(result, ensure_ascii=False, indent=1, default=str))
    if a.command == 'watch' and result.get('notification_error'):
        sys.exit(1)


if __name__ == '__main__':
    main()
