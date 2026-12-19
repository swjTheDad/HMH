"""Where every video of a batch stands: its stages, its running jobs, its open issues, its delivery."""
from pathlib import Path

from ..workflow.io import read
from . import issues, jobs


def video(batch, vid):
    row = batch.video(vid)
    out = dict(video=vid, gpu=row['gpu'], handoff=bool(row.get('handoff')))
    session = batch.session(vid)
    if not (session/'session.json').is_file():
        out.update(stage='not started' if row.get('handoff') else 'waiting for its handoff')
    else:
        from ..video_task.session import next_step
        try:
            step = next_step(session)
        except Exception as exc:                            # noqa: BLE001 - reported, never hidden
            out.update(stage='error', error=f'{type(exc).__name__}: {exc}')
        else:
            out.update(stage='delivered' if step['status'] == 'complete' else
                       ','.join(s['stage'] for s in step['next']) or 'waiting',
                       complete=len(step['complete']), stale=step['stale'])
            if step['status'] == 'complete':
                out['delivery'] = step.get('delivery')
                from ..video_task.session import result
                escalated = read(result(session, 'delivery')['manifest']).get('escalated')
                if escalated:
                    out.update(stage='delivered, needs review', escalated=escalated)
    running = [j for j in jobs.listing(batch, vid) if j['state'] not in jobs.DONE]
    if running:
        out['jobs'] = running
    open_issues = [i['id'] for i in issues.listing(batch) if i['video'] == vid]
    if open_issues:
        out['issues'] = open_issues
    report = batch.folder(vid)/'report.md'
    if report.is_file():
        out['report'] = str(report)
    return out


def summary(batch):
    rows = [video(batch, vid) for vid in batch.videos]
    main = dict(workflow=batch.data['main'].get('workflow'),
                handoffs=sum(1 for r in batch.videos.values() if r.get('handoff')), videos=len(rows))
    workflow = main['workflow']
    if workflow and (Path(workflow)/'workflow.json').is_file():
        from ..workflow.engine import Engine
        try:
            state = Engine(workflow).status()
            main.update(prepared=sum(e['ready'] for e in state['episodes']),
                        waiting=[(e['episode_id'], w['stage']) for e in state['episodes'] for w in e['waiting']],
                        failed=[(e['episode_id'], f['stage']) for e in state['episodes'] for f in e['failed']])
        except Exception as exc:                            # noqa: BLE001
            main.update(error=f'{type(exc).__name__}: {exc}')
    delivered = sum(r['stage'].startswith('delivered') for r in rows)
    return dict(batch=str(batch.root), main=main, delivered=delivered, videos=rows,
                open_issues=[dict(id=i['id'], video=i['video'], severity=i['severity'], title=i['title'])
                             for i in issues.listing(batch)])


def table(value):
    """The summary as a few lines of text."""
    m = value['main']
    lines = [f"{value['batch']}",
             f"main: {m['handoffs']}/{m['videos']} handoffs" + (f", workflow {m['workflow']}" if m.get('workflow') else '') +
             (f", waiting {m['waiting']}" if m.get('waiting') else '') + (f", failed {m['failed']}" if m.get('failed') else ''),
             f"delivered {value['delivered']}/{len(value['videos'])}"]
    for r in value['videos']:
        extra = []
        if r.get('stale'):
            extra.append('stale ' + ','.join(r['stale']))
        if r.get('jobs'):
            extra.append('jobs ' + ','.join(f"{j['name']}({j['state']})" for j in r['jobs']))
        if r.get('issues'):
            extra.append('issues ' + ','.join(map(str, r['issues'])))
        if r.get('error'):
            extra.append(r['error'])
        lines.append(f"  {r['video']:<24} gpu {r['gpu']:<2} {r['stage']:<28} " + '; '.join(extra))
    for i in value['open_issues']:
        lines.append(f"  issue {i['id']} [{i['severity']}] {i['video']}: {i['title']}")
    return '\n'.join(lines)
