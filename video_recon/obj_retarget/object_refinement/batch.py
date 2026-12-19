"""Completion across explicitly requested videos, using the same native flow."""
from pathlib import Path
from ..workflow.io import read, write
from .storage import sha
from .work import next_step


def status(manifest):
    value=read(manifest)
    if value.get('schema')!='object-refinement-batch/v1' or not value.get('items'):
        raise ValueError('Expected a nonempty object-refinement-batch/v1 manifest')
    items=value['items']
    if len({str(i['id']) for i in items})!=len(items):
        raise ValueError('Batch video ids must be unique')
    if len({str(Path(i['session']).resolve()) for i in items})!=len(items):
        raise ValueError('Each requested video needs its own session')
    rows=[]
    for item in items:
        progress=next_step(item['session'])
        rows.append(dict(id=item['id'],session=progress['session'],complete=progress['complete'],
            best=progress['best'],open_issues=progress['open_issues'],
            next=progress['next'],queue=progress['queue'],
            completion_review=progress.get('completion_review')))
    pending=[r for r in rows if not r['complete']]
    return dict(schema='object-refinement-batch-status/v1',
        manifest=dict(path=str(Path(manifest).resolve()),sha256=sha(manifest)),
        complete=not pending,continue_required=bool(pending),items=rows,
        next_video=pending[0]['id'] if pending else None,
        next='Continue the unfinished trajectory repair/review queue' if pending else 'All requested trajectories passed current full timeline reviews')


def finalize(manifest, output):
    result=status(manifest)
    if not result['complete']:
        raise ValueError('Unfinished trajectories: '+', '.join(str(r['id']) for r in result['items'] if not r['complete']))
    output=Path(output)
    if output.exists() and read(output)!=result:
        raise ValueError('Preserve historical batch completion; choose a new output')
    write(output,result)
    return dict(complete=True,definition=str(output.resolve()),items=len(result['items']))
