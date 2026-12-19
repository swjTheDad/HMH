"""Code problems found while working: conversations never edit the repository; they file an issue here, work
around it inside their own folder when they can, and carry on. Whoever maintains the code fixes and resolves it.

issues/NNNN.json: {id, video, title, details, files, severity, state (open|resolved), created, resolution}"""
import time
from pathlib import Path

from ..workflow.io import read, write, locked

SEVERITY = ('blocker', 'wrong_result', 'friction')


def path(batch, number):
    return batch.root/'issues'/f'{int(number):04d}.json'


def add(batch, vid, title, details, files=(), severity='wrong_result'):
    if severity not in SEVERITY:
        raise ValueError('severity: ' + ', '.join(SEVERITY))
    if not title.strip() or not details.strip():
        raise ValueError('Give a title and the details: what you ran, what happened, what you expected')
    if vid not in (None, 'main'):
        batch.video(vid)
    folder = batch.root/'issues'; folder.mkdir(exist_ok=True)
    with locked(folder/'.lock'):
        number = 1 + max([int(p.stem) for p in folder.glob('[0-9]*.json')] or [0])
        value = dict(id=number, video=vid or 'main', title=title.strip(), details=details.strip(),
                     files=[str(Path(f).resolve()) for f in files], severity=severity, state='open', created=time.time())
        write(path(batch, number), value)
    return dict(issue=str(path(batch, number)), id=number,
                next='Work around it inside your own folder if you can (note how in your report), else stop that step')


def listing(batch, everything=False):
    rows = [read(p) for p in sorted((batch.root/'issues').glob('[0-9]*.json'))]
    return [r for r in rows if everything or r['state'] == 'open']


def resolve(batch, number, note):
    p = path(batch, number)
    value = read(p)
    value.update(state='resolved', resolution=dict(note=note, at=time.time()))
    write(p, value)
    return value
