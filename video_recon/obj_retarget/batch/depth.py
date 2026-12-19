"""`batch depth`: every video whose handoff has no seed board beside it gets one (video_task/depth.py): a handoff built
on MoGe depth in the main preparation (P6) only its board; one still on DA3 depth gets MoGe depth scaled onto the
scene and an FP seed tracked on it first. Each video runs on its own card, under that card's lock (the jobs' and the
workflow's) and with its Blender instance; the cards run in parallel. batch.json then names the new handoffs (the old
one stays as handoff_da3, or handoff_prepared when it was already on MoGe) and the prompts are written again. Per video: main/depth/<id>/ and main/depth/<id>.log, or
<id>_v002 and so on when an earlier run's folder is there (a new asset sends a video through again)."""
import fcntl
import subprocess
from concurrent.futures import ThreadPoolExecutor

from ..workflow.io import read
from .gpus import LOCKS, ensure_blender, environment


def pending(batch, videos=None):
    """The videos whose handoff has no seed board beside it: prepared on DA3 depth (swapped here) or on MoGe from the
    start (only the board)."""
    from pathlib import Path
    todo = []
    for vid, row in batch.videos.items():
        if videos and vid not in videos:
            continue
        if not row.get('handoff'):
            raise ValueError(f'{vid} has no handoff yet (batch collect after the main preparation)')
        if not (Path(row['handoff']).parent / 'seed_board' / 'board.jpg').is_file():
            todo.append(vid)
    return todo


def fresh(folder, vid):
    """folder/<id>, or <id>_v002 and so on when earlier runs' are there: each run keeps its own."""
    out, k = folder/vid, 1
    while out.exists():
        k += 1
        out = folder/f'{vid}_v{k:03d}'
    return out


def derive(batch, vid):
    """One video on its card; returns (result, None) or (None, error)."""
    env, c = environment(batch, vid)
    folder = batch.root/'main'/'depth'
    out = fresh(folder, vid)
    log = folder/f'{out.name}.log'
    LOCKS.mkdir(parents=True, exist_ok=True)
    with open(LOCKS/(c['uuid'] + '.lock'), 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)                   # after the card's running job or model run
        ensure_blender(c)
        with open(log, 'w') as stream:
            code = subprocess.run([batch.python, '-B', '-m', 'obj_retarget.video_task.depth', batch.video(vid)['handoff'],
                                   str(out)], env=env, stdout=stream, stderr=subprocess.STDOUT).returncode
    return (read(out/'result.json'), None) if code == 0 else (None, f'exit {code}; see {log}')


def run(batch, videos=None):
    from . import prompts
    todo = pending(batch, videos)
    (batch.root/'main'/'depth').mkdir(parents=True, exist_ok=True)
    cards = {}
    for vid in todo:
        cards.setdefault(batch.video(vid)['gpu'], []).append(vid)
    done, failed = {}, {}

    def card(vids):
        for vid in vids:
            result, error = derive(batch, vid)
            if error:
                failed[vid] = error
            else:
                done[vid] = result
    with ThreadPoolExecutor(max(1, len(cards))) as pool:
        list(pool.map(card, cards.values()))

    def change(data):
        for vid, result in done.items():
            row = data['videos'][vid]
            row['handoff_prepared' if result.get('built_in') else 'handoff_da3'], row['handoff'] = row['handoff'], result['handoff']
    batch.update(change)
    return dict(done={vid: {k: r[k] for k in ('handoff', 'depth_board', 'seed_board', 'scale_median',
                                              'interpolated_frames', 'failed_frames') if k in r} for vid, r in done.items()},
                failed=failed, prompts=prompts.generate(batch),
                next='Open every depth_board (the object, the person and the floor at one depth) and seed_board '
                     '(lost track, wrong object, size or pose); write what you saw in main/report.md')
