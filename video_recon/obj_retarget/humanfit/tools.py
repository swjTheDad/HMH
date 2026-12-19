"""The keys bench's looking tools as commands (docs/HUMANFIT.md, What the agent does): each hold's time board, the
object's named places, a bench hand carried over its hold. They write boards into the bench and print where."""
import json
from pathlib import Path

from .keys import open_bench, read


def bench_holds(bench):
    from .holds import find
    return find(bench.states, list(bench.keys.values()))


def timelines(out, side=None, device='cuda'):
    """BENCH/timeline/HOLD.jpg for each hold (timeline.py)."""
    from .timeline import board
    _, bench = open_bench(out, device)
    rows = []
    for hold in bench_holds(bench):
        if side and hold['side'] != side:
            continue
        path = board(bench, hold['side'], hold, Path(out) / 'timeline' / f"{hold['id']}.jpg")
        rows.append(dict(hold=hold['id'], side=hold['side'], frames=hold['frames'], board=str(path)))
    return rows


def regions(out, device='cuda', frames=None):
    """BENCH/regions.jpg (the object at the first, middle and last holding frames and from either side, its faces and
    bands named) and BENCH/regions.json (what each name is: regions.Regions.describe)."""
    from .regions import board
    _, bench = open_bench(out, device)
    holds = bench_holds(bench)
    selected = frames
    frames = sorted({h['frames'][0] for h in holds} | {(h['frames'][0] + h['frames'][1]) // 2 for h in holds} | {h['frames'][1] for h in holds})
    frames = [frames[0], frames[len(frames) // 2], frames[-1]] if frames else [len(bench.K) // 2]
    frames = list(dict.fromkeys(selected if selected is not None else frames))
    from .pixel_regions import contact_board
    anchors = contact_board(bench, frames, out)
    path = board(bench, bench.regions, frames, Path(out) / 'regions.jpg')
    described = dict(bench.regions.describe(), frames=frames, names=bench.regions.names())
    (Path(out) / 'regions.json').write_text(json.dumps(described, indent=1))
    return dict(board=str(path), json=str(Path(out) / 'regions.json'), names=described['names'], pixel_anchors=anchors)


def carried(out, name, frames=None, compare=(), device='cuda', count=12):
    """BENCH/NAME/carried.jpg: the entry's hand carried with the object over its hold (or `frames`, first and last),
    and BENCH/NAME/curves.png with the entries in `compare` (carry.py). Per frame: off the reading, the thumb hidden."""
    from .carry import board, curves
    from .holds import spread
    _, bench = open_bench(out, device)
    hand = bench.hand(name).restore(read(Path(out) / name / 'state.json'))
    side, f = hand.key['side'], int(hand.key['frame'])
    if frames:
        a, b = frames
    else:
        hold = next((h for h in bench_holds(bench) if h['side'] == side and h['frames'][0] <= f <= h['frames'][1]), None)
        a, b = hold['frames'] if hold else (max(0, f - 20), min(len(bench.K) - 1, f + 20))
    by = bench.readings(side)
    measured = board(bench, hand, [int(x) for x in spread(a, b, count)], Path(out) / name / 'carried.jpg', by)
    others = [bench.hand(n).restore(read(Path(out) / n / 'state.json')) for n in compare if n]
    curves(bench, [hand] + others, list(range(a, b + 1)), Path(out) / name / 'curves.png', by)
    return dict(board=str(Path(out) / name / 'carried.jpg'), curves=str(Path(out) / name / 'curves.png'), frames=[a, b],
                per_frame={g: dict(off=m['off'], thumb_hidden=m['hidden']['thumb']) for g, m in measured.items()})
