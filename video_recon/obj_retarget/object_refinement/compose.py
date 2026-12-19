"""One run from a run and candidates of it that change different frames.

An audit gives a candidate per finding, each solved on its own window (the held, branch and mirror candidates).
Selecting one leaves the others' windows as they were, and solving all the windows together moved little (three held windows, the whole step refused for one window's outline). compose takes each candidate's changed frames
into the run and solves those windows once more together: their seams, the held points when given, and each window's
inside kept near its candidate (`hold`). The result is a run like any other: compare it, then select it or not.

request: {"run": RUN, "candidates": [RUN, ...], "id": optional (default: compose_ and the composition's digest),
"held_points": optional, "hold": optional, "options": {...}}"""
from pathlib import Path

import numpy as np

from ..workflow.io import read, write
from .storage import digest, sha

CHANGED = 1e-6          # a candidate changes a frame where its camera pose differs from the run's by more than this
                        # (a solve that found no better step leaves float noise of some 1e-8 on every frame)
FROZEN = ('scale', 'intrinsics', 'camera_to_world', 'frame_ids', 'fps')


def windows(frames):
    """[[first, last]] of consecutive frames."""
    out = []
    for f in sorted(int(x) for x in frames):
        if out and f == out[-1][1] + 1:
            out[-1][1] = f
        else:
            out.append([f, f])
    return out


def core(run, changed):
    """The frames a candidate was asked to change: its request's intervals (an audit candidate's finding window), else
    every frame it changed. Its other changed frames are the halo its correction eased out over."""
    path = Path(run) / 'request.json'
    intervals = read(path).get('intervals') if path.is_file() else None
    if not intervals:
        return changed.copy()
    out = np.zeros(len(changed), bool)
    for a, b in intervals:
        out[a:b + 1] = True
    return out & changed if (out & changed).any() else out


def assign(moved, cores, names):
    """Per frame, the candidate whose pose the composed seed takes (-1: none). A frame in one candidate's core is its; in
    two cores it is a conflict (compare them and choose one); in halos only it goes to the candidate whose core is
    nearest. Adjacent windows' halos overlap (windows 39-52 and 66-135 both changed 55-63), and the joint solve
    of the composed windows re-solves the seam."""
    count, n = moved.shape
    both = np.flatnonzero(cores.sum(0) > 1)
    if len(both):
        i, j = np.flatnonzero(cores[:, both[0]])[:2]
        clash = both[cores[i, both] & cores[j, both]]
        raise ValueError(f'Candidates {names[i]} and {names[j]} both change frames {clash.min()}-{clash.max()}: compare them '
                         'and choose one')
    frames = np.arange(n); owner = np.full(n, -1)
    far = np.array([np.abs(frames[:, None] - np.flatnonzero(c)[None]).min(1) for c in cores], float)
    far[~moved] = np.inf
    touched = moved.any(0)
    owner[touched] = np.argmin(far[:, touched], 0)
    inside = cores.any(0); owner[inside] = np.argmax(cores[:, inside], 0)
    return owner


def compose(root, request):
    from .audit import CANDIDATE_HOLD
    from .review import resolve_run
    from .session import solve
    root = Path(root).resolve()
    r = read(request) if isinstance(request, (str, Path)) else dict(request)
    if not r.get('candidates'):
        raise ValueError('Name the candidate runs to compose')
    base = resolve_run(root, r['run'])
    with np.load(base / 'object_motion.npz', allow_pickle=False) as raw:
        z = dict(raw)
    n = len(z['poses_camera']); runs, moved, cores, motions = [], [], [], []
    for name in r['candidates']:
        run = resolve_run(root, name)
        with np.load(run / 'object_motion.npz', allow_pickle=False) as raw:
            c = dict(raw)
        for key in FROZEN:
            if not np.array_equal(c[key], z[key]):
                raise ValueError(f'Candidate {run.name} changed the frozen {key}')
        changed = np.abs(c['poses_camera'] - z['poses_camera']).reshape(n, -1).max(1) > CHANGED
        if not changed.any():
            raise ValueError(f'Candidate {run.name} changes no frame of {base.name} (an audit candidate with moved false is '
                             'the run itself): leave it out')
        runs.append(run); moved.append(changed); cores.append(core(run, changed)); motions.append(c['poses_camera'])
    owner = assign(np.array(moved), np.array(cores), [p.name for p in runs])
    poses, parts = z['poses_camera'].copy(), []
    for i, run in enumerate(runs):
        mine = np.flatnonzero(owner == i); poses[mine] = motions[i][mine]
        parts.append(dict(run=str(run), motion_sha256=sha(run / 'object_motion.npz'), frames=windows(mine)))
    seed_motion = dict(z, poses_camera=poses, poses_world=z['camera_to_world'] @ poses)
    out = root / 'composed' / digest([sha(base / 'object_motion.npz'), [p['motion_sha256'] for p in parts]])[:16]
    out.mkdir(parents=True, exist_ok=True)
    seed = out / 'object_motion.npz'
    if not seed.is_file():
        np.savez_compressed(seed, **seed_motion)
        write(out / 'composed.json', dict(run=str(base), motion_sha256=sha(base / 'object_motion.npz'), candidates=parts,
                                          seed_sha256=sha(seed)))
    solved = solve(root, dict(id=r.get('id') or f'compose_{out.name}', motion=str(seed), intervals=windows(np.flatnonzero(owner >= 0)),
                              hold=float(r.get('hold', CANDIDATE_HOLD)), options=dict(r.get('options', {})),
                              **({'held_points': r['held_points']} if r.get('held_points') else {})))
    return dict(solved, composed=str(out / 'composed.json'), windows=windows(np.flatnonzero(owner >= 0)),
                next='compare this run with the best on frames inside and next to every window, then select it or not')
