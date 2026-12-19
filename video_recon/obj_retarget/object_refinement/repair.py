"""A trajectory the object's print contradicts, solved again from several starts.

The alike poses of a near-symmetric object draw one outline, so a solve that starts on the wrong one keeps it: a box
that turned the wrong way ends with a face on the side opposite to where the video shows it, and a local solve from
that run cannot climb back over the half turn. The print seen in the image alone
(observations.py) says where it went wrong and where it is right.

- Windows: each stretch of frames whose observations the run contradicts (observations.consistency: the feature shown
  elsewhere, its face turned away, or not seen where the run shows it plainly), from the last frame before it where a
  feature agrees (else the moving frame after a static interval, or the shot's start) to the first after it (else the
  shot's end), a static interval it reaches taken whole.
- Keys: at the window's frames that show a feature, poses fitted from every coarse orientation (the 24 turns of a cube
  in the object's frame, about its centre): the outline re-associated each pass, the marks pulling the feature's centre
  to where it shows and its face toward the camera. The distinct fits that agree with the marks are the frame's keys.
- Seeds: per alike pose of a static interval ending the window (or the window's fixed end), the sequence of keys that
  turns the object least between them (summed squared turn over the frames between, plus each key's misfit), bridged
  by the rotation spline through them (window.rotation_bridge) with the image path of the run kept between keys. The
  run itself is a seed too.
- Each seed's window is solved with the marks (session.solve; a solve binds the session's observations) and the
  candidates ranked: fewest contradicted frames (elsewhere, away), then fewest unseen, physically valid, then score.
  Every candidate is kept with its numbers; status repaired when the best contradicts no present observation and is
  physically valid, else unresolved: view the candidates, register another feature, or route upstream.

request: {"id", "run", "windows": optional [[a, b]], "options": REPAIR overrides}. Windows are solved in turn, each
from the best of the one before. Returns the record (ROOT/repairs/ID.json) with the best run.

Where the print says too little (a small faint logo the observation cannot follow, a rest the person hides), the agent
chooses key poses by eye instead: {"action": "boards"} draws each frame's pose turned about an axis of the mesh (key_boards),
{"action": "keys"} holds the chosen turns while the window between them is solved again (fix_keys). A pickup that one
feature alone leaves turned a corner off comes out this way: another print moving across the silhouette tells the
turn.
"""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ..workflow.io import read, write

KEY = dict(passes=3, evaluations=40, rotation_step_deg=3.)
# A chosen key is refined on the outline (and the marks) turning at most rotation_step_deg per pass, then seated on what
# it touches: the outline is weak on a box whose faces are nearly as wide (free to turn far, it pulls keys tens of
# degrees off their chosen turns and the bridge between them jumps), and a rest turned about its own axis dips into
# the floor.
FACE_COLOURS = [(.25, .8, .25), (1., .55, .1), (.2, .85, .9), (.9, .2, .9), (.95, .9, .2), (.6, .6, .6)]   # +X -X +Y -Y +Z -Z
REPAIR = dict(join=6, every=2, passes=3, evaluations=40, rotation_step_deg=30., distinct_deg=15., turn=1., seeds=2,
              outer_iterations=24, hold=0.)
# join: contradicted frames this close form one stretch. every: a key at every this many frames that show a feature
# (and the first and last). passes, evaluations, rotation_step_deg: a key's fit (outline re-associations, solver steps
# each, the bound on a step's turn). distinct_deg: fits closer than this are one key. turn: weight of the squared turn
# (radians per frame) between keys against a key's misfit. seeds: the least costly sequences solved (besides the run;
# the others, an end turned over on its way, cost a solve each to refuse). outer_iterations, hold: the window's solve
# (hold 0: none; the marks keep the evidence, the static tether the rest pose).


def cube():
    """The 24 proper rotations that take the axes onto the axes."""
    out = []
    for p in ((0, 1, 2), (1, 2, 0), (2, 0, 1), (0, 2, 1), (2, 1, 0), (1, 0, 2)):
        for signs in np.ndindex(2, 2, 2):
            M = np.zeros((3, 3)); M[np.arange(3), p] = np.where(np.array(signs), -1., 1.)
            if np.linalg.det(M) > 0:
                out.append(M)
    return out


def turned(pose, centre, axis, degrees):
    """A camera pose turned about an axis of the mesh through the object's centre (object frame) by degrees."""
    out = pose.copy(); c = pose[:3, :3] @ centre + pose[:3, 3]
    out[:3, :3] = pose[:3, :3] @ Rotation.from_rotvec(np.eye(3)[axis] * np.deg2rad(degrees)).as_matrix()
    out[:3, 3] = c - out[:3, :3] @ centre
    return out


def contradicted(check):
    """{frame: [kinds]} the run's consistency (observations.consistency) finds against the observations."""
    out = {}
    for c in check.values():
        for kind in ('elsewhere', 'away', 'unseen'):
            for f in c[kind]:
                out.setdefault(f, []).append(kind)
    return out


def windows(check, record, n, static, cuts, join):
    """[[a, b]] around each stretch of contradicted frames (module docstring)."""
    bad = sorted(contradicted(check))
    if not bad:
        return []
    agree = sorted({x['frame'] for name, c in check.items() for x in record['features'][name] if x['state'] == 'present'}
                   - set(bad))
    shot_start = lambda f: max([0] + [c for c in cuts if c <= f])
    shot_end = lambda f: min([n] + [c for c in cuts if c > f]) - 1
    stretches = []
    for f in bad:
        if stretches and f - stretches[-1][1] <= join + 1 and shot_start(f) == shot_start(stretches[-1][1]):
            stretches[-1][1] = f
        else:
            stretches.append([f, f])
    out = []
    for c0, c1 in stretches:
        before = [f for f in agree if shot_start(c0) <= f < c0] + [b + 1 for a, b in static if shot_start(c0) <= b < c0]
        after = [f for f in agree if c1 < f <= shot_end(c1)]
        a, b = whole(max(before, default=shot_start(c0)), min(after, default=shot_end(c1)), static)
        if out and a <= out[-1][1]:
            out[-1] = list(whole(out[-1][0], max(out[-1][1], b), static))
        else:
            out.append([a, b])
    return out


def whole(a, b, static):
    """The window [a, b] widened to every rest it reaches into, whole: a rest is one pose, rebuilt with its window or not
    at all (rotation_bridge refuses part of one, and a window can begin at an agreeing frame inside a rest)."""
    widened = True
    while widened:
        widened = False
        for lo, hi in static:
            if lo <= b and a <= hi and (a > lo or b < hi):
                a, b, widened = min(a, lo), max(b, hi), True
    return a, b


def fit_key(z, f, start, marks, source, extent, o):
    """The pose at frame f fitted from a start (camera pose): outline and marks (None: the outline alone), translation
    and turn free. (pose, iou, mark misfit, worst mark error in sizes, least face cosine)."""
    from .solver import solve_step, mark_residual, DEFAULTS
    from .source import pack
    cameras = z['camera_to_world']; inv = np.linalg.inv(cameras); n = len(cameras)
    mapping = np.full(n, -1); mapping[f] = 0
    world = cameras @ z['poses_camera']; world[f] = cameras[f] @ start
    empty = np.zeros((0, 3), int)
    for _ in range(o['passes']):
        rows = source.evaluate(inv @ world, [f])
        world, _ = solve_step(world, cameras, pack(rows, source.obs['K'], source.confidence, [f]), extent, float(z['fps']),
                              mapping, empty, empty.reshape(0, 4), None,
                              dict(inner_evaluations=o['evaluations'], rotation_step_deg=o['rotation_step_deg'],
                                   translation_step=.2, acceleration=0., jerk=0., prior=.01), marks=marks)
    pose = inv[f] @ world[f]
    iou = float(source.evaluate(inv @ world, [f])[0]['iou'])
    if marks is None:
        return pose, iou, 0., 0., 1.
    camera = np.repeat(pose[None], n, 0)
    r = mark_residual(camera, marks, DEFAULTS['marks_sigma'], DEFAULTS['marks_facing'])
    point = np.einsum('ij,nj->ni', pose[:3, :3], marks['local']) + pose[:3, 3]
    uv = point @ marks['K'][f].T
    error = np.linalg.norm(uv[:, :2] / uv[:, 2:] - marks['pixels'], axis=1) / marks['size']
    cosine = -np.einsum('ij,nj,ni->n', pose[:3, :3], marks['normal'], point) / np.linalg.norm(point, axis=1)
    misfit = DEFAULTS['marks_score'] * float(np.sum(r ** 2) / marks['weight'].sum())
    return pose, iou, misfit, float(error.max()), float(cosine.min())


def keys(z, frames, marks, source, extent, centre, o):
    """{frame: [(cost, camera pose)]}: per frame the distinct fits from the 24 cube turns that agree with its marks
    (observations.CONSISTENT), least costly first (1 - IoU plus the mark misfit); frames without one are left out."""
    from .observations import CONSISTENT
    from .session import angle
    out = {}
    for f in frames:
        here = dict(marks, **{k: marks[k][marks['frame'] == f] for k in ('frame', 'local', 'normal', 'pixels', 'size', 'weight', 'name')})
        P = z['poses_camera'][f]; c = P[:3, :3] @ centre + P[:3, 3]; fits = []
        for G in cube():
            start = P.copy(); start[:3, :3] = P[:3, :3] @ G; start[:3, 3] = c - start[:3, :3] @ centre
            pose, iou, misfit, error, cosine = fit_key(z, f, start, here, source, extent, o)
            if error <= CONSISTENT['error'] and cosine >= CONSISTENT['facing']:
                fits.append((1 - iou + misfit, pose))
        kept = []
        for cost, pose in sorted(fits, key=lambda x: x[0]):
            if all(angle(pose[:3, :3], q[:3, :3]) > o['distinct_deg'] for _, q in kept):
                kept.append((cost, pose))
        if kept:
            out[f] = kept
    return out


def sequences(z, a, b, keyed, ends, turn):
    """Per end state, the least costly sequence of keys from the fixed start a to it: [(cost, {frame: camera pose})].
    ends: [(frame, camera pose)] the window's end may take (a static pose's alike poses, the run's pose at a fixed end;
    empty for a free end). Cost: each key's cost plus turn times the squared turn between consecutive keys (radians)
    over the frames between them."""
    cameras = z['camera_to_world']
    world = lambda f, P: (cameras[f] @ P)[:3, :3]
    rot = lambda A, B: Rotation.from_matrix(A.T @ B).magnitude()
    layers = [[(a, 0., z['poses_camera'][a])]] + [[(f, c, P) for c, P in keyed[f]] for f in sorted(keyed) if a < f < b]
    if ends:
        layers.append([(f, 0., P) for f, P in ends])
    best = [(0., [layers[0][0]])]
    for layer in layers[1:]:
        best = [min(((c + node[1] + turn * rot(world(path[-1][0], path[-1][2]), world(node[0], node[2])) ** 2
                      / max(node[0] - path[-1][0], 1), path + [node]) for c, path in best), key=lambda x: x[0])
                for node in layer]
    return [(c, {f: P for f, _, P in path[1:]}) for c, path in sorted(best, key=lambda x: x[0])]


def repair(root, request):
    import trimesh
    from ..render import Renderer
    from .audit import alike_turns
    from .observations import evidence, marks as surface_marks, consistency
    from .review import resolve_run
    from .session import inputs, solve
    from .source import Source
    from .solver import DEFAULTS
    from .storage import source_identity
    from .window import rotation_bridge
    root = Path(root).resolve(); s, p = inputs(root)
    r = read(request) if isinstance(request, (str, Path)) else dict(request)
    o = dict(REPAIR, **(r.get('options') or {}))
    record, binding = evidence(root)
    if record is None:
        raise ValueError('No surface observations: identity propose/register/observe first')
    run = resolve_run(root, r['run'])
    states = read(p['states']); static = states.get('static_intervals', []); cuts = states.get('cuts', [])
    mesh = trimesh.load(p['mesh'], force='mesh', process=False)
    with np.load(p['observations'], allow_pickle=False) as raw:
        obs = dict(raw)
    history = []
    with np.load(run / 'object_motion.npz', allow_pickle=False) as raw:
        z = dict(raw)
    scale = float(z['scale']); extent = float(max(mesh.extents) * scale); centre = mesh.vertices.mean(0) * scale
    n = len(z['poses_camera']); cameras = z['camera_to_world']
    marks = surface_marks(root, scale, z['intrinsics'], cameras)
    turns = alike_turns(mesh.vertices, mesh.faces)
    check = lambda poses: consistency(root, poses, scale, z['intrinsics'], obs['masks'], obs['people'])
    first = check(z['poses_camera'])
    todo = ([list(whole(int(a), int(b), static)) for a, b in r['windows']] if r.get('windows') else
            windows(first, record, n, static, cuts, o['join']))
    size = list(obs['masks'].shape[2:0:-1])
    best_run = run
    with Renderer(p['mesh'], scale, [384, 384]) as renderer:
        source = Source(obs, renderer, root / 'cache' / 'source', source_identity(s, scale, size), DEFAULTS['samples'],
                        mesh.vertices * scale, scene=p['scene'])
        for index, (a, b) in enumerate(todo):
            with np.load(best_run / 'object_motion.npz', allow_pickle=False) as raw:
                z = dict(raw)
            lo = next((lo for lo, hi in static if a < lo and hi == b), None)
            shown = sorted({int(f) for f in marks['frame'] if a + 1 < f < (b - 1 if lo is None else lo)})
            frames = sorted(set(shown[::o['every']]) | set(shown[-1:]))
            keyed = keys(z, frames, marks, source, extent, centre, o)
            if lo is not None:                  # a static interval ends the window: any of its alike poses (about the
                P = z['poses_camera'][lo]       # mesh's origin, which its symmetries keep)
                ends = [(lo, np.r_[np.c_[P[:3, :3] @ T, P[:3, 3]], [[0, 0, 0, 1]]]) for T in turns]
            elif b < n - 1 and b + 1 not in cuts:
                ends = [(b, z['poses_camera'][b])]
            else:
                ends = []
            seeds = [('run', None, None)]
            ranked = sequences(z, a, b, keyed, ends, o['turn'])
            for k, (cost, chosen) in enumerate(ranked[:o['seeds']]):
                anchors = {f: P for f, P in chosen.items() if f not in (a, a + 1, b - 1, b)}
                if not ends and anchors:        # a free end keeps the last key's pose, not the run's
                    anchors[b] = anchors[max(anchors)]
                if not anchors:
                    continue
                poses = rotation_bridge(z, (a, b), anchors, static, absolute_translation=True, image_translation=True)
                seeds.append((f'keys{k}', cost, poses))
            candidates = []
            for name, cost, poses in seeds:
                motion = best_run / 'object_motion.npz'
                if poses is not None:
                    folder = root / 'seeds'; folder.mkdir(exist_ok=True)
                    motion = folder / f"{r['id']}_{index}_{name}.npz"
                    np.savez_compressed(motion, **dict(z, poses_camera=poses, poses_world=cameras @ poses))
                solved = solve(root, dict(id=f"{r['id']}_{index}_{name}", motion=str(motion), intervals=[[a, b]],
                                          options=dict(outer_iterations=o['outer_iterations']),
                                          **({'hold': o['hold']} if o['hold'] else {})))
                report = read(Path(solved['run']) / 'report.json')
                with np.load(Path(solved['run']) / 'object_motion.npz', allow_pickle=False) as raw:
                    after = check(raw['poses_camera'])
                bad = contradicted(after)
                candidates.append(dict(seed=name, seed_cost=cost, run=solved['run'], score=report['after'],
                                       contradicted=sorted(f for f, k in bad.items() if set(k) & {'elsewhere', 'away'}),
                                       unseen=sorted(f for f, k in bad.items() if 'unseen' in k),
                                       physical_failed_frames=report['physical_failed_frames'], surface=after))
            candidates.sort(key=lambda c: (len(c['contradicted']), len(c['unseen']), bool(c['physical_failed_frames']),
                                           c['score']['total']))
            best = candidates[0]
            history.append(dict(window=[a, b], key_frames=frames, keys={str(f): len(v) for f, v in keyed.items()},
                                ends=len(ends), sequence_costs=[round(c, 4) for c, _ in ranked], candidates=candidates,
                                best=best['run']))
            best_run = Path(best['run'])
    final = history[-1]['candidates'][0] if history else None
    status = ('nothing_to_repair' if not history else
              'repaired' if not final['contradicted'] and not final['physical_failed_frames'] else 'unresolved')
    out = dict(schema='object-surface-repair/v1', request=r, run=str(run), binding=binding, options=o, before=first,
               windows=history, best=str(best_run), status=status,
               next=('compare the best with the run on every window (mesh against video), then select it' if status == 'repaired' else
                     'view the candidates on each window; register another feature at a frame one already agrees on, '
                     'observe, and repair again, or route upstream' if status == 'unresolved' else 'nothing contradicts the observations'))
    folder = root / 'repairs'; folder.mkdir(exist_ok=True)
    write(folder / f"{r['id']}.json", out)
    return dict(record=str(folder / f"{r['id']}.json"), status=status, best=str(best_run),
                windows=[dict(window=h['window'], best=h['best'], candidates=[
                    dict(seed=c['seed'], run=c['run'], contradicted=len(c['contradicted']), unseen=len(c['unseen']),
                         physical=len(c['physical_failed_frames']), total=round(c['score']['total'], 4)) for c in h['candidates']])
                         for h in history])


def session_parts(root, run):
    """(inputs, paths, motion, mesh, scale, extent, centre, physics) of a run of the session."""
    import trimesh
    from .session import inputs
    from ..workflow.object_environment import EnvironmentPriors
    s, p = inputs(root)
    with np.load(Path(run) / 'object_motion.npz', allow_pickle=False) as raw:
        z = dict(raw)
    mesh = trimesh.load(p['mesh'], force='mesh', process=False); scale = float(z['scale'])
    return (s, p, z, mesh, scale, float(max(mesh.extents) * scale), mesh.vertices.mean(0) * scale,
            EnvironmentPriors(p['environment_priors'], mesh, scale, z['camera_to_world']))


FACE_NAMES = ['+X', '-X', '+Y', '-Y', '+Z', '-Z']


class Panels:
    """Drawing a run's poses for choosing and adjusting keys: the source crop with the mesh's outline, where each registered
    feature is put (magenta, filled when it faces the camera) and where it shows (green), beside the mesh alone with its
    six faces coloured (FACE_COLOURS, in the mesh's own axes)."""

    def __init__(self, root, p, z, mesh, scale, frames):
        from ..video_frames import read_frames
        from .identity import features
        self.root, self.z = root, z
        self.V, self.F = np.asarray(mesh.vertices) * scale, np.asarray(mesh.faces)
        self.side = np.full(len(self.F), 5)
        for i in range(5):
            self.side[mesh.face_normals @ (np.eye(3)[i // 2] * (1 - 2 * (i % 2))) > .7] = i
        self.features = features(root, scale)
        self.where = {m['name']: FACE_NAMES[int(np.argmax([m['normal'] @ (np.eye(3)[i // 2] * (1 - 2 * (i % 2))) for i in range(6)]))]
                      for m in self.features}
        observed = Path(root) / 'surface_observations.json'
        import json
        self.observed = json.loads(observed.read_text())['features'] if observed.is_file() else {}
        self.images = read_frames(p['video'], frames)
        self.k = self.images[frames[0]].shape[1] / (2 * z['intrinsics'][0][0, 2])

    def K(self, f):
        return self.z['intrinsics'][f] * np.array([[self.k], [self.k], [1]])

    def legend(self):
        return ', '.join(f'{n} {c}' for n, c in zip(FACE_NAMES, ('green', 'orange', 'cyan', 'magenta', 'yellow', 'grey'))) + ''.join(
            f'; {name} on {face}' for name, face in self.where.items())

    def cell(self, f, pose, title, height=300, margin=40, crop=None):
        import cv2
        from ..humanfit.render import render
        K = self.K(f); v = self.V @ pose[:3, :3].T + pose[:3, 3]; im = self.images[f].copy()
        drawn = render([(v, self.F[self.side == g], FACE_COLOURS[g]) for g in range(6) if np.any(self.side == g)], K, np.eye(3),
                       np.zeros(3), im.shape[1::-1], background=np.full_like(im, 245), alpha=1.)
        outline, _ = cv2.findContours((np.abs(drawn.astype(int) - 245).sum(2) > 0).astype(np.uint8), cv2.RETR_EXTERNAL,
                                      cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(im, outline, -1, (0, 140, 255), 1)
        for m in self.features:
            cam = m['points'] @ pose[:3, :3].T + pose[:3, 3]; q = cam @ K.T; q = (q[:, :2] / q[:, 2:]).round().astype(np.int32)
            if (pose[:3, :3] @ m['normal']) @ (-cam.mean(0)) > 0:
                cv2.polylines(im, [q], True, (255, 0, 255), 2, cv2.LINE_AA)
            else:
                cv2.polylines(im, [q], True, (255, 0, 255), 1, cv2.LINE_4)
            x = self.observed.get(m['name'], [None] * (f + 1))[f]
            if x and x['state'] == 'present':
                cv2.polylines(im, [np.asarray(x['corners']).round().astype(np.int32)], True, (0, 220, 0), 1, cv2.LINE_AA)
        uv = v @ K.T; uv = uv[:, :2] / uv[:, 2:]
        x0, y0 = (uv.min(0) - margin).clip(0).astype(int); x1, y1 = (uv.max(0) + margin).astype(int)
        if crop is not None:
            x0, y0, x1, y1 = crop
        fit = lambda a: cv2.resize(a[y0:y1, x0:x1], (max(int((x1 - x0) * height / max(y1 - y0, 1)), 1), height), interpolation=cv2.INTER_CUBIC)
        cell = cv2.copyMakeBorder(np.concatenate([fit(im), fit(drawn)], 1), 22, 4, 2, 2, cv2.BORDER_CONSTANT, value=(40, 40, 40))
        cv2.putText(cell, title, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
        return cell

    def board(self, cells, path, head):
        import cv2
        width = max(c.shape[1] for c in cells)
        row = np.concatenate([cv2.copyMakeBorder(c, 0, 0, 0, width - c.shape[1], cv2.BORDER_CONSTANT, value=(40, 40, 40)) for c in cells], 1)
        top = np.full((24, row.shape[1], 3), 255, np.uint8)
        cv2.putText(top, head, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.imwrite(str(path), np.concatenate([top, row], 0), [cv2.IMWRITE_JPEG_QUALITY, 90])
        return str(path)


def edited(pose, K, steps):
    """A camera pose after signed controls in order (geometry.delta_pose: dx, dy in source pixels, axis and degrees about
    the object's own axes unless rotation_frame "camera", depth_fraction)."""
    from ..geometry import delta_pose
    for step in steps:
        step = dict(step); step.setdefault('rotation_frame', 'object')
        if set(step) - {'dx', 'dy', 'axis', 'degrees', 'depth_fraction', 'rotation_frame'}:
            raise ValueError(f'Unknown control in {step}: dx, dy, axis, degrees, depth_fraction, rotation_frame')
        pose = delta_pose(pose, K, **step)
    return pose


def key_boards(root, request):
    """{"run", "frames": [F, ...], "axis": a mesh axis (default its longest extent), "degrees": [...] (default -150 to 180
    by 30)} -> a board per frame (ROOT/repairs/keys/<digest>/fF.jpg): the run's pose turned about the axis through the
    object's centre by each angle and seated (Panels). A first look across the turns; adjust from the nearest with view."""
    from .review import resolve_run
    from .storage import digest
    root = Path(root).resolve(); r = read(request) if isinstance(request, (str, Path)) else dict(request)
    run = resolve_run(root, r['run'])
    _, p, z, mesh, scale, _, centre, physics = session_parts(root, run)
    axis = int(r.get('axis', int(np.argmax(mesh.extents))))
    degrees = [float(d) for d in r.get('degrees', range(-150, 181, 30))]
    frames = [int(f) for f in r['frames']]
    draw = Panels(root, p, z, mesh, scale, frames)
    out = root / 'repairs' / 'keys' / digest([str(run), frames, axis, degrees])[:16]; out.mkdir(parents=True, exist_ok=True)
    boards = [draw.board([draw.cell(f, physics.project_pose(f, turned(z['poses_camera'][f], centre, axis, d)), f'f{f} {d:+.0f} deg')
                          for d in degrees], out / f'f{f:03d}.jpg', f'turned about mesh axis {axis}: {draw.legend()}') for f in frames]
    return dict(boards=boards, axis=axis, degrees=degrees, faces=draw.where,
                next='view every board; adjust a frame with view {"frames": {F: [controls]}}, then keys')


def video(root, request):
    """{"runs": [RUN, ...] (a row each), "range": [a, b] (default the clip), "fps": 8} -> ROOT/repairs/video/<digest>.mp4:
    per frame each run's Panels cell (outline on the source, print put and seen, the mesh with its faces coloured), one
    crop for the whole range. The look at the whole of a trajectory."""
    import subprocess
    import tempfile
    import cv2
    from .review import resolve_run
    from .storage import digest
    root = Path(root).resolve(); r = read(request) if isinstance(request, (str, Path)) else dict(request)
    runs = [resolve_run(root, run) for run in r['runs']]
    parts = [session_parts(root, run) for run in runs]
    _, p, z, mesh, scale = parts[0][:5]
    n = len(z['poses_camera']); a, b = map(int, r.get('range', [0, n - 1]))
    out = root / 'repairs' / 'video'; out.mkdir(parents=True, exist_ok=True)
    path = out / (digest([[str(x) for x in runs], a, b])[:16] + '.mp4')
    folder = Path(tempfile.mkdtemp())
    poses = [part[2]['poses_camera'] for part in parts]
    V = np.asarray(mesh.vertices) * scale
    boxes = []
    for q in poses:                       # one crop: every run's projection over the range
        for f in range(a, b + 1):
            K = z['intrinsics'][f]; v = V @ q[f][:3, :3].T + q[f][:3, 3]; uv = v @ K.T; boxes.append(uv[:, :2] / uv[:, 2:])
    for start in range(a, b + 1, 60):
        frames = list(range(start, min(start + 60, b + 1)))
        draw = Panels(root, p, z, mesh, scale, frames)
        corners = np.concatenate(boxes) * draw.k
        crop = [*np.maximum(corners.min(0) - 30, 0).astype(int), *(corners.max(0) + 30).astype(int)]
        for f in frames:
            rows = [draw.cell(f, q[f], f'f{f} {run.name}', 360, 0, crop) for run, q in zip(runs, poses)]
            width = max(c.shape[1] for c in rows)
            image = np.concatenate([cv2.copyMakeBorder(c, 0, 0, 0, width - c.shape[1], cv2.BORDER_CONSTANT, value=(40, 40, 40)) for c in rows], 0)
            cv2.imwrite(str(folder / f'{f - a:05d}.png'), image)
    subprocess.run(['ffmpeg', '-y', '-v', 'error', '-framerate', str(r.get('fps', 8)), '-i', str(folder / '%05d.png'), '-vf',
                    'scale=trunc(iw/2)*2:trunc(ih/2)*2', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', str(path)], check=True)
    return dict(video=str(path), frames=[a, b], runs=[str(x) for x in runs], next='watch it whole; note every stretch that is off')


def view(root, request):
    """{"run", "frames": {F: [controls], ...}} (edited) -> per frame a board of the run's pose and the adjusted one
    (seated), close up, with the outline's IoU and each seen feature's error (in its observed sizes). Adjust by eye
    against the source, view again, and give the controls that match to keys."""
    from ..render import Renderer
    from .review import resolve_run
    from .solver import DEFAULTS
    from .source import Source
    from .storage import digest, source_identity
    root = Path(root).resolve(); r = read(request) if isinstance(request, (str, Path)) else dict(request)
    run = resolve_run(root, r['run'])
    s, p, z, mesh, scale, _, _, physics = session_parts(root, run)
    chosen = {int(f): list(steps) for f, steps in r['frames'].items()}
    draw = Panels(root, p, z, mesh, scale, sorted(chosen))
    with np.load(p['observations'], allow_pickle=False) as raw:
        obs = dict(raw)
    out = root / 'repairs' / 'view' / digest([str(run), {str(f): v for f, v in chosen.items()}])[:16]; out.mkdir(parents=True, exist_ok=True)
    boards, poses = [], {}
    with Renderer(p['mesh'], scale, [384, 384]) as renderer:
        source = Source(obs, renderer, root / 'cache' / 'source', source_identity(s, scale, list(obs['masks'].shape[2:0:-1])),
                        DEFAULTS['samples'], mesh.vertices * scale, scene=p['scene'])
        for f, steps in sorted(chosen.items()):
            before = z['poses_camera'][f]; after = physics.project_pose(f, edited(before, draw.K(f), steps))
            iou = [float(source.evaluate(np.repeat(q[None], f + 1, 0), [f])[0]['iou']) for q in (before, after)]
            errors = []
            for m in draw.features:
                x = draw.observed.get(m['name'], [None] * (f + 1))[f]
                if x and x['state'] == 'present':
                    size = np.sqrt(max(float(np.prod(np.ptp(np.asarray(x['corners']), 0))), 1.))
                    e = [float(np.linalg.norm(((m['points'].mean(0) @ q[:3, :3].T + q[:3, 3]) @ draw.K(f).T)[:2] /
                                             ((m['points'].mean(0) @ q[:3, :3].T + q[:3, 3]) @ draw.K(f).T)[2] - np.asarray(x['centre'])) / size)
                         for q in (before, after)]
                    errors.append(f"{m['name']} {e[0]:.2f}->{e[1]:.2f}")
            boards.append(draw.board([draw.cell(f, before, f'f{f} run  IoU {iou[0]:.3f}', 420, 25),
                                      draw.cell(f, after, f'f{f} adjusted  IoU {iou[1]:.3f}', 420, 25)],
                                     out / f'f{f:03d}.jpg', f'{steps}  {"; ".join(errors)}  | {draw.legend()}'))
            poses[str(f)] = dict(controls=steps, iou_before=round(iou[0], 4), iou_after=round(iou[1], 4), features=errors)
    return dict(boards=boards, frames=poses,
                next='adjust again until the outline and the print match the source; then keys {"keys": {F: {"controls": [...], "why"}}}')


def fix_keys(root, request):
    """{"run", "window": [a, b], "keys": {F: {"controls": [...] (view's) | "degrees", "axis" (default the longest), "refine":
    true, "why"}}, "reviewer"} -> the chosen poses as keys (KEY: refined a few degrees on the outline unless refine is
    false, seated), held exactly while the window is solved again:
    polish.publish (the rotation bridge through the keys, the window fit with the marks, seam repair, and every audit:
    physics, new temporal jumps, contradicted observations). Returns its result: applied, or the parent kept with the
    rejections to answer with other keys (fewer keys where the run already agreed; a key that turns a seen feature away)."""
    from ..render import Renderer
    from .observations import marks as surface_marks
    from .polish import publish, bound_change
    from .review import resolve_run
    from .solver import DEFAULTS, project_fixed
    from .source import Source
    from .storage import source_identity
    from .window import rotation_bridge
    root = Path(root).resolve(); r = read(request) if isinstance(request, (str, Path)) else dict(request)
    if not str(r.get('reviewer', '')).strip() or not r.get('keys'):
        raise ValueError('Name the reviewer and the keys chosen by eye')
    run = resolve_run(root, r['run'])
    s, p, z, mesh, scale, extent, centre, physics = session_parts(root, run)
    n = len(z['poses_camera']); a, b = map(int, r['window'])
    states = read(p['states']); static = states.get('static_intervals', [])
    chosen = {int(f): dict(v) for f, v in r['keys'].items()}
    seams = ([a, a + 1] if a else []) + ([b - 1, b] if b < n - 1 else [])
    if any(not a <= f <= b or f in seams for f in chosen):
        raise ValueError(f'Keys lie inside the window, off its seams {seams}')
    for lo, hi in static:
        if sum(lo <= f <= hi for f in chosen) > 1:
            raise ValueError(f'One key per static interval ({lo}-{hi}): it is one pose')
        if any(lo <= f <= hi for f in chosen) and not a <= lo <= hi <= b:
            raise ValueError(f'A keyed static interval ({lo}-{hi}) lies wholly inside the window')
    marks = surface_marks(root, scale, z['intrinsics'], z['camera_to_world'])
    with np.load(p['observations'], allow_pickle=False) as raw:
        obs = dict(raw)
    import cv2
    capture = cv2.VideoCapture(p['video']); k = capture.get(cv2.CAP_PROP_FRAME_WIDTH) / (2 * z['intrinsics'][0][0, 2]); capture.release()
    anchors, report = {}, {}
    with Renderer(p['mesh'], scale, [384, 384]) as renderer:
        source = Source(obs, renderer, root / 'cache' / 'source', source_identity(s, scale, list(obs['masks'].shape[2:0:-1])),
                        DEFAULTS['samples'], mesh.vertices * scale, scene=p['scene'])
        for f, key in sorted(chosen.items()):
            start = (edited(z['poses_camera'][f], z['intrinsics'][f] * np.array([[k], [k], [1]]), key['controls']) if 'controls' in key
                     else turned(z['poses_camera'][f], centre, int(key.get('axis', int(np.argmax(mesh.extents)))), float(key['degrees'])))
            here = (dict(marks, **{n: marks[n][marks['frame'] == f] for n in ('frame', 'local', 'normal', 'pixels', 'size', 'weight', 'name')})
                    if marks is not None and np.any(marks['frame'] == f) else None)
            pose, iou = (fit_key(z, f, start, here, source, extent, KEY)[:2] if key.get('refine', True) else
                         (start, float(source.evaluate(np.repeat(start[None], f + 1, 0), [f])[0]['iou'])))
            anchors[f] = physics.project_pose(f, pose)
            report[str(f)] = dict(key, iou=round(iou, 3),
                                  refined_deg=round(float(np.degrees(Rotation.from_matrix(start[:3, :3].T @ pose[:3, :3]).magnitude())), 1))
    world=z['camera_to_world']@z['poses_camera']
    for f,pose in anchors.items():world[f]=z['camera_to_world'][f]@pose
    seated=project_fixed(physics,world,anchors,static)
    bound_change(world[sorted(anchors)],seated[sorted(anchors)],extent)
    for f in anchors:
        shift=seated[f,:3,3]-world[f,:3,3]
        anchors[f]=anchors[f].copy()
        anchors[f][:3,3]+=z['camera_to_world'][f,:3,:3].T@shift
        report[str(f)]['interior_shift']=float(np.linalg.norm(shift))
    seed = rotation_bridge(z, (a, b), anchors, static, absolute_translation=True, image_translation=True)
    result = publish(root, z, seed, str(run / 'object_motion.npz'), [dict(operation='keys', reviewer=r['reviewer'], keys=report)],
                     list(range(a, b + 1)), protected_frames=sorted(anchors),
                     reconstruction=[dict(interval=[a, b], anchors=sorted(anchors), preserve_anchors=True, anchor_policy='fixed_pose',
                                          translation='image_depth')])
    return dict(result, keys=report)

