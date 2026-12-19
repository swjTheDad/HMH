"""Which explains the object's structure points better: the asset as it is in another pose (P), or the asset with one
or two proportions changed for the whole clip (S)? A diagnosis for an upstream review (docs/ASSET_FIT.md, Landmarks).

Request (landmark-pose-shape/v1):
  mesh       the asset mesh (its own units); motion: an object_motion.npz (poses_camera, intrinsics, scale): its poses
             start the fit, its cameras and scale stay; video: the source video (for the boards)
  uv_size    [w, h] of the pixel coordinates below (the source frames'), mapped onto the cameras' own image size
  landmarks  [{id, model: [x, y, z] in the mesh's units or {"vertex": i}, observations: [{frame, uv: [u, v], radius_px,
             split: "fit" | "holdout"}]}]: one material point of the object (a corner, an edge's end), marked where the
             source shows it; hidden there, left out (never guessed); an outline that slides with the view is no point
  groups     [[frame, ...], ...] (optional): frames sharing one pose (a still interval); each other frame its own pose
  shape      [{name, axis: [x, y, z] (mesh frame), range: [lo, hi], centre: [x, y, z] (optional: the mesh's box centre)}]:
             at most two stretches along mesh axes, one value for the whole clip (the object stays one rigid mesh);
             or a local edit of one part: {name, op: a shape_patch op (deform.py: scale, stretch, radial) with "k"
             where the value goes, range: [lo, hi]}, e.g. a base scaled in its plane about the pressed point
             {"op": "scale", "axis": 2, "range": [0, .1], "factors": ["k", "k", 1], "anchor": [.3, .5, 0]}. With a local
             edit the candidate is normalised as a shape edit wants it (box centred, the extents' product kept) and its
             shape_patch record is written next to the solution (solution_<variant>_patch_record.json)
  starts     perturbed starts per pose besides the given one (default 8)
  support    (optional) an asset-calibration-request/v1 (support_roles) on this mesh, with `scene`: the scene in the
             motion's world. Then two more variants, P_s (pose_supported) and S_s (shape_supported): each interval
             that rests stands on its support with its bearing region (yaw and a position in the support's plane),
             one size for the clip (the support fixes the depth it trades with); see landmarks_support.py
P fits each pose group's 6D pose to its fit points; S the same, at every value of a grid over the stretches, and keeps
the value whose fit points agree best. Both are then judged on the holdout points, which never pull a pose: a group's
pose comes from its fit points alone (three or more). The result: the residuals per point and split, the stretch's
profile (flat: the points cannot tell), its spread when the marks move within their radius, the pose changes. It decides
nothing: the review reads it with the boards. Monocular: a uniform size and the depth trade off, so only proportions are
compared, at the motion's scale; a camera or registration error can look like a proportion.

The exact fit of each variant (pose: the asset as it is; shape: at the chosen stretch) is kept for other tools to read,
so what is checked next is the solution itself, not a refit: solution_<variant>.json (per group its frames, R, t, K and
cost; the scale; the deformation: x -> centre + M (x - centre) in mesh units, then the scale; the inputs' sha256),
solution_<variant>_motion.npz (the request's motion with the solved frames' poses_camera/poses_world replaced and
`solved` marking them; the rest is the motion as it was), the mesh it holds (the stretched one written next to it), and
mesh_board.jpg: the whole mesh drawn at each solution over the marked frames (its outline: red pose, green shape).
"""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

SCHEMA = 'landmark-pose-shape/v1'
SETTINGS = dict(starts=8, turn_deg=8., shift=.05, grid=21, grid2=11, jitter=12, jitter_supported=4, seed=0)
VARIANTS = (('pose', False, False), ('shape', True, False), ('pose_supported', False, True), ('shape_supported', True, True))
COLOURS = dict(pose=(40, 40, 230), shape=(40, 200, 40), pose_supported=(230, 140, 30), shape_supported=(30, 220, 230))


def load(path):
    value = json.loads(Path(path).read_text())
    if value.get('schema') != SCHEMA:
        raise ValueError(f'{path}: schema is {SCHEMA}')
    if not value.get('landmarks'):
        raise ValueError('landmarks: at least the points the comparison rests on')
    if len(value.get('shape') or []) > 2:
        raise ValueError('shape: at most two stretches (a diagnosis, not a free deformation)')
    return value


def model_point(spec, vertices):
    m = spec['model']
    return np.asarray(vertices[int(m['vertex'])] if isinstance(m, dict) else m, float)


def stretch(points, shape, values, centre):
    """points stretched by values[i] along shape[i]'s unit axis about its centre (the mesh's box centre by default)."""
    out = np.array(points, float)
    for s, v in zip(shape, values):
        a = np.asarray(s['axis'], float); a /= np.linalg.norm(a)
        c = np.asarray(s.get('centre', centre), float)
        out = out + (v - 1.) * ((out - c) @ a)[:, None] * a
    return out


def concrete(op, value):
    """The op with its "k" tokens replaced by value."""
    if op == 'k':
        return float(value)
    if isinstance(op, dict):
        return {key: concrete(v, value) for key, v in op.items()}
    if isinstance(op, list):
        return [concrete(v, value) for v in op]
    return op


def ops_of(case, values):
    """The shape_patch ops of the local edits at values, then the normalisation a shape edit wants (None: no local edit)."""
    ops = [concrete(s['op'], v) for s, v in zip(case['shape'], values) if 'op' in s]
    return ops + [dict(op='normalize', extents=np.ptp(case['vertices'], 0).tolist())] if ops else None


def deformed(case, values):
    """(vertices, model points) of the mesh at the shape values, in mesh units: the stretches about the box centre, the
    local edits (shape_patch ops on the whole mesh, the points carried with it) and their normalisation."""
    V, X = case['vertices'], case['points']
    if not case['shape']:
        return V, X
    stack = np.vstack([V, X])
    stack = stretch(stack, [s for s in case['shape'] if 'op' not in s],
                    [v for s, v in zip(case['shape'], values) if 'op' not in s], case['centre'])
    ops = ops_of(case, values)
    if ops:
        from ..shape_patch import deform
        stack = deform.apply(stack, ops)[0]
    return stack[:len(V)], stack[len(V):]


def deformation(shape, values):
    """The stretch as one linear map M about the centre (x -> c + M (x - c)); the identity without a stretch."""
    M = np.eye(3)
    for s, v in zip(shape, values):
        a = np.asarray(s['axis'], float); a /= np.linalg.norm(a)
        M = (np.eye(3) + (v - 1.) * np.outer(a, a)) @ M
    return M


def project(K, R, t, X):
    uv = (X @ R.T + t) @ K.T
    return uv[:, :2] / uv[:, 2:3]


def fit_pose(K, R0, t0, X, uv, radius, starts, settings, rng, views=None):
    """The pose (R, t) putting camera points of X (object frame, scene units) on uv, robust within radius: from the given
    pose and `starts` perturbed ones; (R, t, cost). views: per point (K, A) when the points are seen by other cameras
    than the first frame's: A takes that camera's points into the point's own camera (a still object, a moving camera)."""
    def residual(p):
        R = Rotation.from_rotvec(p[:3]).as_matrix()
        if views is None:
            return ((project(K, R, p[3:], X) - uv) / radius[:, None]).ravel()
        return ((seen(views, R, p[3:], X) - uv) / radius[:, None]).ravel()
    depth = float(np.linalg.norm(t0))
    best = None
    for k in range(starts + 1):
        turn = Rotation.from_rotvec(rng.normal(size=3) * np.radians(settings['turn_deg']) / np.sqrt(3)) if k else Rotation.identity()
        p0 = np.r_[(turn * Rotation.from_matrix(R0)).as_rotvec(), t0 + (rng.normal(size=3) * settings['shift'] * depth if k else 0)]
        r = least_squares(residual, p0, loss='soft_l1', f_scale=1.)
        if best is None or r.cost < best.cost:
            best = r
    return Rotation.from_rotvec(best.x[:3]).as_matrix(), best.x[3:], float(best.cost)


def seen(views, R, t, X):
    """Each point of X (object frame) at the pose (R, t) of the first frame's camera, projected in its own view (K, A)."""
    out = []
    for (K, A), x in zip(views, X):
        c = A[:3, :3] @ (R @ x + t) + A[:3, 3]
        q = K @ c
        out.append(q[:2] / max(q[2], 1e-9))
    return np.asarray(out)


def view(case, f0, f):
    """(K, A) of frame f for a pose in frame f0's camera: A = frame f's world-to-camera after f0's camera-to-world."""
    c2w = case.get('c2w')
    A = np.eye(4) if c2w is None or f == f0 else np.linalg.inv(c2w[f]) @ c2w[f0]
    return case['K'][f], A


def solve(case, values, rng, settings, uv_shift=None, supported=False):
    """Every pose group fitted to its fit points with the model stretched by values; per observation: its residual (px,
    on the cameras' image) and split, and per group the pose. supported: the rests on their supports
    (landmarks_support)."""
    if supported:
        from .landmarks_support import solve as solve_supported
        return solve_supported(case, values, rng, settings, uv_shift)
    rows, poses = [], {}
    X = deformed(case, values)[1] * case['scale']
    for g, frames in enumerate(case['groups']):
        obs = [o for o in case['obs'] if o['frame'] in frames]
        fit = [o for o in obs if o['split'] == 'fit']
        f0 = frames[0]
        if len(fit) < 3:
            for o in obs:
                rows.append(dict(o, residual_px=None, group=g, why='fewer than three fit points: no pose for this group'))
            continue
        # one pose for the group (a still object) in its first frame's camera; each point seen by its own frame's camera
        K = case['K'][f0]
        uv = np.array([o['uv'] for o in fit], float)
        if uv_shift is not None:
            uv = uv + uv_shift[[case['obs'].index(o) for o in fit]]
        Xf = X[[o['point'] for o in fit]]
        R0, t0 = case['poses'][f0][:3, :3], case['poses'][f0][:3, 3]
        views = [view(case, f0, o['frame']) for o in fit] if case.get('c2w') else None
        R, t, cost = fit_pose(K, R0, t0, Xf, uv, np.array([o['radius'] for o in fit]), settings['starts'], settings, rng, views)
        poses[g] = dict(frames=frames, R=R, t=t, cost=cost,
                        turn_deg=float(np.degrees(Rotation.from_matrix(R @ R0.T).magnitude())),
                        shift=float(np.linalg.norm(t - t0) / max(case['extent'] * case['scale'], 1e-9)))
        for o in obs:
            q = seen([view(case, f0, o['frame'])], R, t, X[[o['point']]])[0]
            rows.append(dict(o, residual_px=float(np.linalg.norm(q - o['uv'])), projected=q.tolist(), group=g))
    return rows, poses


def summary(rows, scale):
    """Median and max residual per split, in the marks' pixels."""
    out = {}
    for split in ('fit', 'holdout'):
        r = [x['residual_px'] / scale for x in rows if x['split'] == split and x['residual_px'] is not None]
        out[split] = dict(points=len(r), median_px=float(np.median(r)) if r else None, max_px=float(np.max(r)) if r else None)
    return out


def prepare(request):
    import trimesh
    mesh = trimesh.load(request['mesh'], force='mesh', process=False)
    vertices = np.asarray(mesh.vertices, float)
    with np.load(request['motion'], allow_pickle=False) as z:
        poses, K, scale = z['poses_camera'].astype(float), z['intrinsics'].astype(float), float(z['scale'])
        size = z['image_size'] if 'image_size' in z.files else None
        ids = z['frame_ids'].astype(int) if 'frame_ids' in z.files else np.arange(len(poses))
        c2w = z['camera_to_world'].astype(float) if 'camera_to_world' in z.files else None
    index = {int(f): i for i, f in enumerate(ids)}
    c2w = {f: c2w[i] for f, i in index.items()} if c2w is not None else None
    if size is None:                                # the principal point at the image centre
        size = np.array([2 * K[0, 0, 2], 2 * K[0, 1, 2]])
    poses, K = {f: poses[i] for f, i in index.items()}, {f: K[i] for f, i in index.items()}
    k = float(size[0]) / float(request['uv_size'][0])              # marks' pixels -> the cameras' pixels
    points, obs = [], []
    for i, lm in enumerate(request['landmarks']):
        points.append(model_point(lm, vertices))
        for o in lm['observations']:
            if o.get('split', 'fit') not in ('fit', 'holdout'):
                raise ValueError(f"{lm['id']}: split is fit or holdout")
            obs.append(dict(landmark=lm['id'], point=i, frame=int(o['frame']), uv=(np.asarray(o['uv'], float) * k).tolist(),
                            radius=float(o.get('radius_px', 6.)) * k, split=o.get('split', 'fit')))
    frames = sorted({o['frame'] for o in obs})
    if set(frames) - set(index):
        raise ValueError(f'marks on frames the motion has no pose for: {sorted(set(frames) - set(index))[:10]}')
    grouped = [list(map(int, g)) for g in request.get('groups') or []]
    seen = {f for g in grouped for f in g}
    groups = [g for g in grouped if set(g) & set(frames)] + [[f] for f in frames if f not in seen]
    lo, hi = vertices.min(0), vertices.max(0)
    case = dict(points=np.asarray(points), obs=obs, groups=groups, K=K, poses=poses, scale=scale, k=k, index=index, c2w=c2w,
                size=[int(round(float(size[0]))), int(round(float(size[1])))],
                shape=request.get('shape') or [], centre=(lo + hi) / 2, extent=float((hi - lo).max()), vertices=vertices,
                faces=np.asarray(mesh.faces, int))
    if request.get('support'):
        if not request.get('scene'):
            raise ValueError('support needs the scene (in the motion\'s world) the object stands in')
        from .landmarks_support import prepare as prepare_support
        case['support'] = prepare_support(request, case)
    return case


def grid(shape, settings):
    if not shape:
        return [()]
    if len(shape) == 1:
        return [(v,) for v in np.linspace(*shape[0]['range'], settings['grid'])]
    a, b = (np.linspace(*s['range'], settings['grid2']) for s in shape)
    return [(x, y) for x in a for y in b]


def search(case, settings, rng, uv_shift=None, supported=False):
    """S: the grid value whose fit points agree best (the holdout never chooses); (value, rows, poses, profile)."""
    profile, best = [], None
    for values in grid(case['shape'], settings):
        rows, poses = solve(case, values, rng, settings, uv_shift, supported)
        cost = sum(p['cost'] for p in poses.values())
        held = [r['residual_px'] for r in rows if r['split'] == 'holdout' and r['residual_px'] is not None]
        profile.append(dict(values=list(values), fit_cost=cost, holdout_median_px=float(np.median(held)) / case['k'] if held else None))
        if best is None or cost < best[0]:
            best = (cost, values, rows, poses)
    return best[1], best[2], best[3], profile


def focal_sensitivity(case, solved, settings):
    """Refit poses at nearby focal lengths, keeping each diagnosed shape fixed.

    Same marks, starts and support at every focal. No shape grid/jitter search and
    no camera publication: the motion's extrinsics and scene are still estimates.
    """
    scales = sorted({1., *map(float, settings['focal_scales'])})
    if any(not np.isfinite(s) or s <= 0 for s in scales):
        raise ValueError('focal_scales must contain positive finite multipliers')
    samples, projected = [], []
    for scale in scales:
        cameras = {f: K.copy() for f, K in case['K'].items()}
        for K in cameras.values():
            K[0, 0] *= scale
            K[1, 1] *= scale
        candidate = dict(case, K=cameras)
        variants, rows = {}, {}
        for name, (_, values) in solved.items():
            supported = name.endswith('_supported')
            v_rows, poses = solve(candidate, values, np.random.default_rng(settings['seed']), settings,
                                   supported=supported)
            if 'support' in case and not supported:
                for g, pose in poses.items():
                    pose['report'] = free_report(candidate, pose, values, g)
            variants[name] = dict(values=values, summary=summary(v_rows, case['k']), poses=pose_rows(poses))
            rows[name] = v_rows
        samples.append(dict(scale=scale, variants=variants))
        projected.append(rows)
    return samples, projected


def diagnose(request_path, out, settings=None):
    o = dict(SETTINGS, **(settings or {}))
    request = load(request_path)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    case = prepare(request)
    rng = np.random.default_rng(o['seed'])
    result = dict(schema='landmark-pose-shape-result/v1', request=str(Path(request_path).resolve()), settings=o,
                  frames=case['groups'], accepted=False, publish=False)
    rows, solved = {}, {}
    for name, stretches, supported in VARIANTS:
        if (stretches and not case['shape']) or (supported and 'support' not in case):
            continue
        if not stretches:
            v_rows, v_poses = solve(case, [1.] * len(case['shape']), rng, o, supported=supported)
            result[name] = dict(summary=summary(v_rows, case['k']), poses=pose_rows(v_poses))
            values = [1.] * len(case['shape'])
        else:
            values, v_rows, v_poses, profile = search(case, o, rng, supported=supported)
            spread = []
            for _ in range(o['jitter_supported'] if supported else o['jitter']):     # the marks moved within their radius
                shift = rng.uniform(-1, 1, size=(len(case['obs']), 2)) * np.array([x['radius'] for x in case['obs']])[:, None]
                spread.append(list(search(case, o, rng, shift, supported)[0]))
            spread = np.asarray(spread)
            result[name] = dict(parameters=[x['name'] for x in case['shape']], values=list(values),
                                summary=summary(v_rows, case['k']), poses=pose_rows(v_poses), profile=profile,
                                jitter=dict(min=spread.min(0).tolist(), max=spread.max(0).tolist(), draws=len(spread)),
                                flat=flatness(profile))
        if 'support' in case and not supported:            # the free fit against the support the request names
            for row, (g, pose) in zip(result[name]['poses'], v_poses.items()):
                row['report'] = free_report(case, pose, values, g)
        rows[name], solved[name] = v_rows, (v_poses, list(values))
    held = {name: result[name]['summary']['holdout']['median_px'] for name in rows}
    if len(held) > 1:
        known = {k: v for k, v in held.items() if v is not None}
        result['compare'] = dict(holdout_median_px=held, better=min(known, key=known.get) if known else None)
    result['observations'] = {k: [dict((key, r[key]) for key in ('landmark', 'frame', 'split', 'uv', 'residual_px', 'projected')
                                       if key in r) for r in v] for k, v in rows.items()}
    result['solutions'] = {name: solution(request_path, request, case, poses, vals, out, name)
                           for name, (poses, vals) in solved.items()}
    focal_rows = []
    if o.get('focal_scales'):
        samples, focal_rows = focal_sensitivity(case, solved, o)
        result['focal_sensitivity'] = dict(samples=samples,
            note='Pose refits only; each shape is fixed at its original-camera solution. Extrinsics and scene fixed. '
                 'No focal selected or published; inspect source correspondences and support before changing a camera.')
    if request.get('video'):
        result['boards'] = boards(request, case, rows, out)
        for i, projected in enumerate(focal_rows):
            folder = out / f'focal_{i:02d}'
            folder.mkdir(exist_ok=True)
            sample = result['focal_sensitivity']['samples'][i]
            sample['boards'] = boards(request, case, projected, folder, caption=f"focal x{sample['scale']:g}  ")
            result['boards'].extend(sample['boards'])
        try:
            result['boards'].append(mesh_board(request, case, result['solutions'], out))
        except Exception as error:                                      # noqa: BLE001  (no renderer: the files stay)
            result['mesh_board_error'] = f'{type(error).__name__}: {error}'
    (out / 'diagnostic_result.json').write_text(json.dumps(result, indent=1, ensure_ascii=False, default=float))
    return dict(result=str(out / 'diagnostic_result.json'), compare=result.get('compare'), boards=result.get('boards', []))


def free_report(case, pose, values, g):
    """A free variant's pose of group g against the support the request names for it (its tilt, heights, depth)."""
    from .landmarks_support import report
    sup = case['support']
    world = np.eye(4); world[:3, :3], world[:3, 3] = pose['R'], pose['t']
    world = sup['c2w'][pose['frames'][0]] @ world
    V = deformed(case, values)[0]
    return report(case, V, world, case['scale'], sup['groups'][g])


def solution(request_path, request, case, poses, values, out, name):
    """The exact fit of one variant as files (see the module's note); returns the record's path and its summary."""
    from ..object_refinement.storage import sha
    ops = ops_of(case, values)
    M = deformation([x for x in case['shape'] if 'op' not in x], [v for x, v in zip(case['shape'], values) if 'op' not in x])
    mesh, patch = Path(request['mesh']), None
    if ops or not np.allclose(M, np.eye(3)):
        from ..shape_patch import deform
        vertices = deformed(case, values)[0]
        mesh = out / f'solution_{name}_mesh{Path(request["mesh"]).suffix}'
        try:
            deform.save_like(request['mesh'], mesh, vertices)        # the same file, new positions (as shape_patch writes)
        except ValueError:                                           # a file whose vertices load split (seams)
            import trimesh
            mesh = out / f'solution_{name}_mesh.obj'
            trimesh.Trimesh(vertices, case['faces'], process=False).export(mesh)
        if ops:                                                      # a local edit: the shape edit's record, ready
            patch = out / f'solution_{name}_patch_record.json'
            patch.write_text(json.dumps(dict(
                schema='shape-patch/v1', source_mesh=str(Path(request['mesh']).resolve()), source_sha256=sha(Path(request['mesh'])),
                patch=str((out / 'diagnostic_result.json').resolve()), ops=ops, reports=deform.apply(case['vertices'], ops)[1],
                evidence=dict(landmarks=str(Path(request_path).resolve()), variant=name), mesh=str(mesh), mesh_sha256=sha(mesh),
                extents_before=np.ptp(case['vertices'], 0).tolist(), extents_after=np.ptp(vertices, 0).tolist()),
                indent=1, ensure_ascii=False, default=float))
    with np.load(request['motion'], allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    camera = arrays['poses_camera'].astype(float).copy()
    solved = np.zeros(len(camera), bool)
    groups = []
    size = next((g['size'] for g in poses.values() if 'size' in g), 1.)       # a supported variant fits the size
    c2w = arrays['camera_to_world'].astype(float) if 'camera_to_world' in arrays else None
    for g in poses.values():
        T = np.eye(4); T[:3, :3], T[:3, 3] = g['R'], g['t']                   # in the camera of its first frame
        world = g.get('pose_world')
        if world is None and c2w is not None:
            world = c2w[case['index'][g['frames'][0]]] @ T
        for f in g['frames']:
            if f in case['index']:
                i = case['index'][f]
                camera[i] = np.linalg.inv(c2w[i]) @ world if world is not None else T   # a still pose, each frame's camera
                solved[i] = True
        f0 = g['frames'][0]
        groups.append(dict(frames=g['frames'], camera_frame=f0, R=g['R'].tolist(), t=g['t'].tolist(),
                           K=case['K'][f0].tolist(), cost=g['cost'], turn_deg=g['turn_deg'], shift=g['shift'],
                           **({'pose_world': np.asarray(world).tolist()} if world is not None else {}),
                           **{k: g[k] for k in ('mode', 'support', 'report') if k in g}))
    arrays['poses_camera'], arrays['solved'] = camera, solved
    arrays['scale'] = np.asarray(case['scale'] * size)
    if c2w is not None:
        arrays['poses_world'] = c2w @ camera
    motion = out / f'solution_{name}_motion.npz'
    np.savez(motion, **arrays)
    record = dict(schema='landmark-solution/v1', variant=name, publish=False,
                  convention='camera point = R (scale (A x + b)) + t, x a vertex of the input mesh (its units); A, b: affine '
                             '(= centre + M (x - centre) when every stretch is about the box centre)',
                  scale=case['scale'] * size, size_factor=size, centre=case['centre'].tolist(),
                  M=None if ops else M.tolist(), affine=None if ops else affine(case, values), ops=ops,
                  patch_record=str(patch) if patch else None, supported=name.endswith('_supported'),
                  stretch=dict(zip([s['name'] for s in case['shape']], values)), groups=groups,
                  mesh=str(mesh), motion=str(motion), image_size=case['size'],
                  inputs=dict(request=dict(path=str(Path(request_path).resolve()), sha256=sha(Path(request_path))),
                              **{k: dict(path=str(request[k]), sha256=sha(Path(request[k])))
                                 for k in ('mesh', 'motion', 'video', 'support', 'scene') if request.get(k)}),
                  motion_sha256=sha(motion), mesh_sha256=sha(mesh),
                  marks=[dict(landmark=o['landmark'], frame=o['frame'], split=o['split']) for o in case['obs']])
    path = out / f'solution_{name}.json'
    path.write_text(json.dumps(record, indent=1, ensure_ascii=False, default=float))
    return dict(record=str(path), mesh=str(mesh), motion=str(motion), frames=[g['frames'] for g in groups],
                scale=case['scale'] * size, patch_record=str(patch) if patch else None)


def affine(case, values):
    """The stretch as x -> A x + b in mesh units (exact whatever centres the stretches have)."""
    b = stretch(np.zeros((1, 3)), case['shape'], values, case['centre'])[0]
    A = (stretch(np.eye(3), case['shape'], values, case['centre']) - b).T
    return dict(A=A.tolist(), b=b.tolist())


def mesh_board(request, case, solutions, out, per_row=3, size=480):
    """Per marked frame: the source with the whole mesh's outline at each solution (red pose, green shape) and the
    marks (white): what the points alone do not show (a leg, an end, a face that the marks leave free)."""
    import cv2
    from ..render import Renderer
    from ..video_frames import read_frames
    frames = sorted({o['frame'] for o in case['obs']})
    images = read_frames(request['video'], frames)
    masks = {}
    for name, sol in solutions.items():
        record = json.loads(Path(sol['record']).read_text())
        with np.load(sol['motion'], allow_pickle=False) as z, Renderer(sol['mesh'], record['scale'], case['size']) as r:
            for f in frames:
                i = case['index'][f]
                if z['solved'][i]:
                    masks[name, f] = r.render(z['poses_camera'][i], z['intrinsics'][i])[0]
    tiles = []
    for f in frames:
        image = images[f].copy()
        k = image.shape[1] / case['size'][0]
        box = []                                         # the object and its marks, with a margin: what to look at
        for name, colour in COLOURS.items():
            if (name, f) in masks:
                m = cv2.resize(masks[name, f], image.shape[1::-1], interpolation=cv2.INTER_NEAREST)
                lines, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(image, lines, -1, colour, 2)
                ys, xs = np.nonzero(m)
                if len(xs):
                    box += [(xs.min(), ys.min()), (xs.max(), ys.max())]
        for o in case['obs']:
            if o['frame'] == f:
                u, v = (np.asarray(o['uv']) * k).astype(int)
                cv2.circle(image, (u, v), max(3, int(o['radius'] * k)), (255, 255, 255), 2)
                box.append((u, v))
        if box:
            pts = np.asarray(box)
            pad = int(.15 * max(1, (pts.max(0) - pts.min(0)).max()))
            x0, y0 = np.maximum(pts.min(0) - pad, 0); x1, y1 = np.minimum(pts.max(0) + pad, image.shape[1::-1])
            image = image[y0:y1, x0:x1]
        tile = cv2.resize(image, (size, max(1, int(image.shape[0] * size / max(image.shape[1], 1)))))
        cv2.putText(tile, f'f{f}  red: pose  green: shape  blue: on support  yellow: shape on support  white: marks',
                    (6, 16), cv2.FONT_HERSHEY_SIMPLEX, .38, (255, 255, 255), 1)
        tiles.append(tile)
    height = max(t.shape[0] for t in tiles)
    tiles = [np.pad(t, ((0, height - t.shape[0]), (0, 0), (0, 0))) for t in tiles]
    rows_ = [np.concatenate(tiles[i:i + per_row] + [np.zeros_like(tiles[0])] * (per_row - len(tiles[i:i + per_row])), 1)
             for i in range(0, len(tiles), per_row)]
    path = out / 'mesh_board.jpg'
    cv2.imwrite(str(path), np.concatenate(rows_, 0), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return str(path)


def pose_rows(poses):
    return [dict(frames=p['frames'], turn_deg=p['turn_deg'], shift=p['shift'],
                 **{k: p[k] for k in ('mode', 'support', 'size', 'report') if k in p}) for p in poses.values()]


def flatness(profile):
    """The fit cost's rise over the grid relative to its best: near zero, the points cannot tell the proportion."""
    costs = np.array([p['fit_cost'] for p in profile])
    return float((costs.max() - costs.min()) / max(costs.min(), 1e-9))


def boards(request, case, rows, out, per_row=3, size=420, caption=''):
    """Per frame with marks: the source with each mark (white ring: its radius), where P puts it (red) and S (green)."""
    import cv2
    from ..video_frames import read_frames
    frames = sorted({r['frame'] for r in rows['pose']})
    images = read_frames(request['video'], frames)
    tiles = []
    for f in frames:
        image = images[f].copy()
        k = image.shape[1] / (case['k'] * float(request['uv_size'][0]))    # cameras' pixels -> this image
        points = []
        for name, colour in COLOURS.items():
            for r in rows.get(name, []):
                if r['frame'] != f:
                    continue
                u, v = (np.asarray(r['uv']) * k).astype(int)
                points.append((u, v))
                if name == 'pose':
                    cv2.circle(image, (u, v), max(3, int(next(o['radius'] for o in case['obs'] if o['frame'] == f and
                                                              o['landmark'] == r['landmark']) * k)), (255, 255, 255), 2)
                    cv2.putText(image, f"{r['landmark']}{'*' if r['split'] == 'holdout' else ''}", (u + 6, v - 6),
                                cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2)
                if r.get('projected'):
                    p, q = (np.asarray(r['projected']) * k).astype(int)
                    cv2.drawMarker(image, (p, q), colour, cv2.MARKER_CROSS, 16, 2)
                    points.append((p, q))
        pts = np.array(points)
        x0, y0 = np.maximum(pts.min(0) - 80, 0); x1, y1 = np.minimum(pts.max(0) + 80, image.shape[1::-1])
        crop = image[y0:y1, x0:x1]
        crop = cv2.resize(crop, (size, max(1, int(crop.shape[0] * size / max(crop.shape[1], 1)))))
        labels = [caption + f'f{f}  white: mark (* holdout)', 'red: pose  green: shape']
        if 'pose_supported' in rows:
            labels.append('blue: on support  yellow: shape on support')
        crop = cv2.copyMakeBorder(crop, 20 * len(labels) + 4, 0, 0, 0, cv2.BORDER_CONSTANT)
        for i, label in enumerate(labels):
            cv2.putText(crop, label, (6, 18 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, .42, (255, 255, 255), 1)
        tiles.append(crop)
    height = max(t.shape[0] for t in tiles)
    tiles = [np.pad(t, ((0, height - t.shape[0]), (0, 0), (0, 0))) for t in tiles]
    rows_ = [np.concatenate(tiles[i:i + per_row] + [np.zeros_like(tiles[0])] * (per_row - len(tiles[i:i + per_row])), 1)
             for i in range(0, len(tiles), per_row)]
    path = out / 'landmarks_board.jpg'
    cv2.imwrite(str(path), np.concatenate(rows_, 0), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return [str(path)]
