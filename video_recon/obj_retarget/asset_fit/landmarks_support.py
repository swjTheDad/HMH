"""The supported variants of the landmark diagnosis (docs/ASSET_FIT.md, Landmarks).

A still interval that rests, as the calibration request says (support_roles: its bearing region, the parts that never
bear, how each still interval is held), stands on its support with its bearing region: its rotation turns the region's
outward normal against the support's top and then about it (yaw), its position slides in the support's plane, and its
lowest bearing point lies on that plane. One size for the whole clip, which the support makes observable (the plane
fixes the depth the size trades with). An interval held, hanging or unknown keeps a free pose, at the same size. So
the marks pose the object only within what its support allows: an explanation that needs the base tilted or sunk to
meet them shows as residuals on the holdout marks, never as a tilt.

Per group the report says, for every variant (free ones too, against the support the request names): the tilt of the
bearing region against its support, the region's heights over the support's top (min, median, max), the deepest point
of the mesh inside any scene surface (the excluded parts included: they may not bear, nor sink in), and the size factor.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

FLAT_DEG = 30.          # a surface whose thin axis is this close to the scene's up can bear (a top, a floor)
CONTACT_SIGMA = .015    # of the distance to the camera: how deep into a surface counts as one unit (as scene_fit)


def prepare(request, case):
    """case['support']: the request's bearing region (minus the excluded parts), the excluded parts, the scene boxes
    in the motion's world, the motion's cameras, and per group how it is held and the surface it stands on."""
    from . import support_roles
    from .scene_fit import scene_boxes
    req = support_roles.load(request['support'], case['vertices'])
    excluded = np.asarray(req['exclude_ids'], int)
    boxes, up = scene_boxes(request['scene'])
    with np.load(request['motion'], allow_pickle=False) as z:
        if 'camera_to_world' not in z.files:
            raise ValueError('the supported variants need the motion\'s camera_to_world (its cameras in the scene\'s world)')
        c2w = z['camera_to_world'].astype(float)
    c2w = {f: c2w[i] for f, i in case['index'].items()}
    bearing = np.asarray(req['bearing_ids'], int)
    groups = []
    for frames in case['groups']:
        entry = next((r for r in req.get('rests') or [] if any(r['frames'][0] <= f <= r['frames'][1] for f in frames)), None)
        mode = (entry or {}).get('mode', 'rest')
        f0 = frames[0]
        world = case['poses'][f0].copy()
        world = c2w[f0] @ world                                        # the motion's pose of the group, in the world
        box = surface(boxes, up, (entry or {}).get('support'),
                      case['vertices'][bearing] * case['scale'] @ world[:3, :3].T + world[:3, 3]) if mode == 'rest' else None
        groups.append(dict(mode=mode, support=None if box is None else box['name'], box=box, start=world, frame=f0))
    return dict(bearing=bearing, excluded=excluded, boxes=boxes, up=up, c2w=c2w, groups=groups)


def surface(boxes, up, named, bearing_world):
    """The box a rest stands on: the one the request names (or a part of it), else the bearing surface nearest below
    the bearing region at its starting pose; with its top plane (point, normal, two tangents)."""
    flat = [b for b in boxes if abs(b['R'][:, int(np.argmin(b['half']))] @ up) > np.cos(np.radians(FLAT_DEG))]
    pick = next((b for b in boxes if named and (b['name'] == named or b['name'].startswith(named + '/'))), None)
    if pick is None and named:
        raise ValueError(f'the request\'s support {named!r} is not a surface of this scene')
    if pick is None:
        if not flat:
            raise ValueError('no surface of the scene can bear the object (none faces up)')
        pick = min(flat, key=lambda b: np.abs(signed(bearing_world, b)).min())
    k = int(np.argmin(pick['half']))
    n = pick['R'][:, k] * np.sign(pick['R'][:, k] @ up)
    e1 = np.cross(n, np.eye(3)[int(np.argmin(np.abs(n)))]); e1 /= np.linalg.norm(e1)
    return dict(pick, normal=n, point=pick['centre'] + n * pick['half'][k], e1=e1, e2=np.cross(n, e1))


def signed(points, box):
    """Signed distance of points (n, 3) to a box (negative inside)."""
    q = np.abs((np.asarray(points) - box['centre']) @ box['R']) - box['half']
    return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0)


def rest_pose(p, base, box, bearing):
    """(R, t) in the world of a rest: yaw p[0] about the support's normal, the plane position p[1:3], its lowest
    bearing point (bearing: scaled mesh points) on the plane."""
    R = Rotation.from_rotvec(p[0] * box['normal']).as_matrix() @ base
    low = float((bearing @ R.T @ box['normal']).min())
    return R, box['point'] + p[1] * box['e1'] + p[2] * box['e2'] - low * box['normal']


def yaw_starts(base, box, start, count=4):
    """Yaws whose rest rotation is closest to the motion's rotation, and the quarter turns from the best."""
    yaws = np.radians(np.arange(0, 360, 5))
    align = [np.trace((Rotation.from_rotvec(y * box['normal']).as_matrix() @ base).T @ start[:3, :3]) for y in yaws]
    best = yaws[int(np.argmax(align))]
    return [best + k * np.pi / 2 for k in range(count)]


def solve(case, values, rng, settings, uv_shift=None):
    """The supported variant at the stretch `values`: (rows like landmarks.solve, poses per group with the shared size
    factor in each)."""
    from . import support_roles
    from .landmarks import deformed
    sup = case['support']
    V, X = deformed(case, values)
    normal = support_roles.outward(V, case['faces'], sup['bearing'])      # the bearing region's, in the mesh frame
    marks = []                                      # (group, observation index, observation) of the fit points
    plan = []                                       # per group: its kind, frames, observations, parameter slice
    width = 1                                       # [log size, per group ...]
    for g, frames in enumerate(case['groups']):
        info = sup['groups'][g]
        obs = [o for o in case['obs'] if o['frame'] in frames]
        fit = [o for o in obs if o['split'] == 'fit']
        kind = 'rest' if info['mode'] == 'rest' else 'free'
        if len(fit) < (2 if kind == 'rest' else 3):
            plan.append(dict(kind=None, frames=frames, obs=obs))
            continue
        n = 3 if kind == 'rest' else 6
        plan.append(dict(kind=kind, frames=frames, obs=obs, fit=fit, at=slice(width, width + n), info=info,
                         sigma=CONTACT_SIGMA * max(float(np.linalg.norm(case['poses'][frames[0]][:3, 3])), 1e-6)))
        width += n
        marks += [(g, case['obs'].index(o), o) for o in fit]
    for row in plan:                                # yaw 0: the region's normal turned against its support's top
        if row['kind'] == 'rest':
            row['base'] = support_roles.orientations(normal, row['info']['box']['normal'], [0.])[0]
    B = V[sup['bearing']]
    G = surface_points(V, case['faces'], sup['excluded'])           # what may not pass through the scene: its surface,
                                                                    # not only its corners (an excluded part's approximate
                                                                    # shape does not pull the pose)

    def pose_of(row, p, s):
        if row['kind'] == 'rest':
            return rest_pose(p[row['at']], row['base'], row['info']['box'], B * s)
        R = Rotation.from_rotvec(p[row['at']][:3]).as_matrix()
        return R, p[row['at']][3:]                  # in the camera of the group's first frame

    def camera_points(row, p, s, frame, points):
        R, t = pose_of(row, p, s)
        X = points * s @ R.T + t                    # a rest: in the world; a free pose: in its first frame's camera
        A = np.linalg.inv(sup['c2w'][frame]) @ (np.eye(4) if row['kind'] == 'rest' else sup['c2w'][row['frames'][0]])
        return X @ A[:3, :3].T + A[:3, 3]           # into this frame's camera

    def residual(p):
        s = case['scale'] * np.exp(p[0])
        out = []
        for row in plan:
            if row['kind'] is None:
                continue
            R, t = pose_of(row, p, s)                   # no point of it inside a scene surface (a rest's own support
            world = G * s @ R.T + t                     # holds its bearing region on its top)
            if row['kind'] == 'free':
                world = world @ sup['c2w'][row['frames'][0]][:3, :3].T + sup['c2w'][row['frames'][0]][:3, 3]
            for b in sup['boxes']:
                out.append(np.maximum(-signed(world, b), 0) / row['sigma'])
            for o in row['fit']:
                frame = o['frame']
                Xc = camera_points(row, p, s, frame, X[[o['point']]])
                uv = np.asarray(o['uv'], float) + (uv_shift[case['obs'].index(o)] if uv_shift is not None else 0)
                q = (Xc @ case['K'][frame].T)
                out.append(((q[0, :2] / max(q[0, 2], 1e-9)) - uv) / o['radius'])
        return np.concatenate(out) if out else np.zeros(0)

    p0 = np.zeros(width)
    for row in plan:                                # free groups from the motion's pose (in their first camera)
        if row['kind'] == 'free':
            f0 = row['frames'][0]
            p0[row['at']] = np.r_[Rotation.from_matrix(case['poses'][f0][:3, :3]).as_rotvec(), case['poses'][f0][:3, 3]]
    for row in plan:                                # each rest alone first (the size as the motion has it)
        if row['kind'] == 'rest':
            box, start = row['info']['box'], row['info']['start']
            uv0 = [(start[:3, 3] - box['point']) @ box['e1'], (start[:3, 3] - box['point']) @ box['e2']]
            best = None
            for yaw in yaw_starts(row['base'], box, start):
                q0 = p0.copy(); q0[row['at']] = [yaw, *uv0]
                r = least_squares(alone(row, q0, residual), q0[row['at']], loss='soft_l1', f_scale=1.)
                if best is None or r.cost < best.cost:
                    best = r
            p0[row['at']] = best.x
    if not marks:
        rows = [dict(o, residual_px=None, group=g, why='too few fit points: no pose for this group')
                for g, row in enumerate(plan) for o in row['obs']]
        return rows, {}
    result = least_squares(residual, p0, loss='soft_l1', f_scale=1.)
    p, s = result.x, case['scale'] * np.exp(result.x[0])
    rows, poses = [], {}
    for g, row in enumerate(plan):
        if row['kind'] is None:
            rows += [dict(o, residual_px=None, group=g, why='too few fit points: no pose for this group') for o in row['obs']]
            continue
        f0 = row['frames'][0]
        R, t = pose_of(row, p, s)
        world = np.eye(4); world[:3, :3], world[:3, 3] = R, t
        if row['kind'] == 'free':
            world = sup['c2w'][f0] @ world
        camera = np.linalg.inv(sup['c2w'][f0]) @ world
        start = case['poses'][f0]
        poses[g] = dict(frames=row['frames'], R=camera[:3, :3], t=camera[:3, 3], pose_world=world, size=float(np.exp(p[0])),
                        cost=float(result.cost), mode=row['info']['mode'], support=row['info']['support'],
                        turn_deg=float(np.degrees(Rotation.from_matrix(camera[:3, :3] @ start[:3, :3].T).magnitude())),
                        shift=float(np.linalg.norm(camera[:3, 3] - start[:3, 3]) / max(case['extent'] * case['scale'], 1e-9)),
                        report=report(case, V, world, s, row['info']))
        for o in row['obs']:
            frame = o['frame']
            Xc = camera_points(row, p, s, frame, X[[o['point']]])
            q = Xc @ case['K'][frame].T
            q = q[0, :2] / q[0, 2]
            rows.append(dict(o, residual_px=float(np.linalg.norm(q - o['uv'])), projected=q.tolist(), group=g))
    return rows, poses


def surface_points(V, faces, excluded=(), count=1500, seed=0):
    """Area-weighted points on the faces with no excluded vertex, plus those faces' vertices: a wall that crosses a face
    between its corners still meets some of them."""
    faces = np.asarray(faces, int)
    keep = faces[~np.isin(faces, np.asarray(excluded, int)).any(1)] if len(excluded) else faces
    if not len(keep):
        return np.asarray(V, float)
    tri = np.asarray(V, float)[keep]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(keep), count, p=area / area.sum()) if area.sum() > 0 else rng.choice(len(keep), count)
    bary = rng.dirichlet(np.ones(3), count)
    return np.vstack([np.einsum('nk,nkd->nd', bary, tri[pick]), np.asarray(V, float)[np.unique(keep)]])


def obstacles_inside(V, faces, world, s, boxes, tolerance=None, *, unknown=None):
    """Deepest confirmed enclosure of each box's sampled points, in the posed object's units."""
    import trimesh
    if not len(boxes):
        return {}
    # Exact welding restores seams of the same geometry. Leave actual boundary loops open.
    triangles = np.asarray(V,float)[np.asarray(faces,int)] * s
    vertices,ids = np.unique(triangles.reshape(-1,3),axis=0,return_inverse=True)
    mesh = trimesh.Trimesh(vertices,ids.reshape(-1,3),process=False)
    components = [mesh] if mesh.is_watertight else mesh.split(only_watertight=False,repair=False)
    closed = [part for part in components if part.is_watertight]
    open_bounds = [part.bounds for part in components if not part.is_watertight]
    # Ray parity across all closed shells preserves cavities, independent of face winding.
    solid = trimesh.util.concatenate(closed) if closed else None
    threshold = tolerance if tolerance is not None else 1e-3 * float(np.ptp(vertices,axis=0).max())
    grid = np.array([[x, y, z] for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)], float)
    def in_bounds(points,bounds):
        return ((points > bounds[0]) & (points < bounds[1])).all(axis=1)
    out = {}
    for b in boxes:
        points = b['centre'] + (grid * b['half']) @ np.asarray(b['R']).T                 # the box's points, world
        local = (points - world[:3, 3]) @ world[:3, :3]                                  # into the object's frame
        if unknown is not None and any(in_bounds(local,bounds).any() for bounds in open_bounds):
            unknown[b['name']] = 'open_surface'
        query = local[in_bounds(local,solid.bounds)] if solid is not None else local[:0]
        if not len(query):
            continue
        try:
            inside = query[solid.contains(query)]
            if len(inside):
                _,depth,_ = trimesh.proximity.closest_point(solid,inside)
                deepest = float(depth.max())
                if deepest > threshold:
                    out[b['name']] = round(deepest,6)
        except Exception:                                                               # noqa: BLE001
            if unknown is not None:
                unknown[b['name']] = 'enclosure_query_failed'
            continue
    return out


def alone(row, q0, residual):
    """The residual as a function of one group's parameters (the others as in q0; its own residuals dominate it)."""
    def f(x):
        q = q0.copy(); q[row['at']] = x
        return residual(q)
    return f


def report(case, V, world, s, info):
    """The support facts of a pose (world 4x4, scale s): tilt and heights of the bearing region over the support it
    names, the deepest point inside any scene surface."""
    sup = case['support']
    points = surface_points(V, case['faces'], count=5000) * s @ world[:3, :3].T + world[:3, 3]
    depth = {b['name']: round(max(0., -float(signed(points, b).min())), 6) for b in sup['boxes']}
    unknown = {}
    held = obstacles_inside(V, case['faces'], world, s, [b for b in sup['boxes'] if b['name'] != info.get('support')],unknown=unknown)
    for name, d in held.items():
        depth[name] = max(depth.get(name, 0.), d)
    out = dict(penetration=max(depth.values()) if depth else 0., penetration_by_surface={k: v for k, v in depth.items() if v > 0},
               inside_object=sorted(held), containment_unknown=unknown, size_factor=round(s / case['scale'], 6))
    box = info.get('box')
    if box is not None:
        from . import support_roles
        n = world[:3, :3] @ support_roles.outward(V, case['faces'], sup['bearing'])
        frame = info.get('frame')
        if frame is not None and frame in sup['c2w']:     # where its support would face for it to rest flat on it
            out.update(support_up_world=np.round(-n, 6).tolist(), frame=int(frame),
                       support_up_camera=np.round(np.linalg.inv(sup['c2w'][frame])[:3, :3] @ -n, 6).tolist())
        bearing = V[sup['bearing']] * s @ world[:3, :3].T + world[:3, 3]      # the bearing vertices themselves
        heights = (bearing - box['point']) @ box['normal']
        out.update(support=box['name'], tilt_deg=round(float(np.degrees(np.arccos(np.clip(n @ -box['normal'], -1, 1)))), 3),
                   heights=[round(float(x), 6) for x in (heights.min(), np.median(heights), heights.max())])
    return out
