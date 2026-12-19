"""Whether the contacts can hold the object: quasi-static, with friction, no dynamics.

A contact pushes on the object's surface: any force inside its friction cone (half-angle
atan(mu) about the surface's inward normal). Each cone is a pyramid of `edges` unit
forces; with the torque about the object's centre (divided by `length`) each force is a
wrench in 6D.

- grasp quality of one hand: the Ferrari-Canny epsilon of its contacts' wrenches, the
  radius of the largest ball about the origin inside their convex hull. It is 0 when the
  hand alone cannot resist some push (a hand resting on the object, fingers on one side),
  more the better it encloses the object. A hand need not hold alone; this says how it
  holds.
- support of the object: can all its contacts together (both hands, the floor and the
  scene boxes it touches) balance its weight? Non-negative least squares over all cone
  edges against gravity at the centre of mass. The residual, as a share of the weight, is 0
  when they can and up to 1 when nothing holds it. Forces are not bounded: whether the
  contacts could balance it at all, not with how much effort.

Contacts are hand skin within contact_mm of the surface. They are thinned on a grid of
cell_mm so that no patch counts by its vertex density.
"""
import numpy as np

DEFAULTS = dict(mu=.6, floor_mu=.5, edges=8, contact_mm=4., cell_mm=10., floor_cm=1., length_cm=10.)


def cones(points, normals, centre, mu, edges, length):
    """Wrenches (m * edges, 6) of friction pyramids at contact points with outward surface normals."""
    out = []
    for p, n in zip(points, normals):
        n = n / np.linalg.norm(n)
        a = np.eye(3)[np.argmin(np.abs(n))]
        t1 = np.cross(n, a); t1 /= np.linalg.norm(t1)
        t2 = np.cross(n, t1)
        for k in range(edges):
            phi = 2 * np.pi * k / edges
            f = -n + mu * (np.cos(phi) * t1 + np.sin(phi) * t2)
            f /= np.linalg.norm(f)
            out.append(np.r_[f, np.cross(p - centre, f) / length])
    return np.asarray(out).reshape(-1, 6)


def epsilon(wrenches):
    """Ferrari-Canny quality: radius of the largest origin-centred ball inside the hull of the wrenches (0 if the
    origin is not inside, or the contacts span less than 6D)."""
    from scipy.spatial import ConvexHull, QhullError
    if len(wrenches) < 7:
        return 0.
    try:
        hull = ConvexHull(wrenches)
    except (QhullError, ValueError):
        return 0.
    offsets = hull.equations[:, -1]                 # n . x + b <= 0 inside, with |n| = 1
    return float(max(0., -offsets.max()))


def support(wrenches, gravity):
    """Share of the weight the contacts cannot balance (0: they can), by non-negative least squares."""
    from scipy.optimize import nnls
    if not len(wrenches):
        return 1.
    _, residual = nnls(np.asarray(wrenches).T, -np.asarray(gravity))
    return float(residual / np.linalg.norm(gravity))


def thin(points, normals, cell):
    """One contact per grid cell: the mean point and normal of the skin there."""
    keys = np.floor(points / cell).astype(np.int64)
    _, index = np.unique(keys, axis=0, return_inverse=True)
    index = index.reshape(-1)
    count = np.bincount(index).astype(float)
    mean = lambda x: np.stack([np.bincount(index, x[:, i]) for i in range(3)], 1) / count[:, None]
    return mean(points), mean(normals)


def mass_centre(geometry):
    """The object's centre of mass for a uniform solid (the surface's area centroid when the mesh is not closed)."""
    import trimesh
    mesh = trimesh.Trimesh(geometry.vertices, geometry.faces, process=False)
    if mesh.is_volume:
        return np.asarray(mesh.center_mass)
    tri = mesh.triangles
    area = mesh.area_faces
    return (tri.mean(1) * area[:, None]).sum(0) / area.sum()


def surface_samples(geometry, count=4000, seed=0):
    """The object's vertices and `count` points spread over its faces by area (fixed seed; kept on the geometry): what
    can rest on a support, where a face lies on it with no vertex over it (a broad base on a small top)."""
    cached = getattr(geometry, '_surface_samples', None)
    if cached is not None:
        return cached
    tri = np.asarray(geometry.vertices)[np.asarray(geometry.faces)]
    area = .5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(tri), size=count, p=area / area.sum())
    a, b = rng.random(count), rng.random(count)
    flip = a + b > 1
    a[flip], b[flip] = 1 - a[flip], 1 - b[flip]
    t = tri[pick]
    points = np.concatenate([np.asarray(geometry.vertices), t[:, 0] + a[:, None] * (t[:, 1] - t[:, 0]) + b[:, None] * (t[:, 2] - t[:, 0])])
    geometry._surface_samples = points
    return points


WORKERS = 8          # processes a clip's frames are measured in (OBJ_RETARGET_CPU_WORKERS; 1: in this process)
INLINE = 24          # fewer frames than this are measured here: starting the processes costs more
_pool = None


def workers():
    import os
    return max(1, int(os.environ.get('OBJ_RETARGET_CPU_WORKERS', WORKERS)))


def pool():
    """The processes that measure frames (started once, on first use, as fresh interpreters: this one may hold a GPU)."""
    global _pool
    if _pool is None:
        import atexit
        from concurrent.futures import ProcessPoolExecutor
        from multiprocessing import get_context
        _pool = ProcessPoolExecutor(workers(), mp_context=get_context('spawn'))
        atexit.register(_pool.shutdown, wait=False, cancel_futures=True)
    return _pool


def frame_wrenches(task):
    """One frame from its contacts (plain arrays: any process can measure it): each holding hand's grasp quality and
    the support residual and contact count of everything that holds the object (None, None where the scene says
    nothing it rests on). task: hands [(side, points, normals)], resting (points, normals) or None, gravity, centre,
    length, options."""
    o, centre, length = task['options'], task['centre'], task['length']
    wrenches, quality = [], {}
    for side, points, normals in task['hands']:
        mine = cones(points, normals, centre, o['mu'], o['edges'], length)
        quality[side] = epsilon(mine)
        wrenches.append(mine)
    if task['resting'] is None and task.get('joint_reactions') is None:
        return quality, None, None
    if task['resting'] is not None:
        points, normals = task['resting']
        if len(points):
            wrenches.append(cones(points, normals, centre, o['floor_mu'], o['edges'], length))
    if task.get('joint_reactions') is not None:
        wrenches.append(np.asarray(task['joint_reactions'], dtype=float))
    stacked = np.concatenate(wrenches) if wrenches else np.zeros((0, 6))
    return quality, support(stacked, task['gravity']), len(stacked) // o['edges']


def evaluate(clip, body, geometry, motion, holding, scale, options=None):
    """Per frame: each holding hand's grasp quality and the object's support residual (NaN where not measured).

    A frame's contacts are found here (the object's distance field lives in this process); its friction cones, their
    convex hull in six dimensions and the least squares against gravity are plain arithmetic on a few hundred points
    and took a quarter of a second a frame, one frame after another: a clip's frames are measured side by side in
    worker processes (frame_wrenches: the same function, so the same numbers)."""
    o = dict(DEFAULTS, **(options or {}))
    n, s = clip.n, scale
    V = motion['vertices_camera']
    centre = mass_centre(geometry)                                       # object frame
    length = o['length_cm'] / 100 * s
    rows = {f'{side}_grasp_quality': np.full(n, np.nan) for side in holding}
    rows['support_residual'] = np.full(n, np.nan)
    rows['support_contacts'] = np.zeros(n)
    tasks = []
    for f in range(n):
        if not any(holding[side][f] for side in holding) or not clip.valid[f]:
            continue
        P = clip.object_pose[f]
        bent = clip.surface_at(f, geometry) if hasattr(clip, 'surface_at') else geometry   # straps as held then
        hands = []
        for side, held in holding.items():
            if not held[f]:
                continue
            skin = (V[f][body.hands[side].vertices] - P[:3, 3]) @ P[:3, :3]     # object frame
            d = bent.distance(skin)
            near = skin[d < o['contact_mm'] / 1000 * s]
            if not len(near):
                rows[f'{side}_grasp_quality'][f] = 0.
                continue
            points, normals = thin(near, bent.normal(near), o['cell_mm'] / 1000 * s)
            hands.append((side, points, normals))
        # what the object rests on (the scene's goal support, else the floor) pushes along its normal where the object's
        # vertices lie on its finite top (within floor_cm, either side); weight pulls against the scene's up
        kin = getattr(clip, 'kinematics', None)
        joint_reactions = (
            kin.bilateral_reaction_wrenches(centre, length, scale=100.0)
            if (kin is not None and kin.is_constrained)
            else None
        )
        resting = clip.support_contacts(f, geometry, surface_samples(geometry), o['floor_cm'] / 100 * s)
        gravity = None
        if resting is not None or joint_reactions is not None:
            if resting is not None and len(resting):
                out = -(P[:3, :3].T @ clip.support_normal[f])                      # the object's outward normal there
                points, _ = thin(resting, np.repeat(out[None], len(resting), 0), o['cell_mm'] / 1000 * s)
                resting = (points, np.repeat(out[None], len(points), 0))
            elif resting is not None:
                resting = (np.zeros((0, 3)), np.zeros((0, 3)))
            gravity = np.r_[-(P[:3, :3].T @ clip.up[f]), np.zeros(3)]            # weight at the centre: no torque about it
        tasks.append(dict(frame=f, hands=hands, resting=resting, joint_reactions=joint_reactions,
                          gravity=gravity, centre=centre, length=length, options=o))
    if len(tasks) < INLINE or workers() == 1:
        results = map(frame_wrenches, tasks)
    else:
        results = pool().map(frame_wrenches, tasks, chunksize=max(1, len(tasks) // (4 * workers())))
    for task, (quality, residual, contacts) in zip(tasks, results):
        f = task['frame']
        for side, value in quality.items():
            rows[f'{side}_grasp_quality'][f] = value
        if residual is not None:
            rows['support_residual'][f] = residual
            rows['support_contacts'][f] = contacts
    return rows
