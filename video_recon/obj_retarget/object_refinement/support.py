"""Support: how an object stands on what holds it, beyond touching it.

The contact relations ask only that the nearest point of a group lie in a band of a surface, so a resting box balanced on
one corner passes them, its other bottom corners several percent of its length above the floor where the video shows a
whole bottom edge down (a lean toward the camera that the outline cannot see). And a pivot under a floor contact can skate
along the floor while the object is raised by one end.

- rest: during a static interval the object stands on the horizontal surface nearest its lowest point (a relation active
  there: the floor, a shelf), on the face of its own that points most down: a flat part of its hull wide enough to stand
  on (`faces`: a hull facet's plane and the hull points within `slack` of it, at least `span` of its smallest extent both
  ways, so neither a rounded edge's strip nor a box tipped far onto one bottom edge passes for a face). Its corners
  must be down; leaning on an upright surface (a declared contact with one, or a barrier it touches), only the two of its
  lowest edge, and only when its centre lies between that edge and the surface (`leaning`): a lean goes toward what holds
  it, never away onto nothing. Its lowest point must touch (within `touch` of the length, above or below: a rest sunk
  into its surface is as wrong as one afloat) and each corner stand within `slack` (a soft box bends and a generated mesh
  is not square, so a bottom may bulge a few percent; but a few percent are not a lean). A rest whose lowest point stands
  more than `near` of the length off every surface is not on one (held still, or on what the scene does not have):
  reported, not pulled down.
  Which face is meant is only taken from the pose when the pose says it clearly: when another face (its normal more than
  `distinct` degrees from the best one's, so not a facet of the same side) points down almost as much (within `margin`
  degrees), the rest is reported as unclear and nothing is pulled. A hull has slanted facets a real object never stands
  on (from the rim of a small base to a wide top, say); pulled onto one of them, an object falls over in the solve.
- pivot: while a contact with a horizontal surface holds a moving object and the agent declared that it does not slip
  there (the relation's `motion`: pinned or rolling), the point lowest in one frame stays where it touched in the next,
  within `slide_rate` of the length a second. A contact declared sliding, or not declared, is not held: a dragged or
  pushed object slides, and the solve must not guess which it is (`travel` still measures it, for the audit to report).

Every cost saturates (`bounded`: at most `cap` sigmas however far off), and a rest's rows do not grow with the number of
frames it lasts: a support far from met pulls nothing, so it cannot trade the outline away, and the solve's outer gate
bounds what the outline may lose for it.

`plan` picks the points at the current poses (each outer pass, as the contact sets); `residual` measures them at any
poses, for the solver (option support) and the outer score (support_score). Heights in the relations' convention:
point . normal + offset.
"""
import numpy as np
from scipy.spatial import ConvexHull, QhullError

from .. import object_units as units

SUPPORT = dict(span=.6, slack=.025, touch=.01, sigma=.01, cap=5., slide_rate=.3, horizontal=.7, near=.2,
               distinct=10., margin=10.)
# span: a face spans at least this share of the object's smallest extent both ways; slack, touch, sigma: the height a
# corner and the lowest point may stand off before they cost, and the cost's scale, as shares of the object's length
# (slack is also how flat a face is); cap: the most a row costs, in sigmas; slide_rate: the pivot's travel a second that
# costs one unit, as a share of the length (a frame of travel at this rate at 30 fps is one percent of the length);
# horizontal: a surface is a floor when its normal is within this cosine of up (the floor barrier's normal); near: a
# rest's lowest point further off its surface than this share of the length is not on it; distinct, margin (degrees):
# another face counts as a rival when its normal is more than `distinct` from the chosen one's, and the choice is
# unclear when a rival points down within `margin` of it.
NO_SLIP = ('pinned', 'rolling')
FACES = {}


def corners(vertices):
    """The object's convex hull vertex ids (the points it can stand on)."""
    try:
        return ConvexHull(vertices).vertices
    except QhullError:
        return np.arange(len(vertices))


def faces(vertices, reach, flat):
    """The faces the object can stand on: [(outward unit normal, four vertex ids of its corners in order around it)]. Each
    hull facet's plane with the hull points within `flat` inside it, kept where they span at least `reach` along both of
    their principal axes; the corners are the points furthest out in its four diagonal directions (one deeper inside by
    as much as it lies further out counts the same). Cached per shape."""
    key = (hash(vertices.tobytes()), round(float(reach), 9), round(float(flat), 9))
    if key not in FACES:
        try:
            hull = ConvexHull(vertices)
        except QhullError:
            FACES[key] = []; return FACES[key]
        ids = hull.vertices; P = vertices[ids]; out, seen = [], set()
        for row in hull.equations:
            depth = P @ row[:3] + row[3]; on = np.flatnonzero(depth >= -flat)
            if len(on) < 3:
                continue
            X = P[on] - P[on].mean(0); axes = np.linalg.svd(X, full_matrices=False)[2]
            if min(np.ptp(X @ axes[0]), np.ptp(X @ axes[1])) < reach:
                continue
            ring = tuple(int(ids[on[np.argmax(X @ (a * axes[0] + b * axes[1]) + depth[on])]])
                         for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1)))
            if frozenset(ring) not in seen:
                seen.add(frozenset(ring)); out.append((row[:3] / np.linalg.norm(row[:3]), ring))
        FACES[key] = out
    return FACES[key]


def upward(priors):
    """The scene's up (coordinates.up_axis), else the normal of the barrier (else contact) facing most against camera y:
    unit or None."""
    from ..scene import load_scene
    spec = getattr(priors, 'spec', None)
    axis = load_scene(spec['scene']).get('coordinates', {}).get('up_axis') if spec else None
    if axis is not None:
        return np.asarray(axis, float) / np.linalg.norm(axis)
    rows = getattr(priors, 'relations', [])
    floors = [r for r in rows if r['kind'] == 'barrier'] or [r for r in rows if contact(r)]
    return min(floors, key=lambda r: r['normal'][1])['normal'] if floors else None


def contact(r):
    """A relation that holds the object on a surface (a band to lie in), not one that keeps it off (airborne)."""
    return r['kind'] in ('gap', 'patch') and r['maximum'] is not None


def footing(priors, local, P, frames, up, o, length):
    """(surface, lean, the points at P, their heights above the surface): the horizontal surface a pose stands on over these
    frames, the active one nearest its lowest point (of `local`, its hull points), and the upright ones it leans on (a
    contact active there, or a barrier within slack of it); None where no horizontal one is active."""
    rows = [r for r in priors.relations if r['active'][frames].all() and (r['kind'] == 'barrier' or contact(r))]
    horizontal = [r for r in rows if r['normal'] @ up > o['horizontal']]
    if not horizontal:
        return None
    points = local @ P[:3, :3].T + P[:3, 3]
    lean = [r for r in rows if abs(r['normal'] @ up) < 1 - o['horizontal']
            and (contact(r) or (points @ r['normal'] + r['offset']).min() <= o['slack'] * length)]
    surface = min(horizontal, key=lambda r: (points @ r['normal'] + r['offset']).min())
    return surface, lean, points, points @ surface['normal'] + surface['offset']


def leaning(V, shapes, R, t, surface, lean):
    """A lean's foot at pose (R, t): of the edges of the faces it can stand on, the lowest (both its corners), and the
    upright surfaces it leans toward: those the object's centre lies on the side of from the foot (the centre between the
    foot and the surface, so the surface holds it up). (foot, surfaces), or (None, []) when it leans toward none of them:
    then it stands on a face. Not the edge of its most downward face nearest the surface: a long box leaning like a ladder
    past 45 deg points a long side most down, and that side's edge nearest what it leans on is the top one, against it:
    asked down, the box would be laid flat."""
    up = np.asarray(surface['normal'], float)
    edges = {tuple(sorted((int(ring[k]), int(ring[(k + 1) % 4])))) for _, ring in shapes for k in range(4)
             if ring[k] != ring[(k + 1) % 4]}                                  # a ring's corners may coincide: a point is no edge
    height = lambda e: float(((V[list(e)] @ R.T + t) @ up).max())
    foot = min(sorted(edges), key=height)
    centre = V.mean(0) @ R.T + t - (V[list(foot)] @ R.T + t).mean(0)
    toward = []
    for r in lean:
        d = -np.asarray(r['normal'], float); d -= (d @ up) * up              # along the floor, toward the surface
        if np.linalg.norm(d) > 1e-9 and centre @ d > 0:
            toward.append(r)
    return (foot, toward) if toward else (None, [])


def seated(priors, P, interval, o=None):
    """P moved along the normal of the surface a rest there stands on until its lowest point touches it."""
    o = dict(SUPPORT, **(o or {})); up = upward(priors); V = priors.vertices
    found = (footing(priors, V[corners(V)], P, np.arange(interval[0], interval[1] + 1), up, o, float(np.ptp(V, 0).max()))
             if up is not None else None)
    if found is None:
        return P
    out = P.copy(); out[:3, 3] -= found[3].min() * np.asarray(found[0]['normal'], float)
    return out


def bounded(e, cap):
    """A cost that saturates: e near zero, never more than `cap` however large e is (signed)."""
    e = np.asarray(e, float)
    return e / np.sqrt(1. + (e / cap) ** 2)


def facing(shapes, R, down, o):
    """(index of the face pointing most down at rotation R, its angle from down, the angle of the best rival or None):
    a rival is a face whose normal is more than `distinct` degrees from the chosen one's (the facets of one side are
    one choice)."""
    normals = np.array([R @ n for n, _ in shapes])
    angles = np.degrees(np.arccos(np.clip(normals @ down, -1., 1.)))
    best = int(np.argmin(angles))
    apart = np.degrees(np.arccos(np.clip(normals @ normals[best], -1., 1.)))
    rivals = angles[apart > o['distinct']]
    return best, float(angles[best]), float(rivals.min()) if len(rivals) else None


def plan(priors, world, static, active, o=None, fps=None):
    """The support rows at the current world poses, for residual(): {rest, pivot} (what the solve holds), and what it
    only reports: travel (every horizontal contact's lowest point between frames, declared to slip or not), floating
    and unclear rests, and skipped ones with the reason. fps: the clip's (default the priors', else 30)."""
    o = dict(SUPPORT, **(o or {}))
    up = upward(priors) if hasattr(priors, 'relations') else None
    if up is None:
        return None
    fps = units.fps_of(fps if fps is not None else getattr(priors, 'fps', None))
    V = priors.vertices; local = V[corners(V)]
    smallest, length = float(np.ptp(V, 0).min()), float(np.ptp(V, 0).max())
    shapes = faces(V, o['span'] * smallest, o['slack'] * length)
    rest, pivot, travel, floating, unclear, skipped = [], [], [], [], [], []
    for a, b in static:
        if not active[a]:
            continue
        if not shapes:
            skipped.append(dict(interval=[a, b], reason='the object has no flat face wide enough to stand on')); continue
        found = footing(priors, local, world[a], np.arange(a, b + 1), up, o, length)
        if found is None:
            skipped.append(dict(interval=[a, b], reason='no horizontal surface (a floor barrier, a contact) is declared over '
                                                        'the whole interval')); continue
        surface, lean, _, h = found
        lowest = local[int(np.argmin(h))]
        if h.min() > o['near'] * length:
            floating.append(dict(interval=[a, b], surface=surface['name'], height=float(h.min()))); continue
        R, t = world[a][:3, :3], world[a][:3, 3]
        best, angle, rival = facing(shapes, R, -np.asarray(surface['normal'], float), o)
        foot, lean = leaning(V, shapes, R, t, surface, lean) if lean else (None, [])
        if foot is None and rival is not None and rival - angle < o['margin']:
            unclear.append(dict(interval=[a, b], surface=surface['name'], face_deg=angle, next_deg=rival,
                                height=float(h.min()))); continue
        rest.append(dict(frame=a, interval=[a, b], local=V[list(dict.fromkeys(foot or shapes[best][1]))], lowest=lowest,
                         normal=surface['normal'], offset=surface['offset'], surface=surface['name'],
                         shape='edge' if foot else 'face', lean=[r['name'] for r in lean], face_deg=angle))
    held = [r for r in priors.relations if contact(r) and r['normal'] @ up > o['horizontal']]
    shared = {f for a, b in static for f in range(a, b + 1)}
    for r in held:
        for f in np.flatnonzero(r['active'][:-1] & r['active'][1:]):
            if not (active[f] or active[f + 1]) or (f in shared and f + 1 in shared):
                continue
            P = world[f]; h = (V[r['ids']] @ P[:3, :3].T + P[:3, 3]) @ r['normal'] + r['offset']
            row = dict(frame=int(f), local=V[r['ids'][int(np.argmin(h))]], normal=r['normal'], relation=r['name'],
                       motion=r.get('motion'))
            travel.append(row)
            if row['motion'] in NO_SLIP:
                pivot.append(row)
    return dict(rest=rest, pivot=pivot, travel=travel, floating=floating, unclear=unclear, skipped=skipped,
                slack=o['slack'] * length, touch=o['touch'] * length, sigma=o['sigma'] * length, cap=o['cap'],
                slide=units.per_frame(o['slide_rate'], fps) * length, length=length, fps=fps)


def standing(P, row, support):
    """(heights of a rest's corners, the height of its lowest point) at pose P, and the costs: each corner above what it
    may, the lowest point off its surface either way."""
    h = (np.vstack([row['local'], row['lowest']]) @ P[:3, :3].T + P[:3, 3]) @ row['normal'] + row['offset']
    return h[:-1], h[-1], np.maximum(np.r_[h[:-1] - support['slack'], abs(h[-1]) - support['touch']], 0.)


def slid(poses, row):
    """How far a contact's lowest point of frame f travels along its surface to frame f + 1 (vector)."""
    f = row['frame']
    p, q = (poses[g][:3, :3] @ row['local'] + poses[g][:3, 3] for g in (f, f + 1))
    d = q - p
    return d - (d @ row['normal']) * row['normal']


def residual(poses, support):
    """(values (m,), frames (m, k)): each rest's corners above its surface by more than slack and its lowest point off
    it by more than touch, in sigmas; each no-slip pivot's travel along its surface in slides; every value saturating
    at `cap`."""
    values, frames = [], []
    cap = support.get('cap', SUPPORT['cap'])
    for row in support['rest']:
        for e in bounded(standing(poses[row['frame']], row, support)[2] / support['sigma'], cap):
            values.append(e); frames.append([row['frame'], row['frame']])
    for row in support['pivot']:
        f = row['frame']
        for e in bounded(slid(poses, row) / support['slide'], cap):
            values.append(e); frames.append([f, f + 1])
    return np.asarray(values, float), np.asarray(frames, int).reshape(-1, 2)


def report(priors, world, static, o=None, fps=None):
    """Per static interval how it stands (the heights of the corners it needs down, the shape, what it leans on; sunk
    when its lowest point lies below its surface; floating, unclear and skipped ones with why) and per horizontal contact
    how fast its lowest point travels along the surface, with what the agent declared of it: what the audit and a run's
    report show."""
    o = dict(SUPPORT, **(o or {}))
    support = plan(priors, world, static, np.ones(len(world), bool), o, fps)
    if support is None:
        return None
    pct = lambda x: round(100 * float(x) / support['length'], 2)
    rests = []
    for row in support['rest']:
        h, low, cost = standing(world[row['frame']], row, support)
        rests.append(dict(interval=row['interval'], surface=row['surface'], needs=row['shape'], lean=row['lean'],
                          heights_pct=[pct(x) for x in h], lowest_pct=pct(low), down=bool(not cost.any()),
                          sunk=bool(low < -support['touch']), face_deg=round(row['face_deg'], 1)))
    for row in support['floating']:
        rests.append(dict(interval=row['interval'], surface=row['surface'], needs=None, floating=True, down=False,
                          heights_pct=[pct(row['height'])]))
    for row in support['unclear']:
        rests.append(dict(interval=row['interval'], surface=row['surface'], needs=None, unclear=True, down=False,
                          face_deg=round(row['face_deg'], 1), next_deg=round(row['next_deg'], 1),
                          lowest_pct=pct(row['height']), sunk=bool(row['height'] < -support['touch'])))
    slides = [dict(frame=row['frame'], relation=row['relation'], motion=row['motion'],
                   rate_pct=round(100 * float(np.linalg.norm(slid(world, row))) * support['fps'] / support['length'], 1))
              for row in support['travel']]
    return dict(rests=sorted(rests, key=lambda r: r['interval']), slides=slides, skipped=support['skipped'],
                slack_pct=100 * o['slack'], touch_pct=100 * o['touch'], slide_rate_pct=100 * o['slide_rate'])


def stands(priors, world, interval, o=None):
    """Whether a rest at these poses stands (its corners within slack of its surface, its lowest point within touch), and
    the corners' heights in % of the object's length; None where no surface holds it or the face it stands on is
    unclear."""
    a, b = interval
    support = plan(priors, world, [interval], np.ones(len(world), bool), o)
    row = next((r for r in (support or {}).get('rest', []) if r['interval'] == [a, b]), None)
    if row is None:
        return None
    h, _, cost = standing(world[a], row, support)
    return bool(not cost.any()), [round(100 * float(x) / support['length'], 2) for x in h]


def settle(priors, source, world, interval, o=None, turns=range(-30, 31, 3), samples=3, drop=None):
    """A rest that does not stand, turned toward or away from the camera (the turn its outline hardly shows: about the
    camera's horizontal axis through its centre, then its vertical one) and seated, until it stands; of the turns that
    stand, the one whose outline fits best (IoU at a few of its frames). (pose or None, record with the turn about each
    axis). The solver's bounded steps, held by the outline, stop short of such a turn. drop: the most IoU the settled
    pose may lose against the pose it started from (the turn is one the outline hardly shows: a turn that costs more is
    not it, and the rest is left for the audit to report)."""
    from scipy.spatial.transform import Rotation
    a, b = interval
    first = stands(priors, world, interval, o)
    if first is None:              # no rest to settle: afloat, on no declared surface, or the face it stands on unclear
        return None, dict(interval=[a, b], stood=None, heights_pct=None)
    if first[0]:
        return None, dict(interval=[a, b], stood=True, heights_pct=first[1])
    C = priors.cameras; inv = np.linalg.inv(C)
    frames = sorted({int(round(f)) for f in np.linspace(a, b, samples) if source.confidence[int(round(f))] > 0}) or [a]
    def fits(W):
        poses = inv @ np.repeat(W[None], len(C), 0)
        return float(np.mean([float(source.evaluate(poses, [f])[0]['iou']) for f in frames]))
    def turned(W, axis, deg):
        centre = W[:3, :3] @ priors.vertices.mean(0) + W[:3, 3]
        R = Rotation.from_rotvec(axis / np.linalg.norm(axis) * np.deg2rad(deg)).as_matrix()
        out = W.copy(); out[:3, :3] = R @ W[:3, :3]; out[:3, 3] = R @ (W[:3, 3] - centre) + centre
        return C[a] @ priors.project_pose(a, inv[a] @ seated(priors, out, interval, o))
    best, tried, start, turn = None, 0, world[a], []
    for axis in (C[a][:3, 0], C[a][:3, 1]):                # the camera's horizontal, then vertical axis, in the world
        for deg in turns:
            W = turned(start, axis, deg); tried += 1
            rest = np.array(world, copy=True); rest[a:b + 1] = W
            standing = stands(priors, rest, interval, o)
            if standing and standing[0]:
                score = fits(W)
                if best is None or score > best[0]:
                    best = (score, W, turn + [deg], standing[1])
        if best is not None:
            start, turn = best[1], best[2]
        else:
            turn = turn + [0]
    record = dict(interval=[a, b], stood=False, heights_pct=first[1], tried=tried, settled=False)
    if best is None:
        return None, record
    if drop is not None:
        before = fits(world[a])
        if best[0] < before - drop:
            return None, dict(record, refused='outline', iou_before=round(before, 4), iou=round(best[0], 4),
                              turn_deg=(best[2] + [0, 0])[:2])
    return best[1], dict(record, settled=True, iou=round(best[0], 4), turn_deg=(best[2] + [0, 0])[:2],
                         settled_heights_pct=best[3])


def carried(world, interval, pose, centre, halo, free, cuts=(), seat=None, valid=None):
    """World poses with a rest set to `pose` and its correction carried into the moving frames beside it, easing out over
    `halo` frames (smoothstep, as a local revision's halo) and stopping at a frame not `free` (inactive, another rest) or a
    cut. A rest turned alone leaves a step at its ends. The turn is about the object's centre (`centre`, local) and the
    centre's shift goes with it. Each frame is then seated as the rest was (`seat(f, pose)`: its contacts and barriers, by
    translation), and a frame physically valid before (`valid(f, pose)`) that is not after takes half the share, down to
    an eighth, else none: carried unseated into frames held by a wall contact, a correction fails frames that passed."""
    from scipy.spatial.transform import Rotation
    a, b = interval; old = world[a]; out = np.array(world, copy=True)
    turn = Rotation.from_matrix(pose[:3, :3] @ old[:3, :3].T).as_rotvec()
    shift = (pose[:3, :3] @ centre + pose[:3, 3]) - (old[:3, :3] @ centre + old[:3, 3])
    cuts = set(cuts)
    def moved(f, share):
        P = world[f]; Q = P.copy()
        Q[:3, :3] = Rotation.from_rotvec(share * turn).as_matrix() @ P[:3, :3]
        Q[:3, 3] = P[:3, :3] @ centre + P[:3, 3] + share * shift - Q[:3, :3] @ centre
        return seat(f, Q) if seat is not None else Q
    for side, edge in ((-1, a), (1, b)):
        for k in range(1, halo + 1):
            f = edge + side * k
            if not 0 <= f < len(world) or not free[f] or (f + 1 if side < 0 else f) in cuts:
                break
            u = 1 - k / (halo + 1); w = u * u * (3 - 2 * u)
            guard = valid is not None and valid(f, world[f])
            for share in (w, w / 2, w / 4, w / 8):
                Q = moved(f, share)
                if not guard or valid(f, Q):
                    out[f] = Q
                    break
    out[a:b + 1] = pose
    return out

