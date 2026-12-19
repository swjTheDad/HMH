"""Can a rigid object rest like this? Physical plausibility of a posed mesh among the boxes of a
fixed scene, with gravity along -up:

- gaps: distance of the mesh to every scene object (negative: through it);
- contacts: objects within `touch` of the mesh, and the touching points;
- support: seen along gravity, the centre of mass must lie over the contacts (inside the convex
  hull of the touching points, within `margin`), otherwise the object tips towards `tip`. An
  object leaning on an upright surface (a wall) may sit up to `friction` further out sideways
  or towards it: friction at both contacts holds a small sideways lean, not one away from it.

The centre of mass assumes uniform density over the surface (a shell): coarse, but enough to
tell which way a leaning object would fall. No friction or forces are modelled.
"""
import numpy as np
from scipy.spatial import ConvexHull, QhullError

from ..scene import geometry_boxes, load_scene, quaternion_matrix
from ..support_surface import finite_top
from ..workflow.object_environment import signed_box
from .geometry import unit


def scene_boxes(scene_path):
    """(boxes, up): every collision box of the scene in world units, and its up axis (None if unset)."""
    scene = load_scene(scene_path)
    boxes = []
    for obj in scene['objects']:
        R = np.asarray(quaternion_matrix(obj['quaternion_wxyz'])); centre = np.asarray(obj['position'], float)
        for b in geometry_boxes(obj):
            boxes.append(dict(name=obj['name'], role=obj.get('role'), R=R, centre=centre + R @ np.asarray(b['position'], float),
                              half=np.asarray(b['half_size'], float)))
    up = scene.get('coordinates', {}).get('up_axis')
    return boxes, (unit(up) if up is not None else None)


def surface_centroid(vertices, faces):
    """Area-weighted centroid of the surface (uniform shell) in the mesh's own coordinates."""
    tri = np.asarray(vertices)[np.asarray(faces)]
    area = .5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    return (tri.mean(1) * area[:, None]).sum(0) / area.sum()


def distances(points, boxes):
    """{object name: per-point signed distance} (the nearest of an object's boxes)."""
    out = {}
    for b in boxes:
        d = signed_box((points - b['centre']) @ b['R'], b['half'])
        out[b['name']] = np.minimum(out[b['name']], d) if b['name'] in out else d
    return out


def outside(point, region):
    """Signed distance of a 2-D point from the convex hull of 2-D points (negative inside), and the
    nearest hull point. Degenerate hulls (one point, a segment) have no inside."""
    region = np.unique(np.round(region, 9), axis=0)
    try:
        hull = ConvexHull(region)
    except (QhullError, ValueError):
        hull = None
    if hull is None:  # collinear or single: distance to the segment through the extreme points
        if len(region) == 1:
            return float(np.linalg.norm(point - region[0])), region[0]
        axis = region[-1] - region[0]; axis = axis / np.linalg.norm(axis)
        s = (region - region[0]) @ axis
        a, b = region[0] + s.min() * axis, region[0] + s.max() * axis
        t = np.clip((point - a) @ (b - a) / max((b - a) @ (b - a), 1e-18), 0, 1)
        near = a + t * (b - a)
        return float(np.linalg.norm(point - near)), near
    eq = hull.equations  # n.x + c <= 0 inside
    inside = float(np.max(eq[:, :2] @ point + eq[:, 2]))
    best, near = np.inf, None
    for i, j in hull.simplices:
        a, b = region[i], region[j]
        t = np.clip((point - a) @ (b - a) / max((b - a) @ (b - a), 1e-18), 0, 1)
        q = a + t * (b - a); d = np.linalg.norm(point - q)
        if d < best:
            best, near = d, q
    return (float(best) if inside > 0 else -float(best)), near


def assess(world, centre, boxes, up, touch, margin, friction=0.):
    """Statics of posed vertices `world` with centre of mass `centre` (world units)."""
    up = unit(up)
    gaps = {name: d for name, d in distances(world, boxes).items()}
    # A load-bearing top is one-sided even when its solid box is a thin slab.
    for name in {b['name'] for b in boxes if b.get('role') == 'support'}:
        tops = [finite_top(world, b, up)[2] for b in boxes if b['name'] == name and b.get('role') == 'support']
        gaps[name] = np.minimum.reduce(tops)
    contacts = sorted(name for name, d in gaps.items() if d.min() <= touch)
    points = np.concatenate([world[gaps[name] <= touch] for name in contacts]) if contacts else np.zeros((0, 3))
    e1 = unit(np.cross(up, np.eye(3)[np.argmin(np.abs(up))])); e2 = np.cross(up, e1)
    flat = lambda x: np.c_[x @ e1, x @ e2] if np.ndim(x) == 2 else np.r_[x @ e1, x @ e2]
    result = dict(gaps={name: round(float(d.min()), 6) for name, d in gaps.items()}, contacts=contacts,
                  penetration={name: round(float(-d.min()), 6) for name, d in gaps.items() if d.min() < -touch})
    if not len(points):
        return dict(result, stable=False, support_distance=None, tip=None, note='touches nothing')
    distance, near = outside(flat(centre), flat(points))
    tip, held = None, False
    if distance > margin:
        d2 = flat(centre) - near
        tip = unit(d2[0] * e1 + d2[1] * e2)
        for name in contacts:  # an upright surface it leans on, the lean not away from it
            box = next(b for b in boxes if b['name'] == name)
            axis, sign = face_towards(box, world[gaps[name] <= touch].mean(0), centre)
            normal = box['R'][:, axis] * sign
            held |= abs(normal @ up) < .7 and tip @ normal <= .5 and distance <= friction
        tip = tip.tolist()
    return dict(result, stable=bool((distance <= margin or held) and not result['penetration']), support_distance=round(distance, 6), tip=tip,
                **(dict(note='held by friction at its contacts') if held else {}))


def leaning_on(world, centre, boxes, tip, reach, exclude=()):
    """The scene object a tipping pose would fall onto: the nearest one within `reach` of the mesh
    whose nearest point lies on the tipping side of the centre of mass; (name, gap) or (None, None)."""
    best = (None, None)
    for name, d in distances(world, boxes).items():
        if name in exclude or d.min() > reach:
            continue
        mine = [b for b in boxes if b['name'] == name]
        k = int(np.argmin(d)); p = world[k]
        # nearest point of the object to the mesh's nearest vertex
        near = min((b['centre'] + b['R'] @ np.clip((p - b['centre']) @ b['R'], -b['half'], b['half']) for b in mine),
                   key=lambda q: np.linalg.norm(q - p))
        if (near - centre) @ np.asarray(tip) > 0 and (best[1] is None or d[k] < best[1]):
            best = (name, float(d[k]))
    return best


def face_towards(box, point, toward=None):
    """Face of a box (axis, sign) whose outward side holds `point`: the face it lies furthest beyond, or, for a point
    inside the box, the nearest face (distances in world units: a contact that dips into a thin floor slab belongs to
    its top, not to the side its long axis points to). `toward` (the object's centre) sets the side when given."""
    local = (np.asarray(point) - box['centre']) @ box['R']
    axis = int(np.argmax(np.abs(local) - box['half']))
    side = local if toward is None else (np.asarray(toward) - box['centre']) @ box['R']
    return axis, 1 if side[axis] >= 0 else -1


def face_surface(box, point, toward=None):
    """That face as a finite plane: normal, point, tangent_u and bounds_uv (geometry.plane's surface)."""
    axis, sign = face_towards(box, point, toward)
    u, v = (axis + 1) % 3, (axis + 2) % 3
    normal = box['R'][:, axis] * sign
    return dict(normal=normal.tolist(), point=(box['centre'] + normal * box['half'][axis]).tolist(),
                tangent_u=box['R'][:, u].tolist(), bounds_uv=[-box['half'][u], -box['half'][v], box['half'][u], box['half'][v]])
