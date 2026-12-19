"""An opening carved into the asset's single rigid mesh, from what the source shows (docs/ASSET_FIT.md, Openings).

A generated mesh can draw a real opening (a box's hand hole, a crate's handle slot) as paint on a closed surface or as
a shallow dent, so fingers that go in on the video have nowhere to go on the mesh: the contact is wrong whatever the
hand solver does. `opening` carves one opening into the same mesh: an entrance (a rounded rectangle in one of the
object's flat faces, `depth` deep) and, when the request asks for it, a wider space behind it (`behind`), which leaves
the entrance a lip whose back fingers can hook. The cut is a boolean difference (Blender's exact solver,
blender_cut.py). Nothing else changes: vertices and faces away from the cut keep their coordinates, parts and colours,
and the canonical frame and scale stay. One opening per request; a second opening is a request on the new version.

The new faces get parts of their own, with labels '<name> wall' etc. and P-names for contact lines:
  wall    the entrance's sides;
  bottom  the pocket's floor (no space behind);
  lip     the back of the entrance's lip, facing into the space behind;
  inside  the space's other faces.
An opening does not make a contact. The contact line still names the hand segments, the region (now also these
P-names) and how they touch, from what the source shows.

REQUEST (asset-opening-request/v1). Sizes are shares of the object, which is what one judges by looking at the source:
  {"asset_mesh_sha256": "...",        the mesh the request was made on (object/mesh_centered.obj of ASSET)
   "name": "hand hole 1",             unique among the asset's openings
   "face": "F3",                      the flat face it is in (the regions board's names)
   "centre": [0.5, 0.75],             where on the face: shares of its extent along u (its longer spread) and v
   "size": [0.3, 0.15],               the entrance: shares of the face's extent along u and v
   "corner": 0.5,                     corner radius, a share of the entrance's half size across its narrow side
   "depth": 0.03,                     how deep the entrance goes: a share of the object's thickness along the face normal
   "behind": {"grow": [0.3, 0.6], "depth": 0.1},   optional: the space after the entrance, its outline wider by these
                                      shares of the entrance's size along u and v, its depth a share of the thickness
   "metre": 3.5,                      optional: mesh units per metre of the person (cm in the record, the finger and
                                      grid checks); by default from the asset's person_scale and source_scale
   "frame": {"u": [...], "normal": [...], "extent": [...]},   recommended (needed for a request written on the mesh
                                      before an earlier opening of the same review): the face as opening-faces drew it
                                      (faces.json: u, normal, extent_mesh_units), so the shares mean what the board
                                      showed and the face is checked to be the same
   "evidence": {"frames": ["...jpg"], "why": "...", "contact": "..."}}   the source frames that show the opening, why it
                                      is an opening and not a printed mark, and the contact that needs it
`opening-faces` draws every flat face from outside with u (right) and v (up) before any request exists. `opening`
refuses a request whose entrance or space leaves its face's own surface (not just its bounding box), reaches through
the object, or repeats an opening the asset already has.

Checks (record.json "checks"; the new version is written only when all pass):
  local       faces away from the cut keep their vertices, parts and colours;
  on_face     the old surface the cut changed lies on the face (a corner past a round face's edge would cut the side);
  closed      one closed piece as before, with no new tunnel (the Euler characteristic is unchanged);
  removed     the cut removed material (a request inside a space the mesh already has changes nothing);
  empty       probe points in the entrance and the space are empty now (they may have been in a dent already);
  solid       the lip around the entrance and the wall beyond the space are still solid;
  parts       every new part has surface the contact regions can name;
  grid        humanfit's body distance grid resolves the opening. The grid is laid out in the person's millimetres
              (`grid_step_mm` a cell, `grid_margin_mm` round the object, at most `grid_max_cells` cells: humanfit's
              defaults), so the check needs the mesh units of one metre of the person: per video, the asset's
              person_scale (scene units per metre) over its source_scale (scene units per mesh unit), else the
              request's `metre`. There the entrance is 3 cells across and the lip 2 cells thick, and the grid's own
              interpolated distance positive in the entrance and the space and negative in the lip (a thinner lip
              blurs into the space); each video's record says the grid_step_mm it would need. An opening carved with a
              finer step than the default records it in the asset (asset.json body_grid_step_mm) and the handoff
              carries it, so humanfit lays its grid out as fine. Without any person scale the check is not run, and the
              record says so;
  fingers     with a metre: the entrance is wider than a finger.
  bearing     a calibration's load-bearing and excluded regions are vertex ids of the mesh before the cut: they are
              mapped onto the new mesh by coordinates and written to its fit/calibration.json (vertex_ids.py); a cut
              that removes the bearing region is refused.
OUT is the new asset version, in the base's layout so every later stage reads it as it reads the base, with
opening/<name>/ (request.json, record.json, board.jpg, review.template.json). It is a candidate until a review
accepts it.
"""
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from ..object_refinement.storage import sha
from .task import read, write

SETTINGS = dict(outside=.05, corner_segments=6, face_margin=.02, max_depth=.95, overlap=.5, lip_probe=.5, beyond=.05,
                snap=1e-5, min_part_samples=20, grid_step_mm=2.5, grid_margin_mm=100., grid_max_cells=64e6,
                grid_cells=3., lip_cells=2.,
                finger_cm=1.8, edge_tolerance=.01, removed_share=.05, face_turn_deg=2., face_extent_share=.02,
                blender='blender', timeout=900)
# outside: the entrance cutter starts this share of the thickness outside the face's plane (clears dents and bulges);
# face_margin: the entrance and the space stay this share inside the face's extent; max_depth: entrance and space reach
# at most this share of the thickness (an open container's inside is a deep pocket; the checks keep its floor solid); overlap: the entrance cutter reaches this share of the space's depth into it, so
# the two volumes overlap instead of touching; lip_probe, beyond: where the lip and the wall beyond the space are probed;
# snap: result vertices within this share of the object's extent of an old vertex are that vertex (Blender works in
# float32); grid_step_mm, grid_margin_mm, grid_max_cells: humanfit's default body distance grid, in the person's
# millimetres (humanfit/pipeline.py DEFAULTS: grid_step_mm, grid_margin_mm, grid_cells); edge_tolerance: old faces the
# cut changes lie within the face's support grown by this share of its extent; removed_share: the cut removes at least
# this share of the entrance's volume (a request inside a space the mesh has already changes nothing).
ROLES = {1: 'wall', 2: 'bottom', 3: 'lip', 4: 'inside'}
WALL, BOTTOM, LIP, INSIDE = 1, 2, 3, 4
ROLE_BGR = {1: (40, 120, 230), 2: (230, 160, 60), 3: (160, 40, 230), 4: (80, 200, 120)}   # boards only


# ---------------------------------------------------------------------------------------------- geometry
def positive(a):
    """The direction with its largest component positive."""
    return a if a[np.argmax(np.abs(a))] >= 0 else -a


def squarer(axes, tol=.05):
    """Of two in-plane axes of a square face, the one nearer the canonical x axis, else y, else z (compared within tol,
    so a face turned near 45 degrees does not flip with a remesh); at a tie, the one with the larger component sum."""
    a, b = (positive(x) for x in axes)
    for k in range(3):
        if abs(abs(a[k]) - abs(b[k])) > tol:
            return a if abs(a[k]) > abs(b[k]) else b
    return a if a.sum() >= b.sum() else b


def face_frame(regions, name, square=1.05, u=None):
    """The plane of face `name` (F1..): its outward normal n, in-plane axes u and v = n x u (u right and v up seen from
    outside), a point on the plane, the face's extent along u and v (1st-99th percentile of its surface points) and its
    support (face_support: where its own surface is, notches kept). u runs along the longer side of the smallest rectangle
    around the face; on a square face (sides within `square`) along the side nearer the canonical x axis (squarer).
    A request that copies the face's u from opening-faces keeps that frame (`u`, projected onto the plane)."""
    from shapely.geometry import MultiPoint
    if not (isinstance(name, str) and name[:1] == 'F' and name[1:].isdigit()):
        raise ValueError(f'face {name!r}: a flat face name (F1..F{len(regions.planes)})')
    i = int(name[1:]) - 1
    regions.check_face(i)
    p = regions.planes[i]
    n = np.asarray(p['normal'], float) / np.linalg.norm(p['normal'])
    points = regions.points[regions.face_of == i]
    on = points - np.outer(points @ n - p['offset'], n)
    origin = on.mean(0)
    if u is not None:
        u = np.asarray(u, float) - n * (np.asarray(u, float) @ n)
        if np.linalg.norm(u) < .5:
            raise ValueError(f'the frame u given for {name} does not lie in its plane: draw opening-faces again')
        u /= np.linalg.norm(u)
    else:
        e1 = np.linalg.svd(on - origin, full_matrices=False)[2][0]
        e1 = e1 - n * (e1 @ n)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(n, e1)
        corners = np.asarray(MultiPoint((on - origin) @ np.c_[e1, e2]).minimum_rotated_rectangle.exterior.coords)[:3]
        sides = [corners[1] - corners[0], corners[2] - corners[1]]
        lengths = [np.linalg.norm(s) for s in sides]
        axes = [(s[0] * e1 + s[1] * e2) / max(np.linalg.norm(s), 1e-12) for s in sides]
        u = squarer(axes) if max(lengths) <= square * min(lengths) else positive(axes[int(np.argmax(lengths))])
    v = np.cross(n, u)
    st = (on - origin) @ np.c_[u, v]
    return dict(name=name, normal=n, u=u, v=v, origin=origin, lo=np.percentile(st, 1, 0), hi=np.percentile(st, 99, 0),
                support=face_support(regions, i, origin, u, v))


def face_support(regions, i, origin, u, v):
    """Where the face's own surface is, in (u, v): the union of the mesh triangles that lie on it (Regions.face_ids),
    with its outer edge as it is (a notch in an L-shaped face stays a notch) and holes inside it filled (a dent or an
    opening already there is still part of the face to carve)."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    tri = regions.vertices[regions.faces[regions.face_ids() == i]]
    flat = (tri - origin) @ np.c_[u, v]
    area = np.abs(np.cross(flat[:, 1] - flat[:, 0], flat[:, 2] - flat[:, 0])) / 2
    pieces = unary_union([Polygon(t) for t, a in zip(flat, area) if a > 1e-14])
    scale = float(np.ptp(flat.reshape(-1, 2), 0).max()) if len(flat) else 1.
    pieces = pieces.buffer(1e-6 * scale).buffer(-1e-6 * scale)        # close the seams between triangles
    parts = getattr(pieces, 'geoms', [pieces])
    return unary_union([Polygon(p.exterior) for p in parts if not p.is_empty])


def outline(half_u, half_v, corner, segments):
    """A rounded rectangle about (0, 0), counter-clockwise in (u, v): corner radius corner * the smaller half size."""
    r = float(np.clip(corner, 0, 1)) * min(half_u, half_v)
    if r <= 1e-12:
        return np.array([[half_u, half_v], [-half_u, half_v], [-half_u, -half_v], [half_u, -half_v]])
    points = [(cu * (half_u - r) + r * np.cos(t), cv * (half_v - r) + r * np.sin(t))
              for (cu, cv), start in zip([(1, 1), (-1, 1), (-1, -1), (1, -1)], (0, 90, 180, 270))
              for t in np.radians(np.linspace(start, start + 90, segments + 1))]
    points = np.asarray(points)
    keep = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-9 * max(half_u, half_v)]
    keep[-1] &= np.linalg.norm(points[-1] - points[0]) > 1e-9 * max(half_u, half_v)
    return points[keep]


def prism(frame, centre, ring, top, bottom, roles):
    """A closed triangle prism over the ring (u, v about `centre`) between offsets top > bottom along the face normal;
    roles (sides, top cap, bottom cap). Returns vertices, outward faces and a role per face."""
    n, u, v = frame['normal'], frame['u'], frame['v']
    k = len(ring)
    flat = ring[:, :1] * u + ring[:, 1:] * v
    vertices = np.vstack([centre + top * n + flat, centre + bottom * n + flat, [centre + top * n], [centre + bottom * n]])
    i, j = np.arange(k), (np.arange(k) + 1) % k
    faces = np.vstack([np.c_[i, k + i, k + j], np.c_[i, k + j, j],            # sides
                       np.c_[np.full(k, 2 * k), i, j],                       # top cap (+n)
                       np.c_[np.full(k, 2 * k + 1), k + j, k + i]])          # bottom cap (-n)
    role = np.r_[np.full(2 * k, roles[0]), np.full(k, roles[1]), np.full(k, roles[2])]
    return vertices, faces, role


def cutters(frame, request, thickness, settings):
    """The entrance and, when asked, the space behind it (or full through-tunnel when mode=='through') as closed prisms."""
    s = settings
    mode = str(request.get('mode') or 'pocket').strip().lower()
    extent = frame['hi'] - frame['lo']
    st = frame['lo'] + np.asarray(request['centre'], float) * extent
    centre = frame['origin'] + st[0] * frame['u'] + st[1] * frame['v']
    half = np.asarray(request['size'], float) * extent / 2
    corner = float(request.get('corner', .5))
    ring = outline(*half, corner, s['corner_segments'])
    if mode == 'through':
        depth = float(thickness)
        geometry = dict(mode='through', centre=centre, centre_st=st, half=half, depth=depth, corner=corner,
                        thickness=thickness, rings=dict(entrance=st + ring))
        pad = s['outside'] * thickness
        pieces = [prism(frame, centre, ring, pad, -(thickness + pad), (WALL, WALL, WALL))]
        return pieces, geometry
    depth = float(request['depth']) * thickness
    geometry = dict(mode='pocket', centre=centre, centre_st=st, half=half, depth=depth, corner=corner,
                    thickness=thickness, rings=dict(entrance=st + ring))
    behind = request.get('behind')
    if not behind:
        pieces = [prism(frame, centre, ring, s['outside'] * thickness, -depth, (WALL, WALL, BOTTOM))]
    else:
        grown = half * (1 + np.asarray(behind['grow'], float))
        space = float(behind['depth']) * thickness
        wide = outline(*grown, corner, s['corner_segments'])
        pieces = [prism(frame, centre, ring, s['outside'] * thickness, -(depth + s['overlap'] * space), (WALL, WALL, INSIDE)),
                  prism(frame, centre, wide, -depth, -(depth + space), (INSIDE, LIP, INSIDE))]
        geometry.update(behind_half=grown, behind_depth=space)
        geometry['rings']['space'] = st + wide
    return pieces, geometry


def inside_face(frame, geometry, settings):
    """Refuse an entrance or space that leaves the face's own surface (its support, shrunk by face_margin of its
    extent): a box around a round or slanted face would let a corner cut the side next to it."""
    from shapely.geometry import Polygon
    margin = settings['face_margin'] * float(min(frame['hi'] - frame['lo']))
    allowed = frame['support'].buffer(-margin)
    for name, ring in geometry['rings'].items():
        if not allowed.contains(Polygon(ring)):
            raise ValueError(f"the opening's {name} leaves face {frame['name']}: its outline must stay on the face's own "
                             f'surface, {settings["face_margin"]} of its extent inside its edge (draw opening-faces and '
                             'make it smaller or move it in)')


def same_face(frame, given, settings):
    """A request that carries its face's frame (opening-faces: normal and extent) is placed on the same face here: the
    normal within face_turn_deg and the extent within face_extent_share (an earlier opening, or another mesh, would
    change them)."""
    if not given or not {'normal', 'extent'} <= set(given):
        return
    turn = np.degrees(np.arccos(np.clip(frame['normal'] @ np.asarray(given['normal'], float), -1, 1)))
    extent = frame['hi'] - frame['lo']
    change = np.abs(extent / np.asarray(given['extent'], float) - 1)
    if turn > settings['face_turn_deg'] or np.any(change > settings['face_extent_share']):
        raise ValueError(f"face {frame['name']} is not the face the request was written for (normal turned {turn:.1f} deg, "
                         f'extent changed by {np.round(change, 3).tolist()}): draw opening-faces again on this version')


def validate(request, frame, settings):
    """Refuse a request whose entrance or space leaves its face or reaches too deep (in pocket mode), or lacks evidence."""
    s = settings
    mode = str(request.get('mode') or 'pocket').strip().lower()
    if mode not in ('pocket', 'through'):
        raise ValueError(f'mode must be "pocket" or "through", got {mode!r}')
    req_keys = ('name', 'face', 'centre', 'size') if mode == 'through' else ('name', 'face', 'centre', 'size', 'depth')
    for key in req_keys:
        if key not in request:
            raise ValueError(f'the request needs "{key}"')
    centre, size = np.asarray(request['centre'], float), np.asarray(request['size'], float)
    if centre.shape != (2,) or size.shape != (2,) or np.any(size <= 0):
        raise ValueError('centre and size are two shares each (u, v), size above 0')
    reach = size / 2
    behind = request.get('behind')
    if mode == 'through' and behind:
        raise ValueError('through-opening mode ("mode": "through") does not take "behind"')
    if behind:
        grow = np.asarray(behind.get('grow', [0, 0]), float)
        if grow.shape != (2,) or np.any(grow < 0) or float(behind.get('depth', 0)) <= 0:
            raise ValueError('behind needs grow (two shares, 0 or more) and a depth above 0')
        reach = reach * (1 + grow)
    if np.any(centre - reach < s['face_margin']) or np.any(centre + reach > 1 - s['face_margin']):
        raise ValueError(f"the opening leaves face {request['face']}: centre {centre.tolist()} with half sizes "
                         f"{np.round(reach, 3).tolist()} (shares of the face) must stay within "
                         f"[{s['face_margin']}, {1 - s['face_margin']}]")
    if mode == 'pocket':
        total = float(request['depth']) + (float(behind['depth']) if behind else 0.)
        if float(request['depth']) <= 0 or total > s['max_depth']:
            raise ValueError(f"depth (entrance and space: {total:.3f} of the thickness) must be above 0 and at most "
                             f"{s['max_depth']}: a pocket opening that reaches through the object is invalid (use "
                             f'\"mode\": \"through\" for a full through-opening)')
    if not 0 <= float(request.get('corner', .5)) <= 1:
        raise ValueError('corner is a share between 0 and 1')
    evidence = request.get('evidence') or {}
    if not str(evidence.get('why', '')).strip() or not evidence.get('frames'):
        raise ValueError('evidence needs the source frames that show the opening and why it is an opening, not a mark')
    missing = [f for f in evidence['frames'] if not Path(f).is_file()]
    if missing:
        raise ValueError(f'evidence frames not found: {missing[:3]}')


# ---------------------------------------------------------------------------------------------- the cut
def cut(vertices, faces, pieces, settings):
    """Boolean difference of the closed mesh and each closed piece in turn (Blender's exact solver): the result's
    vertices, triangles and, per triangle, 0 for the mesh's own surface or the role of the piece face it lies on."""
    script = Path(__file__).with_name('blender_cut.py')
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / 'in.json', Path(tmp) / 'out.json'
        payload = dict(
            base_v=np.asarray(vertices, float).tolist(),
            base_f=np.asarray(faces, np.int64).tolist(),
            cutters=[
                dict(v=np.asarray(v, float).tolist(), f=np.asarray(f, np.int64).tolist(), role=np.asarray(r, np.int64).tolist())
                for v, f, r in pieces
            ],
        )
        src.write_text(json.dumps(payload))
        run = subprocess.run([settings['blender'], '--background', '--factory-startup', '--python', str(script), '--',
                              str(src), str(dst)], capture_output=True, text=True, timeout=settings['timeout'])
        if run.returncode or not dst.is_file():
            raise RuntimeError(f'blender boolean failed ({run.returncode}): {(run.stderr or run.stdout)[-2000:]}')
        out = json.loads(dst.read_text())
        return (np.asarray(out['vertices'], float).reshape(-1, 3),
                np.asarray(out['faces'], np.int64).reshape(-1, 3),
                np.asarray(out['source'], np.int64).reshape(-1))


def inherit(old_vertices, old_faces, vertices, faces, source, tol):
    """Old vertices restored where the result has them, and for every triangle of the mesh's own surface the old
    triangle it lies on. Returns the vertices, per triangle the old face (-1 for new faces) and whether it is that old
    face unchanged, and the largest distance of a split own triangle's centre from its old triangle."""
    import trimesh
    from scipy.spatial import cKDTree
    d, nearest = cKDTree(old_vertices).query(vertices)
    old_index = np.where(d <= tol, nearest, -1)
    vertices = np.where((old_index >= 0)[:, None], old_vertices[np.maximum(old_index, 0)], vertices)
    key = {tuple(sorted(f)): i for i, f in enumerate(old_faces.tolist())}
    parent, unchanged = np.full(len(faces), -1), np.zeros(len(faces), bool)
    own = source == 0
    for t in np.flatnonzero(own):
        corners = old_index[faces[t]]
        if (corners >= 0).all() and (i := key.get(tuple(sorted(corners.tolist())))) is not None:
            parent[t], unchanged[t] = i, True
    split = np.flatnonzero(own & (parent < 0))
    worst = 0.
    if len(split):
        _, dist, tri = trimesh.proximity.closest_point(trimesh.Trimesh(old_vertices, old_faces, process=False),
                                                       vertices[faces[split]].mean(1))
        parent[split], worst = tri, float(dist.max())
    return vertices, parent, unchanged, worst


# ---------------------------------------------------------------------------------------------- checks
def occupancy(vertices, faces, points):
    import open3d as o3d
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.asarray(vertices, np.float32)), o3d.core.Tensor(np.asarray(faces, np.uint32)))
    return scene.compute_occupancy(o3d.core.Tensor(np.asarray(points, np.float32))).numpy() > .5


def laid_step(vertices, step, margin, cells):
    """The step humanfit's grid really takes round this object (objects.Geometry.person_grid): `step`, or the finest
    that fits `cells` cells when the object is too large for it."""
    lo, hi = vertices.min(0) - margin, vertices.max(0) + margin
    count = lambda h: float(np.prod(np.maximum(np.ceil((hi - lo) / h) + 1, 2)))
    while count(step) > cells:
        step *= max(1.02, (count(step) / cells) ** (1 / 3))
    return step


def body_grid_values(vertices, faces, points, step, margin):
    """The value humanfit's body grid gives at points (objects.Geometry.body_grid: exact signed distance at nodes over
    the object's box grown by margin, about `step` apart, trilinear between them; positive outside)."""
    import itertools
    from ..fields import ObjectField
    lo, hi = vertices.min(0) - margin, vertices.max(0) + margin
    shape = np.maximum(np.ceil((hi - lo) / step).astype(int) + 1, 2)
    spacing = (hi - lo) / (shape - 1)
    rel = (np.asarray(points, float) - lo) / spacing
    i0 = np.clip(np.floor(rel).astype(int), 0, shape - 2)
    f = rel - i0
    corners = np.array(list(itertools.product((0, 1), repeat=3)))
    nodes = lo + (i0[:, None, :] + corners[None]) * spacing
    d = ObjectField(vertices, faces).distance(nodes.reshape(-1, 3)).reshape(len(rel), 8)
    w = np.prod(np.where(corners[None] == 1, f[:, None, :], 1 - f[:, None, :]), axis=2)
    return (w * d).sum(1)


def euler(faces):
    """V - E + F of a triangle mesh."""
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    return int(len(np.unique(faces)) - len(np.unique(edges, axis=0)) + len(faces))


def probes(frame, geometry, settings):
    """Points that must be empty after the cut (the entrance, the space/tunnel) and solid (the lip/bridge rim, beyond)."""
    n, c, depth, half = frame['normal'], geometry['centre'], geometry['depth'], geometry['half']
    if geometry.get('mode') == 'through':
        t = float(geometry['thickness'])
        empty = {
            'entrance': c - n * (0.20 * t),
            'middle': c - n * (0.50 * t),
            'exit': c - n * (0.80 * t),
        }
        extent = frame['hi'] - frame['lo']
        rim_u = max(0.03 * float(extent[0]), 0.15 * float(half[0]))
        rim_v = max(0.03 * float(extent[1]), 0.15 * float(half[1]))
        solid = {
            'bridge +u': c + frame['u'] * (half[0] + rim_u) - n * (0.50 * t),
            'bridge -u': c - frame['u'] * (half[0] + rim_u) - n * (0.50 * t),
            'bridge +v': c + frame['v'] * (half[1] + rim_v) - n * (0.50 * t),
            'bridge -v': c - frame['v'] * (half[1] + rim_v) - n * (0.50 * t),
        }
        return empty, solid
    empty, solid = {'entrance': c - n * depth / 2}, {}
    bottom = depth
    if 'behind_half' in geometry:
        space, grown = geometry['behind_depth'], geometry['behind_half']
        empty['space'] = c - n * (depth + space / 2)
        for name, axis, h, g in (('u', frame['u'], half[0], grown[0]), ('v', frame['v'], half[1], grown[1])):
            if g - h > 1e-9:                    # the lip exists where the space reaches past the entrance
                for sign, tag in ((1, '+'), (-1, '-')):
                    solid[f'lip {tag}{name}'] = c + sign * axis * (h + settings['lip_probe'] * (g - h)) - n * depth / 2
        bottom = depth + space
    solid['beyond'] = c - n * (bottom + settings['beyond'] * geometry['thickness'])
    return empty, solid


def grid_check(V1, F1, empty, lips, geometry, metre, settings):
    """One video's humanfit body grid, laid out in the person's millimetres (metre: this video's mesh units per metre
    of the person): the entrance and the lip in cells, and the grid's own interpolated distance at the probes (positive
    in the entrance and the space, negative in the lip); the coarsest grid_step_mm that would resolve the opening."""
    s = settings
    margin = s['grid_margin_mm'] / 1000 * metre
    step = laid_step(V1, s['grid_step_mm'] / 1000 * metre, margin, s['grid_max_cells'])
    narrow = 2 * float(min(geometry['half']))
    lip = geometry['depth'] if 'behind_half' in geometry else None
    values = body_grid_values(V1, F1, [empty[k] for k in empty] + [lips[k] for k in lips], step, margin)
    seen = dict(zip(list(empty) + list(lips), np.round(values / step, 2).tolist()))
    ok = (narrow >= s['grid_cells'] * step and (lip is None or lip >= s['lip_cells'] * step)
          and all(seen[k] > 0 for k in empty) and all(seen[k] < 0 for k in lips))
    finest = min(narrow / s['grid_cells'], lip / s['lip_cells'] if lip else np.inf) / metre * 1000
    return dict(ok=bool(ok), mesh_units_per_metre=metre, step_mm=step / metre * 1000, step_mesh_units=step,
                coarsened=bool(step > s['grid_step_mm'] / 1000 * metre * (1 + 1e-9)), entrance_cells=narrow / step,
                lip_cells=None if lip is None else lip / step, probe_distance_cells=seen,
                entrance_mm=narrow / metre * 1000, lip_mm=None if lip is None else lip / metre * 1000,
                grid_step_mm_needed=float(finest))


def run_checks(base, new, frame, geometry, pieces, new_parts, regions_scale, metres, metre, inherited, settings):
    from shapely import contains_xy
    from ..humanfit.regions import Regions
    import trimesh
    s, out = settings, {}
    V0, F0, V1, F1 = base['vertices'], base['faces'], new['vertices'], new['faces']
    pad = s['outside'] * geometry['thickness']
    lo = np.min([p[0].min(0) for p in pieces], axis=0) - pad
    hi = np.max([p[0].max(0) for p in pieces], axis=0) + pad
    tri = V0[F0]
    away = ~((tri.min(1) <= hi).all(1) & (tri.max(1) >= lo).all(1))      # old faces whose box misses the cut's box
    kept = np.zeros(len(F0), bool)
    kept[inherited['parent'][inherited['unchanged']]] = True
    lost = int((away & ~kept).sum())
    out['local'] = dict(ok=bool(lost == 0 and inherited['worst'] <= 10 * inherited['tol']), old_faces_away=int(away.sum()),
                        lost_away=lost, worst_split_offset=inherited['worst'])
    # the old surface the cut changed lies on the face: a corner past a round face's edge cuts the side next to it
    touched = tri[~kept].mean(1)
    st = (touched - frame['origin']) @ np.c_[frame['u'], frame['v']]
    edge = frame['support'].buffer(s['edge_tolerance'] * float(min(frame['hi'] - frame['lo'])))
    off = int((~contains_xy(edge, st[:, 0], st[:, 1])).sum())
    out['on_face'] = dict(ok=off == 0, old_faces_changed=int((~kept).sum()), changed_off_the_face=off)
    m0, m1 = trimesh.Trimesh(V0, F0, process=False), trimesh.Trimesh(V1, F1, process=False)
    pieces0, pieces1 = len(m0.split(only_watertight=False)), len(m1.split(only_watertight=False))
    is_through = geometry.get('mode') == 'through'
    expected_euler = euler(F0) - 2 if is_through else euler(F0)
    out['closed'] = dict(ok=bool(m1.is_watertight and m1.is_volume and pieces1 == pieces0 and euler(F1) == expected_euler),
                         watertight=bool(m1.is_watertight), volume=bool(m1.is_volume), pieces=[pieces0, pieces1],
                         euler=[euler(F0), euler(F1)], expected_euler=expected_euler, mode=geometry.get('mode', 'pocket'))
    # material was removed: a request inside a space the mesh already has changes nothing
    from shapely.geometry import Polygon
    entrance = Polygon(geometry['rings']['entrance']).area * geometry['depth']
    removed = float(m0.volume - m1.volume)
    out['removed'] = dict(ok=removed >= s['removed_share'] * entrance, volume=removed, entrance_volume=entrance,
                          needs=f"at least {s['removed_share']:g} of the entrance's volume")
    empty, solid = probes(frame, geometry, s)
    names = list(empty) + list(solid)
    points = [empty.get(k, solid.get(k)) for k in names]
    before, after = occupancy(V0, F0, points), occupancy(V1, F1, points)
    rows = {k: dict(solid_before=bool(before[i]), solid_after=bool(after[i])) for i, k in enumerate(names)}
    out['empty'] = dict(ok=not any(rows[k]['solid_after'] for k in empty), probes={k: rows[k] for k in empty},
                        note='solid_before is a diagnostic: deepening a dent the mesh has starts from an empty probe')
    if is_through:
        was_solid = [k for k in solid if rows[k]['solid_before']]
        kept_solid = [k for k in was_solid if rows[k]['solid_after']]
        out['solid'] = dict(ok=bool(len(kept_solid) >= min(2, len(was_solid)) and len(kept_solid) >= 1),
                            probes={k: rows[k] for k in solid},
                            note='at least two surrounding bridge/rim probes stay solid (no disconnected pieces)')
    else:
        out['solid'] = dict(ok=all(rows[k]['solid_after'] for k in solid), probes={k: rows[k] for k in solid})
    regions = Regions(V1, F1, regions_scale, (new['ids'], new['palette']))
    counts = {f'P{j + 1}': int((regions.part_of == j + 1).sum()) for j in new_parts.values()}
    out['parts'] = dict(ok=all(c >= s['min_part_samples'] for c in counts.values()), samples=counts,
                        min_samples=s['min_part_samples'])
    if metres:
        lips = {k: v for k, v in solid.items() if k.startswith('lip')}
        videos = {video: grid_check(V1, F1, empty, lips, geometry, float(m), s) for video, m in metres.items()}
        out['grid'] = dict(ok=all(v['ok'] for v in videos.values()), checked=True, grid_step_mm=s['grid_step_mm'], videos=videos,
                           needs=f"in every video's body grid ({s['grid_step_mm']:g} mm of the person a cell): the entrance "
                                 f"{s['grid_cells']:g} cells across, the lip {s['lip_cells']:g} cells thick, empty in the "
                                 'entrance and the space and solid in the lip; else a deeper entrance (a thicker lip), or '
                                 'carve with --settings {"grid_step_mm": the smallest grid_step_mm_needed here or less} '
                                 '(in the staged pipeline: "settings" on the opening edit): the asset then records that '
                                 'step and the handoff gives it to humanfit')
    else:
        out['grid'] = dict(ok=True, checked=False,
                           note='not checked: no person scale (the asset has no person_scale for its videos and the '
                                'request gives no metre); give the request "metre" (mesh units per metre of the person)')
    narrow = 2 * float(min(geometry['half']))
    if metre:
        out['fingers'] = dict(ok=bool(narrow / metre * 100 >= s['finger_cm']), entrance_cm=narrow / metre * 100,
                              finger_cm=s['finger_cm'])
    return out


# ---------------------------------------------------------------------------------------------- boards
def face_view(vertices, faces, colours, frame, size, ppu, title):
    """The face seen from outside (u right, v up), each mesh face in its colour, shaded by how squarely it is seen."""
    import cv2
    from .colors import Caster
    n, u, v = frame['normal'], frame['u'], frame['v']
    ids, facing = Caster(vertices, faces).orthographic(frame['origin'], -n, v, ppu, (size, size))
    image = np.full((size, size, 3), 245, np.uint8)
    hit = ids >= 0
    image[hit] = np.clip(colours[ids[hit]] * (.35 + .65 * facing[hit])[:, None], 0, 255).astype(np.uint8)
    o = np.array([size / 2, size / 2])
    for axis, colour, label in ((u, (40, 40, 220), 'u'), (v, (40, 160, 40), 'v')):
        tip = o + np.array([axis @ u, -(axis @ v)]) * .3 * size
        cv2.arrowedLine(image, tuple(o.astype(int)), tuple(tip.astype(int)), colour, 2, tipLength=.08)
        cv2.putText(image, label, tuple((tip + 6).astype(int)), cv2.FONT_HERSHEY_SIMPLEX, .6, colour, 2)
    cv2.putText(image, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, .5, (20, 20, 20), 1)
    return image


def section_view(meshes, centre, axis, normal, scale, size, title):
    """Sections of the meshes through `centre` in the plane of axis and normal (outside up), zoomed on the opening."""
    import cv2
    import trimesh
    image = np.full((size, size, 3), 255, np.uint8)
    for (vertices, faces), colour, width in zip(meshes, ((175, 175, 175), (30, 30, 30)), (4, 1)):
        sec = trimesh.Trimesh(vertices, faces, process=False).section(plane_origin=centre, plane_normal=np.cross(normal, axis))
        for line in ([] if sec is None else sec.discrete):
            p = np.c_[(line - centre) @ axis, (line - centre) @ normal]
            cv2.polylines(image, [np.c_[size / 2 + p[:, 0] * scale, size * .3 - p[:, 1] * scale].astype(np.int32)], False,
                          colour, width)
    cv2.putText(image, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, .45, (20, 20, 20), 1)
    return image


def board(path, base, new, frame, geometry, part_of_role, labels, title):
    """Before and after seen from outside (the asset's colours, the new parts in role colours) and sections through the
    opening's centre along u and v (grey before, black after)."""
    import cv2
    size = 520
    ppu = size / (1.15 * float(max(frame['hi'] - frame['lo'])))
    shown = new['colours'][:, ::-1].copy()
    for role, j in part_of_role.items():
        shown[new['ids'] == j] = ROLE_BGR[role]
    window = 3 * float(np.max(geometry.get('behind_half', geometry['half']))) + 2 * (geometry['depth'] + geometry.get('behind_depth', 0))
    scale = size / max(window, 1e-9)
    meshes = [(base['vertices'], base['faces']), (new['vertices'], new['faces'])]
    panels = [face_view(base['vertices'], base['faces'], base['colours'][:, ::-1], frame, size, ppu, f"before: {frame['name']} from outside"),
              face_view(new['vertices'], new['faces'], shown, frame, size, ppu, f"after: {frame['name']} from outside"),
              section_view(meshes, geometry['centre'], frame['u'], frame['normal'], scale, size, 'section along u (outside up)'),
              section_view(meshes, geometry['centre'], frame['v'], frame['normal'], scale, size, 'section along v (outside up)')]
    legend = np.full((70, size * 4, 3), 255, np.uint8)
    for k, (role, j) in enumerate(part_of_role.items()):
        x = 10 + 330 * k
        cv2.rectangle(legend, (x, 12), (x + 22, 34), ROLE_BGR[role], -1)
        cv2.putText(legend, f'P{j + 1} = {labels[j]}', (x + 30, 30), cv2.FONT_HERSHEY_SIMPLEX, .55, (20, 20, 20), 1)
    cv2.putText(legend, title[:160], (10, 60), cv2.FONT_HERSHEY_SIMPLEX, .5, (20, 20, 20), 1)
    cv2.imwrite(str(path), np.vstack([np.hstack(panels), legend]), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return str(path)


# ---------------------------------------------------------------------------------------------- the asset
def load_asset(asset_dir):
    """The published version's mesh with its parts, colours (sRGB per face) and palette (linear)."""
    import trimesh
    obj = Path(asset_dir) / 'object'
    mesh = trimesh.load(obj / 'mesh_centered.obj', force='mesh', process=False)
    V, F = np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int64)
    materials = read(obj / 'materials.json') if (obj / 'materials.json').is_file() else None
    ids, colours = np.zeros(len(F), int), None
    if materials:
        ids = np.load(obj / materials.get('face_ids', 'face_ids.npy')).astype(int)
        seen = materials.get('face_colors')
        if seen and (obj / seen).is_file():
            colours = np.load(obj / seen).astype(float)
    if colours is None:
        colours = np.full((len(F), 3), 180.)
    if ids.shape != (len(F),) or colours.shape != (len(F), 3):
        raise ValueError(f'{obj}: face_ids / face_colors do not belong to this mesh')
    palette = np.asarray(materials['palette'], float) if materials else np.full((1, 3), .5)
    return dict(vertices=V, faces=F, ids=ids, colours=colours, palette=palette, materials=materials,
                info=read(obj / 'asset.json'))


def faces_board(asset_dir, out, metre=None):
    """Every flat face of the asset from outside, u right and v up, before any request (OUT: faces.jpg, faces.json)."""
    from ..humanfit.regions import Regions
    import cv2
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    a = load_asset(asset_dir)
    V, F = a['vertices'], a['faces']
    regions = Regions(V, F, metre or float(np.ptp(V, 0).max()) / .5, (a['ids'], a['palette']))
    tiles, faces = [], {}
    for i in range(len(regions.planes)):
        f = face_frame(regions, f'F{i + 1}')
        tiles.append(face_view(V, F, a['colours'][:, ::-1], f, 360, 360 / (1.2 * float(max(f['hi'] - f['lo']))),
                               f'F{i + 1} from outside'))
        faces[f'F{i + 1}'] = dict(normal=np.round(f['normal'], 4).tolist(), u=np.round(f['u'], 4).tolist(),
                                  v=np.round(f['v'], 4).tolist(), extent_mesh_units=np.round(f['hi'] - f['lo'], 4).tolist(),
                                  frame=dict(u=f['u'].tolist(), normal=f['normal'].tolist(), extent=(f['hi'] - f['lo']).tolist()))
    tiles += [np.full_like(tiles[0], 255)] * (-len(tiles) % 3)
    cv2.imwrite(str(out / 'faces.jpg'), np.vstack([np.hstack(tiles[k:k + 3]) for k in range(0, len(tiles), 3)]),
                [cv2.IMWRITE_JPEG_QUALITY, 90])
    write(out / 'faces.json', dict(schema='asset-opening-faces/v1', asset=str(Path(asset_dir).resolve()),
                                   mesh_sha256=sha(Path(asset_dir) / 'object' / 'mesh_centered.obj'), faces=faces,
                                   note="seen from outside, u is right and v up; an opening's centre and size are shares "
                                        "of the face's extent along them; copy a face's frame into the request's frame"))
    return dict(board=str(out / 'faces.jpg'), faces=list(faces))


def opening(asset_dir, request_path, out, settings=None):
    import trimesh
    from ..humanfit.regions import Regions
    from ..workflow.object_appearance import srgb_to_linear, vertex_colors
    s = dict(SETTINGS, **(settings or {}))
    asset_dir, out = Path(asset_dir).resolve(), Path(out)
    if out.exists():
        raise ValueError(f'{out} exists; asset versions are immutable')
    request = read(request_path)
    if request.get('schema') != 'asset-opening-request/v1':
        raise ValueError('the request needs schema asset-opening-request/v1')
    mesh_path = asset_dir / 'object' / 'mesh_centered.obj'
    base = load_asset(asset_dir)
    info = base['info']
    made_on, current = request.get('asset_mesh_sha256'), sha(mesh_path)
    lineage = [e.get('from_mesh_sha256') for e in info.get('edits') or [] if e.get('kind') == 'opening']
    if made_on != current and made_on not in lineage:
        raise ValueError('the request was made on a mesh that is neither this asset version nor one it was carved from '
                         '(asset_mesh_sha256)')
    if made_on != current and not {'u', 'normal', 'extent'} <= set(request.get('frame') or {}):
        raise ValueError('the request was made on the mesh before an earlier opening: it needs the face\'s frame from '
                         'that mesh (frame: u, normal, extent from faces.json) to check the face is still the same')
    if any(e.get('kind') == 'opening' and e.get('name') == request.get('name') for e in info.get('edits', [])):
        raise ValueError(f"this asset already has an opening named {request.get('name')!r}")
    V0, F0 = base['vertices'], base['faces']
    if not trimesh.Trimesh(V0, F0, process=False).is_volume:
        raise ValueError('the mesh is not one closed volume: an opening needs a closed mesh')
    extent = float(np.ptp(V0, 0).max())
    # mesh units per metre of the person, per video: its person scale (scene units per metre) over its object scale
    # (scene units per mesh unit); one object has one physical size, so the videos' values differ only by their errors
    person = info.get('person_scale') or {}
    metres = {v: float(person[v]) / float(k) for v, k in (info.get('source_scale') or {}).items() if person.get(v)}
    metre = float(request['metre']) if request.get('metre') else float(np.median(list(metres.values()))) if metres else None
    if not metres and metre:
        metres = {'request': metre}
    regions_scale = metre or extent / .5            # Regions uses it for its width and edge strips only
    frame = face_frame(Regions(V0, F0, regions_scale, (base['ids'], base['palette'])), request.get('face'),
                       u=(request.get('frame') or {}).get('u'))
    same_face(frame, request.get('frame'), s)
    validate(request, frame, s)
    thickness = float(np.ptp(V0 @ frame['normal']))
    pieces, geometry = cutters(frame, request, thickness, s)
    inside_face(frame, geometry, s)
    V1, F1, source = cut(V0, F0, pieces, s)
    tol = s['snap'] * extent
    V1, parent, unchanged, worst = inherit(V0, F0, V1, F1, source, tol)
    own = source == 0
    # vertex ids a calibration stored for this mesh (the region it bears on, the parts that never bear) do not survive
    # the cut as numbers: map them onto the new mesh now, before anything is written
    from . import vertex_ids
    calibration = asset_dir / 'fit' / 'calibration.json'
    carried = (vertex_ids.moved(read(calibration), sha(mesh_path), V0, F0, V1, F1, parent, tol)
               if calibration.is_file() else None)
    # parts and colours: the old surface inherits them; each role present gets a part of its own, dark like a hole
    roles = [r for r in ROLES if (source == r).any()]
    k_old = len(base['palette'])
    part_of_role = {r: k_old + i for i, r in enumerate(roles)}
    ids = np.where(own, base['ids'][np.maximum(parent, 0)], 0)
    for r, j in part_of_role.items():
        ids[source == r] = j
    at = int(trimesh.proximity.closest_point(trimesh.Trimesh(V0, F0, process=False), [geometry['centre']])[2][0])
    dark = base['colours'][at] * .45
    colours = np.where(own[:, None], base['colours'][np.maximum(parent, 0)], dark)
    labels = list((base['materials'] or {}).get('labels') or ['surface']) + [f"{request['name']} {ROLES[r]}" for r in roles]
    palette = np.vstack([base['palette'], np.repeat(srgb_to_linear(dark[None] / 255), len(roles), 0)])
    new = dict(vertices=V1, faces=F1, colours=colours, ids=ids, palette=palette)
    checks = run_checks(base, new, frame, geometry, pieces, part_of_role, regions_scale, metres, metre,
                        dict(parent=parent, unchanged=unchanged, worst=worst, tol=tol), s)
    if carried:
        checks['bearing'] = dict(ok=True, counts=carried['counts'],
                                 note='the calibration\'s vertex ids mapped onto the new mesh by coordinates')
    cm = (lambda x: round(float(x) / metre * 100, 2)) if metre else (lambda x: None)
    record = dict(
        schema='asset-opening/v1', status='candidate: a review accepts it (review.template.json)', name=request['name'],
        base=dict(asset=str(asset_dir), mesh=str(mesh_path), mesh_sha256=sha(mesh_path)),
        request=dict(path=str(Path(request_path).resolve()), sha256=sha(request_path), made_on=made_on, applied_on=current),
        face=dict(name=frame['name'], normal=frame['normal'].round(5).tolist(), u=frame['u'].round(5).tolist(),
                  v=frame['v'].round(5).tolist(), extent_mesh_units=(frame['hi'] - frame['lo']).round(5).tolist()),
        geometry=dict(centre=geometry['centre'].round(6).tolist(), half_mesh_units=geometry['half'].round(6).tolist(),
                      depth_mesh_units=round(geometry['depth'], 6), thickness_mesh_units=round(thickness, 6),
                      corner=geometry['corner'], entrance_cm=[cm(2 * h) for h in geometry['half']], depth_cm=cm(geometry['depth']),
                      behind=None if 'behind_half' not in geometry else dict(
                          half_mesh_units=geometry['behind_half'].round(6).tolist(), depth_mesh_units=round(geometry['behind_depth'], 6),
                          size_cm=[cm(2 * h) for h in geometry['behind_half']], depth_cm=cm(geometry['behind_depth']))),
        parts={labels[j]: f'P{j + 1}' for j in part_of_role.values()},
        faces=dict(before=len(F0), after=len(F1), new=int((~own).sum())),
        evidence=request.get('evidence'), checks=checks, ok=all(c['ok'] for c in checks.values()))
    if not record['ok']:
        failed = [k for k, c in checks.items() if not c['ok']]
        refused = Path(tempfile.mkdtemp(prefix=f'{out.name}_refused_', dir=out.parent))
        write(refused / 'record.json', record)
        raise ValueError(f'the opening fails its checks {failed}; nothing published (record: {refused / "record.json"})')
    # the new version: the base's layout with the cut mesh, its parts and colours
    shutil.copytree(asset_dir, out)
    out = out.resolve()
    obj = out / 'object'
    trimesh.Trimesh(V1, F1, process=False).export(obj / 'mesh_centered.obj')
    with np.load(asset_dir / 'object' / 'asset.npz', allow_pickle=False) as z:
        mesh_center = z['mesh_center']
    np.savez_compressed(obj / 'asset.npz', vertices=V1, faces=F1, mesh_center=mesh_center)
    np.save(obj / 'face_ids.npy', ids.astype(np.int16))
    np.save(obj / 'face_colors.npy', np.round(colours).astype(np.uint8))
    materials = dict(base['materials'] or dict(schema='object-diagnostic-materials/v1',
                                                basis='one part for the surface before any opening'),
                     mesh_sha256=sha(obj / 'mesh_centered.obj'), face_ids='face_ids.npy', face_colors='face_colors.npy',
                     palette=np.round(palette, 4).tolist(), labels=labels,
                     openings=list((base['materials'] or {}).get('openings', [])) + [request['name']],
                     geometry_policy='The faces of the published mesh unchanged away from the openings carved into it '
                                     '(asset_fit opening, records in asset.json edits); the openings\' faces are new parts.')
    write(obj / 'materials.json', materials)
    trimesh.Trimesh(V1, F1, vertex_colors=vertex_colors(obj / 'mesh_centered.obj', obj / 'materials.json'),
                    process=False).export(obj / 'mesh_colored.ply')
    folder = out / 'opening' / request['name'].replace(' ', '_')
    info = json.loads((obj / 'asset.json').read_text().replace(str(asset_dir), str(out)))
    if carried:                 # the copied calibration names its regions on the mesh this version has
        target = out / 'fit' / 'calibration.json'
        write(target, dict(read(target), vertex_ids=vertex_ids.carried(carried, obj / 'mesh_centered.obj', len(V1),
                                                                        sha(mesh_path), request['name'])))
    if checks['grid'].get('checked'):       # the finest grid any opening of this asset was checked at: humanfit's step
        info['body_grid_step_mm'] = min(float(info.get('body_grid_step_mm') or s['grid_step_mm']), float(s['grid_step_mm']))
    info.update(mesh_sha256=sha(obj / 'mesh_centered.obj'), mesh_faces=len(F1), mesh_extent=np.ptp(V1, 0).tolist(),
                edits=list(info.get('edits', [])) + [dict(kind='opening', name=request['name'], record=str(folder / 'record.json'),
                                                          from_asset=str(asset_dir), from_mesh_sha256=sha(mesh_path))])
    if info.get('colors'):
        info['colors'] = dict(info['colors'], labels=labels)
    write(obj / 'asset.json', info)
    folder.mkdir(parents=True)
    shutil.copyfile(request_path, folder / 'request.json')
    record['new'] = dict(asset=str(out), mesh_sha256=sha(obj / 'mesh_centered.obj'))
    record['board'] = board(folder / 'board.jpg', base, new, frame, geometry, part_of_role, labels,
                            f"{request['name']} in {frame['name']}: " + ', '.join(f'{k} = {v}' for k, v in record['parts'].items()))
    path = write(folder / 'record.json', record)
    write(folder / 'review.template.json', dict(
        schema='asset-opening-review/v1', record=str(path), record_sha256=sha(path), decision='accept | reject',
        actually_viewed=False, note='',
        notes='Open board.jpg and every evidence frame. Accept when the source shows an opening there (not a printed '
              'mark), the entrance and the space match what it shows, and the sections show an entrance with a lip '
              '(or a pocket) and nothing cut elsewhere. The new P-names go into contact lines only where the source '
              'shows a hand in the opening.'))
    return dict(asset=str(out), record=str(path), board=record['board'], parts=record['parts'],
                checks={k: c['ok'] for k, c in checks.items()})
