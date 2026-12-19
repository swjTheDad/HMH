"""Names for places on an object's surface, for an agent to say where a hand holds it (docs/HUMANFIT.md, Relations).

An agent looking at a hold says what it sees in words like "the thumb on the face that was up when the box was lifted,
the fingers on the side face below it". The names here make that exact and keep it true while the object turns: they
belong to the object, not to the camera ("front" and "back" change from frame to frame, F2 does not). They come from
the shape alone, the same way for any object:
- faces F1..Fn: the flat sides of the object's convex hull, hull triangles merged where they lie in one plane, the
  largest first (a box has six; a pole has none, only its ends);
- edges Fa/Fb: the strips of two neighbouring faces along the edge they share (within edge_cm of the other's plane):
  a hand over a box's edge;
- bands B1..B10: tenths of the object along its longest axis, B10 at the end where more of it lies (a mop's head):
  where on a pole, along a long box;
- parts P1..: the asset's own parts where it has them (asset_fit colours), numbered as its palette.
An expression combines them: 'F2', 'F1/F2', 'B9-B10', 'F3&B8-B10' (both), 'F1,F2' (either).

    python -B -m obj_retarget.humanfit regions BENCH        (the board BENCH/regions.jpg and BENCH/regions.json)"""
import re
from functools import cached_property

from .pixel_regions import alternatives, parsed, Brush, ImageDisk

import numpy as np

DEFAULTS = dict(samples=30000, plane_deg=12., plane_share=.025, min_share=.02, cover=.5, min_width_cm=3., normal_deg=35., edge_cm=4.,
                bands=10)
# samples: surface points labelled; plane_deg, plane_share: hull triangles in one plane within this turn and offset (a
# share of the object's size); min_share: a face covers at least this share of the hull's area; cover: and the object's
# surface covers at least this share of it; min_width_cm: and it is this wide (person cm); normal_deg: a surface point lies on a face when its own normal is within
# this of the face's and it is within plane_share of its plane; edge_cm: an edge's strip on each of its faces (person
# cm); bands: along the longest axis.
COLOURS = [(.85, .33, .31), (.30, .60, .85), (.55, .75, .30), (.95, .70, .20), (.60, .40, .75), (.25, .70, .65),
           (.90, .50, .70), (.65, .55, .35), (.45, .45, .90), (.80, .80, .30)]


class Regions:
    """The named places of one object (vertices and faces in its own frame, scene units). scale: scene units per metre
    of the person (edge_cm); parts: (a part id per mesh face, palette) or None."""

    def __init__(self, vertices, faces, scale, parts=None, options=None):
        import trimesh
        o = self.o = dict(DEFAULTS, **(options or {}))
        self.vertices, self.faces = np.asarray(vertices, float), np.asarray(faces, np.int64)
        mesh = trimesh.Trimesh(self.vertices, self.faces, process=False)
        self.extent = float(np.ptp(self.vertices, 0).max())
        self.scale = float(scale)
        hull = mesh.convex_hull if np.linalg.matrix_rank(self.vertices-self.vertices.mean(0)) == 3 else mesh
        found = planes(hull, o['plane_deg'], o['plane_share'] * self.extent, o['min_share'])
        points, ids = trimesh.sample.sample_surface_even(mesh, o['samples'], seed=0)
        self.points, self.normals = np.asarray(points), np.asarray(mesh.face_normals[ids])
        self.sample_faces = np.asarray(ids)
        self._brushes = {}
        # a hull plane is a face where the object's own surface covers it: a mop's hull spans from its pole's top to its
        # head's edges with sides the object only touches along lines
        each = float(mesh.area) / len(self.points)
        on = on_planes(self.points, self.normals, found, o['normal_deg'], o['plane_share'] * self.extent)
        covered = [p for i, p in enumerate(found) if (on == i).sum() * each >= o['cover'] * p['area']]
        # and it is wide: a smooth pole's hull is strips of a few degrees each, none of them a side to hold
        on = on_planes(self.points, self.normals, covered, o['normal_deg'], o['plane_share'] * self.extent)
        wide = o['min_width_cm'] / 100 * self.scale
        self.planes = [p for i, p in enumerate(covered) if width(self.points[on == i]) >= wide]
        self.face_of = on_planes(self.points, self.normals, self.planes, o['normal_deg'], o['plane_share'] * self.extent)
        centre = self.vertices.mean(0)
        axis = np.linalg.svd(self.vertices - centre, full_matrices=False)[2][0]
        t = (self.vertices - centre) @ axis
        if (t > (t.min() + t.max()) / 2).sum() < len(t) / 2:      # B10 where more of the object lies
            axis, t = -axis, -t
        self.axis, self.centre, self.span = axis, centre, (float(t.min()), float(t.max()))
        u = ((self.points - centre) @ axis - t.min()) / max(t.max() - t.min(), 1e-9)
        self.band_of = np.clip((u * o['bands']).astype(int) + 1, 1, o['bands'])
        self.part_of = None
        if parts is not None:
            self.part_of = np.asarray(parts[0])[ids] + 1
            self.mesh_part_of = np.asarray(parts[0]) + 1
        self.edges = self.neighbours()

    @cached_property
    def pin_mesh(self):
        import trimesh
        return trimesh.Trimesh(self.vertices, self.faces, process=False)

    @cached_property
    def pin_adjacency(self):
        import trimesh
        vertices, index = np.unique(self.vertices, axis=0, return_inverse=True)
        return trimesh.Trimesh(vertices, index[self.faces], process=False).face_adjacency

    def brush(self, atom):
        if atom not in self._brushes:
            brush = ImageDisk if atom.startswith('image_disk(') else Brush
            self._brushes[atom] = brush(self, atom)
        return self._brushes[atom]

    def on(self, vertices, faces):
        """These names on another surface of the same object in the same frame, its collision proxy (a convex
        decomposition without the generated mesh's dents and burrs): this mesh's faces, bands and parts name the
        other's triangles and surface points, so a region an agent named on the object's own mesh is where hands touch
        the proxy."""
        import copy
        import trimesh
        from scipy.spatial import cKDTree
        o, other = self.o, copy.copy(self)
        mesh = trimesh.Trimesh(np.asarray(vertices, float), np.asarray(faces, np.int64), process=False)
        other.vertices, other.faces = np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int64)
        points, ids = trimesh.sample.sample_surface_even(mesh, o['samples'], seed=0)
        other.points, other.normals = np.asarray(points), np.asarray(mesh.face_normals[ids])
        other.sample_faces, other.source_surface, other._brushes = np.asarray(ids), self, {}
        for key in ("pin_mesh", "pin_adjacency"):
            other.__dict__.pop(key, None)
        other.face_of = on_planes(other.points, other.normals, self.planes, o['normal_deg'], o['plane_share'] * self.extent)
        u = ((other.points - self.centre) @ self.axis - self.span[0]) / max(self.span[1] - self.span[0], 1e-9)
        other.band_of = np.clip((u * o['bands']).astype(int) + 1, 1, o['bands'])
        if self.part_of is not None:
            other.part_of = self.part_of[cKDTree(self.points).query(other.points)[1]]
            mine = self.vertices[self.faces].mean(1)
            other.mesh_part_of = self.mesh_part_of[cKDTree(mine).query(other.vertices[other.faces].mean(1))[1]]
        return other

    # ------------------------------------------------------------------ names
    def neighbours(self):
        """Pairs of faces sharing an edge: each has surface points within edge_cm of the other's plane, and the two
        planes meet at a real edge (turned more than 30 deg)."""
        strip = self.o['edge_cm'] / 100 * self.scale
        out = []
        for a in range(len(self.planes)):
            for b in range(a + 1, len(self.planes)):
                na, nb = self.planes[a]['normal'], self.planes[b]['normal']
                if na @ nb > np.cos(np.radians(30)):
                    continue
                near_a = (self.face_of == a) & (np.abs(self.points @ nb - self.planes[b]['offset']) < strip)
                near_b = (self.face_of == b) & (np.abs(self.points @ na - self.planes[a]['offset']) < strip)
                if near_a.sum() >= 20 and near_b.sum() >= 20:
                    out.append((a, b))
        return out

    def mask(self, expression):
        """The surface points (bool over self.points) an expression names; ValueError naming what exists otherwise."""
        total = np.zeros(len(self.points), bool)
        for alternative in alternatives(expression):
            here = np.ones(len(self.points), bool)
            for atom in alternative:
                here &= self.atom(atom.strip())
            total |= here
        if not total.any():
            raise ValueError(f'{expression}: names no surface ({self.names()})')
        return total

    def atom(self, atom):
        if parsed(atom) is not None:
            brush = self.brush(atom)
            return brush.contains(self.points,self.sample_faces)
        strip = self.o['edge_cm'] / 100 * self.scale
        if m := re.fullmatch(r'F(\d+)/F(\d+)', atom):
            a, b = int(m[1]) - 1, int(m[2]) - 1
            self.check_face(a), self.check_face(b)
            if (min(a, b), max(a, b)) not in self.edges:
                raise ValueError(f'{atom}: F{a + 1} and F{b + 1} share no edge (edges: {self.edge_names()})')
            pa, pb = self.planes[a], self.planes[b]
            return (((self.face_of == a) & (np.abs(self.points @ pb['normal'] - pb['offset']) < strip))
                    | ((self.face_of == b) & (np.abs(self.points @ pa['normal'] - pa['offset']) < strip)))
        if m := re.fullmatch(r'F(\d+)', atom):
            self.check_face(int(m[1]) - 1)
            return self.face_of == int(m[1]) - 1
        if m := re.fullmatch(r'B(\d+)(?:-B?(\d+))?', atom):
            lo, hi = int(m[1]), int(m[2] or m[1])
            if not 1 <= lo <= hi <= self.o['bands']:
                raise ValueError(f"{atom}: bands are B1..B{self.o['bands']}")
            return (self.band_of >= lo) & (self.band_of <= hi)
        if m := re.fullmatch(r'P:?(\d+)', atom):
            if self.part_of is None:
                raise ValueError(f'{atom}: this asset has no parts')
            return self.part_of == int(m[1])
        raise ValueError(f'{atom}: not a region name ({self.names()})')

    def check_face(self, i):
        if not 0 <= i < len(self.planes):
            raise ValueError(f'F{i + 1}: this object has faces F1..F{len(self.planes)}')

    def edge_names(self):
        return ', '.join(f'F{a + 1}/F{b + 1}' for a, b in self.edges) or 'none'

    def names(self):
        faces = f'faces F1..F{len(self.planes)}' if self.planes else 'no flat faces'
        return f"{faces}; edges {self.edge_names()}; bands B1..B{self.o['bands']}" + ('; parts P1..' if self.part_of is not None else '')

    def points_of(self, expression):
        """The surface points and their normals (object frame) an expression names."""
        if any(parsed(atom) for clause in alternatives(expression) for atom in clause):
            from .handtrack import RegionSurface
            import trimesh
            surface = RegionSurface(self, expression).mesh
            points, ids = trimesh.sample.sample_surface(surface, min(self.o['samples'], 4096), seed=0)
            return points, surface.face_normals[ids]
        m = self.mask(expression)
        return self.points[m], self.normals[m]

    def describe(self):
        """What there is to name: each face's area (person cm^2), its normal and centre (object frame), its neighbours;
        the bands' length along the axis (person cm)."""
        cm = 100 / self.scale
        faces = {f'F{i + 1}': dict(area_cm2=round(p['area'] * cm * cm, 1), normal=np.round(p['normal'], 3).tolist(),
                                   centre=np.round(p['centre'], 4).tolist(),
                                   neighbours=[f'F{b + 1}' for a, b in self.edges if a == i] + [f'F{a + 1}' for a, b in self.edges if b == i])
                 for i, p in enumerate(self.planes)}
        return dict(faces=faces, edges=[f'F{a + 1}/F{b + 1}' for a, b in self.edges],
                    bands=dict(count=self.o['bands'], length_cm=round((self.span[1] - self.span[0]) * cm, 1),
                               axis=np.round(self.axis, 3).tolist(), B10='the end where more of the object lies'),
                    parts=None if self.part_of is None else sorted(int(p) for p in np.unique(self.part_of)))

    # ------------------------------------------------------------------ for pictures
    def face_ids(self):
        """A face per mesh triangle (-1: none), by its centroid and normal as for the surface points."""
        tri = self.vertices[self.faces]
        centres = tri.mean(1)
        normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        return on_planes(centres, normals, self.planes, self.o['normal_deg'], self.o['plane_share'] * self.extent)

    def band_ticks(self):
        """Points on the axis at the bands' starts and the far end (object frame), with their names."""
        lo, hi = self.span
        steps = np.linspace(lo, hi, self.o['bands'] + 1)
        return [(self.centre + self.axis * t, f'B{i + 1}' if i < self.o['bands'] else 'end') for i, t in enumerate(steps)]


def width(points):
    """How wide a flat patch of points is: its narrower spread (5th to 95th percentile) across its own plane."""
    if len(points) < 10:
        return 0.
    centred = points - points.mean(0)
    axes = np.linalg.svd(centred, full_matrices=False)[2]
    spread = np.percentile(centred @ axes[:2].T, 95, axis=0) - np.percentile(centred @ axes[:2].T, 5, axis=0)
    return float(spread.min())


def planes(hull, plane_deg, offset_tol, min_share):
    """The hull's flat sides: its triangles merged greedily, largest first, into planes they lie in (turn within
    plane_deg, offset within offset_tol); those covering min_share of the hull's area, largest first."""
    normals, areas = np.asarray(hull.face_normals), np.asarray(hull.area_faces)
    centres = np.asarray(hull.triangles_center)
    found = []
    for i in np.argsort(-areas):
        n, c = normals[i], centres[i]
        for p in found:
            if p['normal'] @ n > np.cos(np.radians(plane_deg)) and abs(p['normal'] @ c - p['offset']) < offset_tol:
                w = p['area'] + areas[i]
                p['normal'] = (p['normal'] * p['area'] + n * areas[i]) / np.linalg.norm(p['normal'] * p['area'] + n * areas[i])
                p['centre'] = (p['centre'] * p['area'] + c * areas[i]) / w
                p['area'] = w
                p['offset'] = float(p['normal'] @ p['centre'])
                break
        else:
            found.append(dict(normal=n.copy(), centre=c.copy(), area=float(areas[i]), offset=float(n @ c)))
    total = float(areas.sum())
    return sorted((p for p in found if p['area'] >= min_share * total), key=lambda p: -p['area'])


def on_planes(points, normals, planes_, normal_deg, offset_tol):
    """The plane each point lies on (-1: none): its normal within normal_deg of the plane's, within offset_tol of it;
    the nearest such plane."""
    out = np.full(len(points), -1)
    best = np.full(len(points), np.inf)
    for i, p in enumerate(planes_):
        gap = np.abs(points @ p['normal'] - p['offset'])
        ok = (normals @ p['normal'] > np.cos(np.radians(normal_deg))) & (gap < offset_tol) & (gap < best)
        out[ok], best[ok] = i, gap[ok]
    return out


def board(bench, regions, frames, path):
    """The object at the given frames of the source (the camera's view, each face coloured and named where the camera
    sees it, the bands marked along the axis), and from either side of it; for an agent to name where hands hold."""
    import cv2
    from .keys import fit, label
    from .render import look_at, render
    ids = regions.face_ids()
    panels = []
    k = bench.frame_size[0] / bench.size[0]
    for f in frames:
        P = np.asarray(bench.poses[f]); K = np.asarray(bench.K[f]).copy(); K[:2] *= k
        cam = lambda x: np.asarray(x) @ P[:3, :3].T + P[:3, 3]
        meshes = scene(regions, ids, cam(regions.vertices))
        image = cv2.imread(str(bench.frames_dir / f'{f:06d}.png'))
        over = render(meshes, K, np.eye(3), np.zeros(3), bench.frame_size, bench.device, background=image, alpha=.65)
        names(over, regions, cam, K, np.zeros(3))
        uv = cam(regions.vertices) @ K.T
        uv = uv[:, :2] / uv[:, 2:]
        c, half = uv.mean(0), max(80., .6 * float(np.ptp(uv, 0).max()))
        box = [int(max(0, c[0] - half)), int(max(0, c[1] - half)), int(min(bench.frame_size[0], c[0] + half)), int(min(bench.frame_size[1], c[1] + half))]
        panels.append(label(fit(over[box[1]:box[3], box[0]:box[2]], 420), f'f{f}: the camera'))
    P = np.asarray(bench.poses[frames[len(frames) // 2]])
    cam = lambda x: np.asarray(x) @ P[:3, :3].T + P[:3, 3]
    o = cam(regions.vertices)
    target, size = o.mean(0), 420
    Kv = np.array([[1.6 * size, 0, size / 2], [0, 1.6 * size, size / 2], [0, 0, 1.]])
    toward = -target / np.linalg.norm(target)
    up = np.array([0., -1., 0.])
    for title, direction in (('turned 120 deg', np.cos(np.radians(120)) * toward + np.sin(np.radians(120)) * np.array([1., 0, 0])),
                             ('turned -120 deg', np.cos(np.radians(120)) * toward - np.sin(np.radians(120)) * np.array([1., 0, 0]))):
        R, t = look_at(target, direction + .4 * up, 2.2 * float(np.ptp(o, 0).max()), up)
        view = render(scene(regions, ids, o), Kv, R, t, (size, size), bench.device)
        names(view, regions, cam, Kv, None, R, t)
        panels.append(label(view, f'the object {title}'))
    cv2.imwrite(str(path), np.concatenate(panels, 1), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return path


def scene(regions, ids, vertices_cam):
    grey = (.72, .72, .72)
    out = [(vertices_cam, regions.faces[ids == -1], grey)] if (ids == -1).any() else []
    return out + [(vertices_cam, regions.faces[ids == i], COLOURS[i % len(COLOURS)]) for i in range(len(regions.planes)) if (ids == i).any()]


def names(image, regions, cam, K, origin, R=None, t=None):
    """Write the faces' names where the view sees them (facing it), and the bands along the axis."""
    import cv2
    view = (lambda x: np.asarray(x) @ R.T + t) if R is not None else (lambda x: np.asarray(x))
    project = lambda x: (lambda p: p[:2] / p[2])(K @ view(cam(x)))
    eye = -R.T @ t if R is not None else np.zeros(3)
    for i, p in enumerate(regions.planes):
        normal = cam(p['centre'] + p['normal']) - cam(p['centre'])
        if normal @ (eye - cam(p['centre'])) <= 0:
            continue
        x, y = project(p['centre']).astype(int)
        put(image, f'F{i + 1}', (x - 12, y + 6), .8)
    ticks = regions.band_ticks()
    for point, name in (ticks[0], ticks[len(ticks) // 2 - 1], ticks[-2]):     # B1, the middle band, B10: which end is which
        x, y = project(point).astype(int)
        cv2.circle(image, (x, y), 3, (0, 255, 255), -1)
        put(image, name, (x + 5, y - 5), .42)


def put(image, text, at, scale):
    import cv2
    cv2.putText(image, text, at, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, text, at, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
