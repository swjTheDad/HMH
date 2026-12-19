"""One object in the shared scene, fitted to the reviewed sets of every video (asset_fit scene-fit).

Every video shows the same object in the same scene, and each is registered to it (the source's registration:
scale, rotation and translation into the scene). The object therefore has one shape and one size there; only the
views differ. The fit changes, with the same evidence everywhere:
  - per image-checked physical still group, one rigid world pose (visibility samples and their member frames each
    use their own camera); moving/unknown samples retain independent poses;
  - per part of the plan, its section along the two other canonical axes (shape.py log factors: proportions to
    the object's length), and one overall size, shared by every video. Lengths along the axis keep their
    generated proportions: the length is the object's size.
Image evidence per frame is joint.ImageEvidence (silhouette, inside, cover): person pixels may hide the object, the
visible object must be explained. Where the videos have normal maps, the faces term keeps every pose on the faces
the video shows (normals.py): an outline fits as well with a face turned the wrong way or the other end in view. A
set whose settled pose still shows other faces (more than `faces_wrong` of its object pixels) measures the wrong
sections; it is named and left out, as a video whose size disagrees. A static set also rests in the scene: on the support surface below it and, when
it could not stand on its own (its centre is not above its base), against the nearest other surface. No set goes
through a surface. The contacts fix how far the object is from each camera, so the silhouettes measure its size:
one image alone cannot (bigger and farther looks the same). Sections under `min_px` mask pixels are not measured
here and keep their generated proportion; rod parts get theirs from rods.py at full resolution first
(calibrate.measure, with their own gates) and keep them. A mask whose boundary lies outside (or inside) the
object's colour edge would bias every section by that much on each side: the offset is measured per video on the
boundary of the measured parts (mask_edges.py). The measurement itself is good to about 0.15 px, so the masks are
corrected only when the median over videos is at least `edge_min`; a video far from the others is named.

The shared size starts from the contacts: each rest, at its image pose, implies the size at which it touches its
support; a video whose median is more than max_spread from the others' disagrees with the scene (its registration
or its sets) and is named and left out, so the object does not change for it. When every video is that far from the
median (two videos far apart), there is no majority to side with: all are kept and the record says no_consensus.
When no fitted set touches a surface at all, nothing sizes the object: the size stays the depth map's and is not
fitted (only the one-sided "no penetration" term would move it). What the size rests on is the record's size_basis
(size_basis.py: verified, unverified or conflict).
The object then settles at the
generated shape (poses and size). The free proportions then move together with the poses and the size (the images
and contacts shape them; a weak prior holds what no image sees), once with every video and again without about a
third of them each time (`joint`: resamples, leave_out). The value is the median of those fits. A proportion
changes when it moves by min_change at least, within bounds, every fit moves it the same way and they spread by no
more than `stability` of it; otherwise it stays as generated and the record says why (decide()).
A batch of fewer than min_sources videos leaves out views instead: the fitted poses grouped by the side of the object
they show (viewing directions within `distinct_deg` are one view: the same rest seen again measures nothing new), at
least three of them. That measures how far the wanted change depends on one view, and it is not an independent
check: the views of one video share their masks, their depth and their camera, so their agreement can be a shared
bias (a section three near views agreed on made a part overshoot the image). A change that only views support is
therefore `unverified`: reported with its value and spread, never applied (unverified_changes(), the audit).
"""
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import trimesh
from scipy.spatial import ConvexHull, QhullError

from ..object_refinement.storage import sha
from ..task_data import similarity
from ..support_surface import TOUCH, finite_top, finite_top_torch
from . import normals as normal_maps
from . import size_basis, vertex_ids
from .joint import ImageEvidence, Targets, rodrigues, signed_box
from .shape import PartShape
from .task import read, write

DEFAULTS = dict(
    settle=250, device='cuda', seed=0, chunk=48,
    lr=dict(rotation=.002, translation=.002, shape=.003, size=.002),
    surface_points=3000, cover_points=300, depth_points=1, blur_px=1., inside_px=1.5, cover_px=1.5,
    weights=dict(silhouette=2., inside=1., cover=1., faces=1., contact=1., shape=1., flush=10.),
    face_points=400, face_tolerance_deg=normal_maps.TOLERANCE_DEG, faces_wrong=normal_maps.WRONG_POSE,
    contact_sigma=.015,     # of the distance to the camera: how closely a contact holds (registrations: 1-2 %)
    base_band=.02,          # of the length: hull points this close to the lowest are the base a set stands on
    lean_reach=.25,         # of the length: an unstable rest leans on the nearest other box only this close
    shape_sigma=1., min_px=12.,
    edge_bias=True, edge_min=.3,   # correct every mask by the videos' median edge offset when it is at least this (px)
    edge_odd=.5,                   # a video whose offset is this far from the median: its masks are named
    joint=dict(iterations=800, resamples=8, leave_out=1 / 3, stability=.1,    # the decision: decide()
               distinct_deg=15.),   # fewer videos than min_sources: views this far apart (the direction the object
                                    # is seen from, in its own frame) are left out in turn instead of videos
    fixed=[],
    bearing=None,           # canonical vertex ids the object bears its weight on (support_roles): its support
                            # contact and the size it implies; None: the whole hull (any lowest point)
    exclude=[],             # canonical vertex ids of parts that never bear (support_roles; kept for the static export)
    roles={},               # {set id: rest | lean | held | suspended | unknown}: a set held, hanging or unknown has no
                            # support contact (a hand or a string holds it, not the box under it)
    supports={},            # {set id: scene surface name} it stands on, as a review saw it (else the nearest below)
    leans={},               # {set id: scene surface name} a reviewed lean leans on (else the nearest any part reaches)
    holdout_contact=True,   # held-out sets posed with the contact term too (False: from the image alone, so what they
                            # then show about the support is a check, not what posed them)
    frozen=False,           # the poses and the size as given (a reviewed solution): nothing fitted, only measured
    stability=dict(enabled=True, candidates=4),  # nearby bearing planes compete with the original image fit
    static_groups=None,     # checked asset-static-groups/v1 path, else computed from P1 and the images
    group_search=dict(iterations=150, perturbations=1, turn_deg=8., shift=.03, tie=1.3, distinct=.05))


def merged(options):
    o = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULTS.items()}
    for k, v in (options or {}).items():
        if k not in o:
            raise ValueError(f'unknown option {k}')
        o[k] = dict(o[k], **v) if isinstance(o[k], dict) else v
    return o


def scene_boxes(path):
    """([dict(name, role, centre, R, half)], unit up axis) of a scene file, furniture parts included."""
    from ..scene import geometry_boxes, load_scene, quaternion_matrix
    scene = load_scene(path)
    rows = []
    for item in scene['objects']:
        R = np.asarray(quaternion_matrix(item['quaternion_wxyz']), float)
        for box in geometry_boxes(item):
            rows.append(dict(name=item['name'] + ('' if box['name'] == 'box' else '/' + box['name']), role=item.get('role'),
                             centre=np.asarray(item['position'], float) + R @ np.asarray(box['position'], float), R=R,
                             half=np.asarray(box['half_size'], float)))
    up = scene.get('coordinates', {}).get('up_axis')
    if up is None:  # the thin axis of the support
        support = next(b for b in rows if b['role'] == 'support')
        up = support['R'][:, int(np.argmin(support['half']))]
    up = np.asarray(up, float)
    return rows, up / np.linalg.norm(up)


class Evidence:
    """Every member frame of the given sets of every video: masks, people and camera, and one pose slot per set.

    K (n, 3, 3), w2c (n, 4, 4), masks and people (n, h, w), slot (n,); slots: dict(id, source, role, kind, pose
    (4, 4) in its video's world, unit (canonical -> world units at the starting size), registration_scale, boxes
    [dict(name, role, centre, R, half)] and up (3,) in that world); normals (n, h, w, 3) camera-frame normal maps
    (normals.load, zero where none) or None."""

    def __init__(self, K, w2c, masks, people, slot, slots, rgb=None, normals=None, frame_ids=None):
        self.K, self.w2c = np.asarray(K, float), np.asarray(w2c, float)
        self.masks, self.people, self.slot, self.slots = masks > 0, people > 0, np.asarray(slot), slots
        self.size, self.rgb, self.normals = (masks.shape[2], masks.shape[1]), rgb, normals
        self.frame_ids = np.asarray(frame_ids if frame_ids is not None else np.arange(len(slot)))

    @classmethod
    def load(cls, task, sets, fits, scene):
        """From an asset_fit task, reviewed sets and their fits (camera poses at each video's scale), and the scene
        the sources are registered to. The starting size is the median over videos of the object's size in the
        scene (its video scale times its registration scale); every pose moves along its camera rays to it."""
        boxes, up = scene_boxes(scene)
        regs = {}
        for s in task['sources']:
            if s['id'] in fits:
                r = read(s['registration'])
                regs[s['id']] = similarity(r['source_to_task_scale'], r['source_to_task_rigid'])
        size0 = float(np.median([fits[v]['scale'] * regs[v][0] for v in regs]))
        K, w2c, masks, people, rgb, maps, slot, slots, ids, has_maps = [], [], [], [], [], [], [], [], [], False
        for source in task['sources']:
            mine = [s for s in sets if s['source'] == source['id'] and source['id'] in fits]
            if not mine:
                continue
            k, M = regs[source['id']]
            with np.load(source['observations'], allow_pickle=False) as z:
                obs = {key: z[key] for key in ('masks', 'people', 'K', 'frame_ids', 'c2w', 'rgb')}
            lookup = {int(f): i for i, f in enumerate(obs['frame_ids'])}
            unit, R = size0 / k, M[:3, :3]
            world = [dict(b, centre=R.T @ (b['centre'] - M[:3, 3]) / k, R=R.T @ b['R'], half=b['half'] / k) for b in boxes]
            index, frames = normal_maps.index_of(source), [int(f) for s in mine for f in s['frames']]
            maps.append(normal_maps.load(index, frames, obs['masks'].shape[:0:-1]) if index else
                        np.zeros((len(frames),) + obs['masks'].shape[1:] + (3,), np.float16))
            has_maps = has_maps or bool(index)
            for s in mine:
                pose = np.asarray(fits[source['id']]['poses'][s['id']], float).copy()
                pose[:3, 3] *= unit / fits[source['id']]['scale']   # the same image at the starting size
                rep = lookup[s['representative']]
                slots.append(dict(id=s['id'], source=source['id'], role=s.get('role', 'fit'), kind=s.get('kind', 'static'),
                                  pose=obs['c2w'][rep] @ pose, unit=unit, registration_scale=k, boxes=world, up=R.T @ up,
                                  pose_group=s.get('pose_group'), physical_interval=s.get('physical_interval'),
                                  starts=[]))
                for alternative in fits[source['id']].get('alternatives', {}).get(s['id'], []):
                    p = np.asarray(alternative['pose'], float).copy()
                    p[:3, 3] *= unit / fits[source['id']]['scale']
                    slots[-1]['starts'].append(obs['c2w'][rep] @ p)
                for f in s['frames']:
                    i = lookup[int(f)]
                    K.append(obs['K'][i]); w2c.append(np.linalg.inv(obs['c2w'][i]))
                    masks.append(obs['masks'][i]); people.append(obs['people'][i]); rgb.append(obs['rgb'][i])
                    slot.append(len(slots) - 1)
                    ids.append(int(f))
        return cls(np.stack(K), np.stack(w2c), np.stack(masks), np.stack(people), slot, slots, np.stack(rgb),
                   np.concatenate(maps) if has_maps else None, ids), size0


def signed(points, box):
    """Signed distance of points to a box (torch): negative inside."""
    return signed_box((points - box['centre']) @ box['R'], box['half'])


def rests(vertices, hull, slot, band, reach, leans_on=None, leans=False):
    """(support index, lean index or None) of a static set at its starting pose: the support is the horizontal
    box nearest its lowest point; it leans when its centre is not above its base (the hull points within `band`
    of the lowest), or when a review says it does (leans), on the nearest other box that any of `leans_on` (the whole
    hull: a top touches the wall, not the base) reaches within `reach`."""
    R, t, up, boxes = slot['pose'][:3, :3], slot['pose'][:3, 3], slot['up'], slot['boxes']
    points = (vertices[hull] * slot['unit']) @ R.T + t
    centre = ((vertices.min(0) + vertices.max(0)) / 2 * slot['unit']) @ R.T + t
    as_t = lambda b: {k: torch.as_tensor(b[k]) for k in ('centre', 'R', 'half')}
    gaps = [abs(float(finite_top(points, b, up)[2].min())) for b in boxes]
    flat = [i for i, b in enumerate(boxes) if b.get('role') == 'support' or
            abs(b['R'][:, int(np.argmin(b['half']))] @ up) > np.cos(np.radians(30))]
    if not flat:
        return None, None
    support = min(flat, key=lambda i: gaps[i])
    height = points @ up
    base = points[height <= height.min() + band]
    plane = np.linalg.svd(np.eye(3) - np.outer(up, up))[0][:, :2]
    stands = False
    if len(base) >= 3:
        try:
            edges = ConvexHull(base @ plane).equations
            stands = bool(np.all(edges[:, :2] @ (centre @ plane) + edges[:, 2] <= 1e-9))
        except QhullError:
            pass
    if leans_on is not None:
        anywhere = (vertices[leans_on] * slot['unit']) @ R.T + t
        gaps = [abs(float(signed(torch.as_tensor(anywhere), as_t(b)).min())) for b in boxes]
    others = [i for i in range(len(boxes)) if i != support and gaps[i] <= reach]
    return support, (None if (stands and not leans) or not others else min(others, key=lambda i: gaps[i]))


def lean_vertices(vertices, faces, hull, bearing=None, exclude=()):
    """Vertex ids eligible to lean against a non-support surface: when `bearing` is named, only the upper part
    opposite the bearing outward normal (at least 25% of the span above the bearing centroid, outside `bearing`
    and `exclude`), so the floor-standing base is never pulled sideways into the lean wall."""
    hull = np.asarray(hull, int)
    if bearing is None:
        return hull
    from . import support_roles
    vertices = np.asarray(vertices, float)
    region = np.asarray(bearing, int)
    if not len(region):
        return hull
    up_obj = -support_roles.outward(vertices, faces, region)
    origin = vertices[region].mean(0)
    span = float(((vertices - origin) @ up_obj).max())
    allowed = np.setdiff1d(np.arange(len(vertices)), np.union1d(region, np.asarray(exclude, int)))
    if span <= 1e-9 or not len(allowed):
        return allowed if len(allowed) >= 3 else hull
    above_hull = np.intersect1d(hull, allowed)
    above_hull = above_hull[((vertices[above_hull] - origin) @ up_obj) >= .25 * span]
    if len(above_hull) >= 3:
        return above_hull
    above_all = allowed[((vertices[allowed] - origin) @ up_obj) >= .25 * span]
    return above_all if len(above_all) >= 3 else hull


class Problem(ImageEvidence):
    def __init__(self, evidence, vertices, faces, plan, options, held=()):
        """held: (part, axis letter) sections measured elsewhere (rods): they keep the base mesh's."""
        import nvdiffrast.torch as dr
        o = self.o = options
        self.dr, self.ev = dr, evidence
        dev = self.device = torch.device(o['device'])
        torch.manual_seed(o['seed'])
        self.size = evidence.size
        base = self.base = np.asarray(vertices, float)
        self.shape = PartShape(base, plan)
        n, S, P = len(evidence.slot), len(evidence.slots), len(self.shape.parts)
        clip = SimpleNamespace(masks=evidence.masks, people=evidence.people, depth=np.zeros((n, 1, 1), np.float32),
                               conf=np.zeros((n, 1, 1), np.float32), n=n, size=evidence.size)
        self.targets = Targets(clip, 1., o, dev)
        self.add_faces()
        self.ctx = dr.RasterizeCudaContext(device=dev)
        self.faces = torch.as_tensor(np.asarray(faces), dtype=torch.int32, device=dev)
        t = lambda x, dtype=torch.float32: torch.as_tensor(np.asarray(x), dtype=dtype, device=dev)
        self.K_all, self.w2c, self.slot = t(evidence.K), t(evidence.w2c), t(evidence.slot, torch.long)
        self.unit = t([s['unit'] for s in evidence.slots])
        first = np.array([np.flatnonzero(evidence.slot == s)[0] for s in range(S)])
        P0 = evidence.w2c[first] @ np.stack([s['pose'] for s in evidence.slots])   # in the camera of each set's first frame
        self.R0, self.t0, self.c2w0 = t(P0[:, :3, :3]), t(P0[:, :3, 3]), t(np.linalg.inv(evidence.w2c[first]))
        # Each physical group has one anchor and only its six parameters enter the geometry.
        # Scale moves the entire group about this one camera, including when cameras translate.
        names = [(s['source'], s.get('pose_group') or s['id']) for s in evidence.slots]
        anchors = {key: min((i for i, name in enumerate(names) if name == key),
                            key=lambda i: (evidence.slots[i]['role'] != 'fit', evidence.frame_ids[first[i]])) for key in names}
        self.anchor_np = np.array([anchors[key] for key in names])
        self.anchor = t(self.anchor_np, torch.long)
        self.length0 = float(np.ptp(base[:, self.shape.axis]))
        members = np.bincount(evidence.slot, minlength=S)
        self.weight = t(1. / members[evidence.slot])            # a static set is one view, however many frames
        self.is_fit = np.array([s['role'] == 'fit' for s in evidence.slots])
        weights, contacts = np.zeros(n), np.ones(S)
        for key in set(names):
            for role in ('fit', 'holdout'):
                slots = [s for s in range(S) if names[s] == key and evidence.slots[s]['role'] == role]
                frames = np.flatnonzero(np.isin(evidence.slot, slots))
                if len(frames):
                    unique, counts = np.unique(evidence.frame_ids[frames], return_counts=True)
                    weights[frames] = [1. / len(unique) / counts[np.searchsorted(unique, evidence.frame_ids[f])] for f in frames]
                    contacts[slots] = 1. / len(slots)
        self.weight, self.contact_weight = t(weights), t(contacts)
        self.excluded = np.zeros(S, bool)          # videos whose size disagrees, sets on wrong faces: not fitted
        mesh = trimesh.Trimesh(base, faces, process=False)
        rng = np.random.default_rng(o['seed'])
        area = mesh.area_faces / mesh.area_faces.sum()
        self.sample_faces = t(rng.choice(len(area), o['surface_points'], p=area), torch.long)
        self.sample_bary = t(rng.dirichlet(np.ones(3), o['surface_points']))
        hull = ConvexHull(base).vertices
        self.hull = t(hull, torch.long)
        bearing = hull if o['bearing'] is None else np.intersect1d(hull, o['bearing'])
        bearing = bearing if len(bearing) >= 3 else np.asarray(o['bearing'], int)   # a flat base: its own vertices
        self.bearing = t(bearing, torch.long)
        # the bearing region as a surface: its faces (their area-weighted normal is the way it faces the support:
        # a flat base, a curved one, a table's feet alike) and its vertices
        region = np.asarray(o['bearing'] if o['bearing'] is not None else hull, int)
        self.region = t(region, torch.long)
        self.region_faces = t(np.asarray(faces, int)[np.isin(np.asarray(faces, int), region).all(1)].reshape(-1, 3), torch.long)
        lean_hull = lean_vertices(base, faces, hull, o['bearing'], o.get('exclude', ()))
        self.contacts = []
        for index, s in enumerate(evidence.slots):
            length = self.length0 * s['unit']
            mode = o['roles'].get(s['id'])
            unsupported = mode in ('held', 'suspended', 'unknown')
            contact_slot = evidence.slots[self.anchor_np[index]]
            support, lean = (rests(base, bearing, contact_slot, o['base_band'] * length, o['lean_reach'] * length, leans_on=lean_hull,
                                   leans=mode == 'lean')
                             if s['kind'] == 'static' and not unsupported else (None, None))
            named_lean = o['leans'].get(s['id'])
            if named_lean is not None and mode == 'lean':      # the surface a review saw it lean on
                match = [i for i, b in enumerate(s['boxes']) if b['name'] == named_lean or b['name'].startswith(named_lean + '/')]
                if not match:
                    raise ValueError(f"{s['id']}: the request's lean surface {named_lean!r} is not a scene surface")
                lean = match[0]
            if mode == 'rest':     # a reviewed rest stands on its bearing region: no lean, whatever the box centre says
                lean = None        # (a lamp's heavy base holds the head reaching past it; its box centre is no centre of mass)
            named = o['supports'].get(s['id'])
            if named is not None and not unsupported:
                match = [i for i, b in enumerate(s['boxes']) if b['name'] == named or b['name'].startswith(named + '/')]
                if not match:
                    raise ValueError(f"{s['id']}: the request's support {named!r} is not a scene surface")
                support = match[0]
            self.contacts.append(dict(names=[b['name'] for b in s['boxes']], support=support, lean=lean,
                                      mode=o['roles'].get(s['id'], 'rest' if s['kind'] == 'static' else None)))
        # every slot's scene boxes in its video's world, stacked: (S, B, ...)
        self.box_centre = t(np.stack([[b['centre'] for b in s['boxes']] for s in evidence.slots]))
        self.box_R = t(np.stack([[b['R'] for b in s['boxes']] for s in evidence.slots]))
        self.box_half = t(np.stack([[b['half'] for b in s['boxes']] for s in evidence.slots]))
        self.support = t([-1 if c['support'] is None else c['support'] for c in self.contacts], torch.long)
        # a reviewed rest on a named bearing region faces its support squarely (flush: the region's normal against the
        # support's, not every bearing point pressed onto it: a curved base touches along a line)
        self.flush = t([o['bearing'] is not None and c['mode'] == 'rest' for c in self.contacts], torch.bool)
        self.lean = t([-1 if c['lean'] is None else c['lean'] for c in self.contacts], torch.long)
        self.sigma = o['contact_sigma'] * torch.linalg.norm(self.t0, dim=1)   # by the distance to the camera
        self.up = t(np.stack([s['up'] for s in evidence.slots]))
        # free: the sections measured here: the directions of the plan's chords parts, not thin in the masks, not
        # held, not fixed; why every other section keeps its generated proportion is in self.why
        axes = [*self.shape.others, self.shape.axis]
        chords = {p['name']: p['directions'] for p in plan['parts'] if p['measure'] == 'chords'}
        fixed = set()
        for item in o['fixed']:
            name, _, axis = item.partition('.')
            fixed |= {(name, a) for a in ([axis] if axis else ['xyz'[axes[0]], 'xyz'[axes[1]]])}
        self.pixels = self.part_pixels()
        free, self.why = np.zeros((P, 3), bool), {}
        for i, name in enumerate(self.shape.names):
            for k in (0, 1):
                letter, px = 'xyz'[axes[k]], self.pixels[name]['xyz'[axes[k]]]
                why = ('not in the plan' if axes[k] not in chords.get(name, []) else 'held (rod)' if (name, letter) in set(held)
                       else 'fixed' if (name, letter) in fixed else f'thin ({px} px)' if px is None or px < o['min_px']
                       else 'measured')
                free[i, k] = why == 'measured'
                self.why[f'{name}.{letter}'] = why
        self.free = t(free)
        self.omega = torch.zeros(S, 3, device=dev, requires_grad=True)
        self.delta = torch.zeros(S, 3, device=dev, requires_grad=True)
        self.theta = torch.zeros(P, 3, device=dev, requires_grad=True)
        self.log_size = torch.zeros((), device=dev, requires_grad=True)

    def add_faces(self):
        """Normal-map samples of every frame on the targets (the faces term), when the evidence has normal maps."""
        ev, o, T = self.ev, self.o, self.targets
        if ev.normals is None:
            return
        rng = np.random.default_rng(o['seed'])
        rows = [normal_maps.samples(ev.masks[i], ev.people[i], ev.normals[i], o['face_points'], rng) for i in range(len(ev.slot))]
        if not any(len(px) for px, _ in rows):   # an object thin everywhere: no surface the maps resolve
            return
        m = max(len(px) for px, _ in rows)
        pad = lambda x: np.pad(x, [(0, m - len(x))] + [(0, 0)] * (x.ndim - 1))
        t = lambda x, dtype=torch.float32: torch.as_tensor(np.stack(x), dtype=dtype, device=self.device)
        T.face_px = t([pad(px) for px, _ in rows], torch.long)
        T.face_obs = t([pad(n) for _, n in rows])
        T.face_ok = t([pad(np.ones(len(px))) for px, _ in rows]) > 0

    def part_pixels(self):
        """Median image size (mask pixels) of every part's extent along each canonical axis at the starting poses,
        as if seen side-on (extent x focal / depth): what the masks can resolve where a view shows that side."""
        ev, out = self.ev, {}
        P0 = np.stack([s['pose'] for s in ev.slots])
        for name, part in zip(self.shape.names, self.shape.parts):
            inside = (self.shape.t >= part['range'][0]) & (self.shape.t <= part['range'][1])
            lo, hi = self.base[inside].min(0), self.base[inside].max(0)
            sizes = {}
            for axis in range(3):
                rows = []
                for f, s in enumerate(ev.slot):
                    centre = ((lo + hi) / 2 * ev.slots[s]['unit']) @ P0[s, :3, :3].T + P0[s, :3, 3]
                    depth = float(centre @ ev.w2c[f, 2, :3] + ev.w2c[f, 2, 3])
                    if depth > 1e-6:
                        rows.append((hi[axis] - lo[axis]) * ev.slots[s]['unit'] * ev.K[f, 0, 0] / depth)
                sizes['xyz'[axis]] = round(float(np.median(rows)), 1) if rows else None
            out[name] = sizes
        return out

    # --- geometry -------------------------------------------------------------------------
    def full(self, theta=None):
        """Every log factor: the free sections from theta, the rest as in the base mesh."""
        return (self.theta if theta is None else theta) * self.free

    def pose_camera(self, size=None):
        """Every sample's own camera projection of its group's one world pose."""
        R, t = self.pose_world(size)
        w2c = torch.linalg.inv(self.c2w0)
        return w2c[:, :3, :3] @ R, torch.einsum('sij,sj->si', w2c[:, :3, :3], t) + w2c[:, :3, 3]

    def pose_world(self, size=None):
        """One world pose per physical group, expanded to its visibility samples."""
        size = self.log_size if size is None else torch.as_tensor(size, dtype=torch.float32, device=self.device)
        a = self.anchor
        R = (rodrigues(self.omega) @ self.R0)[a]
        t = (self.t0 + self.delta * (self.unit * self.length0)[:, None])[a] * torch.exp(size)
        return self.c2w0[a, :3, :3] @ R, torch.einsum('sij,sj->si', self.c2w0[a, :3, :3], t) + self.c2w0[a, :3, 3]

    def world(self, theta=None, size=None, detach_shape=False):
        """Posed vertices (slots, n, 3), each in its video's world. detach_shape: the sections take no gradient
        (contacts place the object and size it; only the images shape it)."""
        size = self.log_size if size is None else torch.as_tensor(size, dtype=torch.float32, device=self.device)
        V = self.shape(self.full(theta))
        V = (V.detach() if detach_shape else V) * torch.exp(size)
        R, t = self.pose_world(size)
        return torch.einsum('sij,nj->sni', R, V) * self.unit[:, None, None] + t[:, None]

    def camera(self, world, frames):
        w = world[self.slot[frames]]
        return torch.einsum('fij,fnj->fni', self.w2c[frames, :3, :3], w) + self.w2c[frames, None, :3, 3]

    def chunk_targets(self, frames):
        T = self.targets
        keys = ('outside', 'has_mask_t', 'mask', 'visible', 'perimeter', 'cover_px', 'cover_ok', 'face_px', 'face_obs', 'face_ok')
        return SimpleNamespace(**{k: getattr(T, k)[frames] for k in keys if hasattr(T, k)})

    # --- objective --------------------------------------------------------------------------
    def lean_gaps(self, world_idx, idx):
        """Signed gaps (s, B) of the non-bearing upper body to every scene box (whole mesh when no bearing is named)."""
        bearing_spec = self.o.get('bearing')
        if bearing_spec is None:
            return torch.minimum(self.scene_gaps(world_idx[:, self.hull], idx).min(-1).values,
                                 self.surface_gaps(world_idx, idx).min(-1).values)
        key = (len(bearing_spec), int(bearing_spec[0]) if len(bearing_spec) else -1, int(bearing_spec[-1]) if len(bearing_spec) else -1)
        cached = getattr(self, '_lean_cache', None)
        if cached is None or cached[0] != key:
            from . import support_roles
            base = self.shape.base
            faces_np = self.faces.detach().cpu().numpy()
            hull_np = self.hull.detach().cpu().numpy()
            exclude_np = np.asarray(self.o.get('exclude', ()), int)
            region_np = np.asarray(bearing_spec, int)
            lh = torch.as_tensor(lean_vertices(base, faces_np, hull_np, region_np, exclude_np),
                                 dtype=torch.long, device=self.device)
            up_obj = -support_roles.outward(base, faces_np, region_np)
            origin = base[region_np].mean(0)
            span = float(((base - origin) @ up_obj).max())
            sf = self.sample_faces.detach().cpu().numpy()
            sb = self.sample_bary.detach().cpu().numpy()
            tri = faces_np[sf]
            pts = (base[tri] * sb[:, :, None]).sum(1)
            forbid = np.union1d(region_np, exclude_np)
            mask_np = (((pts - origin) @ up_obj) >= .25 * span) & ~np.isin(tri, forbid).any(1) if span > 1e-9 else np.zeros(len(sf), bool)
            cached = (key, lh, torch.as_tensor(mask_np, dtype=torch.bool, device=self.device), bool(mask_np.any()))
            self._lean_cache = cached
        _, lh, mask, has_surf = cached
        pts_gap = self.scene_gaps(world_idx[:, lh], idx).min(-1).values
        if not has_surf:
            return pts_gap
        return torch.minimum(pts_gap, self.surface_gaps(world_idx, idx)[:, :, mask].min(-1).values)

    def contact(self, world, slots):
        """Per slot: complete-mesh support-top penetration and bearing / solid lean gaps, over its
        sigma, squared."""
        idx = torch.as_tensor(list(slots), dtype=torch.long, device=self.device)
        point_gaps = lambda which: self.scene_gaps(world[idx][:, which], idx)
        surface = self.surface_gaps(world[idx], idx).min(-1).values
        gaps = torch.minimum(point_gaps(self.hull).min(-1).values, surface)
        supported = torch.nonzero(self.support[idx] >= 0, as_tuple=True)[0]
        if len(supported):
            b = self.support[idx[supported]]
            complete = self.scene_gaps(world[idx[supported]], idx[supported]).min(-1).values
            gaps = gaps.clone()
            gaps[supported, b] = torch.minimum(complete[torch.arange(len(b), device=self.device), b], surface[supported, b])
        bearing = point_gaps(self.bearing).min(-1).values                                   # (s, B) its bearing points
        lean_gap = self.lean_gaps(world[idx], idx) if bool((self.lean[idx] >= 0).any()) else gaps
        sigma = self.sigma[idx]
        loss = ((-gaps).clamp_min(0) / sigma[:, None]).pow(2).sum(1)
        # it stands on its bearing region; it leans with its upper part on the other surface (its top on a wall)
        for which, gap_of in ((self.support[idx], bearing), (self.lean[idx], lean_gap)):
            gap = gap_of.gather(1, which.clamp_min(0)[:, None])[:, 0]
            loss = loss + torch.where(which >= 0, (gap / sigma).pow(2), torch.zeros_like(gap))
        support = self.support[idx]
        if not bool((self.flush[idx] & (support >= 0)).any()):
            return loss
        cos, extent = self.facing(world[idx], idx, support)
        # 2 (1 - cos) is the squared tilt for small tilts (smooth at zero): the region's rim off the plane, in sigmas
        flush = self.o['weights']['flush'] / self.o['weights']['contact'] * extent.pow(2) * 2 * (1 - cos) / sigma.pow(2)
        return loss + torch.where(self.flush[idx] & (support >= 0), flush, torch.zeros_like(flush))

    def scene_gaps(self, points, idx):
        """Solid obstacles; the designated support uses signed height on its finite top."""
        local = torch.einsum('sbji,sbhj->sbhi', self.box_R[idx], points[:, None] - self.box_centre[idx][:, :, None])
        gaps = signed_box(local, self.box_half[idx][:, :, None])
        selected = torch.arange(self.box_half.shape[1], device=self.device)[None, :] == self.support[idx, None]
        if not bool(selected.any()):
            return gaps
        canonical = self.shape(self.full()).detach()
        extent = (canonical.max(0).values - canonical.min(0).values).max() * self.log_size.detach().exp() * self.unit[idx]
        top = finite_top_torch(points[:, None], self.box_centre[idx], self.box_R[idx], self.box_half[idx],
                               self.up[idx, None], TOUCH * extent[:, None, None], local=local)[2]
        return torch.where(selected[..., None], top, gaps)

    def surface_gaps(self, world, idx):
        """Signed distances (s, B, P) of the posed surface samples (world: (s, n, 3) of the slots idx) to every box:
        a box that crosses a face between its corners meets some of them."""
        corners = world[:, self.faces[self.sample_faces].long()]                         # (s, P, 3, 3)
        points = (corners * self.sample_bary[None, :, :, None]).sum(2)                   # (s, P, 3)
        return self.scene_gaps(points, idx)

    def facing(self, world, idx, support):
        """Per slot: (the cosine of the angle between the bearing region's outward normal and the way down into its
        support's top; the region's radius), from the world points of those slots."""
        if len(self.region_faces):
            tri = world[:, self.region_faces]                                              # (s, F, 3, 3)
            n = torch.cross(tri[:, :, 1] - tri[:, :, 0], tri[:, :, 2] - tri[:, :, 0], dim=-1).sum(1)
        else:                                                         # a region given as points: away from the middle
            n = world[:, self.region].mean(1) - world.mean(1)
        n = n / torch.linalg.norm(n, dim=-1, keepdim=True).clamp_min(1e-12)
        b = support.clamp_min(0)
        R, half = self.box_R[idx, b], self.box_half[idx, b]                                 # (s, 3, 3), (s, 3)
        k = torch.einsum('sji,sj->si', R, self.up[idx]).abs().argmax(1)
        axis = R.gather(2, k[:, None, None].expand(-1, 3, 1))[:, :, 0]                       # the box's thin axis
        top = axis * torch.sign((axis * self.up[idx]).sum(-1, keepdim=True))
        points = world[:, self.region]
        extent = torch.linalg.norm(points - points.mean(1, keepdim=True), dim=-1).max(1).values
        return (n * -top).sum(-1), extent

    def held_boxes(self, world, s, support, *, unknown=None):
        """{box name: depth} of the scene boxes (but its support) part of which lies inside the posed object (world:
        (n, 3)): their corners, face and edge centres and centre against the posed mesh."""
        from .landmarks_support import obstacles_inside
        boxes = []
        for b in range(self.box_half.shape[1]):
            if support is not None and b == support:
                continue
            R, half, centre = (x[s, b].cpu().numpy().astype(float) for x in (self.box_R, self.box_half, self.box_centre))
            boxes.append(dict(name=self.contacts[s]['names'][b],centre=centre,R=R,half=half))
        return obstacles_inside(world.detach().cpu().numpy(),self.faces.cpu().numpy(),np.eye(4),1.,boxes,
                                tolerance=.1*float(self.sigma[s]),unknown=unknown)

    @torch.no_grad()
    def support_report(self):
        """Per slot, at the current poses: the support it was given, the size factor that support implies (None: the
        scene says nothing about the size here), the bearing region's gap to it (signed, scene units, and over sigma),
        its heights over the support's top (min, median, max), its tilt, and the deepest penetration of any point."""
        world, implied, out = self.world(), self.implied_sizes(), []
        for s, c in enumerate(self.contacts):
            idx = torch.as_tensor([s], device=self.device)
            def signed_to(which, b):
                return self.scene_gaps(world[idx][:, which], idx)[0, b]
            surface = self.surface_gaps(world[idx], idx)[0]                              # (B, P)
            deepest = min(min(float(signed_to(slice(None), b).min()), float(surface[b].min())) for b in range(self.box_half.shape[1]))
            unknown = {}
            held = self.held_boxes(world[s], s, c['support'],unknown=unknown)
            row = dict(support=None if c['support'] is None else c['names'][c['support']], implied=implied[s],
                       penetration=round(max(0., -deepest, *held.values()), 6), sigma=float(self.sigma[s]),
                       inside_object=sorted(held),containment_unknown=unknown)
            if c['lean'] is not None:                      # what it leans on: its upper part, at that surface
                lean_gap = float(self.lean_gaps(world[idx], idx)[0, c['lean']])
                row.update(lean=c['names'][c['lean']], lean_gap=round(lean_gap, 6),
                           lean_gap_sigma=round(lean_gap / float(self.sigma[s]), 3))
            if c['support'] is not None:
                gap = float(signed_to(self.bearing, c['support']).min())
                row.update(gap=round(gap, 6), gap_sigma=round(gap / float(self.sigma[s]), 3), heights=None, tilt_deg=None)
                if self.o['bearing'] is not None:   # a named bearing region: how squarely it faces its support (the
                    heights = finite_top_torch(world[idx][:, None, self.region],
                        self.box_centre[idx, c['support']][:, None], self.box_R[idx, c['support']][:, None],
                        self.box_half[idx, c['support']][:, None], self.up[idx, None])[0][0, 0]
                    cos, extent = self.facing(world[idx], idx, torch.as_tensor([c['support']], device=self.device))
                    tilt = torch.atan2(torch.sqrt(torch.clamp(1 - cos * cos, min=0.)), cos)
                    row.update(heights=[round(float(x), 6) for x in (heights.min(), heights.median(), heights.max())],
                               tilt_deg=round(float(torch.rad2deg(tilt[0])), 3), radius=round(float(extent[0]), 6))
                from .stability import assess
                b = c['support']
                support_box = dict(name=c['names'][b], centre=self.box_centre[s, b].cpu().numpy(),
                                   R=self.box_R[s, b].cpu().numpy(), half=self.box_half[s, b].cpu().numpy())
                row['stability'] = assess(world[s].cpu().numpy(), self.faces.cpu().numpy(),
                    support_box, self.up[s].cpu().numpy(),
                    bearing=self.o['bearing'], exclude=self.o['exclude'], max_angle=self.o['group_search']['turn_deg'],
                    extent=float(np.ptp(self.shape.numpy(self.full().cpu().numpy()), axis=0).max() * self.unit[s] * self.log_size.exp()))
            search = self.stability_search.get(self.ev.slots[s]['id']) if hasattr(self, 'stability_search') else None
            if search is not None:
                row['stability_search'] = search
            out.append(row)
        return out

    def frame_data(self, theta, size, frames):
        """Weighted image loss of the given frames, (len(frames),)."""
        camera = self.camera(self.world(theta, size), frames)
        terms, _ = self.image_terms(camera, self.chunk_targets(frames), self.K_all[frames])
        return sum(self.o['weights'][k] * v for k, v in terms.items()) * self.weight[frames]

    def step_loss(self, slots, shape_prior, theta=None, size=None, contact=True):
        """Backward of the loss over `slots`, chunk by chunk (each chunk's graph freed at once); its value. contact:
        False leaves the contact term out (held-out sets posed from the image alone)."""
        o, count = self.o, len(set(self.anchor_np[list(slots)]))
        if not count:
            return 0.
        frames = torch.as_tensor(np.flatnonzero(np.isin(self.ev.slot, np.asarray(slots))), device=self.device)
        total = 0.
        for a in range(0, len(frames), o['chunk']):
            loss = self.frame_data(theta, size, frames[a:a + o['chunk']]).sum() / count
            loss.backward()
            total += float(loss)
        loss = (o['weights']['contact'] * (self.contact(self.world(theta, size, detach_shape=True), slots) *
                                         self.contact_weight[list(slots)]).sum() / count
                if contact else torch.zeros((), device=self.device))
        if shape_prior:
            loss = loss + o['weights']['shape'] * ((self.theta * self.free) ** 2).sum() / o['shape_sigma'] ** 2 / count
        if loss.requires_grad:                  # no contact, no shape prior (a held-out set posed from the image alone)
            loss.backward()
        return total + float(loss)

    @torch.no_grad()
    def slot_losses(self, theta=None, size=None):
        """Image plus contact loss of every slot (S,), at the current poses."""
        o = self.o
        out = torch.zeros(len(self.ev.slots), device=self.device)
        for a in range(0, len(self.ev.slot), o['chunk']):
            f = torch.arange(a, min(a + o['chunk'], len(self.ev.slot)), device=self.device)
            out.index_add_(0, self.slot[f], self.frame_data(theta, size, f))
        out += o['weights']['contact'] * self.contact(self.world(theta, size), range(len(self.ev.slots))) * self.contact_weight
        return out.cpu().numpy()

    @torch.no_grad()
    def agreement(self, theta=None, size=None):
        """Per slot: IoU of the rendered silhouette with the mask where no person can hide the object, and the
        share of the compared object pixels on a wrong face (NaN without normal maps)."""
        S, o = len(self.ev.slots), self.o
        inter, union, wrong, compared = np.zeros(S), np.zeros(S), np.zeros(S), np.zeros(S)
        world = self.world(theta, size)
        for a in range(0, len(self.ev.slot), o['chunk']):
            f = torch.arange(a, min(a + o['chunk'], len(self.ev.slot)), device=self.device)
            camera = self.camera(world, f)
            rast, _ = self.rasterize(camera, K=self.K_all[f])
            rendered = (rast[..., 3] > 0).cpu().numpy()
            if hasattr(self.targets, 'face_px'):
                _, share, count = self.faces_seen(camera, rast, self.chunk_targets(f), self.K_all[f])
                np.add.at(wrong, self.ev.slot[a:a + o['chunk']], (share * count).cpu().numpy())
                np.add.at(compared, self.ev.slot[a:a + o['chunk']], count.cpu().numpy())
            for j, s in enumerate(self.ev.slot[a:a + o['chunk']]):
                m, keep = self.ev.masks[a + j], ~self.ev.people[a + j]
                inter[s] += (rendered[j] & m & keep).sum()
                union[s] += ((rendered[j] | m) & keep).sum()
        return inter / np.maximum(union, 1), np.where(compared >= normal_maps.MIN_PIXELS, wrong / np.maximum(compared, 1), np.nan)

    @torch.no_grad()
    def edge_offsets(self):
        """{video: per-frame median offsets (px) of the mask boundary from the colour edge}, on the boundary points
        next to the measured parts (rendered at the current state); frames with fewer than 30 such points skip."""
        from scipy.ndimage import distance_transform_edt
        from . import mask_edges
        t_face = self.shape.t[np.asarray(self.faces.cpu())].mean(1)
        lo, hi = np.array([p['range'] for p in self.shape.parts]).T
        face_part = np.argmin(np.maximum(lo - t_face[:, None], 0) + np.maximum(t_face[:, None] - hi, 0), 1)
        measured = np.flatnonzero(self.free.cpu().numpy().any(1))
        world, out = self.world(), {}
        for a in range(0, len(self.ev.slot), self.o['chunk']):
            f = torch.arange(a, min(a + self.o['chunk'], len(self.ev.slot)), device=self.device)
            ids = self.rasterize(self.camera(world, f), K=self.K_all[f])[0][..., 3].long().cpu().numpy()
            for j, i in enumerate(f.cpu().numpy()):
                mask, people = self.ev.masks[i], self.ev.people[i]
                xs, ys, normals = mask_edges.boundary_points(mask, people)
                rendered = ids[j] > 0
                if not rendered.any() or len(xs) < 30:
                    continue
                distance, (ny, nx) = distance_transform_edt(~rendered, return_indices=True)
                part = face_part[ids[j][ny[ys, xs], nx[ys, xs]] - 1]
                near = (distance[ys, xs] <= 3) & np.isin(part, measured)
                if near.sum() < 30:
                    continue
                o = mask_edges.offsets(mask, self.ev.rgb[i], xs[near], ys[near], normals[near])
                if np.isfinite(o).sum() >= 30:
                    out.setdefault(self.ev.slots[self.ev.slot[i]]['source'], []).append(float(np.nanmedian(o)))
        return out

    def correct_masks(self, offsets):
        """Targets from the masks moved by each video's offset {video: px} (the silhouette term sees the soft,
        sub-pixel mask; cover and inside its binary half)."""
        from . import mask_edges
        from .joint import blur
        soft, binary = np.zeros(self.ev.masks.shape, np.float32), self.ev.masks.copy()
        for i, s in enumerate(self.ev.slot):
            offset = offsets.get(self.ev.slots[s]['source'], 0.)
            soft[i], binary[i] = mask_edges.corrected(self.ev.masks[i], offset) if offset else (self.ev.masks[i].astype(np.float32), self.ev.masks[i])
        n = len(self.ev.slot)
        clip = SimpleNamespace(masks=binary, people=self.ev.people, depth=np.zeros((n, 1, 1), np.float32),
                               conf=np.zeros((n, 1, 1), np.float32), n=n, size=self.ev.size)
        self.targets = Targets(clip, 1., self.o, self.device)
        self.targets.mask = blur(torch.as_tensor(soft, device=self.device), self.o['blur_px'])
        self.add_faces()

    @torch.no_grad()
    def implied_sizes(self):
        """Per slot: the factor about its camera at which the object, at its current pose and shape, first touches
        the plane of its support's top (None without one). From image poses this is what each view and the scene
        say about the size."""
        world, out = self.world(), []
        for s, c in enumerate(self.contacts):
            if c['support'] is None:
                out.append(None)
                continue
            R, half, centre = self.box_R[s, c['support']], self.box_half[s, c['support']], self.box_centre[s, c['support']]
            k = int((R.T @ self.up[s]).abs().argmax())
            n = R[:, k] * torch.sign(R[:, k] @ self.up[s])
            top, eye = centre + n * half[k], self.c2w0[self.anchor[s], :3, 3]
            out.append(size_basis.implied(world[s, self.bearing], eye, top, n))
        return out

    @torch.no_grad()
    def view_directions(self):
        """Per slot: the unit direction it is seen from, in the object's own frame, at its current pose (the camera
        of its first frame towards the object's centre)."""
        R, t = (x.cpu().numpy().astype(float) for x in self.pose_camera())
        centre = (self.base.min(0) + self.base.max(0)) / 2
        unit = self.unit.cpu().numpy().astype(float) * float(self.log_size.exp())
        to_object = np.einsum('sij,j->si', R, centre) * unit[:, None] + t
        d = np.einsum('sji,sj->si', R, to_object)
        return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)

    # --- solve ------------------------------------------------------------------------------
    def poses(self):
        return self.omega.detach().clone(), self.delta.detach().clone()

    def set_state(self, poses, theta=None, size=None):
        with torch.no_grad():
            self.omega.copy_(poses[0]); self.delta.copy_(poses[1])
            if theta is not None:
                self.theta.copy_(theta)
            if size is not None:
                self.log_size.fill_(float(size))

    def run_adam(self, slots, iterations, moving, theta=None, log=None, tag='', contact=True):
        """Adam over the moving groups ('poses', 'shape', 'size') on the loss of `slots` (contact: step_loss)."""
        o = self.o
        groups = dict(rotation=self.omega, translation=self.delta, shape=self.theta, size=self.log_size)
        on = dict(rotation='poses' in moving or 'rotation' in moving,
                  translation='poses' in moving or 'translation' in moving, shape='shape' in moving, size='size' in moving)
        for name, p in groups.items():
            p.requires_grad_(on[name])
        opt = torch.optim.Adam([dict(params=[groups[n]], lr=o['lr'][n], name=n) for n in groups if on[n]])
        value = None
        for it in range(iterations):
            for g in opt.param_groups:
                g['lr'] = o['lr'][g['name']] * (.1 if it > .85 * iterations else 1.)
            opt.zero_grad(set_to_none=True)
            value = self.step_loss(slots, 'shape' in moving, theta, contact=contact)
            opt.step()
            if log and (it % 100 == 0 or it == iterations - 1):
                log(dict(stage=tag, iteration=it, loss=round(value, 5), size=round(float(torch.exp(self.log_size)), 4),
                         factors=np.exp(self.full(theta).detach().cpu().numpy()).round(4).tolist()))
        return value

    def fit_slots(self):
        return list(np.flatnonzero(self.is_fit & ~self.excluded))

    def held_out(self):
        fitted = set(self.anchor_np[self.is_fit])
        return [s for s in np.flatnonzero(~self.is_fit & ~self.excluded) if self.anchor_np[s] not in fitted]


def subsets(sources, count, leave_out, seed=0):
    """Up to `count` different subsets of the videos, each without round(leave_out * n) of them (at least one, and
    at least two kept); every one when there are no more than `count`."""
    from itertools import combinations
    n = len(sources)
    k = min(max(1, int(round(leave_out * n))), n - 2)
    if k < 1:
        return []
    every = list(combinations(range(n), k))
    rng = np.random.default_rng(seed)
    picked = every if len(every) <= count else [every[i] for i in rng.choice(len(every), count, replace=False)]
    return [[v for j, v in enumerate(sources) if j not in out] for out in picked]


def views(directions, anchors, distinct_deg):
    """{anchor: view id} of fitted poses (anchors: one id per physical pose; directions: {anchor: the unit direction
    the object is seen from, in its own frame}): a pose within distinct_deg of a view's first pose shows the same
    side and joins it. Leaving such a pose out removes no evidence, so views, not poses, are what a fit goes
    without."""
    first, out = [], {}
    for a in anchors:
        d = np.asarray(directions[a], float)
        hit = next((k for k, f in enumerate(first)
                    if np.degrees(np.arccos(np.clip(float(d @ f), -1., 1.))) <= distinct_deg), None)
        if hit is None:
            first.append(d)
            hit = len(first) - 1
        out[a] = hit
    return out


def decide(values, part, gates, stability, by='video'):
    """(value or None, verdict, reason) of one proportion from its fits, with every video first, then each without a
    part of them (by: 'video', or 'view' in a batch of few videos). The value is their median (where the images pin a
    proportion loosely, a fit drifts along it; the median does not follow one fit). It changes when the value moves by
    min_change at least (interaction parts: interaction_min_change), within bounds, every fit moves it the same way,
    and they spread by no more than `stability` of it either side (half their range); otherwise it stays as
    generated."""
    pg = dict(gates, **part.get('gates', {}))
    min_change = pg['interaction_min_change'] if part.get('interaction') else pg['min_change']
    if len(values) < 2:
        return None, 'insufficient', f'too few {by}s to fit without a part of them'
    value, lo, hi = float(np.median(values)), float(min(values)), float(max(values))
    half = (hi - lo) / 2 / value
    note = f'x{value:.3f} (x{lo:.3f}-{hi:.3f} over {len(values)} fits: every {by}, and without a part of them)'
    if abs(value - 1) < min_change:
        return None, 'below_min_change', 'below min_change: ' + note
    if not pg['bounds'][0] <= value <= pg['bounds'][1]:
        return None, 'outside_bounds', f"outside bounds {pg['bounds']}: " + note
    if lo <= 1 <= hi:
        return None, 'not_significant', 'a fit keeps it as generated: ' + note
    if half > stability:
        return None, 'unstable', f'the fits spread by +-{half:.1%}, more than +-{stability:.0%}: ' + note
    return value, 'change', 'change ' + note


def unverified_changes(decisions, plan, gates):
    """The proportions a fit would change but could not verify: [dict(name, part, value, lo, hi, fits, verdict,
    reason, interaction)]. One whose fits' median moves it by min_change at least (the part's own gates, as decide)
    while its verdict is insufficient (nothing to fit without), unverified (only views of too few videos agree on
    it), unstable (the fits spread) or outside_bounds (the gates refuse it). It keeps its generated size; the number
    is what the images asked for."""
    parts = {p['name']: p for p in plan.get('parts', []) + plan.get('omitted_parts', [])}
    out = []
    for name, row in (decisions or {}).items():
        if row.get('verdict') not in ('insufficient', 'unverified', 'unstable', 'outside_bounds') or not row.get('fits'):
            continue
        part = parts.get(name.split('.')[0], {})
        pg = dict(gates, **part.get('gates', {}))
        value = float(np.median(row['fits']))
        if abs(value - 1) < (pg['interaction_min_change'] if part.get('interaction') else pg['min_change']):
            continue
        out.append(dict(name=name, part=name.split('.')[0], value=value, lo=float(min(row['fits'])),
                        hi=float(max(row['fits'])), fits=len(row['fits']), verdict=row['verdict'], reason=row.get('reason'),
                        by=row.get('by', 'video'), interaction=bool(part.get('interaction'))))
    return out


def fit(evidence, base, faces, plan, gates, options, held=(), log=print):
    """The scene fit over in-memory evidence (see the module docstring). Returns the problem at the decided state
    and the numbers: every proportion's decision, the decided proportions, the size per video and agreement per set."""
    o = options
    problem = Problem(evidence, base, faces, plan, o, held)
    log(dict(stage='start', slots=len(evidence.slots), frames=len(evidence.slot), pixels=problem.pixels, sections=problem.why,
             normal_maps=evidence.normals is not None, faces_compared=hasattr(problem.targets, 'face_px')))
    zero = torch.zeros_like(problem.theta)
    before, faces_before = problem.agreement(zero, torch.zeros(()))
    if o['frozen']:                     # a reviewed solution: its poses and size stay; what they show is measured
        log(dict(stage='frozen', note='poses and size as given; nothing fitted'))
        sources = sorted({s['source'] for s in evidence.slots})
        sizes = {v: dict(factor=1., sets=[1.] * sum(s['source'] == v for s in evidence.slots), disagrees=False,
                         no_consensus=False) for v in sources}
        return dict(problem=problem, decisions={}, final=zero, size=0., decided={}, sizes=sizes, disagree=[], misfaced=[],
                    no_consensus=False, size_fitted=False, resampled=None,
                    edges={}, group_search={}, before=before, after=before, generated_after=before,
                    faces=dict(start=faces_before, generated=faces_before, after=faces_before))
    edges = {}
    if o['edge_bias'] and evidence.rgb is not None:
        per_frame = problem.edge_offsets()
        per_video = {v: float(np.median(x)) for v, x in per_frame.items()}
        median = float(np.median(list(per_video.values()))) if per_video else 0.
        applied = median if abs(median) >= o['edge_min'] else 0.
        if applied:
            problem.correct_masks({v: applied for v in {s['source'] for s in evidence.slots}})
        edges = dict(per_video=per_video, median=median, applied=applied,
                     odd=sorted(v for v, x in per_video.items() if abs(x - median) > o['edge_odd']))
        log(dict(stage='edges', median=round(median, 3), applied=applied, odd=edges['odd'],
                 per_video={v: round(x, 2) for v, x in per_video.items()}))
    from .shared_pose import search
    group_search = search(problem, log)
    implied, per_video = problem.implied_sizes(), {}
    for s, f in enumerate(implied):
        if f is not None and problem.is_fit[s]:
            per_video.setdefault(evidence.slots[s]['source'], []).append(f)
    first = size_basis.start(per_video, gates['max_spread'])
    shared0, disagree, no_consensus, sizes = (first[k] for k in ('factor', 'disagree', 'no_consensus', 'sizes'))
    problem.excluded = np.array([s['source'] in disagree for s in evidence.slots])
    with torch.no_grad():
        problem.log_size.fill_(float(np.log(shared0)))

    def sized():
        """('size',) while a fitted set's contact gives the size a basis, else (): without one the size is the depth
        map's and stays (only the one-sided "no penetration" term and noise would move it)."""
        return ('size',) if any(f is not None and problem.is_fit[s] and not problem.excluded[s]
                                for s, f in enumerate(implied)) else ()
    log(dict(stage='sizes', start_factor=shared0, per_video={v: round(r['factor'], 3) for v, r in sizes.items()}, disagree=disagree,
             no_consensus=no_consensus, size_fitted=bool(sized())))
    fit_slots, held_out = problem.fit_slots(), problem.held_out()
    problem.run_adam(fit_slots, o['settle'], ('poses', *sized()), theta=zero, log=log, tag='settle')
    if held_out:
        problem.run_adam(held_out, o['settle'], ('poses',), theta=zero, log=log, tag='holdout', contact=o['holdout_contact'])
    (generated_after, faces_generated), start, size_start = problem.agreement(zero), problem.poses(), float(problem.log_size)
    wrong = (faces_generated > o['faces_wrong']) & ~problem.excluded    # NaN (no maps) compares False
    misfaced = [evidence.slots[s]['id'] for s in np.flatnonzero(wrong)]
    log(dict(stage='faces', misfaced={evidence.slots[s]['id']: round(float(faces_generated[s]), 3) for s in np.flatnonzero(wrong)},
             median=None if np.isnan(faces_generated).all() else round(float(np.nanmedian(faces_generated)), 3)))
    if misfaced:   # left out; the poses and the size settle again without them
        problem.excluded |= wrong
        fit_slots, held_out = problem.fit_slots(), problem.held_out()
        problem.run_adam(fit_slots, o['settle'], ('poses', *sized()), theta=zero, log=log, tag='settle without misfaced')
        start, size_start = problem.poses(), float(problem.log_size)
    sources = sorted({evidence.slots[s]['source'] for s in fit_slots})
    axes = [*problem.shape.others, problem.shape.axis]
    parts = {p['name']: p for p in plan['parts'] + plan.get('omitted_parts', [])}
    j, free = o['joint'], problem.free.clone()

    def joint(slots, mask, tag=''):
        """The proportions in `mask`, the size and the poses of `slots` fitted together from the settled state: the
        fitted log factors (zero outside the mask)."""
        problem.free = mask
        problem.set_state(start, theta=zero, size=size_start)
        problem.run_adam(slots, j['iterations'], ('poses', *sized(), 'shape'), log=log if tag else None, tag=tag)
        theta = (problem.theta * mask).detach().clone()
        problem.free = free
        return theta

    entries = [(int(i), int(k)) for i, k in zip(*np.nonzero(free.cpu().numpy() > 0))]
    decisions, final, resampled = {}, zero.clone(), None
    if entries:
        enough = len(sources) >= gates['min_sources']
        if enough:
            units, unit_of, by = sources, {s: evidence.slots[s]['source'] for s in fit_slots}, 'video'
        else:           # too few videos to leave one out: leave out views (the sides of the object the poses show)
            anchors = sorted({int(problem.anchor_np[s]) for s in fit_slots})
            seen = views(dict(zip(anchors, problem.view_directions()[anchors])), anchors, j['distinct_deg'])
            units, unit_of, by = sorted(set(seen.values())), {s: seen[int(problem.anchor_np[s])] for s in fit_slots}, 'view'
        resampled = dict(by=by, units=len(units), videos=len(sources), need_videos=gates['min_sources'])
        fits = [joint(fit_slots, free, 'joint')] + [
            joint([s for s in fit_slots if unit_of[s] in subset], free)
            for subset in subsets(units, j['resamples'], j['leave_out'], o['seed'])]
        for i, k in entries:
            name = f"{problem.shape.names[i]}.{'xyz'[axes[k]]}"
            values = [float(np.exp(float(t[i, k]))) for t in fits]
            value, verdict, reason = decide(values, parts.get(problem.shape.names[i], {}), gates, j['stability'], by)
            if not enough:
                if verdict == 'change':      # views of few videos agree: a measure of stability, not an independent check
                    value, verdict = None, 'unverified'
                    reason = 'the fits without a view agree, but views of so few videos share their masks, depth and ' \
                             'camera, so it is reported and not applied: ' + reason.replace('change ', '', 1)
                reason = (f"only {len(sources)} videos measure it (need {gates['min_sources']}), so views were left out "
                          f"instead ({len(units)} distinct): " + reason)
            decisions[name] = dict(entry=[i, k], fits=values, verdict=verdict, reason=reason, value=value, by=by,
                                   units=len(units))
            if value is not None:
                final[i, k] = float(np.log(value))
            log(dict(stage='decide', proportion=name, verdict=verdict, reason=reason))
    problem.set_state(start, theta=final, size=size_start)
    problem.run_adam(fit_slots, o['settle'], ('poses', *sized()), theta=final, log=log, tag='verify')
    if held_out:
        problem.run_adam(held_out, o['settle'], ('poses',), theta=final, log=log, tag='verify holdout',
                         contact=o['holdout_contact'])
    from .stability import settle
    settle(problem, final, log)
    after, faces_after = problem.agreement(final)
    return dict(problem=problem, decisions=decisions, final=final, size=float(problem.log_size),
                decided={name: row['value'] for name, row in decisions.items()}, sizes=sizes, disagree=disagree,
                no_consensus=no_consensus, size_fitted=bool(sized()), resampled=resampled,
                misfaced=misfaced, edges=edges, group_search=group_search, before=before, after=after, generated_after=generated_after,
                faces=dict(start=faces_before, generated=faces_generated, after=faces_after))


def run(asset_dir, poses_review, plan_path, scene, out, options=None, log=print):
    """Scene fit of an asset_fit task's reviewed sets (measure())."""
    from .poses import accepted
    sets, fits, pose_record = accepted(poses_review)
    return measure(asset_dir, sets, fits, pose_record['mesh'], dict(poses_review=str(Path(poses_review).resolve()),
                                                                    poses_review_sha256=sha(poses_review)),
                   plan_path, scene, out, options, log)


def contacts_record(slots, contacts, reports):
    """{set: its kind, support and lean names, how it is held, and its support_report} for the calibration record."""
    return {s['id']: dict(report, kind=s['kind'], support=c['names'][c['support']] if c['support'] is not None else None,
                          lean=c['names'][c['lean']] if c['lean'] is not None else None, mode=c['mode'])
            for s, c, report in zip(slots, contacts, reports)}


def measure(asset_dir, sets, fits, poses_mesh, provenance, plan_path, scene, out, options=None, log=print):
    """Scene fit of given sets and their poses (fits: sets.fit_sets' layout, one pose per set) with the mesh
    `poses_mesh`, recording `provenance` (where the sets and poses come from). Writes OUT/calibration.json (the
    asset_fit calibration fields colors and publish read, plus the decisions and sizes), mesh_centered.obj (the
    decided shape at the generated length), boards and review.template.json."""
    from . import calibrate, scene_fit_show, shared_pose, static_groups
    from .sets import mesh_of, observation_slices, tracks
    from .task import load, template
    from ..shape_patch import deform
    out = Path(out)
    if out.exists():
        raise ValueError(f'{out} exists; use a new folder')
    o, started = merged(options), time.time()
    task, plan = load(asset_dir), read(plan_path)
    grouping = read(o['static_groups']) if o['static_groups'] else static_groups.build(task)
    if grouping.get('schema') != 'asset-static-groups/v1':
        raise ValueError('expected checked asset-static-groups/v1')
    for source in task['sources']:
        inputs = grouping['inputs'][source['id']]
        for key in ('observations', 'timeline'):
            if source.get(key) and (not inputs.get(key) or inputs[key]['sha256'] != sha(source[key])):
                raise ValueError(f'{source["id"]}: static groups belong to other {key}')
        if inputs.get('supported') != source.get('supported'):
            raise ValueError('P1 support intervals changed since motion check')
    sets = static_groups.attach(sets, grouping)
    sets, fits = static_groups.independent_frames(task, sets, fits)
    out.mkdir(parents=True)
    group_boards = static_groups.motion_boards(task, grouping, out / 'static_groups')
    group_record = write(out / 'static_groups' / 'groups.json', dict(grouping, boards=group_boards))
    boxes, _ = scene_boxes(scene)
    for group in grouping['groups']:
        supports = group.get('surfaces') or []
        if len(supports) == 1 and any(b['name'] == supports[0] or b['name'].startswith(supports[0] + '/') for b in boxes):
            for s in sets:
                if s.get('pose_group') == group['id'] and s['kind'] == 'static':
                    o['supports'].setdefault(s['id'], supports[0])
    # A support flag survives on a moving sample, but it cannot make a static pose or a flush rest.
    for s in sets:
        if s.get('sample_kind') == 'static':
            o['roles'][s['id']] = 'unknown'
    calibrate.check_plan(plan)
    gates = dict(calibrate.GATES, **plan.get('gates', {}))
    generated = mesh_of(task['canonical_mesh'])
    if not np.array_equal(np.asarray(mesh_of(poses_mesh).faces), np.asarray(generated.faces)):
        raise ValueError('the poses belong to a mesh of another topology')   # any calibration of this task
    axis = plan.get('axis', 2)
    # Rods first, at full resolution, with their own gates: sections too thin for the masks.
    rods = [p for p in plan['parts'] if p['measure'] == 'rod']
    rod_parts, ops = {}, []
    if rods:
        fit_sets_ = [s for s in sets if s.get('role', 'fit') == 'fit']
        rod_parts, _ = calibrate.measure(dict(plan, parts=rods), tracks(task, fit_sets_, generated, fits,
                                                                        observation_slices(task, fit_sets_)), axis, gates)
        ops = [p['op'] for p in rod_parts.values() if p['op']]
    base = deform.apply(np.asarray(generated.vertices), ops)[0] if ops else np.asarray(generated.vertices, float)
    held = [(p['name'], 'xyz'[k]) for p in rods for k in range(3) if k != axis]
    evidence, size0 = Evidence.load(task, sets, fits, scene)
    result = fit(evidence, base, generated.faces, plan, gates, o, held, log)
    problem, decisions, decided, final, size_final = (result[k] for k in ('problem', 'decisions', 'decided', 'final', 'size'))
    sizes, disagree, before, after, generated_after = (result[k] for k in ('sizes', 'disagree', 'before', 'after', 'generated_after'))
    from .stability import boards as stability_boards
    support_boards = stability_boards(problem, final, out / 'support_stability')
    contacts = contacts_record(evidence.slots, problem.contacts, problem.support_report())
    # Export: the decided shape at the generated length; each video's scale carries the shared size.
    vertices = problem.shape.numpy(problem.full(final).cpu().numpy())
    out.mkdir(parents=True, exist_ok=True)
    mesh_path = deform.save_like(task['canonical_mesh'], out / 'mesh_centered.obj', vertices)
    shared = size0 * float(np.exp(size_final))
    with torch.no_grad():
        R, t = (x.cpu().numpy() for x in problem.pose_camera())
    scales, poses = {}, {}
    for s, slot in enumerate(evidence.slots):
        scales[slot['source']] = shared / slot['registration_scale']
        camera = np.eye(4); camera[:3, :3], camera[:3, 3] = R[s], t[s]
        poses.setdefault(slot['source'], {})[slot['id']] = camera   # in the camera of the set's first frame
    faces = result['faces']
    wrong = lambda x: None if np.isnan(x) else float(x)
    agreement = {s['id']: dict(start=dict(iou=float(before[j]), faces_wrong=wrong(faces['start'][j])),
                               generated=dict(iou=float(generated_after[j]), faces_wrong=wrong(faces['generated'][j])),
                               calibrated=dict(iou=float(after[j]), faces_wrong=wrong(faces['after'][j])), role=s['role'])
                 for j, s in enumerate(evidence.slots)}
    fits_out = {v: dict(poses=poses[v], scale=scales[v]) for v in poses}
    boards = scene_fit_show.boards(out, task, sets, plan, generated, trimesh.Trimesh(vertices, generated.faces, process=False),
                                   fits_out, observation_slices(task, sets), decisions, sizes, disagree, agreement)
    pose_audit = shared_pose.audit(task, sets, grouping, problem, result['group_search'], vertices, out)
    boards += group_boards + pose_audit['boards'] + support_boards
    from .correct import SETTINGS as CORRECT
    from .stability import _outlines
    fitted = {slot['id'] for j, slot in enumerate(evidence.slots) if problem.is_fit[j] and not problem.excluded[j]}
    resting = [j for j, slot in enumerate(evidence.slots) if slot['id'] in fitted and contacts[slot['id']].get('support')]
    outlines = {evidence.slots[j]['id']: (None if not np.isfinite(share) else share) for j in resting
                for share in [max(_outlines(problem, final, [j]))]}      # the same misfit the audit measures
    size = dict(start=size0, shared=shared, per_video=sizes, disagree=disagree, no_consensus=bool(result['no_consensus']),
                fitted=bool(result['size_fitted']))
    basis = size_basis.build(contacts, fitted, o['roles'], CORRECT, dict(size, given=bool(o['frozen'])),
                             {k: v['calibrated']['iou'] for k, v in agreement.items()}, outlines,
                             {slot['id']: slot['source'] for slot in evidence.slots})
    log(dict(stage='size basis', verdict=basis['verdict'], source=basis['source'], reason=basis['reason']))
    record = write(out / 'calibration.json', dict(
        schema='asset-fit-scene-fit/v1', task=str(Path(asset_dir).resolve() / 'task.json'), scene=str(Path(scene).resolve()),
        **provenance, plan=str(Path(plan_path).resolve()), plan_content=plan, gates=gates, options=o,
        sets=sets, static_groups=dict(path=group_record, sha256=sha(group_record)), static_pose_audit=pose_audit,
        canonical_mesh=task['canonical_mesh'], canonical_sha256=sha(task['canonical_mesh']), poses_mesh=poses_mesh,
        mesh=mesh_path, mesh_sha256=sha(mesh_path), ops=ops,
        ops_from_generated=ops + [dict(op='part_shape', plan=str(Path(plan_path).resolve()),
                                       theta=problem.full(final).cpu().numpy().tolist())],
        rods=rod_parts, part_pixels=problem.pixels, sections=problem.why, normal_maps=evidence.normals is not None,
        faces_compared=hasattr(problem.targets, 'face_px'),
        misfaced=result['misfaced'],
        decisions=decisions, decided=decided,
        mask_edges=result['edges'], size=size, size_basis=basis, resampled=result['resampled'],
        vertex_ids=vertex_ids.bind(mesh_path, o['bearing'], o['exclude'], len(vertices)),
        registration_scale=dict(median=shared, spread=0., note='one shared size in the scene (scene-fit)',
                                per_source={v: shared for v in scales}),
        scales=scales, reference=task['reference'], poses={v: {k: p.tolist() for k, p in d.items()} for v, d in poses.items()},
        set_agreement=agreement, contacts=contacts,
        extents_generated=np.ptp(generated.vertices, 0).tolist(), extents_after=np.ptp(vertices, 0).tolist(),
        boards=boards, seconds=round(time.time() - started, 1)))
    write(out / 'review.template.json', template(
        record, schema='asset-fit-review/v1',
        parts={p['name']: dict(agree=None, note='') for p in plan['parts']}, poses_ok=None, decision='accept | reject',
        note='', notes='For every part say whether decisions.jpg and the boards agree with its decision (agree true/false, '
                       'note required for interaction parts). poses_ok: the fitted outlines sit on the object in every set.'))
    return dict(calibration=record, boards=boards, decided=decided, size=dict(shared=shared, disagree=disagree),
                size_basis=dict(verdict=basis['verdict'], source=basis['source'], reason=basis['reason']),
                misfaced=result['misfaced'])
