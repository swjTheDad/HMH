"""Surface normals the video shows, and how well a posed mesh agrees with them.

A box-like object's outline hardly changes when it turns one face away and another towards the camera, or shows
its other end: the outline fits while the visible faces are wrong, and every section measured from such a pose is
wrong too. The surface inside the outline tells the faces apart. Monocular normal maps (MoGe, per frame, in the
camera frame: x right, y down, z forward, facing the camera) give it for any object. They blur across edges and
are rough on small details, but a face turned the wrong way is tens of degrees off over its whole area: a pixel
counts as wrong only beyond `TOLERANCE_DEG`, so the maps tell faces apart without pulling a fitted pose by their
own small errors.

The agreement of a posed mesh: its rendered normals against the map on the object pixels inside the mask, away
from its boundary (where the map mixes object and background) and from people (hands hide the object), on the
parts of the mask wide enough for the map to resolve their surface: a pole a few pixels wide takes the normal of
the wall behind it, so thin parts are not compared (an object that is thin everywhere is fitted on outlines). A pixel
the mesh leaves uncovered counts as wrong too: the mesh does not show the face the video shows there (otherwise a
pose that covers a sliver of the object would agree best).
"""
import json
from pathlib import Path

import cv2
import numpy as np

TOLERANCE_DEG = 35.     # a rendered normal further than this from the map's is on a wrong face
WRONG_POSE = .25        # a pose with more of its object pixels on a wrong face shows other faces than the video
BAND_PX = 2             # mask boundary pixels left out (observation resolution)
WIDE_PX = 8             # only parts of the mask that hold a disk of this radius (observation resolution): the
                        # map resolves a surface about 34 of its pixels across; a part 12 px tall it does not
MIN_PIXELS = 30


def index_of(source):
    """The MoGe index (schema moge3-index/v1) of an asset_fit task source: its `normals` field, else the index its
    observations were prepared from (request.json next to them), else None."""
    if source.get('normals'):
        return source['normals']
    request = Path(source['observations']).parent / 'request.json'
    if request.is_file():
        index = json.loads(request.read_text()).get('episode', {}).get('imports', {}).get('moge3', {}).get('index')
        if index and Path(index).is_file():
            return index
    return None


def load(index, frame_ids, size):
    """(n, h, w, 3) float16 unit normals at the observation size (w, h) for these video frames; zero where the map
    has none (and for frames it lacks)."""
    paths = {int(r['frame']): r['path'] for r in json.loads(Path(index).read_text())['frames']}
    w, h = size
    out = np.zeros((len(frame_ids), h, w, 3), np.float16)
    for j, f in enumerate(frame_ids):
        if int(f) not in paths:
            continue
        with np.load(paths[int(f)], allow_pickle=False) as z:
            n = z['normal'] * (z['mask'][..., None] if 'mask' in z.files else 1)
        if n.shape[1] * h != n.shape[0] * w:
            raise ValueError(f'{paths[int(f)]}: the normal map is not the shape of the observations')
        n = cv2.resize(n.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
        norm = np.linalg.norm(n, axis=-1, keepdims=True)
        out[j] = np.where(norm > .5, n / np.maximum(norm, 1e-6), 0)
    return out


def region(mask, people=None, band=BAND_PX, wide=WIDE_PX):
    """Object pixels whose normals are compared: on the parts of the mask that hold a disk of radius `wide`,
    inside them by `band`, away from people."""
    kernel = np.ones((2 * band + 1, 2 * band + 1), np.uint8)
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * wide + 1, 2 * wide + 1))
    inner = cv2.erode(cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, disk), kernel) > 0
    if people is not None:
        inner &= ~(cv2.dilate(people.astype(np.uint8), kernel) > 0)
    return inner


def samples(mask, people, observed, count, rng):
    """Up to `count` compared object pixels ((m, 2) x, y) and the map's normals there ((m, 3) float32)."""
    ys, xs = np.nonzero(region(mask, people) & (np.abs(observed).sum(-1) > 0))
    pick = rng.permutation(len(xs))[:count]
    return np.c_[xs[pick], ys[pick]], observed[ys[pick], xs[pick]].astype(np.float32)


def agreement(rendered, observed, where, tolerance=TOLERANCE_DEG):
    """dict(wrong: share of the compared pixels (on `where` with a map normal) the mesh leaves uncovered or covers
    further than `tolerance` from the map, angle_deg: median angle on the covered ones, pixels: compared pixels) of
    rendered (h, w, 3, zero off the object) against observed normals; None with too few pixels."""
    seen = where & (np.abs(observed).sum(-1) > 0)
    if seen.sum() < MIN_PIXELS:
        return None
    covered = seen & (np.abs(rendered).sum(-1) > 0)
    angle = np.degrees(np.arccos(np.clip((rendered[covered] * observed[covered].astype(np.float32)).sum(-1), -1, 1)))
    return dict(wrong=float(((angle > tolerance).sum() + (seen & ~covered).sum()) / seen.sum()),
                angle_deg=float(np.median(angle)) if len(angle) else None, pixels=int(seen.sum()))


def directions(vectors, k, weights=None, merge_deg=25., min_share=.08, iterations=12):
    """[(unit direction, share)] of the main directions among unit vectors, largest first: k-means on the sphere
    from farthest points, directions closer than merge_deg merged, those under min_share of the weight dropped."""
    v = np.asarray(vectors, float)
    w = np.ones(len(v)) if weights is None else np.asarray(weights, float)
    centres = [v[int(np.argmax(w))]]
    while len(centres) < min(k, len(v)):
        centres.append(v[int(np.argmin(np.max(v @ np.array(centres).T, 1)))])
    centres = np.array(centres)
    for _ in range(iterations):
        label = np.argmax(v @ centres.T, 1)
        sums = np.array([(v[label == j] * w[label == j, None]).sum(0) for j in range(len(centres))])
        keep = np.linalg.norm(sums, axis=1) > 1e-9
        centres = sums[keep] / np.linalg.norm(sums[keep], axis=1, keepdims=True)
    label = np.argmax(v @ centres.T, 1)
    rows = sorted(((c, float(w[label == j].sum() / w.sum())) for j, c in enumerate(centres)), key=lambda r: -r[1])
    merged = []
    for c, share in rows:
        near = next((m for m in merged if m[0] @ c > np.cos(np.radians(merge_deg))), None)
        if near is None:
            merged.append([c, share])
        else:
            near[1] += share
    return [(c, share) for c, share in merged if share >= min_share]


def turning(pairs):
    """The rotation that best turns the first vector of each (from, to) pair onto the second (Kabsch)."""
    a = np.array([p[0] for p in pairs], float)
    b = np.array([p[1] for p in pairs], float)
    u, _, vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    return vt.T @ np.diag([1., 1., d]) @ u.T


def orientations(vertices, faces, observed, where, spins=12, match_deg=20.):
    """Rotations (canonical -> camera) that turn the mesh's main face directions onto the main directions of the
    normal map on the object, i.e. that show the faces the video shows: two directions of the map against every
    pair of the mesh's at about the same angle (both orders, either sign), or with one direction in view, every
    mesh direction onto it at `spins` turns about it. [] without enough map normals."""
    seen = observed[where & (np.abs(observed).sum(-1) > 0)].astype(float)
    if len(seen) < MIN_PIXELS:
        return []
    seen /= np.linalg.norm(seen, axis=1, keepdims=True)
    shown = [c for c, _ in directions(seen, 3)]
    import trimesh
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    own = [c for c, _ in directions(mesh.face_normals, 6, mesh.area_faces, min_share=.03)]
    out = []
    if len(shown) >= 2:
        for a, b in [(0, 1), (0, 2), (1, 2)][:1 if len(shown) == 2 else 3]:
            angle = np.arccos(np.clip(shown[a] @ shown[b], -1, 1))
            for i, m in enumerate(own):
                for j, n in enumerate(own):
                    if i != j and abs(np.arccos(np.clip(m @ n, -1, 1)) - angle) < np.radians(match_deg):
                        out.append(turning([(m, shown[a]), (n, shown[b]), (np.cross(m, n), np.cross(shown[a], shown[b]))]))
    else:
        o = shown[0]
        for m in own:
            base = turning([(m, o), (np.cross(m, [1., 0, 0]) if abs(m[0]) < .9 else np.cross(m, [0., 1, 0]),
                                     np.cross(o, [1., 0, 0]) if abs(o[0]) < .9 else np.cross(o, [0., 1, 0]))])
            for spin in np.radians(np.arange(spins) * 360. / spins):
                c, s = np.cos(spin), np.sin(spin)
                K = np.array([[0, -o[2], o[1]], [o[2], 0, -o[0]], [-o[1], o[0], 0]])
                out.append((np.eye(3) + s * K + (1 - c) * K @ K) @ base)
    return out


def colour(normals):
    """BGR picture of normals (x right: red, y down: green, z away: blue, each as 0.5 + n / 2); black where none."""
    n = np.asarray(normals, np.float32)
    rgb = ((n * .5 + .5) * 255).clip(0, 255).astype(np.uint8)
    rgb[np.abs(n).sum(-1) == 0] = 0
    return rgb[..., ::-1].copy()
