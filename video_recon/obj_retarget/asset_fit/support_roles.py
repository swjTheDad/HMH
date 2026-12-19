"""What the object stands on, from a reviewed calibration request (asset-calibration-request/v1; docs/ASSET_FIT.md,
Calibration): the load-bearing region of the asset, the parts that never bear (an appendage: a cord, a strap end), and
how each still segment is held up.

A still object rests on the part made to bear it (a lamp's base, a table's feet, a box's face it lies on), not on
whatever point of its mesh happens to be lowest: a cord lying beside the base reaches as low, and an image pose that
puts the lamp on its side then stands it on the cord's end. The request names, in the asset's canonical mesh
coordinates, the bearing region and the excluded parts; the same region then makes the rest's starting orientations
(orientations: its outward normal against the scene's up, every turn about it), its contact with the support and
the size it implies (scene_fit), so no other point decides them.

Request fields:
  schema            asset-calibration-request/v1
  asset_mesh        the canonical mesh the regions refer to (the asset's object/mesh_centered.obj), with its
                    asset_mesh_sha256: the fit's own canonical mesh must be the same shape, vertex for vertex
  bearing           the load-bearing region: {"box": [[x0, y0, z0], [x1, y1, z1]]} or {"vertices": [i, ...]}
  exclude           parts that never bear, the same forms (optional)
  rests             [{video, frames: [a, b], mode, support, lean, why}]: how the still segments overlapping those frames are held:
                    rest (stands on its bearing region), lean (rests and leans on another surface), held (a hand keeps
                    it still), suspended (hangs), unknown; a still segment no entry names rests. support: the scene
                    surface it stands on as the source shows it (optional; else the nearest below its bearing region);
                    lean: for a lean, the surface it leans on (optional; else the nearest any part of it reaches).
                    An entry (rest or lean) over frames in which the survey found no still set adds a contact frame
                    there (correct.contact_frames): the sharpest frame of the range with the object whole in the
                    image. So a size without a basis gets one from frames the review saw the object stand on a
                    surface in, a hand on it or not
  why, evidence     what the source shows (images bound by sha256), for the review
"""
import json
from pathlib import Path

import numpy as np

SCHEMA = 'asset-calibration-request/v1'
MODES = ('rest', 'lean', 'held', 'suspended', 'unknown')


def region(spec, vertices):
    """Vertex ids of a region spec: a box (canonical coordinates) or explicit vertex ids."""
    vertices = np.asarray(vertices, float)
    if not isinstance(spec, dict):
        raise ValueError('a region is {"box": [[x0, y0, z0], [x1, y1, z1]]} or {"vertices": [...]}')
    if 'box' in spec:
        lo, hi = (np.asarray(c, float) for c in spec['box'])
        if lo.shape != (3,) or hi.shape != (3,) or not np.all(lo <= hi):
            raise ValueError('a region box is [[x0, y0, z0], [x1, y1, z1]] with x0 <= x1, y0 <= y1, z0 <= z1')
        return np.flatnonzero(np.all((vertices >= lo) & (vertices <= hi), axis=1))
    if 'vertices' in spec:
        ids = np.asarray(spec['vertices'], int)
        if ids.size and (ids.min() < 0 or ids.max() >= len(vertices)):
            raise ValueError('region vertex ids out of range')
        return np.unique(ids)
    raise ValueError('a region is {"box": ...} or {"vertices": ...}')


def load(path, vertices, mesh_sha=None, source=None):
    """The request, checked, with `bearing` resolved to vertex ids (the bearing region minus the excluded parts). The
    mesh it names must be this one: the same file (mesh_sha), or the same vertices (a re-export of it); or a source
    mesh this canonical mesh came from (a shape-edit base or the un-centered input mesh recorded at init, same vertex
    count and order): its regions are then read where the review drew them, on that source, and the same vertices bear
    on this mesh."""
    from ..object_refinement.storage import sha
    value = json.loads(Path(path).read_text())
    if value.get('schema') != SCHEMA:
        raise ValueError(f'{path}: schema is {SCHEMA}')
    coords = np.asarray(vertices, float)
    if value.get('asset_mesh'):
        import trimesh
        named = Path(value['asset_mesh'])
        if not named.is_file() or (value.get('asset_mesh_sha256') and sha(named) != value['asset_mesh_sha256']):
            raise ValueError('the calibration request\'s asset_mesh is missing or changed since the request')
        theirs = np.asarray(trimesh.load(named, force='mesh', process=False).vertices)
        mine = np.asarray(vertices, float)
        same = theirs.shape == mine.shape and np.allclose(theirs, mine, atol=1e-6 * float(np.ptp(mine, 0).max()))
        sources = [source] if isinstance(source, dict) else list(source or ())
        source_shas = {s.get('sha256') for s in sources if isinstance(s, dict) and s.get('sha256')}
        base = bool(source_shas) and theirs.shape == mine.shape and sha(named) in source_shas
        if not same and not base:
            raise ValueError('the calibration request was made on another mesh than this fit\'s (asset_mesh)')
        if base and not same:
            coords = theirs                         # the regions as drawn on the source; the ids hold on this mesh
    elif value.get('asset_mesh_sha256') and mesh_sha and value['asset_mesh_sha256'] != mesh_sha:
        raise ValueError('the calibration request was made on another mesh (asset_mesh_sha256)')
    rests_list = value.get('rests') or []
    for r in rests_list:
        if r.get('mode') not in MODES or not isinstance(r.get('frames'), list) or len(r['frames']) != 2:
            raise ValueError(f'rests: each {{video, frames: [a, b], mode}} with mode one of {MODES}')
    all_unsupported = bool(rests_list) and all(r.get('mode') in ('suspended', 'held') for r in rests_list)
    excluded = region(value['exclude'], coords) if value.get('exclude') else np.zeros(0, int)
    if value.get('bearing') is None and all_unsupported:
        bearing = np.zeros(0, int)
    else:
        bearing = region(value.get('bearing'), coords)
        bearing = np.setdiff1d(bearing, excluded)
        if len(bearing) < 3:
            raise ValueError('the bearing region holds fewer than 3 vertices (outside the excluded parts)')
    return dict(value, bearing_ids=bearing.tolist(), exclude_ids=excluded.tolist())


def entry_of(request, s):
    """The first rests entry of a still set's video overlapping its frames (None: none names it)."""
    for r in (request or {}).get('rests') or []:
        a, b = r['frames']
        if r.get('video') in (None, s['source']) and any(a <= f <= b for f in s['frames']):
            return r
    return None


def mode_of(request, s):
    """How a still set is held: its rests entry's mode; rest by default."""
    return (entry_of(request, s) or {}).get('mode', 'rest')


def support_of(request, s):
    """The scene surface its rests entry says it stands on (None: the nearest below it)."""
    return (entry_of(request, s) or {}).get('support')


def lean_of(request, s):
    """The scene surface its rests entry says it leans on (None: the nearest any part of it reaches)."""
    return (entry_of(request, s) or {}).get('lean')


def outward(vertices, faces, ids):
    """The bearing region's outward unit normal: the area-weighted normal of the faces wholly in it, else the direction
    from the mesh's box centre to the region's centroid."""
    vertices, faces = np.asarray(vertices, float), np.asarray(faces, int)
    inside = np.isin(faces, ids).all(1)
    if inside.any():
        tri = vertices[faces[inside]]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]).sum(0)        # area-weighted (twice the area)
        if np.linalg.norm(n) > 1e-12:
            return n / np.linalg.norm(n)
    d = vertices[ids].mean(0) - (vertices.min(0) + vertices.max(0)) / 2
    return d / max(np.linalg.norm(d), 1e-12)


def orientations(normal, up, yaws_deg):
    """Object-to-camera rotations that turn the bearing region's outward normal against `up` (the scene's up in the
    camera), each turned about `up` by one of yaws_deg."""
    from scipy.spatial.transform import Rotation
    n, u = np.asarray(normal, float), np.asarray(up, float)
    n, u = n / np.linalg.norm(n), u / np.linalg.norm(u)
    down = -u
    axis, cos = np.cross(n, down), float(n @ down)
    if np.linalg.norm(axis) < 1e-9:              # already down, or straight up: a half turn about an axis across it
        across = np.cross(n, np.eye(3)[int(np.argmin(np.abs(n)))])
        base = Rotation.identity() if cos > 0 else Rotation.from_rotvec(np.pi * across / np.linalg.norm(across))
    else:
        base = Rotation.from_rotvec(axis / np.linalg.norm(axis) * np.arctan2(np.linalg.norm(axis), cos))
    return [(Rotation.from_rotvec(np.radians(y) * u) * base).as_matrix() for y in yaws_deg]


def lean_direction(eye, ray, point, box):
    """World direction from a posed object (`point` on camera `ray` from `eye`) into `box` (`centre`, `R`, `half`).
    When the camera ray through the object enters `box` from outside, uses that entry face's inward normal (independent
    of noisy depth); otherwise points from `point` to the nearest point on `box` (or into the camera-facing side)."""
    o_loc = (np.asarray(eye, float) - box['centre']) @ box['R']
    d_raw = np.asarray(ray, float)
    d_loc = (d_raw / max(np.linalg.norm(d_raw), 1e-12)) @ box['R']
    p_loc = (np.asarray(point, float) - box['centre']) @ box['R']
    half = np.asarray(box['half'], float)
    t0, t1 = np.full(3, -np.inf), np.full(3, np.inf)
    for a in range(3):
        if abs(d_loc[a]) < 1e-12:
            if abs(o_loc[a]) > half[a]:
                t0[a], t1[a] = np.inf, -np.inf
        else:
            lo, hi = (-half[a] - o_loc[a]) / d_loc[a], (half[a] - o_loc[a]) / d_loc[a]
            t0[a], t1[a] = (lo, hi) if lo <= hi else (hi, lo)
    t_enter, t_exit = float(t0.max()), float(t1.min())
    if t_enter <= t_exit and t_enter > 1e-6:
        hit = int(np.argmax(t0))
        return float(np.sign(d_loc[hit])) * box['R'][:, hit]
    q_loc = np.clip(p_loc, -half, half)
    if np.allclose(q_loc, p_loc, atol=1e-9):
        near = int(np.argmax(np.abs(o_loc) / np.maximum(half, 1e-6)))
        sign = -float(np.sign(o_loc[near])) if abs(o_loc[near]) > 1e-9 else float(np.sign(d_loc[near]) or 1.)
        return sign * box['R'][:, near]
    return box['centre'] + box['R'] @ q_loc - np.asarray(point, float)


def lean_orientations(normal, up, lean_into=None, tilts_deg=(15., 30., 45.), yaws_deg=range(0, 360, 30)):
    """[(rotation, tag)] for a reviewed `lean`: starts from `bearing` pointing downward (`-up`) and tilts the upper end
    (`+up`) toward `lean_into` (with a +-35 deg horizontal azimuth fan, or all 8 horizontal azimuths when no direction
    is known), so the bearing end never starts upside-down and each tilt bracket survives `fit.starts_of`."""
    from scipy.spatial.transform import Rotation
    u = np.asarray(up, float)
    u = u / np.linalg.norm(u)
    bases = orientations(normal, u, yaws_deg)
    d = None if lean_into is None else np.asarray(lean_into, float) - float(np.asarray(lean_into, float) @ u) * u
    if d is not None and np.linalg.norm(d) > 1e-6:
        d = d / np.linalg.norm(d)
        dirs = [Rotation.from_rotvec(np.radians(az) * u).as_matrix() @ d for az in (-35., 0., 35.)]
    else:
        across = np.cross(u, np.eye(3)[int(np.argmin(np.abs(u)))])
        across = across / np.linalg.norm(across)
        dirs = [Rotation.from_rotvec(np.radians(az) * u).as_matrix() @ across for az in range(0, 360, 45)]
    out = []
    for tilt in tilts_deg:
        tag = f'lean_{int(round(tilt))}'
        for direction in dirs:
            axis = np.cross(u, direction)
            R_tilt = Rotation.from_rotvec(np.radians(tilt) * axis / max(np.linalg.norm(axis), 1e-12)).as_matrix()
            for base in bases:
                out.append((R_tilt @ base, tag))
    return out
