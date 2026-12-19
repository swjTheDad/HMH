"""Surface identity: which face of a near-symmetric object is which, kept with the session and checked in the video.

A box turned half round about its long axis draws the same outline and depth profile, so the outline, depth, held and
branch checks all pass a trajectory that turns the box the wrong way: a face ends on the side opposite to where the
video shows it, and every grip on it lands on the wrong face. What tells the alike poses
apart is the object's own print: a label, a logo, letters, tape, a seam. ROOT/surface_identity.json (patches beside it in
ROOT/surface_identity/) keeps the mesh's symmetries (audit.symmetries) and its features: each a region of the print, its
support on the mesh (corner points in the mesh's own units and the face's normal), the source-video patch it was
registered from, and how far that registration is trusted (provisional; verified once another frame shows it where the
registering run puts it).

- propose: patches whose colour stands apart from the object's, in the frames that show the object clearest, grouped
  across frames by their look; a board numbers them for the agent, who registers the ones that are print. Line art (a
  drawn logo, letters) is strokes: with options "close" (observation pixels) strokes that near are one patch, its
  colour the strokes' own, not the board's between them (thin strokes of a drawn logo differ from the board in colour
  but are each too small alone).
- register: a feature from one frame (a proposal numbered at that frame, or four corners in source pixels), cast onto the mesh at a run's pose
  there. The first feature fixes which alike pose is which: any clear frame serves, it is a convention. A later feature
  only at a frame where a feature already registered is seen where the run puts it (observations.agrees), or within
  REACH frames of one with the run turning less than REACH_DEG between them, so a pose that turned the object the wrong
  way cannot carry a new feature onto the wrong face (a second print may show plainly only a few frames after the
  first turned out of view).
"""
import json
from pathlib import Path

import cv2
import numpy as np
import trimesh

PROPOSE = dict(delta_e=22., min_area=60, frames=24, group_delta_e=14., erode=3, person_pad=8, margin=.5, close=0)
REACH, REACH_DEG = 4, 30.


def source_frames(root, frames=None):
    """The source video's frames (original pixels, BGR) and the factor from observation pixels to them."""
    from .session import inputs
    from ..video_frames import read_frames
    _, p = inputs(root)
    with np.load(p['observations'], allow_pickle=False) as obs:
        n, width = len(obs['K']), obs['masks'].shape[2]
    frames = list(range(n)) if frames is None else list(frames)
    images = read_frames(p['video'], frames)
    return images, images[frames[0]].shape[1] / width


def object_region(mask, people, k, erode, person_pad):
    """The object's pixels clear of the person, at the source frame's size (k times the observation's)."""
    kernel = lambda r: np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    inner = cv2.erode((mask > 0).astype(np.uint8), kernel(erode)) & ~cv2.dilate((people > 0).astype(np.uint8), kernel(person_pad))
    return cv2.resize(inner, None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST) > 0


def print_pixels(lab, region, delta_e):
    """The region's pixels whose colour (CIELAB) stands over delta_e apart from the region's median."""
    return region & (np.linalg.norm(lab - np.median(lab[region], 0), axis=-1) > delta_e)


def joined(pixels, close, region):
    """Pixels with the gaps between them up to `close` pixels filled (inside the region): one patch per stroke group."""
    if not close:
        return pixels
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * close + 1,) * 2)
    return (cv2.morphologyEx(pixels.astype(np.uint8), cv2.MORPH_CLOSE, kernel) > 0) & region


def distinct_patches(image, region, delta_e, min_area, close=0):
    """Connected patches of the region whose colour (CIELAB) stands over delta_e apart from the region's median, strokes
    up to `close` pixels apart joined: [{corners (4, 2), centre, area, lab (the print's own pixels)}]."""
    if region.sum() < min_area:
        return []
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(float)
    shown = print_pixels(lab, region, delta_e)
    n, label, stats, centres = cv2.connectedComponentsWithStats(joined(shown, close, region).astype(np.uint8))
    out = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            continue
        points = np.stack(np.nonzero(label == i)[::-1], 1).astype(np.float32)
        out.append(dict(corners=cv2.boxPoints(cv2.minAreaRect(points)), centre=centres[i], area=int(stats[i, cv2.CC_STAT_AREA]),
                        lab=lab[(label == i) & shown].mean(0)))
    return out


def clear_frames(obs, count):
    """The frames that show the object clearest: most of its mask clear of the person, largest, sharpest (variance of
    the Laplacian over its pixels); spread over the clip."""
    rows = []
    for f in range(len(obs['masks'])):
        mask = obs['masks'][f] > 0
        if mask.sum() < 50:
            continue
        clear = 1 - (mask & (obs['people'][f] > 0)).sum() / mask.sum()
        gray = cv2.cvtColor(obs['rgb'][f], cv2.COLOR_RGB2GRAY)
        sharp = cv2.Laplacian(gray, cv2.CV_64F)[mask].var()
        rows.append((f, clear * np.sqrt(mask.sum()) * np.log1p(sharp)))
    rows.sort(key=lambda r: -r[1])
    chosen = []
    for f, _ in rows:                                                     # spread: none within 3 frames of another
        if all(abs(f - g) > 3 for g in chosen):
            chosen.append(f)
        if len(chosen) == count:
            break
    return sorted(chosen)


def propose(root, request=None):
    """Patches of print to register, grouped across the clearest frames (or at the request's "frame") by colour:
    [{id, frames, frame (the best), corners there (source pixels), instances {frame: corners}, area, colour}] and a
    board numbering them (ROOT/surface_identity/proposals.jpg)."""
    from .session import inputs
    r = dict(request or {}); o = dict(PROPOSE, **(r.get('options') or {}))
    root = Path(root).resolve(); _, p = inputs(root)
    with np.load(p['observations'], allow_pickle=False) as raw:
        obs = {k: raw[k] for k in ('rgb', 'masks', 'people')}
    frames = [int(r['frame'])] if 'frame' in r else clear_frames(obs, o['frames'])
    images, k = source_frames(root, frames)
    seen = []
    for f in frames:
        region = object_region(obs['masks'][f], obs['people'][f], k, o['erode'], o['person_pad'])
        seen += [dict(c, frame=f, sharp=float(cv2.Laplacian(cv2.cvtColor(images[f], cv2.COLOR_BGR2GRAY), cv2.CV_64F)[region].var()))
                 for c in distinct_patches(images[f], region, o['delta_e'], o['min_area'] * k * k, int(round(o['close'] * k)))]
    groups = []                                    # by the group's mean colour: one dark or bright sample does not split
    for c in sorted(seen, key=lambda c: -c['area']):  # a label, and colours do not chain from dark to light
        g = min(groups, key=lambda g: np.linalg.norm(np.mean([m['lab'] for m in g], 0) - c['lab']), default=None)
        if g is not None and np.linalg.norm(np.mean([m['lab'] for m in g], 0) - c['lab']) < o['group_delta_e']:
            g.append(c)
        else:
            groups.append([c])
    proposals = []
    for i, g in enumerate(sorted(groups, key=lambda g: -len({c['frame'] for c in g}) * max(c['area'] for c in g))):
        best = max(g, key=lambda c: c['area'] * np.log1p(c['sharp']))
        instances = {}
        for c in sorted(g, key=lambda c: -c['area']):
            instances.setdefault(int(c['frame']), np.round(c['corners'], 1).tolist())
        proposals.append(dict(id=i, frames=sorted(instances), frame=int(best['frame']), corners=np.round(best['corners'], 1).tolist(),
                              instances=instances, area=best['area'], lab=np.round(best['lab'], 1).tolist()))
    folder = root / 'surface_identity'; folder.mkdir(exist_ok=True)
    cells = []
    for q in proposals[:12]:
        image = images[q['frame']].copy(); corners = np.asarray(q['corners'])
        cv2.polylines(image, [corners.round().astype(np.int32)], True, (0, 0, 255), 2, cv2.LINE_AA)
        c, span = corners.mean(0), max(np.ptp(corners, 0).max() * 4, 120)
        x0, y0 = (c - span / 2).astype(int).clip(0); crop = image[y0:int(c[1] + span / 2), x0:int(c[0] + span / 2)]
        crop = cv2.resize(crop, (240, int(240 * crop.shape[0] / max(crop.shape[1], 1))))[:240]
        crop = cv2.copyMakeBorder(crop, 26, 240 - crop.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(30, 30, 30))
        cv2.putText(crop, f"#{q['id']} f{q['frame']} seen in {len(q['frames'])} frames", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1, cv2.LINE_AA)
        cells.append(crop)
    board = folder / 'proposals.jpg'
    if cells:
        cv2.imwrite(str(board), np.concatenate(cells, 1), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return dict(proposals=proposals, board=str(board), frames=frames)


def cast(vertices, faces, pose, K, pixels):
    """Object-frame points under pixels at a camera-from-object pose (the first surface each ray meets) and the
    normals of the faces they lie on; NaN where a ray meets nothing."""
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    R, t = pose[:3, :3], pose[:3, 3]
    directions = np.c_[pixels, np.ones(len(pixels))] @ np.linalg.inv(K).T @ R
    hits, ray, tri = trimesh.ray.ray_triangle.RayMeshIntersector(mesh).intersects_location(
        np.repeat((-R.T @ t)[None], len(pixels), 0), directions, multiple_hits=False)
    points, normals = np.full((len(pixels), 3), np.nan), np.full((len(pixels), 3), np.nan)
    if len(ray):
        points[ray], normals[ray] = hits, mesh.face_normals[tri]
    return points, normals


def path(root):
    return Path(root) / 'surface_identity.json'


def read_identity(root):
    """The session's identity record, or a new one with the mesh's symmetries."""
    from .audit import alike_turns
    from .session import inputs
    if path(root).is_file():
        return json.loads(path(root).read_text())
    _, p = inputs(root)
    mesh = trimesh.load(p['mesh'], force='mesh', process=False)
    turns = alike_turns(mesh.vertices, mesh.faces)
    return dict(schema='object-surface-identity/v1', mesh=dict(path=p['mesh']), symmetry=dict(turns=[np.round(T, 6).tolist() for T in turns]),
                features=[])


def register(root, request):
    """{"name", "run", "frame", "corners": 4 source pixels | "proposal": an id from propose at that frame, "options": propose's
    (its "close" kept for observing line art), "note"} -> the feature in ROOT/surface_identity.json with its patch. A
    feature after the first needs `frame` verified by one already there."""
    from .review import resolve_run
    from .session import inputs
    from ..workflow.io import read, write
    root = Path(root).resolve(); _, p = inputs(root)
    r = read(request) if isinstance(request, (str, Path)) else dict(request)
    run, f = resolve_run(root, r['run']), int(r['frame'])
    record = read_identity(root)
    others = [x for x in record['features'] if x['name'] != r['name']]
    with np.load(run / 'object_motion.npz', allow_pickle=False) as z:
        pose, scale, K_obs = z['poses_camera'][f], float(z['scale']), z['intrinsics'][f]
        world = z['camera_to_world'][:, :3, :3] @ z['poses_camera'][:, :3, :3]
    held = []
    if others:
        from .observations import agrees
        from .session import angle
        for g in sorted(range(max(f - REACH, 0), min(f + REACH + 1, len(world))), key=lambda g: abs(g - f)):
            if angle(world[g], world[f]) < REACH_DEG:
                held = [dict(feature=x['name'], frame=g) for x in others if agrees(root, run, x['name'], g)]
            if held:
                break
        if not held:
            raise ValueError(f'Frame {f} is not verified: no registered feature ({", ".join(x["name"] for x in others)}) is seen '
                             f'where this run puts it there or within {REACH} frames turning less than {REACH_DEG:g} deg. Register '
                             'at a frame where one is (observe, then pick a frame it agrees on), so a wrongly turned pose cannot '
                             'carry the new feature onto the wrong face')
    images, k = source_frames(root, [f])
    image = images[f]
    if 'corners' in r:
        corners = np.asarray(r['corners'], float)
    else:                                          # a proposal at this frame (propose with "frame" numbers those)
        q = next(q for q in propose(root, dict(frame=f, options=r.get('options')))['proposals'] if q['id'] == int(r['proposal']))
        corners = np.asarray(q['corners'], float)
    K = K_obs * np.array([[k], [k], [1]])
    mesh = trimesh.load(p['mesh'], force='mesh', process=False)
    points, normals = cast(np.asarray(mesh.vertices) * scale, np.asarray(mesh.faces), pose, K, corners)
    if not np.isfinite(points).all():
        raise ValueError('A corner misses the object at this pose: choose corners inside the object')
    normal = normals.mean(0); normal /= np.linalg.norm(normal)
    margin = PROPOSE['margin'] * np.ptp(corners, 0).max()
    x0, y0 = np.floor(corners.min(0) - margin).astype(int).clip(0)
    x1, y1 = np.ceil(corners.max(0) + margin).astype(int)
    folder = root / 'surface_identity'; folder.mkdir(exist_ok=True)
    patch = folder / f"{r['name']}.png"
    cv2.imwrite(str(patch), image[y0:y1, x0:x1])
    o = dict(PROPOSE, **(r.get('options') or {}))
    inside = np.zeros(image.shape[:2], np.uint8); cv2.fillConvexPoly(inside, corners.round().astype(np.int32), 1)
    lab_image = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(float)
    with np.load(p['observations'], allow_pickle=False) as raw:
        region = object_region(raw['masks'][f], raw['people'][f], k, o['erode'], o['person_pad'])
    own = print_pixels(lab_image, region, o['delta_e']) & (inside > 0) if region.any() else np.zeros_like(inside, bool)
    lab = lab_image[own if own.sum() >= 12 else inside > 0].mean(0)          # the print's colour, not the board's
    feature = dict(name=r['name'], kind='patch', support=dict(points=(points / scale).tolist(), normal=normal.tolist(), units='mesh'),
                   appearance=dict(patch=str(patch), corners=(corners - [x0, y0]).tolist(), lab=np.round(lab, 1).tolist(),
                                   delta_e=float(o['delta_e']), close=float(o['close'])),
                   registration=dict(run=str(run), frame=f, corners=corners.tolist(), status='provisional' if not others else 'verified_frame',
                                     verified_by=held, note=r.get('note', '')))
    record['features'] = others + [feature]
    write(path(root), record)
    return dict(feature=feature, identity=str(path(root)))


def remove(root, request):
    """{"name"}: the feature out of the identity and its observations (its board showed it taken on the wrong patch, or
    it is not print): observe again after."""
    from ..workflow.io import write
    record = read_identity(root)
    if not any(x['name'] == request['name'] for x in record['features']):
        raise ValueError(f"No feature {request['name']}")
    record['features'] = [x for x in record['features'] if x['name'] != request['name']]
    write(path(root), record)
    observed = Path(root) / 'surface_observations.json'
    if observed.is_file():
        data = json.loads(observed.read_text()); data['features'].pop(request['name'], None); write(observed, data)
    return dict(identity=str(path(root)), features=[x['name'] for x in record['features']], next='observe again')


def features(root, scale):
    """The registered features with their support in the run's scene units, their patches read (BGR) and their colour."""
    if not path(root).is_file():
        return []
    out = []
    for x in json.loads(path(root).read_text())['features']:
        out.append(dict(x, points=np.asarray(x['support']['points']) * scale, normal=np.asarray(x['support']['normal']),
                        patch_image=cv2.imread(x['appearance']['patch']), patch_corners=np.asarray(x['appearance']['corners'], np.float32),
                        lab=np.asarray(x['appearance']['lab'])))
    return out
