"""Part colours of the calibrated mesh, from the object's own pixels at the reviewed static poses.

Every member frame of every accepted set is ray cast at the video resolution with the
calibrated mesh and its final pose. A pixel colours the face it hits when it lies inside
the object mask and the rendered silhouette (away from both edges), away from people, and
the face is not seen edge-on. A face takes the median of its samples. Faces cluster into a
few part colours in CIELAB with lightness down-weighted, so shading matters less than hue
(`parts`: a number, or auto: as many as stay clearly distinct). A smoothness pass over the
face adjacency removes speckle and gives faces no view saw the part of their neighbours.
Open or holed structures whose mesh shape is approximate collect background through the
holes and come out as a muddy extra colour: the automatic parts are a proposal to review.
With `partition` (a face-colour manifest of the same topology, e.g. authored part colours)
its face parts, labels and palette are kept; the videos are still sampled, and every part's
measured colour is recorded and shown next to its palette colour.

Printed marks (labels, logos, tape) are smaller than any part, so the parts smooth them away; yet they are what tells
one side of a plain object from another (a carton's four long sides look alike in shape). markings() keeps them: seen
faces whose colour lies at least min_delta_e from their part's (the same lightness-weighted CIELAB) cluster into up to
max_marks colours of their own, each covering at least min_mark_share of the surface; a lone marked face is speckle.
Marks are looked for in each face's best view (best_view_colors()): a mark faces the camera in few views.
Each face's appearance is also kept as its best view saw it (face_colors.npy, sRGB; the part colour where no view
did): renderers that take vertex colours (FoundationPose) show the marks from it, the parts stay the partition.
These are coarse diagnostic part colours, not a texture. publish --colors puts the
reviewed colours into the asset, so FoundationPose tracks a coloured mesh and every later
board shows the same parts. OUT: colors.json, materials.json + face_ids.npy, colors.jpg
(canonical views: sampled and part colours, swatches), frames_NN.jpg (source / coloured /
overlay per video) and review.template.json.
"""
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

from ..object_refinement.storage import sha
from ..workflow.object_appearance import linear_to_srgb, srgb_to_linear
from . import show
from .poses import record_sets
from .sets import SetTrack, mesh_of, observation_slices
from .task import read, template, write

SETTINGS = dict(mask_erode_px=2, edge_px=2.5, person_px=6, min_facing=.25, min_samples=2, max_parts=6, min_share=.02,
                min_delta_e=18., lightness_weight=.5, smoothness=1.5, iterations=12, seed=0,
                markings=True, mark_delta_e=18., max_marks=3, min_mark_share=.002,   # printed marks: markings()
                more_views=2, max_contour=.0125, contour_floor_px=.5, max_contour_px=None,   # further frames per video
                                                                # for colour only: more_views(), correct's outline gate
                side_deg=30.)   # a side of the mesh takes its colours from one view: best_view_colors()
UNSEEN = (200, 120, 230)  # BGR, faces no view saw (sampled-colour view only)
MIN_SEEN = 10             # faces with samples below which parts cannot be told apart: one part (assign)


class Caster:
    """Ray casting of one mesh: the face hit by every pixel of an image box, and how squarely."""

    def __init__(self, vertices, faces):
        import open3d as o3d
        self.o3d = o3d
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.core.Tensor(np.asarray(vertices, np.float32)),
                                 o3d.core.Tensor(np.asarray(faces, np.uint32)))
        v = np.asarray(vertices)
        self.corners = np.array(np.meshgrid(*zip(v.min(0), v.max(0)))).reshape(3, -1).T

    def box(self, K, pose, scale, size, margin=3):
        cam = (self.corners * scale) @ pose[:3, :3].T + pose[:3, 3]
        uv = cam @ np.asarray(K).T
        uv = uv[:, :2] / uv[:, 2:]
        x0, y0 = np.maximum(np.floor(uv.min(0)).astype(int) - margin, 0)
        x1, y1 = np.minimum(np.ceil(uv.max(0)).astype(int) + margin, size)
        return int(x0), int(y0), int(x1), int(y1)

    def rays(self, origins, directions, shape):
        """(face id, or -1 for a miss; |cos| between ray and face normal), each of `shape`."""
        d = directions / np.linalg.norm(directions, axis=1, keepdims=True)
        hit = self.scene.cast_rays(self.o3d.core.Tensor(np.concatenate([origins, d], 1).astype(np.float32)))
        ids = np.where(np.isfinite(hit['t_hit'].numpy()), hit['primitive_ids'].numpy().astype(np.int64), -1)
        facing = np.abs((hit['primitive_normals'].numpy() * d).sum(1))
        return ids.reshape(shape), facing.reshape(shape)

    def camera(self, K, pose, scale, box):
        x0, y0, x1, y1 = box
        R, t = pose[:3, :3], pose[:3, 3]
        jj, ii = np.meshgrid(np.arange(x0, x1) + .5, np.arange(y0, y1) + .5)
        rays = np.stack([(jj - K[0, 2]) / K[0, 0], (ii - K[1, 2]) / K[1, 1], np.ones_like(jj)], -1).reshape(-1, 3)
        d = rays @ R  # R.T @ ray, in mesh units
        return self.rays(np.broadcast_to(-(R.T @ t) / scale, d.shape), d, (y1 - y0, x1 - x0))

    def orthographic(self, centre, forward, up, ppu, size):
        f = np.asarray(forward, float) / np.linalg.norm(forward)
        u = np.asarray(up, float) - np.dot(up, f) * f
        u /= np.linalg.norm(u)
        r, (w, h) = np.cross(f, u), size
        jj, ii = np.meshgrid(np.arange(w) + .5, np.arange(h) + .5)
        o = (np.asarray(centre, float) + ((jj.ravel() - w / 2) / ppu)[:, None] * r
             - ((ii.ravel() - h / 2) / ppu)[:, None] * u - 100 * f)
        return self.rays(o, np.broadcast_to(f, o.shape), (h, w))


def frame_samples(caster, frame, mask, people, K, pose, scale, settings):
    """Face ids and RGB colours of the reliable object pixels of one video frame."""
    s, (H, W) = settings, frame.shape[:2]
    x0, y0, x1, y1 = caster.box(K, pose, scale, (W, H))
    if x1 <= x0 or y1 <= y0:
        return np.zeros(0, np.int64), np.zeros((0, 3), np.uint8)
    ids, facing = caster.camera(K, pose, scale, (x0, y0, x1, y1))
    inner = cv2.distanceTransform((ids >= 0).astype(np.uint8), cv2.DIST_L2, 3) >= s['edge_px']
    full = lambda m: cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)[y0:y1, x0:x1]
    e, p = s['mask_erode_px'], s['person_px']
    inside = cv2.erode(full(mask), np.ones((2 * e + 1,) * 2, np.uint8)) > 0
    person = cv2.dilate(full(people), np.ones((2 * p + 1,) * 2, np.uint8)) > 0
    keep = (ids >= 0) & inner & inside & ~person & (facing >= s['min_facing'])
    return ids[keep], frame[y0:y1, x0:x1][keep][:, ::-1]


def face_colors(faces, rgb, n_faces):
    """Sample count, median CIELAB (L 0-100) and median RGB (0-255) of every face (NaN where unseen)."""
    counts = np.bincount(faces, minlength=n_faces)
    seen = np.flatnonzero(counts)
    lab = cv2.cvtColor(rgb.reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3) * np.array([100 / 255, 1, 1]) - [0, 128, 128]
    median = lambda values: np.asarray(ndimage.median(values, labels=faces, index=seen), float)
    face_lab, face_rgb = np.full((n_faces, 3), np.nan), np.full((n_faces, 3), np.nan)
    if len(seen):
        face_lab[seen] = np.stack([median(lab[:, c]) for c in range(3)], 1)
        face_rgb[seen] = np.stack([median(rgb[:, c].astype(float)) for c in range(3)], 1)
    return counts, face_lab, face_rgb


def sides(mesh, angle_deg):
    """A side per face: faces joined across edges while their normals stay within angle_deg of the side's first
    face (a box's six sides; a curved surface in pieces)."""
    normals, adjacency = mesh.face_normals, np.asarray(mesh.face_adjacency)
    neighbours = [[] for _ in range(len(normals))]
    for a, b in adjacency:
        neighbours[a].append(b)
        neighbours[b].append(a)
    side, cos = np.full(len(normals), -1), np.cos(np.radians(angle_deg))
    for seed in np.argsort(-mesh.area_faces):
        if side[seed] >= 0:
            continue
        side[seed], stack = seed, [seed]
        while stack:
            for f in neighbours[stack.pop()]:
                if side[f] < 0 and normals[f] @ normals[seed] >= cos:
                    side[f] = seed
                    stack.append(f)
    return np.unique(side, return_inverse=True)[1]


def best_view_colors(samples, n_faces, side=None):
    """Per face: the sample count, median CIELAB and median RGB of its samples in one frame, the frame that saw its
    side largest (most pixels; with side None, the face itself), else the frame that saw the face largest. Marks
    seen squarely in one view survive, where the median over every view blends them with the views that saw the
    face edge-on, or misplaced by a pose error; a whole side from one view keeps a print in one piece (each view is
    misplaced its own way)."""
    per = [face_colors(faces, rgb, n_faces) if len(faces) else None for faces, rgb in samples]
    side = np.arange(n_faces) if side is None else side
    score = np.array([np.bincount(side, p[0], side.max() + 1) if p else np.zeros(side.max() + 1) for p in per])
    best, best_lab, best_rgb = np.zeros(n_faces, int), np.full((n_faces, 3), np.nan), np.full((n_faces, 3), np.nan)
    chosen = score.argmax(0)[side]
    for k, p in enumerate(per):
        if p is None:
            continue
        counts, lab, rgb = p
        mine = (chosen == k) & (counts > 0)
        best[mine], best_lab[mine], best_rgb[mine] = counts[mine], lab[mine], rgb[mine]
    for p in per:   # faces their side's frame did not see: their own largest view
        if p is None:
            continue
        counts, lab, rgb = p
        better = (counts > best) & ~np.isfinite(best_lab[:, 0]) | (best == 0) & (counts > 0)
        best[better], best_lab[better], best_rgb[better] = counts[better], lab[better], rgb[better]
    return best, best_lab, best_rgb


def kmeans(x, w, k, rng, iterations=60, restarts=5):
    """Weighted k-means (k-means++ starts): (centres, labels) with the lowest weighted inertia."""
    best = None
    for _ in range(restarts):
        centres = [x[rng.choice(len(x), p=w / w.sum())]]
        for _ in range(1, k):
            d = np.min([((x - c) ** 2).sum(1) for c in centres], 0) * w
            centres.append(x[rng.choice(len(x), p=d / d.sum())] if d.sum() > 0 else x[rng.integers(len(x))])
        c = np.array(centres)
        for _ in range(iterations):
            label = ((x[:, None] - c[None]) ** 2).sum(2).argmin(1)
            new = np.array([np.average(x[label == j], 0, w[label == j]) if (label == j).any() else c[j] for j in range(k)])
            if np.allclose(new, c):
                break
            c = new
        label = ((x[:, None] - c[None]) ** 2).sum(2).argmin(1)
        inertia = float((w * ((x - c[label]) ** 2).sum(1)).sum())
        if best is None or inertia < best[0]:
            best = (inertia, c, label)
    return best[1], best[2]


def part_colours(features, weights, parts, settings, rng):
    """Cluster centres: `parts` of them, or (auto) the most that stay distinct (CIELAB distance
    of at least min_delta_e between centres) and each hold min_share of the weight."""
    if parts != 'auto':
        return kmeans(features, weights, int(parts), rng)[0]
    lab = lambda c: c / [settings['lightness_weight'], 1, 1]
    best = kmeans(features, weights, 1, rng)[0]
    for k in range(2, settings['max_parts'] + 1):
        c, label = kmeans(features, weights, k, rng)
        share = np.bincount(label, weights, k) / weights.sum()
        gaps = [np.linalg.norm(lab(c)[i] - lab(c)[j]) for i in range(k) for j in range(i)]
        if share.min() >= settings['min_share'] and min(gaps) >= settings['min_delta_e']:
            best = c
    return best


def smooth(adjacency, cost, seen, settings):
    """Face labels minimising data cost + smoothness x disagreeing neighbours (iterated conditional
    modes). Unseen faces carry no data cost and first take their labelled neighbours' majority."""
    n, k = cost.shape
    a, b = np.asarray(adjacency).T
    label = np.where(seen, cost.argmin(1), -1)
    while (label < 0).any():
        votes = np.zeros((n, k))
        for x, y in ((a, b), (b, a)):
            ok = label[y] >= 0
            np.add.at(votes, (x[ok], label[y][ok]), 1)
        grow = (label < 0) & (votes.sum(1) > 0)
        if not grow.any():  # pieces no view reached at all
            label[label < 0] = 0
            break
        label[grow] = votes[grow].argmax(1)
    degree = np.bincount(np.r_[a, b], minlength=n)
    for _ in range(settings['iterations']):
        votes = np.zeros((n, k))
        np.add.at(votes, (a, label[b]), 1)
        np.add.at(votes, (b, label[a]), 1)
        new = (cost + settings['smoothness'] * (degree[:, None] - votes)).argmin(1)
        if (new == label).all():
            break
        label = new
    return label


def assign(face_lab, counts, adjacency, parts, settings):
    """Part centres and a part for every face, from the per-face median colours. Faces weigh by
    their pixel samples (how much of them the videos showed), not by their mesh area. With fewer than
    MIN_SEEN faces seen (an object a few pixels wide in every view) no parts can be told apart: one
    part, the colour of what was seen (a mid grey when nothing was). Colours never stop an asset."""
    s = settings
    seen = counts >= s['min_samples']
    features = face_lab * [s['lightness_weight'], 1, 1]
    if seen.sum() < MIN_SEEN:
        centre = np.nanmedian(features[seen], 0) if seen.any() else np.array([50. * s['lightness_weight'], 0., 0.])
        return np.nan_to_num(centre)[None], np.zeros(len(counts), int), seen
    centres = part_colours(features[seen], counts[seen].astype(float), parts, s, np.random.default_rng(s['seed']))
    d2 = ((np.nan_to_num(features)[:, None] - centres[None]) ** 2).sum(2)
    sigma2 = max(float(np.median(d2[seen].min(1))), 1.)
    cost = np.where(seen[:, None], d2 / (2 * sigma2) * np.minimum(1, counts / 5)[:, None], 0.)
    return centres, smooth(adjacency, cost, seen, s), seen


def markings(face_lab, counts, label, centres, adjacency, area, settings):
    """(labels, mark centres): faces of printed marks get labels of their own after the parts' (see the module
    docstring). Marks differ from their part mostly in lightness (white labels, black print), so they are told and
    clustered in full CIELAB; their centres come back in the parts' feature space (lightness-weighted)."""
    s, weight = settings, np.array([settings['lightness_weight'], 1, 1])
    lab = np.nan_to_num(face_lab)
    seen = counts >= s['min_samples']
    marked = seen & (np.linalg.norm(lab - centres[label] / weight, axis=1) >= s['mark_delta_e'])
    a, b = np.asarray(adjacency).T
    neighbours = np.bincount(np.r_[a[marked[b]], b[marked[a]]], minlength=len(label))
    marked &= neighbours > 0   # a lone face is speckle
    if area[marked].sum() < s['min_mark_share'] * area.sum():
        return label, np.zeros((0, 3))
    rng, weights = np.random.default_rng(s['seed']), area[marked] * counts[marked]
    marks = kmeans(lab[marked], weights, 1, rng)[0]
    for k in range(2, s['max_marks'] + 1):   # the most colours that stay distinct and each cover enough
        if marked.sum() < k:
            break
        c, which = kmeans(lab[marked], weights, k, rng)
        cover = np.bincount(which, area[marked], k) / area.sum()
        if cover.min() >= s['min_mark_share'] and min(np.linalg.norm(c[i] - c[j]) for i in range(k) for j in range(i)) >= s['mark_delta_e']:
            marks = c
    which = ((lab[marked][:, None] - marks[None]) ** 2).sum(2).argmin(1)
    keep = np.bincount(which, area[marked], len(marks)) >= s['min_mark_share'] * area.sum()
    out = label.copy()
    index = np.cumsum(keep) - 1 + len(centres)
    out[np.flatnonzero(marked)[keep[which]]] = index[which[keep[which]]]
    return out, marks[keep] * weight


def more_views(cal, task, mesh, settings):
    """Further frames for colour only (they take no part in any fit): per video up to `more_views` of its survey
    candidates not measured, those that turn the object most against the views it has (correct.difference),
    posed with the calibrated mesh and kept where the outline lies within correct's outline gate (outline_limit: a
    share of the mask's diagonal over the outline's resolution) and the faces are the video's (normals.WRONG_POSE).
    [(source id, sets, poses {set: 4x4}, scale)]."""
    from .correct import candidates, diagonals, difference, outline_limit
    from .normals import WRONG_POSE
    from .sets import fit_sets
    used = {(v, k) for v, poses in cal['poses'].items() for k in poses}
    measured = {s['id']: s for s in record_sets(cal)}
    extra = []
    for v, found in candidates(task).items():
        given = [measured[k] for (u, k) in used if u == v and k in measured]
        pool = [c for c in found if (v, c['id']) not in used]
        for _ in range(settings['more_views']):
            if not pool:
                break
            pick = max(pool, key=lambda c: (difference(c, given), c['area']))
            pool.remove(pick)
            given.append(pick)
            extra.append(dict(pick, role='colour'))
    if not extra:
        return []
    slices = observation_slices(task, extra)
    fits, diagonal = fit_sets(task, extra, mesh, slices), diagonals(slices, extra)
    groups = []
    for v, fit in fits.items():
        good = [s for s in extra if s['source'] == v and fit['rows'][s['id']]['contour_px'] is not None
                and fit['rows'][s['id']]['contour_px'] <= outline_limit(diagonal[s['id']], settings)
                and not ((fit['rows'][s['id']].get('faces') or {}).get('wrong', 0) > WRONG_POSE)]
        if good:
            groups.append((v, good, {s['id']: np.asarray(fit['poses'][s['id']]) for s in good}, fit['scale']))
    return groups


def weighted_median(values, weights):
    order = np.argsort(values)
    cum = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(cum, cum[-1] / 2)])


def colors(calibration, out, parts='auto', reference=None, partition=None, settings=None, accept=False):
    """accept: also write acceptance.json, accepting the proposed parts with no review (the automatic path)."""
    s = dict(SETTINGS, **(settings or {}))
    out = Path(out)
    if out.exists():
        raise ValueError(f'{out} exists; use a new folder')
    cal = read(calibration)
    task = read(cal['task'])
    sets = [x for x in record_sets(cal) if x['id'] in cal['poses'].get(x['source'], {})]
    mesh = mesh_of(cal['mesh'])
    V, F = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    caster = Caster(V, F)
    samples, shown, per_source = [], {}, {}
    groups = [(source['id'], [x for x in sets if x['source'] == source['id']],
               {k: np.asarray(p) for k, p in cal['poses'].get(source['id'], {}).items()}, cal['scales'].get(source['id']))
              for source in task['sources']]
    if s['more_views']:
        groups += more_views(cal, task, mesh, s)
    by_id = {source['id']: source for source in task['sources']}
    for sid, mine, poses, scale in groups:
        if not mine:
            continue
        source = by_id[sid]
        obs, where = observation_slices(task, mine)[source['id']]
        entries = [(x['id'], where[f], poses[x['id']]) for x in mine for f in x['frames']]
        track = SetTrack(source, obs, V, F, scale, entries)
        first = where[mine[0]['representative']]
        n_before = sum(len(f) for f, _ in samples)
        for i, frame in track.frames(range(len(entries))):
            K, pose = track.intrinsics(i), track.poses[i]
            samples.append(frame_samples(caster, frame, track.masks[i], track.people[i], K, pose, track.scale, s))
            if entries[i][1] == first and source['id'] not in shown:
                box = caster.box(K, pose, track.scale, track.size, margin=int(.06 * max(track.size)))
                shown[source['id']] = (frame, box, *caster.camera(K, pose, track.scale, box),
                                       f"{source['id']} {mine[0]['id'].split('_')[-1]} f{mine[0]['representative']}")
        row = per_source.setdefault(source['id'], dict(sets=0, frames=0, pixels=0, colour_only=0))
        row.update(sets=row['sets'] + len(mine), frames=row['frames'] + len(entries),
                   pixels=row['pixels'] + sum(len(f) for f, _ in samples) - n_before,
                   colour_only=row['colour_only'] + sum(x.get('role') == 'colour' for x in mine))
        print(f"  {source['id']}: {len(mine)} sets, {len(entries)} frames, {sum(len(f) for f, _ in samples) - n_before} pixels", flush=True)
    faces = np.concatenate([f for f, _ in samples])
    counts, face_lab, face_rgb = face_colors(faces, np.concatenate([c for _, c in samples]), len(F))
    best_counts, best_lab, best_rgb = best_view_colors(samples, len(F), sides(mesh, s['side_deg']))
    area = mesh.area_faces
    if partition:
        spec = read(partition)
        ids_path = Path(spec['face_ids'])
        label = np.load(ids_path if ids_path.is_absolute() else Path(partition).parent / ids_path).astype(int)
        if label.shape != (len(F),):
            raise ValueError('the partition belongs to a mesh with another face count')
        seen, k = counts >= s['min_samples'], int(label.max()) + 1
        centres = np.zeros((k, 3))
    else:
        centres, label, seen = assign(face_lab, counts, mesh.face_adjacency, parts, s)
        base = len(centres)
        if s['markings'] and seen.sum() >= MIN_SEEN:
            label, marks = markings(best_lab, best_counts, label, centres, mesh.face_adjacency, area, s)
            centres = np.vstack([centres, marks])
        k = len(centres)
    measured = np.full((k, 3), np.nan)
    for j in range(k):
        m = seen & (label == j)
        if m.any():
            measured[j] = [weighted_median(face_rgb[m, c], counts[m].astype(float)) / 255 for c in range(3)]
        elif not partition:  # a part only neighbours reached: its cluster centre
            lab = np.clip(np.round((centres[j] / [s['lightness_weight'], 1, 1] + [0, 128, 128]) * [255 / 100, 1, 1]), 0, 255)
            measured[j] = cv2.cvtColor(lab.astype(np.uint8).reshape(1, 1, 3), cv2.COLOR_LAB2RGB).reshape(3) / 255
    srgb = linear_to_srgb(spec['palette']) if partition else measured
    labels = (spec.get('labels') if partition else None) or \
        [f"{'part' if partition or j < base else 'mark'} {j + 1 if partition or j < base else j - base + 1} "
         f"(sRGB {', '.join(str(int(round(255 * c))) for c in srgb[j])})" for j in range(k)]
    out.mkdir(parents=True)
    np.save(out / 'face_ids.npy', label.astype(np.int16))
    np.savez_compressed(out / 'faces.npz', counts=counts, lab=face_lab, rgb=face_rgb, label=label, best_counts=best_counts,
                        best_lab=best_lab)
    shown_rgb = np.round(255 * srgb)[label]   # appearance: each face as its best view saw it, its part's colour where none did
    appearance = np.where((best_counts >= s['min_samples'])[:, None], np.nan_to_num(best_rgb), shown_rgb).astype(np.uint8)
    np.save(out / 'face_colors.npy', appearance)
    materials = write(out / 'materials.json', dict(
        schema='object-diagnostic-materials/v1', mesh_sha256=sha(cal['mesh']), face_ids='face_ids.npy', face_colors='face_colors.npy',
        palette=np.round(srgb_to_linear(srgb), 4).tolist(), labels=labels,
        basis=(f'face parts and palette of {partition}; colours measured in the videos are in colors.json' if partition else
               f"median colour of the object's own pixels at the reviewed static poses of {calibration}, "
               f'{k} part colours (CIELAB clusters, smoothed over face adjacency)'),
        geometry_policy='Mesh faces, vertices, scale and motion unchanged.',
        hidden_surfaces="Faces no view saw take their neighbours' part colour."))
    share = np.bincount(label, area, k) / area.sum()
    record = dict(schema='asset-fit-colors/v1', calibration=str(Path(calibration).resolve()), calibration_sha256=sha(calibration),
                  mesh=cal['mesh'], mesh_sha256=sha(cal['mesh']), settings=s, parts_requested=parts, parts=k,
                  partition=str(Path(partition).resolve()) if partition else None,
                  palette_srgb=np.round(srgb, 4).tolist(), measured_srgb=np.round(measured, 4).tolist(), labels=labels,
                  share=np.round(share, 4).tolist(),
                  seen_area=float(area[seen].sum() / area.sum()), sources=per_source,
                  one_part_for_lack_of_samples=bool(not partition and seen.sum() < MIN_SEEN),
                  materials=str(materials), face_ids=str(out / 'face_ids.npy'))
    if reference:
        record['reference'] = compare(reference, label, area, k)
    record['boards'] = boards(out, caster, V, label, srgb, measured, face_rgb, seen, share, counts, shown, record)
    path = write(out / 'colors.json', record)
    write(out / 'review.template.json', template(
        path, schema='asset-fit-colors-review/v1', decision='accept | reject', labels=labels, note='',
        notes='Open every board. Accept when each part colour lies on the matching part in every video (source / '
              'coloured / overlay); name each colour in labels. Otherwise run again into a new folder with another '
              'parts count (parts merged or split) or report what the poses get wrong.'))
    acceptance = write(out / 'acceptance.json', dict(
        schema='asset-fit-acceptance/v1', record=path, record_sha256=sha(path), decision='accept',
        accepted_by='asset_fit colors --accept: the proposed parts, unreviewed', labels=labels)) if accept else None
    return dict(record=path, parts=k, share=record['share'], seen_area=record['seen_area'],
                reference=record.get('reference', {}).get('agreement'), boards=record['boards'], acceptance=acceptance,
                next='open every board, save a filled copy of review.template.json, then publish --colors')


def compare(reference, label, area, k):
    """Area agreement with another face-colour manifest of the same topology, parts matched one to one."""
    from scipy.optimize import linear_sum_assignment
    spec = read(reference)
    ids_path = Path(spec['face_ids'])
    ref = np.load(ids_path if ids_path.is_absolute() else Path(reference).parent / ids_path)
    if len(ref) != len(label):
        raise ValueError('the reference colours belong to a mesh with another face count')
    confusion = np.zeros((k, int(ref.max()) + 1))
    np.add.at(confusion, (label, ref), area)
    rows, cols = linear_sum_assignment(-confusion)
    names = spec.get('labels') or [str(j) for j in range(confusion.shape[1])]
    return dict(path=str(Path(reference).resolve()), agreement=float(confusion[rows, cols].sum() / area.sum()),
                matched={f'part {r + 1}': names[c] for r, c in zip(rows, cols)})


def boards(out, caster, V, label, srgb, measured, face_rgb, seen, share, counts, shown, record):
    bgr = (np.round(255 * srgb[:, ::-1])).astype(np.uint8)
    sampled = np.where(seen[:, None], np.nan_to_num(face_rgb[:, ::-1]), UNSEEN).astype(np.uint8)

    def paint(ids, facing, colours, background):
        img = np.full(ids.shape + (3,), background, np.uint8)
        hit = ids >= 0
        img[hit] = (colours[ids[hit]] * (.35 + .65 * facing[hit])[:, None]).astype(np.uint8)
        return img
    lo, hi = V.min(0), V.max(0)
    ppu, centre = 900 / np.ptp(V[:, 2]), (lo + hi) / 2
    width = lambda axis: int(np.ptp(V[:, axis]) * ppu) + 60
    views = [('front', [0, 1, 0], width(0)), ('back', [0, -1, 0], width(0)), ('side', [-1, 0, 0], max(width(1), 160)),
             ('oblique', [.7, .7, -.25], max(width(0), width(1)))]
    panels = []
    for name, forward, w in views[:1]:
        ids, facing = caster.orthographic(centre, forward, [0, 0, 1], ppu, (w, 960))
        panels.append((paint(ids, facing, sampled, 255), f'sampled {name} (magenta: unseen)'))
    for name, forward, w in views:
        ids, facing = caster.orthographic(centre, forward, [0, 0, 1], ppu, (w, 960))
        panels.append((paint(ids, facing, bgr[label], 255), f'parts {name}'))
    swatch = np.full((960, 420, 3), 255, np.uint8)
    rgb_text = lambda c: 'unseen' if np.isnan(c).any() else ', '.join(str(int(round(255 * x))) for x in c)
    for j in range(len(srgb)):
        y = 20 + 120 * j
        swatch[y:y + 80, 10:90] = bgr[j]
        if not np.isnan(measured[j]).any():
            swatch[y:y + 80, 95:125] = np.round(255 * measured[j][::-1]).astype(np.uint8)
        for line, text in enumerate([record['labels'][j][:38], f'{share[j]:.0%} of area, {int(counts[label == j].sum())} px',
                                     f'palette sRGB {rgb_text(srgb[j])}', f'video sRGB {rgb_text(measured[j])}']):
            cv2.putText(swatch, text, (135, y + 16 + 22 * line), cv2.FONT_HERSHEY_SIMPLEX, .45, (20, 20, 20), 1, cv2.LINE_AA)
    panels.append((swatch, 'part colours (big: palette, narrow: measured in the videos)'))
    ref = record.get('reference')
    title = (f"{record['parts']} part colours, {record['seen_area']:.0%} of the surface seen"
             + (f", {ref['agreement']:.0%} of the area agrees with {Path(ref['path']).parent.name}" if ref else ''))
    paths = [show.pack(panels, out / 'colors.jpg', title)]
    rows = []
    for source, (frame, (x0, y0, x1, y1), ids, facing, tag) in shown.items():
        crop = frame[y0:y1, x0:x1]
        coloured = paint(ids, facing, bgr[label], 0)
        hit = ids >= 0
        coloured[~hit] = crop[~hit]
        overlay = crop.copy()
        overlay[hit] = (.45 * crop[hit] + .55 * coloured[hit]).astype(np.uint8)
        zoom = 380 / crop.shape[0]
        size = (max(1, int(crop.shape[1] * zoom)), 380)
        rows += [(cv2.resize(im, size, interpolation=cv2.INTER_AREA if zoom < 1 else cv2.INTER_CUBIC), f'{tag} {kind}')
                 for im, kind in ((crop, 'source'), (coloured, 'parts'), (overlay, 'overlay'))]
    for b, chunk in enumerate(show.chunks(rows, 24)):
        paths.append(show.pack(chunk, out / f'frames_{b + 1:02d}.jpg',
                               'source / part colours at the reviewed pose / overlay, one set per video'))
    return paths
