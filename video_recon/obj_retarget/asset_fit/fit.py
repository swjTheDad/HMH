"""Set poses with a contour objective that tolerates wrong part sizes.

A generated mesh's parts can be off by tens of percent. With an area objective (IoU) the
biggest part then decides the pose and tilts or spins the rest to compensate. Here the
loss is the symmetric mean distance between the rendered and the observed silhouette
contours, in observation pixels, truncated: a rod weighs by its length and a wide part by its
perimeter, so a part that is too big shows as a few pixels of excess instead of moving the pose.
Depth does not enter the loss: on a thin object the video depth flipped correct poses in
trials. A thin object leaning towards instead of away from the camera can give almost the
same silhouette, and the contour error does not reliably pick the right lean. Such near-ties
go to the pose review: the refined poses within `tie` of the best loss that differ in shape
(not merely by a symmetry of the mesh) are kept as alternatives to choose from.

The outline cannot tell which faces of a box-like object face the camera, or which end of it
shows: those poses fit the outline equally well. Where the video has normal maps
(normals.py), the share of object pixels whose rendered normal is on a wrong face adds to the
loss (`face_weight` per share; the review boards show both normal pictures), so the pose with
the right faces wins and the lean is no longer a guess.

Per video, each set's representative frame tries every orientation hypothesis, sized to
its mask box at the observed depth. The best few, plus the best of each lean of an elongated
object (unrefined tilted hypotheses score worse, so the best few can all share one lean), are
carried to one shared scale (same image: size and distance scale together) and refined by the
shared local search. The scale is finally rescaled so rendered depth agrees with the video's
depth on reliable object pixels, which leaves every projection unchanged.
"""
import itertools

import cv2
import numpy as np
import trimesh
from scipy.spatial import cKDTree

from . import normals

SETTINGS = dict(truncate_px=12., loss_px=4., keep=4, tilts_deg=[-60., -40., -20., 0., 20., 40., 60.],
                spins_deg=[float(a) for a in range(0, 360, 30)], so3_samples=192,
                tie=1.3, alternatives=2, distinct_fraction=.02, face_weight=4.,
                local=dict(passes=4, rotation_step_deg=6., translation_step_px=4., max_rotation_from_initial_deg=40.,
                           max_translation_from_initial_px=30., depth_step_fraction=.04,
                           max_depth_from_initial_fraction=.25,
                           repeat=8))   # each step swept until it stops moving (at most 8 sweeps), around its start


def contour(mask):
    m = mask.astype(np.uint8)
    return (m - cv2.erode(m, np.ones((3, 3), np.uint8))) > 0


def distance_to(edges):
    return cv2.distanceTransform((~edges).astype(np.uint8), cv2.DIST_L2, 3)


class ContourObjective:
    """refine.local_search interface (k, measure, require_orientation) at observation resolution.
    With obs['normals'] (normals.load) the share of wrongly faced pixels adds face_weight x share."""

    def __init__(self, obs, truncate_px, loss_px, face_weight=None):
        self.k, self.depth = obs['K'], obs['depth']
        self.mask, self.reliable = obs['masks'] > 0, obs['reliable'] > 0
        person = obs['people'] > 0
        near = [cv2.dilate(p.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0 for p in person]
        self.hidden = [p & ~m for p, m in zip(person, self.mask)]
        self.ignore = near  # contour next to a person: occlusion, not shape
        self.edges = [contour(m) & ~n for m, n in zip(self.mask, near)]
        self.to_mask = [distance_to(contour(m)) for m in self.mask]
        self.truncate, self.unit = truncate_px, loss_px
        self.normals = obs.get('normals')
        self.face_weight = SETTINGS['face_weight'] if face_weight is None else face_weight
        if self.normals is not None:
            self.compared = [normals.region(m, p) for m, p in zip(self.mask, person)]

    def require_orientation(self, frame, pose):
        pass

    def measure(self, renderer, frame, pose):
        alpha, depth, rendered = renderer.render(pose, self.k[frame])
        r = alpha.astype(bool) & ~self.hidden[frame]
        if not r.any():
            return dict(loss=float('inf'), contour_px=None, iou=0., valid_depth_pixels=0)
        mine = contour(r) & ~self.ignore[frame]
        out = np.minimum(self.to_mask[frame][mine], self.truncate).mean() if mine.any() else self.truncate
        back = (np.minimum(distance_to(contour(r))[self.edges[frame]], self.truncate).mean()
                if self.edges[frame].any() else self.truncate)
        both = r & self.mask[frame]
        px = float((out + back) / 2)
        row = dict(loss=px / self.unit, contour_px=px, iou=float(both.sum() / (r | self.mask[frame]).sum()),
                   valid_depth_pixels=int((both & self.reliable[frame] & np.isfinite(depth)).sum()))
        if self.normals is not None:
            row['faces'] = normals.agreement(rendered, self.normals[frame], self.compared[frame])
            if row['faces']:
                row['loss'] += self.face_weight * row['faces']['wrong']
        return row


class RayRenderer:
    """Silhouette, camera depth and normals by ray casting, only inside the projected box of the
    mesh (a thin object costs few rays). render(pose, k) -> (mask, depth, normals) like
    render.Renderer, with the same pixel centres (+0.5, as shape_patch.Silhouette); normals are
    the mesh's smooth vertex normals in the camera frame, facing the camera, zero off the object;
    `scale` may change between calls."""

    def __init__(self, vertices, faces, scale, size, margin=4):
        import open3d as o3d
        self.o3d = o3d
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.core.Tensor(np.asarray(vertices, np.float32)),
                                 o3d.core.Tensor(np.asarray(faces, np.uint32)))
        v = np.asarray(vertices)
        self.corners = np.array(list(itertools.product(*zip(v.min(0), v.max(0)))))
        self.faces = np.asarray(faces)
        self.vertex_normals = np.asarray(trimesh.Trimesh(v, self.faces, process=False).vertex_normals, np.float32)
        self.scale, self.size, self.margin = float(scale), tuple(size), margin

    def render(self, pose, k):
        w, h = self.size
        mask, depth, normals = np.zeros((h, w), np.uint8), np.zeros((h, w), np.float32), np.zeros((h, w, 3), np.float32)
        R, t = pose[:3, :3], pose[:3, 3]
        cam = (self.corners * self.scale) @ R.T + t
        x0, y0, x1, y1 = 0, 0, w, h
        if (cam[:, 2] > 1e-6).all():
            uv = cam @ np.asarray(k).T
            uv = uv[:, :2] / uv[:, 2:]
            x0, y0 = np.maximum(np.floor(uv.min(0)).astype(int) - self.margin, 0)
            x1, y1 = np.minimum(np.ceil(uv.max(0)).astype(int) + self.margin + 1, [w, h])
            if x1 <= x0 or y1 <= y0:
                return mask, depth, normals
        u, v = np.meshgrid(np.arange(x0, x1) + .5, np.arange(y0, y1) + .5)
        rays = np.stack([(u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], np.ones_like(u)], -1).reshape(-1, 3)
        directions = rays @ R  # R.T @ d for every ray, in mesh units
        origin = -(R.T @ t) / self.scale
        cast = self.scene.cast_rays(self.o3d.core.Tensor(np.concatenate(
            [np.broadcast_to(origin, directions.shape), directions], 1).astype(np.float32)))
        hit = cast['t_hit'].numpy().reshape(y1 - y0, x1 - x0)
        ok = np.isfinite(hit)
        mask[y0:y1, x0:x1] = ok
        depth[y0:y1, x0:x1][ok] = hit[ok] * self.scale  # camera z: the ray's z component is 1
        if ok.any():
            flat = ok.ravel()
            ids, uv = cast['primitive_ids'].numpy()[flat], cast['primitive_uvs'].numpy()[flat]
            corner = self.vertex_normals[self.faces[ids]]
            n = corner[:, 0] * (1 - uv.sum(1))[:, None] + corner[:, 1] * uv[:, :1] + corner[:, 2] * uv[:, 1:]
            face = cast['primitive_normals'].numpy()[flat]
            n = np.where(np.linalg.norm(n, axis=1, keepdims=True) > .3, n, face) @ R.T   # to the camera frame
            n *= -np.sign((n * rays[flat]).sum(1, keepdims=True) + 1e-12)                  # facing the camera
            normals[y0:y1, x0:x1][ok] = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        return mask, depth, normals


def hypotheses(vertices, mask, k, settings, faces=None, observed=None, where=None):
    """[(rotation, lean)]: mask-axis hypotheses (both ends, depth tilts, spins) for elongated meshes
    and masks, with lean -1/0/1 = the mesh's +z end nearer than / level with / farther than its -z
    end; else SO(3) with lean None. With the frame's normal map (observed, on the object pixels
    `where`), also the rotations that show the faces it shows (normals.orientations), lean 'faces':
    an object seen end-on or from a corner is far from every sampled rotation."""
    from ..asset_calibration import mask_axis_candidates
    from ..assets import orientation_candidates
    extent = np.sort(np.ptp(vertices, 0))
    ys, xs = np.nonzero(mask)
    values = np.linalg.eigvalsh(np.cov(np.stack([xs, ys]).astype(float)))
    if extent[2] >= 2.5 * extent[1] and values[1] >= 4 * max(values[0], 1e-9):
        out = [(r, int(info['polarity'] * np.sign(info['depth_tilt_deg']))) for r, info in mask_axis_candidates(mask, k, dict(
            canonical_axis=[0., 0., 1.], depth_tilts_deg=settings['tilts_deg'], axial_spins_deg=settings['spins_deg']))]
    else:
        out = [(r, None) for r, _ in orientation_candidates(dict(orientation_mode='so3', orientation_samples=settings['so3_samples']))]
    if observed is not None:
        out += [(r, 'faces') for r in normals.orientations(vertices, faces, observed, where)]
    return out


def starts_of(scored, keep):
    """The best `keep` scored hypotheses plus the best of each lean (and of those from the normal map) not
    among them."""
    ranked = sorted(scored, key=lambda x: x[0])
    chosen = ranked[:keep]
    for lean in {x[3] for x in ranked} - {None}:
        best = next(x for x in ranked if x[3] == lean)
        if not any(best is x for x in chosen):
            chosen.append(best)
    return chosen


def distinct(vertices, scale, a, b, fraction):
    """Two poses place the mesh differently: mean distance from each posed sample point to the
    other posed mesh above fraction x length. A symmetry of the mesh moves no point, so its
    twin poses are not distinct."""
    v = vertices[np.linspace(0, len(vertices) - 1, min(len(vertices), 1500), dtype=int)] * scale
    pa, pb = v @ a[:3, :3].T + a[:3, 3], v @ b[:3, :3].T + b[:3, 3]
    return cKDTree(pb).query(pa)[0].mean() > fraction * np.ptp(v, 0).max()


def observed_depth(objective, frame):
    """The depth map's median on the object's reliable pixels: where the pose search places the object first."""
    valid = objective.reliable[frame] & objective.mask[frame] & np.isfinite(objective.depth[frame]) & (objective.depth[frame] > 0)
    if not valid.any():
        raise ValueError(
            f'observation row {int(frame)}: the depth map has no reliable pixel on the object (its mask holds '
            f'{int(objective.mask[frame].sum())} px), so the pose search has nowhere to place it. Leave this frame out of '
            'the sets (the survey lists such frames as without_depth and never offers them), or look at the depth and '
            'the mask of this video before anything else')
    return float(np.median(objective.depth[frame][valid]))


def placed(rotation, depth, box, vertices, k):
    """Pose and size that fill the mask box at the observed depth with this rotation."""
    from ..geometry import project, translation
    from ..initialize import centered_pose
    trial = np.eye(4)
    trial[:3, :3], trial[:3, 3] = rotation, translation((box[:2] + box[2:]) / 2, depth, k)
    tiny = depth / max(np.ptp(vertices, 0)) * .001
    extent = np.ptp(project(vertices, trial, tiny, k)[0], 0)
    size = tiny * float(extent @ (box[2:] - box[:2])) / float(extent @ extent)
    return centered_pose(rotation, depth, box, vertices, size, k), size


def depth_ratio(renderer, objective, frame, pose):
    """Median observed / rendered depth on reliable pixels where both see the object."""
    alpha, rendered, _ = renderer.render(pose, objective.k[frame])
    observed = objective.depth[frame]
    ok = (alpha > 0) & objective.mask[frame] & objective.reliable[frame] & np.isfinite(rendered) & (rendered > 0)
    ok &= np.isfinite(observed) & (observed > 0)
    return float(np.median(observed[ok] / rendered[ok])) if ok.sum() >= 8 else None


def lean_deg(vertices, scale, pose):
    """How far the mesh's +z axis tilts away from the camera (degrees, along the ray to its centre)."""
    centre = pose[:3, :3] @ ((vertices.min(0) + vertices.max(0)) / 2 * scale) + pose[:3, 3]
    return float(np.degrees(np.arcsin(np.clip(pose[:3, 2] @ centre / np.linalg.norm(centre), -1, 1))))


def converge(renderer, objective, frame, pose, s):
    """(pose, how the search stopped): the local search around its start, each step swept until it stops moving
    (`local.repeat`): one sweep per step stopped short of where the same search, the same limits and prior, comes to
    rest (frames left out for their outline came closer by a good share of the gate). The start stays its anchor: a pose that
    needs to leave its limits is another hypothesis, not a longer search (boundary_hit says it pushed against them)."""
    from ..refine import local_search
    report = {}
    return local_search(renderer, objective, frame, pose, pose, None, s['local'], 1., report), report


WORKERS = 8          # processes one video's frames are searched in (OBJ_RETARGET_CPU_WORKERS; 1: in this process)
_pool = None         # the frame pool: not started yet, or False where its processes could not run


def frame_workers():
    import os
    return max(1, int(os.environ.get('OBJ_RETARGET_CPU_WORKERS', WORKERS)))


def frame_pool():
    """The processes one video's frames are searched in (started once, on first use, as fresh interpreters: this one
    may hold a GPU, and thread pools a forked copy would inherit); None where they could not run here. As
    multiprocessing's spawn does, each imports the caller's main module: the command line (python -m
    obj_retarget.asset_fit) guards it; a script that calls these tools does its work under if __name__ == '__main__'.
    Threads in place of processes searched a video's frames half as fast (measured: 149 s against 80 s)."""
    global _pool
    if _pool is None:
        import atexit
        from concurrent.futures import ProcessPoolExecutor
        from multiprocessing import get_context
        _pool = ProcessPoolExecutor(frame_workers(), mp_context=get_context('spawn'))
        atexit.register(_pool.shutdown, wait=False, cancel_futures=True)
    return _pool or None


def each(function, tasks, parallel=False):
    """function(*task) of every task, in order: in the frame pool when `parallel` (and it has more than one process),
    else here. The same function on the same arguments: the same results either way.

    A frame's search and its refits read nothing but its own observation row (frame_rows), the mesh and the settings,
    yet one video's frames waited for each other in one process: a batch of one video spent five minutes there per
    pose search (several videos already run in processes of their own: sets.fit_sets). Where the pool's processes
    cannot start (a script run without a main-module guard) or die, the frames are searched here."""
    global _pool
    from concurrent.futures.process import BrokenProcessPool
    tasks = list(tasks)
    pool = frame_pool() if parallel and len(tasks) > 1 and frame_workers() > 1 else None
    if pool is not None:
        try:
            return list(pool.map(function, *zip(*tasks)))
        except BrokenProcessPool:
            pool.shutdown(wait=False, cancel_futures=True)
            _pool = False
    return [function(*task) for task in tasks]


def frame_rows(obs, f):
    """Observation row f alone: every per-row array of `obs`, one row long (all one frame's search reads)."""
    n = len(obs['K'])
    return {k: np.asarray(v)[f:f + 1] for k, v in obs.items() if np.asarray(v).ndim and len(v) == n}


def frame_starts(objective, renderer, vertices, faces, f, s, turns=None):
    """The scored hypotheses of observation row f the local search starts from (starts_of): every orientation
    hypothesis, or the given `turns` (lean 'bearing'), sized to the mask box at the observed depth."""
    from ..geometry import mask_box
    box, depth = mask_box(objective.mask[f]), observed_depth(objective, f)
    scored = []
    seen = (objective.normals[f], objective.compared[f]) if objective.normals is not None else (None, None)
    tried = ([r if isinstance(r, tuple) else (r, 'bearing') for r in turns] if turns is not None
             else hypotheses(vertices, objective.mask[f], objective.k[f], s, faces, *seen))
    for rotation, lean in tried:
        pose, renderer.scale = placed(rotation, depth, box, vertices, objective.k[f])
        scored.append((objective.measure(renderer, f, pose)['loss'], renderer.scale, pose, lean))
    return starts_of(scored, s['keep'])


def frame_poses(objective, renderer, vertices, f, options, s, scale):
    """(pose, its measure with the search's report, alternatives) of observation row f: the local search from every
    start at the video's scale; the best by loss, and the distinct refined poses within `tie` of it."""
    renderer.scale = scale
    searched = [converge(renderer, objective, f, p, s) for p in options]
    refined = [p for p, _ in searched]
    results = [dict(objective.measure(renderer, f, p), search=r) for p, (_, r) in zip(refined, searched)]
    order = [int(i) for i in np.argsort([r['loss'] for r in results])]
    best = results[order[0]]
    kept, alts = [refined[order[0]]], []
    for i in order[1:]:
        r = results[i]
        if len(alts) == s['alternatives'] or r['contour_px'] is None or r['loss'] > s['tie'] * best['loss']:
            break
        if all(distinct(vertices, scale, refined[i], q, s['distinct_fraction']) for q in kept):
            kept.append(refined[i])
            alts.append(dict(pose=refined[i].copy(), contour_px=r['contour_px'], iou=r['iou'], faces=r.get('faces')))
    return refined[order[0]], best, alts


def search_starts(vertices, faces, rows, s, turns):
    """frame_starts of one frame's observation row (frame_rows): a task each() can run in another process."""
    objective = ContourObjective(rows, s['truncate_px'], s['loss_px'], s['face_weight'])
    renderer = RayRenderer(vertices, faces, 1., (rows['masks'].shape[2], rows['masks'].shape[1]))
    return frame_starts(objective, renderer, vertices, faces, 0, s, turns)


def search_poses(vertices, faces, rows, s, options, scale):
    """frame_poses of one frame's observation row (frame_rows): a task each() can run in another process."""
    objective = ContourObjective(rows, s['truncate_px'], s['loss_px'], s['face_weight'])
    renderer = RayRenderer(vertices, faces, 1., (rows['masks'].shape[2], rows['masks'].shape[1]))
    return frame_poses(objective, renderer, vertices, 0, options, s, scale)


def fit_source(mesh, obs, frames, seeds=None, scale=None, settings=None, orientations=None, parallel=False):
    """Poses of the given observation frames and the video's scale, and per frame the alternatives:
    [dict(pose, contour_px, iou, lean_deg)] of distinct refined poses within `tie` of the best.

    seeds/scale continue a previous fit (local search only, no alternatives); otherwise hypotheses first.
    orientations: {frame: [rotation, ...]} tried in place of the hypotheses for those frames (a rest standing on its
    bearing region: support_roles.orientations), lean 'bearing'. parallel: each frame's search and refits in the
    frame pool (each(): the same results).
    """
    s = dict(SETTINGS, **(settings or {}))
    objective = ContourObjective(obs, s['truncate_px'], s['loss_px'], s['face_weight'])
    vertices, faces = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    renderer = RayRenderer(vertices, mesh.faces, 1., (obs['masks'].shape[2], obs['masks'].shape[1]))
    if seeds is None:
        turns = lambda f: orientations[f] if orientations and f in orientations else None
        starts = each(search_starts, [(vertices, faces, frame_rows(obs, f), s, turns(f)) for f in frames], parallel)
        scale = float(np.median([best[0][1] for best in starts]))
        seeds = []
        for best in starts:  # the same images at the shared scale: distance scales with size
            moved = [p.copy() for _, _, p, _ in best]
            for p, (_, size_f, _, _) in zip(moved, best):
                p[:3, 3] *= scale / size_f
            seeds.append(moved)
    else:
        seeds = [[np.asarray(p)] for p in seeds]
    renderer.scale = scale
    searched = each(search_poses, [(vertices, faces, frame_rows(obs, f), s, options, scale)
                                   for f, options in zip(frames, seeds)], parallel)
    poses, rows, alternatives = [], [], []
    for f, options, (pose, best, alts) in zip(frames, seeds, searched):
        poses.append(pose)
        rows.append(dict(best, observation_index=int(f), frame=int(obs['frame_ids'][f]), starts=len(options)))
        alternatives.append(alts)
    ratios = [depth_ratio(renderer, objective, f, p) for f, p in zip(frames, poses)]
    usable = [r for r in ratios if r is not None]
    k = float(np.median(usable)) if usable else 1.
    poses = np.stack(poses)
    poses[:, :3, 3] *= k  # scale about the camera centre: identical projections, depth now agrees
    for row, r, p in zip(rows, ratios, poses):
        row['depth_ratio_before_rescale'] = r
        row['lean_deg'] = lean_deg(vertices, scale * k, p)
    for alts in alternatives:
        for a in alts:
            a['pose'][:3, 3] *= k
            a['lean_deg'] = lean_deg(vertices, scale * k, a['pose'])
    from .branch_fit import refine as refine_branches
    discovery = refine_branches(mesh, obs, frames, poses, rows, alternatives, scale * k, s, parallel)
    return dict(scale=float(scale * k), poses=poses, rows=rows, depth_rescale=k, alternatives=alternatives,
                branch_discovery=discovery)
