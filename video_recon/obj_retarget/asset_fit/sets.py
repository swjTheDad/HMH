"""Selected frame sets of every video: observation slices, poses per set (fit.py) and the
shape_patch track interface over their member frames. No trajectory is read."""

import cv2
import numpy as np
import trimesh

from . import normals
from .fit import fit_source

OBS_KEYS = ('rgb', 'masks', 'people', 'depth', 'reliable', 'K', 'frame_ids')


def load_observations(path):
    """The members OBS_KEYS of a video's observations that it holds: each read by a thread of its own (threaded_io.load,
    the same arrays), as it is loaded several times by one asset command."""
    from ..threaded_io import load
    return load(path, OBS_KEYS)


class SetTrack:
    """shape_patch's track interface over the frames of selected sets of one video."""

    def __init__(self, source, obs, vertices, faces, scale, entries):
        """entries: [(set_id, observation_index, pose)] for every member frame."""
        self.session, self.video = source['id'], source['video']
        idx = [e[1] for e in entries]
        self.set_of = [e[0] for e in entries]
        self.poses = np.stack([e[2] for e in entries]) if entries else np.zeros((0, 4, 4))
        self.K, self.frame_ids = obs['K'][idx], obs['frame_ids'][idx]
        self.masks, self.people = obs['masks'][idx] > 0, obs['people'][idx] > 0
        self.depth, self.reliable = obs['depth'][idx], obs['reliable'][idx] > 0
        self.normals = obs['normals'][idx] if 'normals' in obs else None
        self.obs_size = (obs['masks'].shape[2], obs['masks'].shape[1])
        self.vertices, self.faces, self.scale = np.asarray(vertices), np.asarray(faces), float(scale)
        self.mesh_path = None
        cap = cv2.VideoCapture(self.video)
        self.size = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

    def intrinsics(self, i, size=None):
        w, h = size or self.size
        K = self.K[i].copy()
        K[0] *= w / self.obs_size[0]; K[1] *= h / self.obs_size[1]
        return K

    def camera_points(self, i, points):
        T = self.poses[i]
        return (np.asarray(points) * self.scale) @ T[:3, :3].T + T[:3, 3]

    def speed_px(self, i):
        return 0.  # members of a static set share one pose

    def frames(self, wanted):
        by_frame = {}
        for i in wanted:
            by_frame.setdefault(int(self.frame_ids[i]), []).append(i)
        cap, number = cv2.VideoCapture(self.video), 0
        while by_frame and number <= max(by_frame):
            ok, frame = cap.read()
            if not ok:
                break
            for i in by_frame.pop(number, []):
                yield i, frame
            number += 1
        cap.release()


def mesh_of(path):
    return trimesh.load(path, force='mesh', process=False)


def observation_slices(task, sets):
    """Per source: observations of only the frames the sets use, and frame id -> slice index. Where the source
    has normal maps (normals.index_of), obs['normals'] holds the representative frames' (zero elsewhere)."""
    slices = {}
    for source in task['sources']:
        mine = [s for s in sets if s['source'] == source['id']]
        if not mine:
            continue
        obs = load_observations(source['observations'])
        lookup = {int(f): i for i, f in enumerate(obs['frame_ids'])}
        frames = sorted({f for s in mine for f in s['frames']} | {s['representative'] for s in mine})
        where = {f: j for j, f in enumerate(frames)}
        obs = {k: v[[lookup[f] for f in frames]] for k, v in obs.items()}
        index = normals.index_of(source)
        if index:
            reps = sorted({s['representative'] for s in mine})
            obs['normals'] = np.zeros(obs['masks'].shape + (3,), np.float16)
            obs['normals'][[where[f] for f in reps]] = normals.load(index, reps, obs['masks'].shape[:0:-1])
        slices[source['id']] = (obs, where)
    return slices


def fit_sets(task, sets, mesh, slices, previous=None, workers=24, orientations=None):
    """{source: dict(scale, depth_rescale, poses {set: 4x4}, rows {set: row with contour_px and iou},
    alternatives {set: [dict(pose, contour_px, iou, lean_deg)]} for sets with near-tie poses)}.

    previous (same layout) continues from earlier poses and scales; otherwise bootstrap. The videos are fitted in
    up to `workers` processes at once (the search ray-casts on the CPU); a single video's frames are searched in the
    frame pool instead (fit.each), unless workers is 1. orientations: {set: [rotation, ...]} tried
    in place of the hypotheses for those sets' representative frames (fit_source).
    """
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    jobs = []
    for source in task['sources']:
        mine = [s for s in sets if s['source'] == source['id']]
        if not mine:
            continue
        obs, where = slices[source['id']]
        prev = (previous or {}).get(source['id'])
        seeds = [np.asarray(prev['poses'][s['id']]) for s in mine] if prev else None
        turns = {where[s['representative']]: orientations[s['id']] for s in mine if s['id'] in (orientations or {})}
        jobs.append((source['id'], mine, (mesh, obs, [where[s['representative']] for s in mine], seeds,
                                          prev['scale'] if prev else None, None, turns or None)))
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(min(workers, len(jobs)), mp_context=get_context('fork')) as pool:
            fitted = list(pool.map(fit_source, *zip(*[args for _, _, args in jobs])))
    else:       # one video: its frames are searched in processes of their own instead (fit.each, the same results)
        fitted = [fit_source(*args, parallel=workers > 1) for _, _, args in jobs]
    result = {}
    for (sid, mine, _), fit in zip(jobs, fitted):
        result[sid] = dict(scale=fit['scale'], depth_rescale=fit['depth_rescale'],
                           poses={s['id']: p for s, p in zip(mine, fit['poses'])},
                           rows={s['id']: r for s, r in zip(mine, fit['rows'])},
                           alternatives={s['id']: a for s, a in zip(mine, fit['alternatives']) if a})
        print(f"  {sid}: scale {fit['scale']:.5g} (depth x{fit['depth_rescale']:.3f}), contour px " +
              ' '.join(f"{r['contour_px']:.2f}" + ('+alt' * len(a)) for r, a in zip(fit['rows'], fit['alternatives'])), flush=True)
    return result


def tracks(task, sets, mesh, fits, slices, members=True):
    """One SetTrack per source: every member frame of its sets (members=False: representatives only)."""
    out = []
    for source in task['sources']:
        mine = [s for s in sets if s['source'] == source['id'] and source['id'] in fits]
        if not mine:
            continue
        obs, where = slices[source['id']]
        entries = [(s['id'], where[f], np.asarray(fits[source['id']]['poses'][s['id']]))
                   for s in mine for f in (s['frames'] if members else [s['representative']])]
        out.append(SetTrack(source, obs, mesh.vertices, mesh.faces, fits[source['id']]['scale'], entries))
    return out


def agreement(fits):
    """{set: dict(contour_px, iou, faces)} of the fitted poses (observation resolution; faces: normals.agreement or
    None)."""
    return {sid: dict(contour_px=row['contour_px'], iou=row['iou'], faces=row.get('faces'))
            for fit in fits.values() for sid, row in fit['rows'].items()}


def agreement_at(task, sets, mesh, fits, slices):
    """{set: dict(contour_px, iou, faces)} of `mesh` placed at the given poses, without fitting."""
    from .fit import SETTINGS, ContourObjective, RayRenderer
    out = {}
    for source in task['sources']:
        mine = [s for s in sets if s['source'] == source['id'] and source['id'] in fits]
        if not mine:
            continue
        obs, where = slices[source['id']]
        objective = ContourObjective(obs, SETTINGS['truncate_px'], SETTINGS['loss_px'])
        renderer = RayRenderer(mesh.vertices, mesh.faces, fits[source['id']]['scale'], (obs['masks'].shape[2], obs['masks'].shape[1]))
        for s in mine:
            row = objective.measure(renderer, where[s['representative']], np.asarray(fits[source['id']]['poses'][s['id']]))
            out[s['id']] = dict(contour_px=row['contour_px'], iou=row['iou'], faces=row.get('faces'))
    return out
