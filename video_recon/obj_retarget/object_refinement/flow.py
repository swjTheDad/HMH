"""Surface flow: the object's own texture followed from frame to frame, found in the image alone.

The outline of a box turned a little more or less, or the other way, is nearly the same; its surface is not: the
cardboard's grain, its print and its edges move across the image as the box turns. A trajectory can turn the box one
way while its surface moves the other, or keep one face frontal while its print slides across the outline, and every
outline check passes. Corners are taken inside the object's mask, clear of its edge (an edge pixel moves with
the outline, not with the surface) and of the person, followed to the next frame by pyramidal Lucas-Kanade and kept
where following them back lands within `back` pixels and where they land inside the next mask.
ROOT/surface_flow.npz: frame (each pair's first frame), start, end (observation pixels).

A solve casts each pair's start onto the model at its frame's pose (the outline's render, source.Source) and asks the
next frame's pose to put that surface point where the corner went, and the same backward (correspondences): a
trajectory turning the wrong way, or too fast or too slow, moves the model's surface off the image's.
"""
import json
from pathlib import Path

import cv2
import numpy as np

FLOW = dict(points=150, quality=.01, distance=5, edge=4, person_pad=4, back=.7, window=15, levels=3, sigma=3.)
# points, quality, distance: Shi-Tomasi corners per frame (at most, quality relative to the frame's best, pixels apart);
# edge, person_pad: the mask eroded and the person widened by these pixels; window, levels: Lucas-Kanade; back: the
# forward-backward tolerance in pixels; sigma: a corner's residual over this many pixels weighs less (robust).


def path(root):
    return Path(root) / 'surface_flow.npz'


def track(root, request=None):
    """{"options": FLOW overrides} -> ROOT/surface_flow.npz and the corners kept per frame pair."""
    from .session import inputs
    from ..workflow.io import read
    r = dict(request or {}); o = dict(FLOW, **(r.get('options') or {}))
    root = Path(root).resolve(); _, p = inputs(root)
    cuts = set(read(p['states']).get('cuts', []))
    with np.load(p['observations'], allow_pickle=False) as raw:
        rgb, masks, people = raw['rgb'], raw['masks'], raw['people']
    kernel = lambda n: np.ones((2 * n + 1, 2 * n + 1), np.uint8)
    region = [(cv2.erode((m > 0).astype(np.uint8), kernel(o['edge'])) & (1 - cv2.dilate((q > 0).astype(np.uint8), kernel(o['person_pad']))))
              for m, q in zip(masks, people)]
    gray = [cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in rgb]
    lk = dict(winSize=(o['window'], o['window']), maxLevel=o['levels'])
    frames, start, end = [], [], []
    for f in range(len(gray) - 1):
        if f + 1 in cuts or not region[f].any():
            continue
        corners = cv2.goodFeaturesToTrack(gray[f], o['points'], o['quality'], o['distance'], mask=region[f] * 255)
        if corners is None:
            continue
        ahead, found, _ = cv2.calcOpticalFlowPyrLK(gray[f], gray[f + 1], corners, None, **lk)
        back, again, _ = cv2.calcOpticalFlowPyrLK(gray[f + 1], gray[f], ahead, None, **lk)
        a, b = corners[:, 0], ahead[:, 0]
        h, w = region[f + 1].shape
        xb, yb = np.round(b).astype(int).T
        inside = (xb >= 0) & (xb < w) & (yb >= 0) & (yb < h)
        keep = (found[:, 0] > 0) & (again[:, 0] > 0) & (np.linalg.norm(back[:, 0] - a, axis=1) < o['back']) & inside
        keep[keep] &= region[f + 1][yb[keep], xb[keep]] > 0
        frames += [f] * int(keep.sum()); start.append(a[keep]); end.append(b[keep])
    start = np.concatenate(start) if start else np.zeros((0, 2)); end = np.concatenate(end) if end else np.zeros((0, 2))
    np.savez_compressed(path(root), frame=np.asarray(frames, int), start=start.astype(float), end=end.astype(float),
                        options=np.array(json.dumps(o)))
    counts = np.bincount(np.asarray(frames, int), minlength=len(gray) - 1)
    return dict(flow=str(path(root)), pairs=int((counts > 0).sum()), corners=int(len(frames)),
                median_per_pair=float(np.median(counts[counts > 0])) if counts.any() else 0.)


def load(root):
    """The session's surface flow as solve inputs, or None: {frame, start, end, points (per frame: the pixels to cast
    there, starts of its pairs then ends of the pairs before), forward/backward (each pair's index into its frames'
    points), sigma}."""
    if not path(root).is_file():
        return None
    with np.load(path(root), allow_pickle=False) as z:
        frame, start, end = z['frame'], z['start'], z['end']
        sigma = json.loads(str(z['options']))['sigma']
    points, forward, backward = {}, np.zeros(len(frame), int), np.zeros(len(frame), int)
    for f in np.unique(np.r_[frame, frame + 1]):
        first, second = np.flatnonzero(frame == f), np.flatnonzero(frame + 1 == f)
        points[int(f)] = np.r_[start[first], end[second]].reshape(-1, 2)
        forward[first] = np.arange(len(first)); backward[second] = len(first) + np.arange(len(second))
    return dict(frame=frame, start=start, end=end, points=points, forward=forward, backward=backward, sigma=float(sigma))


def correspondences(rows, flow, poses, K, frames=None, weight=1.):
    """Point correspondences of the flow for the solver: each pair's start cast at its frame (rows[f]['flow_local'])
    put where the corner went in the next frame, and its end cast at the next frame put back at the start. Weight per
    frame pair `weight` in all (as the outline's per frame), robust in the residual at the current poses."""
    out = dict(frame=[], local=[], pixels=[], weight=[])
    by_frame = dict(zip(range(len(rows)) if frames is None else frames, rows))
    for f in np.unique(flow['frame']):
        f = int(f)
        if f not in by_frame or f + 1 not in by_frame:
            continue
        pairs = np.flatnonzero(flow['frame'] == f)
        for source, target, index, pixels in ((f, f + 1, flow['forward'], flow['end']), (f + 1, f, flow['backward'], flow['start'])):
            local = np.asarray(by_frame[source].get('flow_local', np.zeros((0, 3))))
            if not len(local):
                continue
            local = local[index[pairs]]; ok = np.isfinite(local).all(1)
            if not ok.any():
                continue
            camera = local[ok] @ poses[target][:3, :3].T + poses[target][:3, 3]
            uv = camera @ K[target].T; error = np.linalg.norm(uv[:, :2] / uv[:, 2:] - pixels[pairs][ok], axis=1)
            robust = 1 / np.sqrt(1 + (error / flow['sigma']) ** 2)
            out['frame'] += [target] * int(ok.sum()); out['local'].append(local[ok]); out['pixels'].append(pixels[pairs][ok])
            out['weight'].append(np.sqrt(weight / 2 / ok.sum()) * robust)
    return dict(frame=np.asarray(out['frame'], int), local=np.concatenate(out['local']) if out['local'] else np.zeros((0, 3)),
                pixels=np.concatenate(out['pixels']) if out['pixels'] else np.zeros((0, 2)),
                weight=np.concatenate(out['weight']) if out['weight'] else np.zeros(0))


def residuals(rows, flow, poses, K):
    """Each cast corner's distance (pixels) from where the image takes it, at the poses: the flow's misfit."""
    c = correspondences(rows, flow, poses, K)
    if not len(c['frame']):
        return np.zeros(0)
    camera = np.einsum('nij,nj->ni', poses[c['frame'], :3, :3], c['local']) + poses[c['frame'], :3, 3]
    uv = np.einsum('nij,nj->ni', K[c['frame']], camera)
    return np.linalg.norm(uv[:, :2] / uv[:, 2:] - c['pixels'], axis=1)


def per_frame(rows, flow, poses, K):
    """{frame: median distance (pixels) of the corners the frame's pose puts off where the image takes them}."""
    c = correspondences(rows, flow, poses, K)
    if not len(c['frame']):
        return {}
    camera = np.einsum('nij,nj->ni', poses[c['frame'], :3, :3], c['local']) + poses[c['frame'], :3, 3]
    uv = np.einsum('nij,nj->ni', K[c['frame']], camera)
    error = np.linalg.norm(uv[:, :2] / uv[:, 2:] - c['pixels'], axis=1)
    return {int(f): float(np.median(error[c['frame'] == f])) for f in np.unique(c['frame'])}

