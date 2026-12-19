"""Per-frame monocular depth in the units of the fixed scene: a new observations version.

Each video's observations carry one depth map per frame, so every stage reads the same
depth. This module swaps that depth for per-frame MoGe predictions (adapters/moge3.py,
one NNNNNN.npz per source frame). MoGe estimates every frame on its own, with its own
scale, so each frame is scaled onto the fixed scene.

How a frame's scale is chosen:
  - Pixels count where the ray first meets a scene box (floor, walls, furniture) at
    least `margin` pixels away from the object and the person.
  - MoGe's own field of view makes box depth / MoGe depth vary smoothly across the
    image, so each frame fits log(box depth / MoGe depth) as a quadratic in the image
    position (robust least squares; a lower degree when the scene covers too little of
    the image) and scales every pixel by it.
  - Frames that show too little of the scene take the scale interpolated from their
    neighbours.
  - Now and then MoGe puts the person or the object of one frame much nearer or farther than
    the frames around it while the scene around them is right (jumps): a region whose median
    depth lies beyond both sides' by more than 20 %, the same way, has no depth in that frame.

What changes in the observations:
  - depth and conf are replaced (conf: MoGe's valid mask);
  - reliable, measured_depth and center_depth are recomputed as observations.build
    does;
  - cameras, masks, RGB and the timeline stay.

The manifest keeps the per-frame scales, the number of scene pixels behind each and the
regions whose depth was dropped; depth_scales.jpg shows them.

    python -B -m obj_retarget.scene_depth OBSERVATIONS.npz MOGE_PREDICTION_DIR|MOGE3_INDEX.json SCENE.json OUT_DIR

A video's handoff gets this depth (and an FP seed tracked on it) from video_task/depth.py.
"""
import argparse
from contextlib import closing
import json
from pathlib import Path

import cv2
import numpy as np

from .common import sha256
from .observations import object_depth
from .scene import geometry_boxes, load_scene, quaternion_matrix
from . import threaded_io

SMOOTHING = 1.5          # center_depth smoothing (frames), as configs/defaults.yaml initialize.depth_smoothing_sigma
JUMP_SIDE = 2            # frames on each side a region's depth is compared with
JUMP_RATIO = 1.2         # beyond both sides by more than this, the same way, is one frame's mistake: a body or a
                         # carried object does not move a fifth of its distance and back within a few frames


def scene_boxes(scene):
    """(centre, world-from-box rotation, half size) of every box of a scene file (validated) or
    scene dict, furniture parts included."""
    rows = []
    for item in (load_scene(scene) if isinstance(scene, (str, Path)) else scene)['objects']:
        R = np.asarray(quaternion_matrix(item['quaternion_wxyz']))
        for box in geometry_boxes(item):
            rows.append((np.asarray(item['position']) + R @ box['position'], R, np.asarray(box['half_size'])))
    return rows


def box_depth(boxes, K, c2w, size, stride=4):
    """Pixel grid (iy, ix) of an image of `size` and the camera depth where each pixel's ray
    first enters a scene box (inf where it meets none)."""
    w, h = size
    u, v = np.meshgrid(np.arange(0, w, stride) + .5, np.arange(0, h, stride) + .5)
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1).reshape(-1, 3)
    origin, direction = c2w[:3, 3], rays @ c2w[:3, :3].T      # unit camera depth along each ray
    best = np.full(len(rays), np.inf)
    for centre, R, half in boxes:
        o, d = R.T @ (origin - centre), direction @ R
        with np.errstate(divide='ignore', invalid='ignore'):
            t1, t2 = (-half - o) / d, (half - o) / d
        near = np.nanmax(np.minimum(t1, t2), 1)
        far = np.nanmin(np.maximum(t1, t2), 1)
        hit = (near <= far) & (near > 0) & np.isfinite(near)
        best = np.where(hit & (near < best), near, best)
    return (v.ravel() - .5).astype(int), (u.ravel() - .5).astype(int), best


def terms(x, y, degree):
    """Polynomial terms of normalised image positions (x, y in [-.5, .5])."""
    rows = [np.ones_like(x)] + ([x, y] if degree >= 1 else []) + ([x * x, y * y, x * y] if degree >= 2 else [])
    return np.stack(rows, -1)


def fit_field(x, y, ratio, degree=2, band=.15, rounds=3):
    """log(scene depth / MoGe depth) as a smooth function of the image position (robust least
    squares; outliers past 3 median deviations, at least 3 %, are dropped each round). MoGe's
    own field of view makes the ratio vary across the image; the degree drops when the scene
    pixels cover too little of the image to support it."""
    while degree > 0 and min(x.std(), y.std()) < .12:
        degree -= 1
    log_ratio = np.log(ratio)
    A = terms(x, y, degree)
    keep = np.abs(log_ratio - np.median(log_ratio)) < band
    for _ in range(rounds):
        coef = np.linalg.lstsq(A[keep], log_ratio[keep], rcond=None)[0]
        residual = log_ratio - A @ coef
        keep = np.abs(residual) < max(.03, 3 * np.median(np.abs(residual[keep])))
    return coef, degree, float(np.median(np.abs(residual[keep]))), int(keep.sum())


def prediction_files(prediction):
    """Source frame -> MoGe prediction file: a folder of NNNNNN.npz, or a moge3 index (moge3-index/v1, whose
    frames may live in several shard folders)."""
    prediction = Path(prediction)
    if prediction.is_dir():
        return lambda frame: prediction / f'{int(frame):06d}.npz'
    index = json.loads(prediction.read_text())
    if index.get('schema') != 'moge3-index/v1':
        raise ValueError(f'{prediction} is neither a MoGe prediction folder nor a moge3 index')
    files = {int(row['frame']): Path(row['path']) for row in index['frames']}
    def path(frame):
        if int(frame) not in files:
            raise ValueError(f'the MoGe index has no frame {int(frame)}')
        return files[int(frame)]
    return path


def align(masks, people, K, c2w, frame_ids, prediction, boxes, min_pixels=300, margin=11):
    """MoGe depth of every frame at the size of the masks, scaled onto the scene boxes by a
    smooth field over the image (fit_field). Frames that show too little of the scene take
    one scale interpolated from their neighbours; a person or object whose depth jumps off
    the frames on both sides loses it in that frame (jumps).

    Returns depth (n, h, w; 0 where MoGe has no valid pixel), its valid mask and, per frame,
    the scale at the object (image centre without a mask), the fit's median deviation, the
    scene pixels kept and whether it was interpolated; and the dropped regions and medians."""
    n, h, w = masks.shape
    depth, valid = np.zeros((n, h, w), np.float32), np.zeros((n, h, w), bool)
    scales, spreads, counts = np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, int)
    gy, gx = np.mgrid[0:h, 0:w]
    gx, gy = (gx + .5) / w - .5, (gy + .5) / h - .5
    file = prediction_files(prediction)

    def predicted(f):
        """MoGe's depth and valid map of observation row f at the masks' size."""
        with np.load(file(frame_ids[f]), allow_pickle=False) as z:
            d = cv2.resize(z['depth'].astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
            ok_map = cv2.resize(z['mask'].astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        return d, ok_map
    # each frame's file read and inflated by a few threads ahead of the loop: one after the other, the 10 MB of a
    # frame's depth on the network filesystem took a third of a second; the same maps in the same order
    with closing(threaded_io.ordered(predicted, range(n))) as maps:
        for f, (d, ok_map) in enumerate(maps):
            ok_map &= np.isfinite(d) & (d > 0)
            depth[f], valid[f] = np.where(ok_map, d, 0), ok_map
            iy, ix, scene = box_depth(boxes, K[f], c2w[f], (w, h))
            away = cv2.dilate((masks[f] | people[f]).astype(np.uint8), np.ones((margin, margin), np.uint8)) == 0
            ok = np.isfinite(scene) & away[iy, ix] & ok_map[iy, ix]
            if ok.sum() < min_pixels:
                continue
            coef, degree, spreads[f], counts[f] = fit_field((ix[ok] + .5) / w - .5, (iy[ok] + .5) / h - .5,
                                                            scene[ok] / d[iy[ok], ix[ok]])
            log_scale = terms(gx, gy, degree) @ coef
            depth[f] *= np.exp(log_scale).astype(np.float32)
            ys, xs = np.nonzero(masks[f])
            centre = (int(ys.mean()), int(xs.mean())) if len(xs) else (h // 2, w // 2)
            scales[f] = np.exp(log_scale[centre])
    missing = ~np.isfinite(scales)
    if missing.all():
        raise ValueError('no frame shows enough of the scene to scale the MoGe depth')
    scales[missing] = np.interp(np.flatnonzero(missing), np.flatnonzero(~missing), scales[~missing])
    depth[missing] *= scales[missing, None, None].astype(np.float32)
    dropped, medians = jumps(depth, valid, dict(person=people, object=masks))
    return depth, valid, dict(scales=scales, spreads=spreads, counts=counts, missing=missing, dropped=dropped,
                              medians=medians)


def jumps(depth, valid, regions, side=JUMP_SIDE, ratio=JUMP_RATIO, min_pixels=50):
    """Drop a region's depth in the frames where it jumps off the frames on both sides.

    MoGe estimates every frame on its own, and now and then puts the person or the object much nearer or farther than
    the frames around it while the scene around them is right, so the frame's scale is fine and only that region is
    wrong. A region whose median depth lies beyond the median of the `side` frames before it and of those after it,
    both the same way and both by more than `ratio`, loses its depth in that frame (0, not valid): later stages then
    carry it over from the frames around. Frames with fewer than `min_pixels` of a region are not judged. A stretch of
    several wrong frames looks like motion here and stays. regions: {name: (n, h, w) bool}. Changes depth and valid
    in place; returns the dropped [{frame, region, off: median / its sides' median}] and each region's median depth
    per frame before."""
    n = len(depth); dropped, medians = [], {}
    for name, masks in regions.items():
        median = np.full(n, np.nan)
        for f in range(n):
            pixels = masks[f] & valid[f]
            if pixels.sum() >= min_pixels:
                median[f] = np.median(depth[f][pixels])
        medians[name] = median
        log = np.log(median)
        for f in np.flatnonzero(np.isfinite(log)):
            before, after = log[max(0, f - side):f], log[f + 1:f + 1 + side]
            before, after = before[np.isfinite(before)], after[np.isfinite(after)]
            if len(before) and len(after):
                off = log[f] - np.array([np.median(before), np.median(after)])
                if np.sign(off[0]) == np.sign(off[1]) and np.abs(off).min() > np.log(ratio):
                    dropped.append(dict(frame=int(f), region=name, off=float(np.exp(off.mean()))))
    for r in dropped:
        pixels = regions[r['region']][r['frame']] & valid[r['frame']]
        depth[r['frame']][pixels] = 0
        valid[r['frame']][pixels] = False
    return dropped, medians


def board(path, arrays, before, fit, frames=6):
    """Per-frame scale at the object and the fit's deviation; the person's and the object's median depth over the
    video, circled where a jump was dropped; and a few frames (evenly spaced, plus the two largest jumps): RGB |
    previous depth | aligned MoGe depth, one colour range per frame."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    scales, missing, dropped = fit['scales'], fit['missing'], fit['dropped']
    worst = sorted(dropped, key=lambda r: -abs(np.log(r['off'])))[:2]
    picks = sorted(set(np.linspace(0, len(scales) - 1, frames).round().astype(int)) | {r['frame'] for r in worst})
    fig = plt.figure(figsize=(16, 6.5 + 2.6 * len(picks)))
    grid = fig.add_gridspec(len(picks) + 2, 3)
    ax = fig.add_subplot(grid[0, :])
    ax.plot(scales, 'tab:blue', lw=1, label='scale at the object (scene / MoGe)')
    ax.plot(np.flatnonzero(missing), scales[missing], 'rx', ms=4, label='interpolated')
    ax2 = ax.twinx(); ax2.plot(fit['spreads'], color='0.6', lw=.8); ax2.set_ylabel('fit median deviation (log)', color='0.5')
    ax.set_xlabel('frame'); ax.legend(fontsize=8, loc='upper left'); ax.grid(alpha=.3)
    ax = fig.add_subplot(grid[1, :])
    for name, colour in (('person', 'tab:blue'), ('object', 'tab:orange')):
        median = fit['medians'][name]; jumped = [r['frame'] for r in dropped if r['region'] == name]
        ax.plot(median, color=colour, lw=1, label=f'{name} median depth')
        ax.plot(jumped, median[jumped], 'o', mfc='none', color=colour, ms=8, label=f'{name} depth dropped ({len(jumped)} frames)')
    ax.set_xlabel('frame'); ax.legend(fontsize=8, loc='upper left'); ax.grid(alpha=.3)
    for k, f in enumerate(picks):
        lo, hi = np.percentile(arrays['depth'][f][arrays['depth'][f] > 0], [2, 98])
        note = ', '.join(f"{r['region']} x{r['off']:.2f} dropped" for r in dropped if r['frame'] == f)
        for j, (image, title) in enumerate(((arrays['rgb'][f], f'frame {f}'), (before[f], 'previous depth'),
                                            (arrays['depth'][f], 'MoGe, scaled onto the scene' + (f' ({note})' if note else '')))):
            a = fig.add_subplot(grid[k + 2, j])
            a.imshow(image) if image.ndim == 3 else a.imshow(np.where(image > 0, image, np.nan), vmin=lo, vmax=hi, cmap='turbo')
            a.set_title(title, fontsize=8); a.axis('off')
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)
    return str(path)


def build(observations, prediction, scene, out):
    out = Path(out)
    if out.exists():
        raise ValueError(f'{out} exists; observations versions are immutable')
    with np.load(observations, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    masks, people = arrays['masks'] > 0, arrays['people'] > 0
    depth, valid, fit = align(masks, people, arrays['K'], arrays['c2w'], arrays['frame_ids'], prediction, scene_boxes(scene))
    before = arrays['depth']
    conf = np.where(valid, 10., 0.).astype(np.float32)        # one confidence for every valid MoGe pixel
    reliable, measured, center = object_depth(arrays['masks'], depth, conf, SMOOTHING)
    arrays.update(depth=depth, conf=conf, reliable=reliable, measured_depth=measured, center_depth=center)
    out.mkdir(parents=True)
    threaded_io.savez_compressed(out / 'observations.npz', **arrays)   # np.savez_compressed's file, members deflated at once
    index = Path(prediction) / 'index.json' if Path(prediction).is_dir() else Path(prediction)
    manifest = dict(
        schema='scene-depth-observations/v1', observations=dict(path=str(Path(observations).resolve()), sha256=sha256(observations)),
        prediction=dict(path=str(Path(prediction).resolve()), index_sha256=sha256(index) if index.exists() else None),
        scene=dict(path=str(Path(scene).resolve()), sha256=sha256(scene)),
        method='MoGe depth per frame x exp(quadratic field over the image) fitted to log(scene box depth / MoGe depth)',
        scales_at_object=fit['scales'].round(6).tolist(), fit_deviation=np.round(fit['spreads'], 4).tolist(),
        scene_pixels=fit['counts'].tolist(), interpolated_frames=np.flatnonzero(fit['missing']).tolist(),
        foreground_dropped=fit['dropped'],
        scale_median=float(np.median(fit['scales'])), scale_p10_p90=np.percentile(fit['scales'], [10, 90]).tolist(),
        deviation_median=float(np.nanmedian(fit['spreads'])),
        replaced=['depth', 'conf', 'reliable', 'measured_depth', 'center_depth'])
    manifest['board'] = board(out / 'depth_scales.jpg', arrays, before, fit)
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=1))
    return dict(observations=str(out / 'observations.npz'), manifest=str(out / 'manifest.json'),
                scale_median=manifest['scale_median'], interpolated=len(manifest['interpolated_frames']),
                dropped=len(fit['dropped']), board=manifest['board'])


def main():
    p = argparse.ArgumentParser(prog='python -B -m obj_retarget.scene_depth', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('observations')
    p.add_argument('prediction', help='MoGe prediction folder (NNNNNN.npz per frame) or a moge3 index JSON')
    p.add_argument('scene'); p.add_argument('out')
    a = p.parse_args()
    print(json.dumps(build(a.observations, a.prediction, a.scene, a.out), indent=1))


if __name__ == '__main__':
    main()
