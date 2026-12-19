"""Boards of a joint fit (JPEG): source crops with the outlines before and after, the depth
profile on the object before and after, the per-frame numbers, and the shape."""
from pathlib import Path

import cv2
import numpy as np

from .show import BLUE, MAGENTA, cut, pack, shape_board

GREEN = (60, 220, 60)


def decode(video, frame_ids, wanted):
    """{index: BGR frame} for the wanted trajectory indices, decoding the video once."""
    by_number = {int(frame_ids[i]): i for i in wanted}
    cap, number, frames = cv2.VideoCapture(video), 0, {}
    while by_number and number <= max(by_number):
        ok, frame = cap.read()
        if not ok:
            break
        if number in by_number:
            frames[by_number.pop(number)] = frame
        number += 1
    cap.release()
    return frames


def pick(rows, count=12):
    """Observed frames spread over the video, the worst-fitting ones before or after included."""
    observed = [r['index'] for r in rows['after'] if r['observed']]
    if not observed:
        return []
    spread = list(np.array(observed)[np.linspace(0, len(observed) - 1, count - 2).round().astype(int)])
    worst = lambda key: min(observed, key=lambda i: rows[key][i]['iou'])
    return sorted(set(spread + [worst('before'), worst('after')]))


def crops(problem, states, rows, frames, height=520, part=None):
    """Source crops (video resolution) with green = object mask, magenta = before, blue = after;
    around the whole object, or around one part (its vertices at both states)."""
    v = problem.video
    images = decode(v.video, v.frame_ids, frames)
    size = images[frames[0]].shape[1::-1]
    drawn = [problem.render(state, frames, size)[0] for state in states]
    region = None
    if part is not None:
        lo, hi = problem.shape.parts[part]['range']
        ids = np.flatnonzero((problem.shape.t >= lo) & (problem.shape.t <= hi))
        region = [problem.image_points(state, frames, ids, size) for state in states]
    panels = []
    for k, f in enumerate(frames):
        mask = cv2.resize(v.masks[f].astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
        layers = [mask] + [d[k].astype(np.uint8) for d in drawn]
        if region is None:
            ys, xs = np.nonzero(np.any(layers, 0))
        else:
            xs, ys = np.concatenate([r[k] for r in region]).T
        pad = 20 + .1 * max(np.ptp(xs), np.ptp(ys))
        x0, y0, x1, y1 = int(xs.min() - pad), int(ys.min() - pad), int(xs.max() + pad), int(ys.max() + pad)
        zoom = min(height / (y1 - y0), 1.6 * height / (x1 - x0))
        shown = (max(1, int((x1 - x0) * zoom)), max(1, int((y1 - y0) * zoom)))
        panel = cv2.resize(cut(images[f], x0, y0, x1, y1), shown, interpolation=cv2.INTER_CUBIC)
        for layer, colour in zip(layers, [GREEN, MAGENTA, BLUE]):
            outline = cv2.resize(cut(layer, x0, y0, x1, y1), shown, interpolation=cv2.INTER_NEAREST)
            contours, _ = cv2.findContours(outline, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(panel, contours, -1, colour, 1, cv2.LINE_AA)
        iou = lambda key: rows[key][f]['iou']
        panels.append((panel, f"f{int(v.frame_ids[f])} IoU {iou('before'):.2f}>{iou('after'):.2f}"))
    return panels


def profiles(problem, states, frames, height=220, limit=.15):
    """Depth profile on the object (observation pixels): model / map about the frame's median,
    red = the model is farther there, blue = nearer, full colour at +-limit; before | after."""
    v = problem.video
    rendered = [problem.render(state, frames, v.size) for state in states]
    panels = []
    for k, f in enumerate(frames):
        tiles = []
        for silhouette, depth in rendered:
            both = silhouette[k] & v.masks[f] & ~v.people[f] & (v.depth[f] > 0)
            ratio = np.zeros(v.size[::-1])
            if both.sum() >= 8:
                log_ratio = np.log(depth[k][both] / (v.depth[f][both] / problem.units))
                ratio[both] = np.clip((log_ratio - np.median(log_ratio)) / limit, -1, 1)
            image = (cv2.cvtColor(v.rgb[f], cv2.COLOR_RGB2BGR) * .45).astype(np.uint8)
            image[both] = np.stack([255 * np.clip(-ratio[both], 0, 1), 60 * np.ones(both.sum()),
                                    255 * np.clip(ratio[both], 0, 1)], -1).astype(np.uint8) + 40
            tiles.append(image)
        ys, xs = np.nonzero(v.masks[f] | rendered[0][0][k] | rendered[1][0][k])
        pad = 8 + .1 * max(np.ptp(xs), np.ptp(ys))
        x0, y0, x1, y1 = int(xs.min() - pad), int(ys.min() - pad), int(xs.max() + pad), int(ys.max() + pad)
        zoom = height / (y1 - y0)
        shown = (max(1, int((x1 - x0) * zoom)), height)
        tiles = [cv2.resize(cut(t, x0, y0, x1, y1), shown, interpolation=cv2.INTER_NEAREST) for t in tiles]
        panels.append((np.concatenate([tiles[0], np.full((height, 3, 3), 255, np.uint8), tiles[1]], 1),
                       f"f{int(v.frame_ids[f])} before | after"))
    return panels


def timeline(rows, intervals, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    frames = [r['frame'] for r in rows['before']]
    series = lambda key, k: [np.nan if r.get(k) is None else r[k] for r in rows[key]]
    fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
    plots = [('iou', 'mask IoU (person pixels left out)'),
             ('depth_offset', 'depth offset: model / map - 1 (not fitted in relative mode)'),
             ('depth_spread', 'depth profile spread: median |log ratio - frame median|'),
             ('contact_depth', 'map / model depth where the object rests on a reviewed support')]
    for ax, (k, title) in zip(axes, plots):
        for key, colour in (('before', 'm'), ('after', 'tab:blue')):
            ax.plot(frames, series(key, k), colour, lw=1, label=key)
        for a, b in intervals:
            ax.axvspan(frames[a], frames[b], color='0.9', zorder=0)
        ax.set_title(title, fontsize=9); ax.grid(alpha=.3); ax.legend(fontsize=7, loc='upper right')
    axes[-1].set_xlabel('frame (grey: reviewed static intervals)')
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=90)
    plt.close(fig)
    return str(path)


def boards(problem, states, rows, out, report, scales):
    """Every board of a joint fit; returns their paths."""
    out = Path(out)
    frames = pick(rows)
    paths = [pack(crops(problem, states, rows, frames), out / 'frames.jpg',
                  'green = object mask, magenta = before, blue = after (source pixels)')]
    for i, part in enumerate(problem.shape.parts):
        if part['name'] in problem.interaction:
            paths.append(pack(crops(problem, states, rows, frames, 360, part=i), out / f"part_{part['name']}.jpg",
                              f"{part['name']}: green = object mask, magenta = before, blue = after (source pixels)"))
    paths += [pack(profiles(problem, states, frames), out / 'depth_profile.jpg',
                   'depth profile on the object, model vs map about each frame median: red = model farther, '
                   'blue = nearer (+-15%)'),
              timeline(rows, problem.video.static, out / 'timeline.jpg')]
    before, after = (problem.shape.numpy(s['theta']) * s['scale'] for s in states)
    lines = [f'scale {scales[0]:.5f} -> {scales[1]:.5f} (x{scales[1] / scales[0]:.3f}); outlines in scene units']
    for name, part in report.items():
        px, held = problem.pixels[name], problem.held.get(name, [])
        lines.append(f"{name} {part['range']}: " + ', '.join(
            f"{k} x{x:.3f} ({px[k]:.0f}px{', held' if k in held else ''})" for k, x in part['factors'].items())
                     + f" ({part['length_axis']} = length)")
    paths.append(shape_board(out / 'shape.jpg', before, after, problem.video.faces, problem.shape.axis,
                             problem.shape.parts, lines, legend='magenta = before, blue = after (scene units)'))
    return paths
