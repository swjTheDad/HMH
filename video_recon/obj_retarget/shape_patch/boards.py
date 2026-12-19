"""Review images for shape patches (one JPEG each, square-panel board layout)."""
from pathlib import Path

import cv2
import numpy as np

from .. import board_layout as rv

ZOOM, HALF = 8, 20  # 40 x 40 source pixels per 320 px panel


def rod_samples(rows, tracks, path, per_session=6, columns=6):
    """Zoomed source pixels at measured rod samples: observed edges (green) vs mesh edges (magenta)."""
    panels = rod_panels(rows, tracks, per_session)
    lines = [panels[i:i + columns] for i in range(0, len(panels), columns)]
    return rv.board(lines, path, title='rod width: green = measured edges, magenta = mesh edges (same centre)')


def rod_panels(rows, tracks, per_session=6):
    chosen = []
    for session, track in tracks.items():
        mine = sorted((r for r in rows if r['session'] == session), key=lambda r: (r['frame'], r['t']))
        chosen += [mine[int(k)] for k in np.linspace(0, len(mine) - 1, min(per_session, len(mine)))] if mine else []
    panels = []
    for session, track in tracks.items():
        mine = [r for r in chosen if r['session'] == session]
        frames = dict(track.frames({r['index'] for r in mine}))
        for r in mine:
            panels.append((_zoom(frames[r['index']], r), f"{Path(track.video).name} f{r['frame']} "
                                                         f"obs {r['width_px']:.1f} mesh {r['mesh_width_px']:.1f}px"))
    return panels


def _zoom(frame, r):
    u, v, n = r['u'], r['v'], np.array(r['normal'])
    x0, y0 = int(round(u)) - HALF, int(round(v)) - HALF
    pad = cv2.copyMakeBorder(frame, HALF, HALF, HALF, HALF, cv2.BORDER_CONSTANT, value=0)
    crop = pad[y0 + HALF:y0 + 3 * HALF, x0 + HALF:x0 + 3 * HALF]
    big = cv2.resize(crop, None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_NEAREST)
    centre = np.array([u, v]) + r['centre_px'] * n
    along = np.array([n[1], -n[0]])
    for width, colour, reach in ((r['width_px'], (60, 220, 60), 9), (r['mesh_width_px'], (220, 60, 220), 5)):
        for side in (-1, 1):
            e = centre + side * width / 2 * n
            a, b = [((e + s * reach * along - [x0, y0] + .5) * ZOOM).astype(int) for s in (-1, 1)]
            cv2.line(big, tuple(map(int, a)), tuple(map(int, b)), colour, 2, cv2.LINE_AA)
    return big


def outlines(track, items, meshes, path, part=None, columns=4):
    """Source crops (full resolution) with the object-mask outline (green) and mesh outlines.

    items: [(index, label)]; meshes: [(name, vertices, BGR colour)];
    part: (axis, span) to centre the crop on, default the whole object.
    """
    panels = outline_panels(track, items, meshes, part)
    names = ', '.join(name for name, _, _ in meshes)
    lines = [panels[k:k + columns] for k in range(0, len(panels), columns)]
    return rv.board(lines, path, title=f'green = object mask, {names}')


def outline_panels(track, items, meshes, part=None):
    from .chords import part_frame
    from .silhouette import Silhouette
    sils = [(name, Silhouette(v, track.faces), colour) for name, v, colour in meshes]
    axis, span = part or (2, (0., 1.))
    centre, region = part_frame(track.vertices, axis, span)
    frames = dict(track.frames({i for i, _ in items}))
    panels = []
    for i, label in items:
        frame = frames[i]
        K = track.intrinsics(i)
        uv = track.camera_points(i, region) @ K.T
        uv = uv[:, :2] / uv[:, 2:]
        lo, hi = uv.min(0), uv.max(0)
        side = float(max(hi - lo) * 1.4 + 24)
        x0, y0 = (lo + hi) / 2 - side / 2
        box = (x0, y0, side)
        crop = rv.source_crop(frame, box)
        scale = rv.PANEL / side
        mask = cv2.resize(track.masks[i].astype(np.uint8), track.size, interpolation=cv2.INTER_NEAREST)
        layers = [(mask, (60, 220, 60))]
        layers += [(sil.render(track.poses[i], track.scale, K, track.size).astype(np.uint8), colour)
                   for _, sil, colour in sils]
        for layer, colour in layers:
            contours, _ = cv2.findContours(layer, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            for c in contours:
                pts = ((c[:, 0, :] - [x0, y0]) * scale).astype(np.int32)
                cv2.polylines(crop, [pts], True, colour, 1, cv2.LINE_AA)
        panels.append((crop, label))
    return panels
