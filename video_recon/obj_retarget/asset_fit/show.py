"""Review boards (JPEG) for poses and calibrations: source crops with outlines, the faces the
video shows next to the mesh's (normal pictures), rod samples, the rod section over the viewing
angle, and the generated vs calibrated shape."""
from pathlib import Path
import textwrap

import cv2
import numpy as np

from .. import board_layout as rv
from ..shape_patch import boards
from .sets import tracks

MAGENTA, BLUE = (220, 60, 220), (255, 160, 0)


def chunks(items, n):
    return [items[k:k + n] for k in range(0, len(items), n)]


def crop_box(track, i, region, height, max_width):
    """(x0, y0, x1, y1, display size) of the crop around `region` (canonical points) at the track's pose."""
    K = track.intrinsics(i)
    uv = track.camera_points(i, region) @ K.T
    uv = uv[:, :2] / uv[:, 2:]
    lo, hi = uv.min(0), uv.max(0)
    pad = .12 * float(np.max(hi - lo)) + 10
    x0, y0 = np.floor(lo - pad).astype(int)
    x1, y1 = np.ceil(hi + pad).astype(int)
    zoom = min(height / (y1 - y0), max_width / (x1 - x0))
    return x0, y0, x1, y1, (max(int(round((x1 - x0) * zoom)), 1), max(int(round((y1 - y0) * zoom)), 1))


def crops(track, items, meshes, part=None, height=560, max_width=900):
    """Source crops around the object (or a part) at their own aspect, `height` px tall
    (at most max_width wide), outlines drawn at display resolution: green = object mask,
    then every mesh at the track's pose. items: [(index, label)]."""
    from ..shape_patch.chords import part_frame
    from ..shape_patch.silhouette import Silhouette
    sils = [(Silhouette(v, track.faces), colour) for _, v, colour in meshes]
    _, region = part_frame(track.vertices, *(part or (2, (0., 1.))))
    frames = dict(track.frames({i for i, _ in items}))
    panels = []
    for i, label in items:
        K = track.intrinsics(i)
        x0, y0, x1, y1, size = crop_box(track, i, region, height, max_width)
        panel = cv2.resize(cut(frames[i], x0, y0, x1, y1), size, interpolation=cv2.INTER_AREA)
        layers = [cv2.resize(track.masks[i].astype(np.uint8), track.size, interpolation=cv2.INTER_NEAREST)]
        layers += [sil.render(track.poses[i], track.scale, K, track.size).astype(np.uint8) for sil, _ in sils]
        for layer, colour in zip(layers, [(60, 220, 60)] + [c for _, c in sils]):
            shown = cv2.resize(cut(layer, x0, y0, x1, y1), size, interpolation=cv2.INTER_NEAREST)
            contours, _ = cv2.findContours(shown, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(panel, contours, -1, colour, 1, cv2.LINE_AA)
        panels.append((panel, label))
    return panels


def face_crops(track, items, vertices, height=280, max_width=560):
    """The faces the video shows next to the mesh's, at the crop of the whole object: the normal map of the
    frame (normals.colour, the object mask outlined) | the mesh (`vertices`) at the track's pose, normals in the
    same colours. The same colour is the same direction, so a face turned the wrong way, or the wrong end,
    shows as a different colour. None for a track without normal maps. items: [(index, label)]."""
    from . import normals
    from .fit import RayRenderer
    if track.normals is None:
        return None
    renderer = RayRenderer(vertices, track.faces, track.scale, track.size)
    region = np.asarray(vertices)
    panels = []
    for i, label in items:
        x0, y0, x1, y1, size = crop_box(track, i, region, height, max_width // 2)
        seen = cv2.resize(normals.colour(track.normals[i]), track.size, interpolation=cv2.INTER_NEAREST)
        mask = cv2.resize(track.masks[i].astype(np.uint8), track.size, interpolation=cv2.INTER_NEAREST)
        mesh = normals.colour(renderer.render(track.poses[i], track.intrinsics(i))[2])
        pair = []
        for image in (seen, mesh):
            shown = cv2.resize(cut(image, x0, y0, x1, y1), size, interpolation=cv2.INTER_NEAREST)
            contours, _ = cv2.findContours(cv2.resize(cut(mask, x0, y0, x1, y1), size, interpolation=cv2.INTER_NEAREST),
                                           cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(shown, contours, -1, (255, 255, 255), 1, cv2.LINE_AA)
            pair.append(shown)
        panels.append((np.concatenate([pair[0], np.full((size[1], 3, 3), 255, np.uint8), pair[1]], 1), label))
    return panels


def cut(image, x0, y0, x1, y1):
    """image[y0:y1, x0:x1] with black outside the image."""
    h, w = image.shape[:2]
    out = np.zeros((y1 - y0, x1 - x0) + image.shape[2:], image.dtype)
    a, b = max(x0, 0), max(y0, 0)
    c, d = min(x1, w), min(y1, h)
    if c > a and d > b:
        out[b - y0:d - y0, a - x0:c - x0] = image[b:d, a:c]
    return out


def pack(panels, path, title, max_width=2400):
    """Rows of labelled panels (same height per row), left to right, into one JPEG."""
    rows, row, width = [], [], 0
    for image, label in panels:
        if row and width + image.shape[1] + 4 > max_width:
            rows.append(row); row, width = [], 0
        row.append((image, label)); width += image.shape[1] + 4
    if row:
        rows.append(row)
    lines = []
    for row in rows:  # labels wrap to the panel width, never cut
        texts = [textwrap.wrap(label, max(8, image.shape[1] // 7)) or [''] for image, label in row]
        top = 18 * max(len(t) for t in texts) + 4
        height = max(image.shape[0] for image, _ in row) + top
        strip = []
        for (image, _), text in zip(row, texts):
            cell = np.full((height, image.shape[1] + 4, 3), 255, np.uint8)
            cell[top:top + image.shape[0], 2:2 + image.shape[1]] = image
            for k, line in enumerate(text):
                cv2.putText(cell, line, (3, 14 + 18 * k), cv2.FONT_HERSHEY_SIMPLEX, .42, (20, 20, 20), 1, cv2.LINE_AA)
            strip.append(cell)
        strip = np.concatenate(strip, 1)
        lines.append(cv2.copyMakeBorder(strip, 0, 0, 0, max_width - strip.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
                     if strip.shape[1] < max_width else strip)
    width = max(line.shape[1] for line in lines)
    lines = [cv2.copyMakeBorder(line, 0, 0, 0, width - line.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for line in lines]
    bar = np.full((26, width, 3), 25, np.uint8)
    cv2.putText(bar, title, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1, cv2.LINE_AA)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.concatenate([bar] + lines, 0), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return str(path)


def widest(vertices, axis=2, keep=.7):
    """Range along `axis` (fractions) of the widest cross-sections: the part that shows a
    wrong spin or lean best."""
    from ..shape_patch.profile import table
    rows = table(np.asarray(vertices), axis, step=.01)
    width = np.array([max(v for k, v in r.items() if k.startswith('extent_')) for r in rows])
    t = np.array([r['t'] for r in rows])[width >= keep * width.max()]
    return float(t.min()), float(min(t.max() + .01, 1.))


def pose_boards(out, prefix, task, sets, meshes, mesh, fits, slices, labels, per_board=12):
    """Per set: the whole object, a zoom on its widest part and, where the video has normal maps, the faces
    it shows next to the last mesh's (face_crops), at the representative frame (all meshes at the same pose)."""
    wide = (2, widest(mesh.vertices))
    rows = []   # per set: its panels
    for track in tracks(task, sets, mesh, fits, slices, members=False):
        # the set id as the review names it (an alternative pose: set~choice), its numbers on the wider zoom
        whole = crops(track, list(enumerate(track.set_of)), meshes)
        zoom = crops(track, [(j, f"{sid} {labels.get(sid, '')} (widest part)") for j, sid in enumerate(track.set_of)],
                     meshes, part=wide, height=280, max_width=560)
        faces = face_crops(track, [(j, f'{sid} faces: video | mesh') for j, sid in enumerate(track.set_of)], meshes[-1][1])
        rows += [list(group) for group in zip(*([whole, zoom] + ([faces] if faces else [])))]
    names = ', '.join(name for name, _, _ in meshes)
    title = f'green = object mask, {names}; faces: normals of the video | of the mesh, same colour = same direction'
    return [pack([x for row in group for x in row], Path(out) / f'{prefix}_{b + 1:02d}.jpg', title)
            for b, group in enumerate(chunks(rows, per_board))]


def part_boards(out, plan, task, sets, meshes, mesh, fits, slices, per_board=25):
    """Crops of each part at the first set of every video (sets of one video share a view)."""
    paths = []
    names = ', '.join(name for name, _, _ in meshes)
    first = list({s['source']: s for s in reversed(sets)}.values())[::-1]
    trs = tracks(task, first, mesh, fits, slices, members=False)
    for part in plan['parts']:
        panels = []
        for track in trs:
            panels += crops(track, list(enumerate(track.set_of)), meshes, part=(plan.get('axis', 2), part['range']),
                            height=300, max_width=460)
        flag = ' (interaction)' if part.get('interaction') else ''
        for b, group in enumerate(chunks(panels, per_board)):
            paths.append(pack(group, Path(out) / f"part_{part['name']}_{b + 1:02d}.jpg",
                              f"{part['name']}{flag}: green = object mask, {names}"))
    return paths


def rod_boards(out, name, rows, trs, mesh_label, per_source=3, per_board=24, columns=6):
    by_name = {t.session: t for t in trs}
    panels = boards.rod_panels(rows, by_name, per_source)
    return [rv.board(chunks(group, columns), Path(out) / f'rod_{name}_{b + 1:02d}.jpg',
                     title=f'{name} width: green = measured edges, magenta = edges of the {mesh_label}')
            for b, group in enumerate(chunks(panels, per_board))]


def section_plot(path, name, points, current, fitted, target):
    """Measured rod diameter / length per set over the viewing angle, with the generated,
    fitted and published sections drawn as ellipse width curves."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    phi = np.linspace(0, 180, 181)
    width = lambda d: np.sqrt((d[0] * np.cos(np.radians(phi))) ** 2 + (d[1] * np.sin(np.radians(phi))) ** 2)
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=110)
    sources = sorted({p['source'] for p in points})
    cmap = plt.get_cmap('tab20')
    for k, s in enumerate(sources):
        mine = [p for p in points if p['source'] == s]
        ax.scatter([p['phi'] for p in mine], [p['d'] for p in mine], s=18, color=cmap(k % 20), label=s if len(sources) <= 12 else None)
    ax.plot(phi, width(current), color='#c03cc0', lw=1.5, label='generated mesh')
    if fitted and fitted.get('diameters'):
        ax.plot(phi, width(fitted['diameters']), color='#888888', lw=1, ls='--', label='elliptic fit')
    if target is not None:
        ax.plot(phi, width(target), color='#0a7fd0', lw=2, label='calibrated mesh')
    ax.set_xlabel('viewing angle across the rod (deg, 0 = first other canonical axis)')
    ax.set_ylabel('diameter / object length')
    ax.set_xlim(0, 180)
    ax.set_title(f'{name}: one point per static set')
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(path, pil_kwargs=dict(quality=90))
    plt.close(fig)
    return str(path)


def outline(vertices, faces, axes, origin, scale, size):
    """Filled orthographic silhouette on (axes[0] right, axes[1] up) from an explicit origin."""
    w, h = size
    p = vertices[:, axes] - origin[list(axes)]
    q = np.stack([p[:, 0] * scale + 20, h - 20 - p[:, 1] * scale], 1)
    img = np.zeros((h, w), np.uint8)
    for tri in np.round(q[faces] * 4).astype(np.int32):
        cv2.fillPoly(img, [tri], 255, shift=2)
    return img


def shape_board(path, before, after, faces, axis, parts, lines, height=1000,
                legend='magenta = generated, blue = calibrated (canonical units)'):
    """Orthographic outlines from one origin: magenta = before (generated), blue = after; part ranges; decisions."""
    both = np.concatenate([before, after])
    origin = both.min(0)
    scale = (height - 40) / float(np.ptp(both[:, axis]))
    start, length = before[:, axis].min() - origin[axis], np.ptp(before[:, axis])
    level = lambda t: int(height - 20 - (start + t * length) * scale)
    panels = []
    for other in [k for k in range(3) if k != axis]:
        width = max(int(np.ptp(both[:, other]) * scale) + 40, 260)
        panel = np.full((height, width, 3), 255, np.uint8)
        for vertices, colour in ((before, MAGENTA), (after, BLUE)):
            contours, _ = cv2.findContours(outline(vertices, faces, (other, axis), origin, scale, (width, height)),
                                           cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(panel, contours, -1, colour, 1, cv2.LINE_AA)
        for part in parts:
            for t in part['range']:
                cv2.line(panel, (0, level(t)), (12, level(t)), (90, 90, 90), 1)
            cv2.putText(panel, part['name'], (14, level(np.mean(part['range'])) + 4), cv2.FONT_HERSHEY_SIMPLEX, .4,
                        (60, 60, 60), 1, cv2.LINE_AA)
        cv2.putText(panel, f'axis {other} (right) vs {axis} (up)', (6, 14), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 0), 1,
                    cv2.LINE_AA)
        panels.append(panel)
    width = 640  # text wraps at words to the measured width; the board grows to hold every line
    chars = int(10 * (width - 16) / cv2.getTextSize('abcdefghij', cv2.FONT_HERSHEY_SIMPLEX, .42, 1)[0][0])
    pieces = [piece for line in [legend] + lines for piece in (textwrap.wrap(line, chars, subsequent_indent='  ') or [''])]
    total = max(height, 32 + 17 * len(pieces))
    text = np.full((total, width, 3), 255, np.uint8)
    for k, piece in enumerate(pieces):
        cv2.putText(text, piece, (8, 22 + 17 * k), cv2.FONT_HERSHEY_SIMPLEX, .42, (20, 20, 20), 1, cv2.LINE_AA)
    panels = [cv2.copyMakeBorder(panel, 0, total - height, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for panel in panels]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.concatenate(panels + [text], 1), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return str(path)
