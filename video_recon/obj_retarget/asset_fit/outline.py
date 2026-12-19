"""Local outline misfit of a published asset: where its outline leaves the image although the rest of it fits.

The contour pose fit tolerates a wrong part size by design (a part too big shows as a few pixels of excess, not as a
moved pose), and an IoU over the whole silhouette hides a part off by a few percent of the object: the large part
fits, the ends of the thin ones sit tens of pixels off, and the IoU stays high. Such an asset passes every whole-
silhouette check and the error surfaces only later, from structure points. Per set, at its first frame: the rendered
mesh silhouette against the object mask, people (dilated) and the image border left out; how far the rendering sticks
out of the mask and the mask out of the rendering (99th percentile of the distances, px), as a share of the mask's
diagonal. A part sized or placed wrong shows in every view, so the finding is on the median over the sets; the board
shows the worst set. The threshold is not tuned per object: it is the tolerance one still interval's samples agree
within; generated layouts that were wrong measured above it and the same objects, once fixed, below it.
"""
from pathlib import Path

import cv2
import numpy as np

from .fit import RayRenderer
from .sets import observation_slices
from .task import write

MISFIT = .05     # of the object's image size: the tolerance one still interval's samples agree within (object_refinement)
ROUTE = ('P9 seeds_review: open the misfit board. A wrong mask there: edit or reanchor the mask. A wrong pose: '
         'landmarks -> supported solution, or a calibration edit. A part sized or placed wrong: a shape or plan edit, '
         'or reopen the mesh with the board as evidence')
BRIDGE_ROUTE = ('P9 seeds_review: open the bridged-opening board. The mesh covers an interior background gap '
                'enclosed by the object mask (e.g., webbed/filled handle arch or cut-out grip). Confirm in the source '
                'frames; if real, carve a through-opening (asset_fit opening with "mode": "through") or reopen mesh')


def bridged_opening(rendered, mask, people, border=4, dilate=9, min_area_px=25, min_enclosed=0.75):
    """Detect enclosed interior regions where the rendered mesh fills a background hole inside the object mask.

    Category-agnostic topology check: finds connected components of `stick = rendered & ~mask & keep` whose
    1-ring boundary is surrounded on ALL 4 sides (left, right, top, bottom) and >= `min_enclosed` share
    by `mask` pixels — rejecting thin outer-edge slivers while detecting true enclosed interior holes.
    Returns (summary_dict, hole_mask).
    """
    keep = ~(cv2.dilate(people.astype(np.uint8), np.ones((dilate, dilate), np.uint8)) > 0)
    keep[:border] = keep[-border:] = False
    keep[:, :border] = keep[:, -border:] = False
    stick = (rendered & ~mask & keep).astype(np.uint8)
    mask_u8 = mask.astype(np.uint8)
    mask_area = max(int(mask_u8.sum()), 1)
    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(stick, connectivity=8)
    hole_mask = np.zeros_like(mask, dtype=bool)
    holes = []
    k3 = np.ones((5, 5), np.uint8)
    for cid in range(1, n_labels):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < min_area_px:
            continue
        comp = labels == cid
        ring = (cv2.dilate(comp.astype(np.uint8), k3) > 0) & ~comp
        ring_n = int(ring.sum())
        if ring_n < 8:
            continue
        ring_on_mask = ring & mask
        enclosed = float(ring_on_mask.sum()) / float(ring_n)
        if enclosed < min_enclosed:
            continue
        ys, xs = np.nonzero(ring_on_mask)
        cx, cy = float(centroids[cid, 0]), float(centroids[cid, 1])
        has_lr = bool((xs < cx - 1.5).any() and (xs > cx + 1.5).any())
        has_tb = bool((ys < cy - 1.5).any() and (ys > cy + 1.5).any())
        if not (has_lr and has_tb):
            continue
        hole_mask |= comp
        holes.append(dict(area_px=area, enclosed_share=round(enclosed, 3),
                          bbox=[int(stats[cid, cv2.CC_STAT_LEFT]), int(stats[cid, cv2.CC_STAT_TOP]),
                                int(stats[cid, cv2.CC_STAT_WIDTH]), int(stats[cid, cv2.CC_STAT_HEIGHT])]))
    total_px = int(hole_mask.sum())
    return dict(count=len(holes), total_px=total_px, share_of_mask=round(total_px / mask_area, 5), holes=holes), hole_mask


def bridged_board(video, frame, mask, rendered, people, hole_mask, row, path, size=640):
    """Zoomed crop highlighting enclosed interior filled openings (magenta) over the source frame."""
    from ..video_frames import read_frames
    h, w = mask.shape
    image = cv2.resize(read_frames(video, [int(frame)])[int(frame)], (w, h), interpolation=cv2.INTER_AREA)
    out = image.copy()
    out[people] = (.5 * out[people] + .5 * np.array([128, 128, 128])).astype(np.uint8)
    out[hole_mask] = (.25 * out[hole_mask] + .75 * np.array([230, 40, 230])).astype(np.uint8)
    for m, colour in ((mask, (60, 220, 60)), (rendered, (40, 40, 255))):
        contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, contours, -1, colour, 1)
    ys, xs = np.nonzero(hole_mask | mask)
    pad = 24
    x0, y0, x1, y1 = max(xs.min() - pad, 0), max(ys.min() - pad, 0), min(xs.max() + pad, w), min(ys.max() + pad, h)
    cut = out[y0:y1, x0:x1]
    f = size / max(cut.shape[:2])
    cut = cv2.resize(cut, (int(cut.shape[1] * f), int(cut.shape[0] * f)), interpolation=cv2.INTER_NEAREST)
    title = (f"{row['set']} f{frame}: {row['bridged']['count']} bridged opening(s), "
             f"{row['bridged']['total_px']} px ({100 * row['bridged']['share_of_mask']:.2f}% of mask); magenta=filled hole")
    bar = np.full((28, cut.shape[1], 3), 30, np.uint8)
    cv2.putText(bar, title[:120], (6, 19), cv2.FONT_HERSHEY_SIMPLEX, .44, (255, 255, 255), 1, cv2.LINE_AA)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.vstack([bar, cut]), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return str(path)


def misfit(rendered, mask, people, border=4, dilate=9):
    """Of one frame (boolean images): how far the rendering sticks out of the mask and the mask out of the rendering
    (99th percentile, px) where no person can hide the object and away from the image border, the IoU there, the
    mask's diagonal (px), and the pixels each way."""
    keep = ~(cv2.dilate(people.astype(np.uint8), np.ones((dilate, dilate), np.uint8)) > 0)
    keep[:border] = keep[-border:] = False
    keep[:, :border] = keep[:, -border:] = False
    to_mask = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 3)
    to_render = cv2.distanceTransform((~rendered).astype(np.uint8), cv2.DIST_L2, 3)
    stick, miss = rendered & ~mask & keep, mask & ~rendered & keep
    p99 = lambda d, where: float(np.percentile(d[where], 99)) if where.any() else 0.
    ys, xs = np.nonzero(mask)
    diagonal = float(np.hypot(np.ptp(xs), np.ptp(ys))) if len(xs) > 1 else 0.
    union = ((rendered | mask) & keep).sum()
    return dict(stick_px=round(p99(to_mask, stick), 1), miss_px=round(p99(to_render, miss), 1),
                iou=round(float((rendered & mask & keep).sum() / max(union, 1)), 3), diagonal_px=round(diagonal, 1),
                share=round(max(p99(to_mask, stick), p99(to_render, miss)) / diagonal, 4) if diagonal else None), (stick, miss)


def board(video, frame, mask, rendered, people, stick, miss, row, path, size=640):
    """The set's frame cut round the object: the mask's outline green, the mesh's red, where the mesh sticks out
    tinted red and where the image shows object the mesh misses tinted blue, people grey."""
    from ..video_frames import read_frames
    h, w = mask.shape
    image = cv2.resize(read_frames(video, [int(frame)])[int(frame)], (w, h), interpolation=cv2.INTER_AREA)
    out = image.copy()
    out[people] = (.5 * out[people] + .5 * np.array([128, 128, 128])).astype(np.uint8)
    out[stick] = (.4 * out[stick] + .6 * np.array([40, 40, 230])).astype(np.uint8)
    out[miss] = (.4 * out[miss] + .6 * np.array([230, 120, 40])).astype(np.uint8)
    for m, colour in ((mask, (60, 220, 60)), (rendered, (40, 40, 255))):
        contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, contours, -1, colour, 1)
    ys, xs = np.nonzero(mask | rendered)
    pad = 20
    x0, y0, x1, y1 = max(xs.min() - pad, 0), max(ys.min() - pad, 0), min(xs.max() + pad, w), min(ys.max() + pad, h)
    cut = out[y0:y1, x0:x1]
    f = size / max(cut.shape[:2])
    cut = cv2.resize(cut, (int(cut.shape[1] * f), int(cut.shape[0] * f)), interpolation=cv2.INTER_NEAREST)
    title = (f"{row['set']} f{frame}: mesh out {row['stick_px']} px, image beyond {row['miss_px']} px (p99) = "
             f"{100 * row['share']:.1f}% of size; green image, red mesh")
    bar = np.full((28, cut.shape[1], 3), 30, np.uint8)
    cv2.putText(bar, title, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1, cv2.LINE_AA)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.vstack([bar, cut]), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return str(path)


def run(record, task, sets, mesh, out):
    """Per posed set its misfit (at its first frame), the board of the worst, and a finding when the median share over
    the sets is MISFIT or more."""
    out = Path(out)
    slices = observation_slices(task, sets)
    videos = {s['id']: s['video'] for s in task['sources']}
    rows, worst, worst_bridge = [], None, None
    bridged_hits = 0
    for s in sets:
        src = s['source']
        pose = (record['poses'].get(src) or {}).get(s['id'])
        if pose is None or src not in slices:
            continue
        obs, where = slices[src]
        frame = int(s['frames'][0])
        i = where[frame]
        mask, people = obs['masks'][i] > 0, obs['people'][i] > 0
        h, w = mask.shape
        rendered = RayRenderer(mesh.vertices, mesh.faces, record['scales'][src], (w, h)).render(np.asarray(pose, float),
                                                                                               np.asarray(obs['K'][i], float))[0] > 0
        row, (stick, miss) = misfit(rendered, mask, people)
        bridge, hole_mask = bridged_opening(rendered, mask, people)
        row = dict(set=s['id'], source=src, frame=int(obs['frame_ids'][i]), bridged=bridge, **row)
        rows.append(row)
        if row['share'] is not None and (worst is None or row['share'] > worst[0]['share']):
            worst = (row, videos[src], mask, rendered, people, stick, miss)
        if bridge['count'] > 0 and bridge['total_px'] >= 40 and bridge['share_of_mask'] >= 0.002:
            bridged_hits += 1
            if worst_bridge is None or bridge['total_px'] > worst_bridge[0]['bridged']['total_px']:
                worst_bridge = (row, videos[src], mask, rendered, people, hole_mask)
    shares = [r['share'] for r in rows if r['share'] is not None]
    median = float(np.median(shares)) if shares else None
    boards, findings = [], []
    if worst is not None:
        row, video, mask, rendered, people, stick, miss = worst
        boards.append(board(video, row['frame'], mask, rendered, people, stick, miss, row, out / f"{row['set']}_outline.jpg"))
    if median is not None and median >= MISFIT:
        findings.append(dict(
            id='outline-misfit', angle='alignment', severity='high', median_share=round(median, 4), threshold=MISFIT,
            sets=rows, boards=boards,
            message=(f'Part of the outline sits {100 * median:.1f}% of the object\'s size off the image in the median set '
                     f'(worst {worst[0]["set"]}: the mesh {worst[0]["stick_px"]} px out of the mask, the mask '
                     f'{worst[0]["miss_px"]} px beyond the mesh) while the rest fits: a part sized or placed wrong, a wrong '
                     'pose, or a wrong mask there'),
            route=ROUTE))
    min_bridge_views = 2 if len(rows) >= 3 else 1
    if worst_bridge is not None and bridged_hits >= min_bridge_views:
        brow, bvid, bmask, brend, bppl, bhole = worst_bridge
        b_path = bridged_board(bvid, brow['frame'], bmask, brend, bppl, bhole, brow, out / f"{brow['set']}_bridged_opening.jpg")
        boards.append(b_path)
        findings.append(dict(
            id='bridged-opening', angle='topology', severity='high', views=bridged_hits, total_views=len(rows),
            worst_set=brow['set'], worst_px=brow['bridged']['total_px'], boards=[b_path],
            message=(f'Mesh fills an enclosed interior background hole in {bridged_hits}/{len(rows)} views '
                     f'(worst {brow["set"]}: {brow["bridged"]["total_px"]} px, {100 * brow["bridged"]["share_of_mask"]:.2f}% of mask): '
                     'likely a webbed/filled handle arch or cut-out grip that blocks finger wrapping'),
            route=BRIDGE_ROUTE))
    path = write(out / 'outline.json', dict(threshold=MISFIT, median_share=median, bridged_views=bridged_hits, sets=rows, boards=boards))
    return dict(record=path, rows=rows, median_share=median, findings=findings, boards=boards)
