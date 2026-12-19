"""Boards for the agent, so it reads the hands from the video over time and from whole frames, not single small crops.

strips: per hand, source crops at evenly spaced frames over a range (a row of 7), with a solved hand drawn below each
        when one exists: what the agent writes the lines from (when the hand reaches, touches, holds, lets go; which
        side of the hand the camera sees; where on the object it is) and checks them against.
review: per flag of the structured timeline (checks.py), three whole frames (the flag's first, middle, last) with BOTH
        solved hands boxed (left blue, right red) and the object outlined (green), so the agent first sees which hand
        is where and which side of the body faces the camera; then six crops of the flagged hand, plain and solved."""
import json
from pathlib import Path
import textwrap

import cv2
import numpy as np
import torch

COL = {'left': (230, 120, 30), 'right': (40, 40, 230)}                 # BGR: left blue, right red
GREEN, ORANGE = (.35, .72, .35), (.95, .55, .3)


def text(img, s, at=(6, 18), scale=.5):
    cv2.putText(img, s, at, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, s, at, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def solved_vertices(bench, side, track, frames):
    """{frame: the solved hand's skin in the camera} for the frames the track covers."""
    if track is None or not Path(track).is_file():
        return {}
    f32 = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=bench.body.hands[side].device)
    with np.load(track, allow_pickle=False) as z, torch.no_grad():
        ids = {f: i for i, f in enumerate(z['frame_ids'])}
        keep = [f for f in frames if f in ids]
        if not keep:
            return {}
        idx = [ids[f] for f in keep]
        V = bench.body.hands[side].whole(f32(z['rows'][idx]), f32(z['rotation'][idx]), f32(z['position'][idx]), bench.s).cpu().numpy()
    return {f: v @ bench.poses[f][:3, :3].T + bench.poses[f][:3, 3] for f, v in zip(keep, V)}


def project(K, X):
    q = X @ K.T
    return q[:, :2] / q[:, 2:]


def body_wrist(bench, side, f):
    """Where the body-only pass puts the wrist in the image (bench pixels), or None."""
    from ..body import WRISTS
    if bench.arm_joints is None:
        return None
    return project(bench.K[f], bench.arm_joints[f, WRISTS[side]][None])[0]


def source_arms(bench):
    """Reuse one visibility assessment for every review window and both timeline strips."""
    if hasattr(bench, '_review_arms'):
        return bench._review_arms
    from .run import forearm_observations
    found = {}
    body = getattr(bench, 'sources', {}).get('body_only')
    if body and (Path(body).parent / 'keypoints.npz').is_file():
        inputs = json.loads((Path(bench.out) / 'handoff.json').read_text())
        with np.load(inputs['observations']['path'], allow_pickle=False) as data:
            masks = data['masks'] > 0
        for side in ('left', 'right'):
            found[side] = forearm_observations(bench, side, 0, len(bench.K) - 1, masks)
    bench._review_arms = found
    return found


def crops(bench, side, frames, V, size=200, span=2.6, label=None):
    """Use the identical crop for source and overlay, including the visible source wrist when a fit misses it."""
    from ..render import render
    observed = source_arms(bench).get(side)
    bounds, centres, extent = {}, {}, []
    for f in frames:
        wrist = observed['wrist_uv'][f] if observed is not None and observed['wrist_visible'][f] else None
        if f in V:
            uv = project(bench.K[f], V[f])
            centres[f] = np.median(uv, 0)
            hand_size = float(np.ptp(uv, 0).max())
            extent.append(hand_size)
            if wrist is not None:
                # Leave room beyond the wrist for fingers in any direction, including when the fit is on another limb.
                margin = max(hand_size, observed['tolerance_px'][f])
                bounds[f] = (np.minimum(uv.min(0), wrist - margin), np.maximum(uv.max(0), wrist + margin))
        else:
            wrist = body_wrist(bench, side, f) if wrist is None else wrist
            if wrist is not None:
                centres[f] = wrist
    typical = max(float(np.median(extent)) * span if extent else 120., 40.)
    plain, drawn = [], []
    for f in frames:
        if f not in centres:
            continue
        centre, side_px = centres[f], typical
        if f in bounds:
            low, high = bounds[f]
            side_px = max(typical, float((high - low).max()))
            centre = np.clip(centre, high - side_px / 2, low + side_px / 2)
        x0, y0 = centre - side_px / 2
        img = cv2.resize(cv2.imread(str(Path(bench.frames_dir) / f'{f:06d}.png')), tuple(bench.size))
        M = np.array([[size / side_px, 0, -x0 * size / side_px], [0, size / side_px, -y0 * size / side_px]])
        crop = cv2.warpAffine(img, M, (size, size), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        plain.append(text(crop.copy(), f'f{f} {side}' + (label(f) if label else '')))
        if f in V:
            K = bench.K[f]
            Kc = np.array([[K[0, 0] * size / side_px, 0, (K[0, 2] - x0) * size / side_px], [0, K[1, 1] * size / side_px, (K[1, 2] - y0) * size / side_px],
                           [0, 0, 1.]])
            obj = bench.object_vertices @ bench.poses[f][:3, :3].T + bench.poses[f][:3, 3]
            drawn.append(render([(obj, bench.object_faces, GREEN), (V[f], bench.body.hands[side].whole_faces, ORANGE)], Kc, np.eye(3), np.zeros(3),
                                (size, size), background=crop, alpha=.55))
        else:
            drawn.append(None)
    return plain, drawn


def grid(plain, drawn, per=7):
    """Rows of `per` crops, each with its solved row below (left out where nothing is solved)."""
    size = plain[0].shape[0]
    blank = np.full((size, size, 3), 255, np.uint8)
    solved = any(d is not None for d in drawn)
    rows = []
    for k in range(0, len(plain), per):
        t = plain[k:k + per] + [blank] * (per - len(plain[k:k + per]))
        rows.append(np.concatenate(t, 1))
        if solved:
            d = [blank if x is None else x for x in drawn[k:k + per]]
            rows.append(np.concatenate(d + [blank] * (per - len(d)), 1))
        rows.append(np.full((6, size * per, 3), 255, np.uint8))
    return np.concatenate(rows[:-1], 0)


def strip(bench, side, out, first, last, track=None, n=14, lines=()):
    """A hand's time strip over frames first..last (module doc); a crop inside a line's span is captioned with the
    line's number (#k, its place in the lines file)."""
    frames = sorted({int(round(x)) for x in np.linspace(first, last, n)})
    spans = [(k, l['span']) for k, l in enumerate(lines) if l['hand'] == side]
    label = lambda f: ''.join(f' #{k}' for k, (a, b) in spans if a <= f <= b)
    plain, drawn = crops(bench, side, frames, solved_vertices(bench, side, track, frames), label=label)
    if plain:
        cv2.imwrite(str(out), grid(plain, drawn), [cv2.IMWRITE_JPEG_QUALITY, 88])


def compare_plans(bench, side, frame, plans, output):
    """Give every plan the same source crop and non-source view."""
    from ..render import look_at, render

    size = 280
    hands = [(name, solved_vertices(bench, side, path, [frame]).get(frame), status) for name, path, status in plans]
    present = [v for _, v, _ in hands if v is not None]
    if not present:
        return False
    cloud = np.concatenate(present)
    k = bench.K[frame]
    uv = project(k, cloud)
    observed = source_arms(bench).get(side)
    if observed is not None and observed['wrist_visible'][frame]:
        uv = np.concatenate([uv, [observed['wrist_uv'][frame]]])
    centre = (uv.max(0) + uv.min(0)) / 2
    crop_size = max(float(np.ptp(uv, axis=0).max()) * 1.45, 40.)
    origin = centre - crop_size / 2
    factor = size / crop_size
    transform = np.array([[factor, 0, -origin[0] * factor], [0, factor, -origin[1] * factor]])
    source = cv2.resize(cv2.imread(str(bench.frames_dir / f'{frame:06d}.png')), bench.size)
    crop = cv2.warpAffine(source, transform, (size, size), borderMode=cv2.BORDER_REPLICATE)
    source_k = np.vstack((transform, [0, 0, 1.])) @ k
    pose = bench.poses[frame]
    obj = bench.object_vertices @ pose[:3, :3].T + pose[:3, 3]
    view = np.array([[size, 0., size / 2], [0., size, size / 2], [0., 0., 1.]])
    step = max(float(np.linalg.norm(np.ptp(cloud, 0))), 0.06 * bench.s)
    r, t = look_at((cloud.max(0) + cloud.min(0)) / 2, [1., -.25, -0.35], step * 1.55, [0., -1., 0.])
    rows = []
    for name, v, status in hands:
        meshes = [(obj, bench.object_faces, GREEN)]
        if v is not None:
            meshes.append((v, bench.body.hands[side].whole_faces, ORANGE))
        overlay = render(meshes, source_k, np.eye(3), np.zeros(3), (size, size), bench.device, background=crop, alpha=.55)
        other = render(meshes, view, r, t, (size, size), bench.device)
        label = text(np.full((24, 3 * size, 3), 30, np.uint8), f'{name} | {status} | source / overlay / side view')
        rows.extend((label, np.hstack((text(crop.copy(), f'f{frame} {side}'), overlay, other))))
    if not cv2.imwrite(str(output), np.vstack(rows)):
        raise OSError(output)
    return True


def review(bench, side, a, b, out, tracks, note=''):
    """A board for one flag of one hand over frames a..b (module doc); tracks: {'left': npz, 'right': npz}."""
    n = len(bench.K)
    whole = sorted({a, (a + b) // 2, b})
    near = sorted({int(round(x)) for x in np.linspace(max(0, a - 5), min(n - 1, b + 5), 6)})
    V = {s: solved_vertices(bench, s, t, sorted(set(whole) | set(near))) for s, t in tracks.items()}
    observed = source_arms(bench).get(side)
    k = bench.frame_size[0] / bench.size[0]
    row = []
    for f in whole:
        img = cv2.imread(str(Path(bench.frames_dir) / f'{f:06d}.png'))
        K = bench.K[f].copy(); K[:2] *= k
        obj = bench.object_vertices @ bench.poses[f][:3, :3].T + bench.poses[f][:3, 3]
        cv2.polylines(img, [cv2.convexHull(np.round(project(K, obj)).astype(np.int32))], True, (60, 200, 60), 2, cv2.LINE_AA)
        for s, Vs in V.items():
            if f in Vs:
                uv = project(K, Vs[f])
                (x0, y0), (x1, y1) = uv.min(0).astype(int) - 6, uv.max(0).astype(int) + 6
                cv2.rectangle(img, (x0, y0), (x1, y1), COL[s], 3)
                cv2.putText(img, 'L' if s == 'left' else 'R', (x0, max(y0 - 6, 20)), cv2.FONT_HERSHEY_SIMPLEX, 1., COL[s], 3, cv2.LINE_AA)
        if observed is not None and observed['wrist_visible'][f]:
            point = tuple(np.rint(observed['wrist_uv'][f] * k).astype(int))
            radius = max(4, round(observed['tolerance_px'][f] * k))
            cv2.circle(img, point, radius, (0, 0, 0), 6, cv2.LINE_AA)
            cv2.circle(img, point, radius, (0, 255, 255), 3, cv2.LINE_AA)
        img = cv2.resize(img, (int(img.shape[1] * 420 / img.shape[0]), 420))
        img = text(img, f'f{f}  (L blue, R red, object green)', (8, 26), .7)
        if observed is not None and observed['wrist_visible'][f]:
            text(img, f'yellow: source wrist ({side})', (8, 50), .58)
        row.append(img)
    top = np.concatenate(row, 1)
    plain, drawn = crops(bench, side, near, V.get(side, {}), size=230, span=2.4)
    parts = [top]
    if plain:
        blank = np.full_like(plain[0], 255)
        rows = [np.concatenate(plain, 1)]
        if any(d is not None for d in drawn):
            rows.append(np.concatenate([blank if d is None else d for d in drawn], 1))
        strip_img = np.concatenate(rows, 0)
        parts.append(strip_img)
    width = max(img.shape[1] for img in parts)
    board = np.concatenate([cv2.copyMakeBorder(img, 0, 0, 0, width - img.shape[1], cv2.BORDER_CONSTANT,
                                               value=(255, 255, 255)) for img in parts], 0)
    if note:
        char_width = cv2.getTextSize('W', cv2.FONT_HERSHEY_SIMPLEX, .6, 1)[0][0]
        lines = [line for paragraph in note.splitlines()
                 for line in textwrap.wrap(paragraph, max(1, (width - 16) // char_width))]
        head = np.full((10 + 25 * len(lines), width, 3), 30, np.uint8)
        for i, line in enumerate(lines):
            text(head, line, (8, 22 + 25 * i), .6)
        board = np.concatenate([head, board], 0)
    cv2.imwrite(str(out), board, [cv2.IMWRITE_JPEG_QUALITY, 88])


def review_windows(timeline):
    """Group only identical source-and-overlay views. Keep every unresolved question and its original span."""
    windows = {}
    for side, segments in timeline['hands'].items():
        for segment in segments:
            span = segment['span']
            for flag in segment['flags']:
                if flag.get('confirmed'):
                    continue
                frames = flag['frames'] or span
                a, b = frames[0], frames[-1]
                if flag['what'] == 'side_weak':
                    a, b = max(min(frames) - 3, span[0]), min(max(frames) + 3, span[1])
                window = windows.setdefault((side, a, b), dict(side=side, frames=[a, b],
                    board=f'{side}_{a}-{b}_flags.jpg', flags=[]))
                window['flags'].append(dict(span=span, **flag))
    return list(windows.values())


def review_flags(bench, out_dir, who='agent'):
    """Render each distinct window once with all its questions. With who=None also write the complete index."""
    out_dir = Path(out_dir)
    timeline = json.loads((out_dir / 'timeline.json').read_text())
    tracks = {s: out_dir / f'{s}.npz' for s in ('left', 'right')}
    folder = out_dir / 'review'
    folder.mkdir(exist_ok=True)
    made = []
    windows = review_windows(timeline)
    for window in windows:
        flags = window['flags']
        if who is not None and not any(f['who'] == who for f in flags):
            continue
        side, (a, b) = window['side'], window['frames']
        path = folder / window['board']
        notes = [f"{side} f{a}-{b}"] + [f"{f['who']} / {f['what']}: {f['ask']}" for f in flags]
        review(bench, side, a, b, path, tracks, note='\n'.join(notes))
        made.append(str(path))
    if who is None:
        (folder / 'index.json').write_text(json.dumps(windows, ensure_ascii=False, indent=1))
    return made
