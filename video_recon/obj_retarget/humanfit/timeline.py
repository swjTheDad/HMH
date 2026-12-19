"""One hand's whole hold in time, for an agent to read before it decides how the hand holds (docs/HUMANFIT.md, Time).

A hold's frames do not show the hand equally: where the object turns, the hand on it is seen from other sides, and
the moment of taking hold often shows best what later hides. A thumb on a box's top face is in sight while the box
is lifted and out of sight once the box turns that face away; generated references and later readings then show a
flat hand. So the agent reads the hold as a whole: where the
hand is clearest, what it shows there, what hides it later and by what.

The board: every `step`-th frame from the approach to the release, cropped round the hand where the body-only pass
puts it (the person's own left or right, so another hand's reading does not stand in for it), enlarged without new
detail, each with its state; and a row of frames round the person with both arms drawn from the shoulder (L, R), to
tell the hands apart. Two hands near each other are easily taken for each other, by the reader and by the readings:
a hand behind the object while the other lies on its front face, both read on the visible one. A tile marked "L=R?" is a frame whose left and right readings lie on one hand; follow the arms to tell whose.

    python -B -m obj_retarget.humanfit timeline BENCH [--side S] [--hold ID]"""
from pathlib import Path

import cv2
import numpy as np

from .body import ELBOWS, FINGER_BASE, SHOULDERS, WRISTS

TILE = 240
SIDES = ('left', 'right')
COLOURS = {'left': (60, 200, 255), 'right': (255, 160, 60)}                  # BGR: L yellow, R blue


def hand_centres(bench):
    """Per side, (frames, 2) source pixels of the hand's middle (the wrist and its middle finger's base) and the hand's
    length there (pixels), from the body-only pass."""
    with np.load(bench.sources['body_only'], allow_pickle=False) as z:
        joints = z['joints_camera'].astype(float)
    k = bench.frame_size[0] / bench.size[0]
    out = {}
    for side in SIDES:
        wrist, middle = joints[:, WRISTS[side]], joints[:, FINGER_BASE[side] + 3]
        project = lambda x: np.stack([(bench.K[f] @ x[f])[:2] / (bench.K[f] @ x[f])[2] for f in range(len(x))]) * k
        w, m = project(wrist), project(middle)
        out[side] = ((w + m) / 2, 2.2 * np.linalg.norm(m - w, axis=1))
    return out


def arms(bench):
    """Per side, (frames, 4, 2) source pixels of the shoulder, the elbow, the wrist and the hand's middle (body-only)."""
    with np.load(bench.sources['body_only'], allow_pickle=False) as z:
        joints = z['joints_camera'].astype(float)
    k = bench.frame_size[0] / bench.size[0]
    out = {}
    for side in SIDES:
        idx = [SHOULDERS[side], ELBOWS[side], WRISTS[side]]
        x = np.concatenate([joints[:, idx], (joints[:, [WRISTS[side]]] + joints[:, [FINGER_BASE[side] + 3]]) / 2], 1)
        uv = np.einsum('fij,fpj->fpi', np.asarray(bench.K, float), x)
        out[side] = uv[..., :2] / uv[..., 2:] * k
    return out


def same_hand(bench, near=.5):
    """Frames whose left and right readings (the body-only pass's AnyHand) lie on one hand: their keypoints within
    `near` of the smaller one's size apart. One of the two is of the other hand."""
    from .holds import borrowed_readings
    by = {}
    for r in borrowed_readings(bench):
        by.setdefault(int(r['frame']), {})[r['side']] = np.asarray(r['keypoints'], float)
    out = set()
    for f, d in by.items():
        if len(d) == 2:
            a, b = d['left'], d['right']
            size = min(np.ptp(a, 0).max(), np.ptp(b, 0).max())
            if np.median(np.linalg.norm(a - b, axis=1)) <= near * max(size, 1.):
                out.add(f)
    return out


def person(image, arm, width):
    """The frame round the person's arms (shoulders to hands, both sides), each arm drawn from its shoulder."""
    pts = np.concatenate([arm['left'], arm['right']])
    lo, hi = pts.min(0), pts.max(0)
    half = max(90., .65 * float((hi - lo).max()))
    image = image.copy()
    for side in SIDES:
        p = arm[side].round().astype(int)
        cv2.polylines(image, [p.reshape(-1, 1, 2)], False, COLOURS[side], 3, cv2.LINE_AA)
        cv2.circle(image, tuple(p[2]), 7, COLOURS[side], 2, cv2.LINE_AA)
        cv2.putText(image, side[0].upper(), tuple(p[3] + [10, 0]), cv2.FONT_HERSHEY_SIMPLEX, 1., COLOURS[side], 3, cv2.LINE_AA)
    c = (lo + hi) / 2
    return cv2.resize(crop(image, c, half, size=None), (width, width), interpolation=cv2.INTER_AREA)


def board(bench, side, hold, path, step=None, margin=None):
    """The hold's time board (module docstring). hold: a holds.find row (side, frames); the approach before it and the
    release after it run along (the hand's states next to the hold), up to `margin` frames each side."""
    a, b = hold['frames']
    states = bench.states[side]
    margin = margin if margin is not None else max(8, (b - a) // 4)
    lo, hi = a, b
    while lo > 0 and a - lo < margin and states[lo - 1] not in ('free',):
        lo -= 1
    lo = max(0, min(lo, a - 4))
    while hi < len(states) - 1 and hi - b < margin and states[hi + 1] not in ('free',):
        hi += 1
    hi = min(len(states) - 1, max(hi, b + 4))
    step = step or max(1, -(-(hi - lo + 1) // 40))                 # about 40 tiles
    centres, lengths = hand_centres(bench)[side]
    both = same_hand(bench)
    tiles = []
    for f in range(lo, hi + 1, step):
        image = cv2.imread(str(bench.frames_dir / f'{f:06d}.png'))
        half = max(40., 1.4 * float(np.median(lengths[max(lo, f - 5):f + 6])))
        c = centres[f]
        tiles.append(tag(crop(image, c, half), f'f{f} {states[f]}' + (' L=R?' if f in both else '')))
    cols = 8
    while len(tiles) % cols:
        tiles.append(np.full((TILE, TILE, 3), 255, np.uint8))
    grid = np.concatenate([np.concatenate(tiles[i:i + cols], 1) for i in range(0, len(tiles), cols)], 0)
    whole = []
    traced = arms(bench)
    for f in np.linspace(lo, hi, 6).round().astype(int):          # round the person: which hand is which
        image = cv2.imread(str(bench.frames_dir / f'{f:06d}.png'))
        whole.append(tag(person(image, {s: traced[s][f] for s in SIDES}, grid.shape[1] // 6), f'f{f}'))
    row = np.concatenate(whole, 1)
    row = np.pad(row, ((0, 0), (0, grid.shape[1] - row.shape[1]), (0, 0)), constant_values=255)
    head = np.full((26, grid.shape[1], 3), 255, np.uint8)
    cv2.putText(head, f"{side} hand, hold f{a}-{b} ({hold['id']}): approach to release every {step} frame(s); L=R?: both "
                      f"readings on one hand. Below: the arms from the shoulder, L the person's left (yellow), R the right (blue)",
                (6, 18), cv2.FONT_HERSHEY_SIMPLEX, .5, (20, 20, 20), 1, cv2.LINE_AA)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.concatenate([head, grid, row], 0), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return path


def crop(image, c, half, size=TILE):
    x0, y0, s = int(round(c[0] - half)), int(round(c[1] - half)), int(round(2 * half))
    big = cv2.copyMakeBorder(image, s, s, s, s, cv2.BORDER_CONSTANT, value=(40, 40, 40))
    out = big[y0 + s:y0 + 2 * s, x0 + s:x0 + 2 * s]
    return out if size is None else cv2.resize(out, (size, size), interpolation=cv2.INTER_CUBIC)


def tag(image, text):
    image = image.copy()
    cv2.putText(image, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1, cv2.LINE_AA)
    return image
