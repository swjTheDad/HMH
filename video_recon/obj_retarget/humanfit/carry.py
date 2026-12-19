"""A bench hand carried with the object over its hold, against the source (docs/HUMANFIT.md, Carry).

A hand that holds does not move on the object, so a hand placed at one frame predicts every other frame of its hold:
where it is in the image, and which of its parts the object hides there. Carried over the hold it is checked against
what the frames show: the hand it explains, the parts it says the object hides where the image shows none. A hand
placed where it took hold, with its thumb on a box's top, carried to the frames where the box has turned puts the thumb
behind it, where the source shows none; hands read in those frames put it in front. Where a carried hand drifts off the image the
hand moved on the object there (or its pose is off): another key in that stretch, with the same relation.

Per frame three tiles round the hand: the source; what the camera sees of the object and the hand (the object hides
the hand behind it; digits coloured: thumb red, index orange, middle yellow, ring blue, pinky violet); the hand alone
over the source (x-ray). Above: how far the hand lands from the frame's reading (hand sizes) and the share of each
digit the object hides. Curves: the same per frame for several hands, to see which holds where.

    python -B -m obj_retarget.humanfit carry BENCH NAME [--frames A B] [--compare NAME2,NAME3]"""
from pathlib import Path

import cv2
import numpy as np
import torch

from .body import DIGITS

TILE = 260


def posed(hand):
    with torch.no_grad():
        v, _ = hand.posed()
    return v.cpu().numpy()


def owners(hand):
    out = np.full(len(hand.mano.parts['palm']), 'palm', dtype=object)
    for g, m in hand.mano.parts.items():
        if g != 'palm':
            out[m.cpu().numpy()] = g
    return out


def hidden(bench, vertices, owner, frame):
    """Per part (each digit and the palm), the share of its skin the object hides from the camera at a frame."""
    P = np.asarray(bench.poses[frame])
    origin = -(P[:3, :3].T @ P[:3, 3])
    rays = vertices - origin
    far = np.linalg.norm(rays, axis=1)
    hit = np.asarray(bench.geo.hits(origin, rays / far[:, None]))
    behind = hit < far - .003 * bench.s
    return {g: float(behind[owner == g].mean()) for g in (*DIGITS, 'palm')}


def readings_by_frame(bench, side):
    from .holds import borrowed_readings, on_the_object
    return {int(r['frame']): r for r in borrowed_readings(bench) if r['side'] == side and on_the_object(bench, r)}


def measures(bench, hand, frames, by=None):
    """Per frame: how far the carried hand lands from the frame's reading (hand sizes; None without one) and the share
    of each digit the object hides."""
    from .holds import carried
    by = readings_by_frame(bench, hand.key['side']) if by is None else by
    off = carried(bench, hand, frames, by)
    v, owner = posed(hand), owners(hand)
    return {int(f): dict(off=None if f not in off else round(off[f], 2), hidden={g: round(x, 2) for g, x in hidden(bench, v, owner, f).items()})
            for f in frames}


def board(bench, hand, frames, path, by=None):
    """The board (module docstring) for one hand over the frames; returns the per-frame measures."""
    from .keys import DIGIT_COLOURS
    from .render import render
    rows_, m = [], measures(bench, hand, frames, by)
    v, owner = posed(hand), owners(hand)
    faces = hand.mano.faces
    sx = bench.frame_size[0] / bench.size[0]
    W, H = bench.frame_size
    for f in frames:
        P, K = np.asarray(bench.poses[f]), np.asarray(bench.K[f]).copy()
        K[:2] *= sx
        cam = lambda x: x @ P[:3, :3].T + P[:3, 3]
        hv = cam(v)
        image = cv2.imread(str(bench.frames_dir / f'{f:06d}.png'))
        hand_scene = [(hv, faces[owner[faces[:, 0]] == g], c) for g, c in DIGIT_COLOURS.items() if (owner[faces[:, 0]] == g).any()]
        seen = render(bench.object_meshes(cam(bench.object_vertices)) + hand_scene, K, np.eye(3), np.zeros(3), (W, H), bench.device,
                      background=image, alpha=.75)
        xray = render(hand_scene, K, np.eye(3), np.zeros(3), (W, H), bench.device, background=image, alpha=.75)
        uv = hv @ K.T
        uv = uv[:, :2] / uv[:, 2:]
        c, half = uv.mean(0), max(60., 1.6 * float(np.ptp(uv, 0).max()))
        h = m[f]['hidden']
        names = (f"f{f} source" + (f"  off {m[f]['off']:.2f}" if m[f]['off'] is not None else ''),
                 'hidden: ' + ' '.join(f'{g[0].upper()}{100 * h[g]:.0f}' for g in DIGITS), 'x-ray')
        tiles = []
        for im, name in zip((image, seen, xray), names):
            tiles.append(tag(cut(im, c, half), name))
        rows_.append(np.concatenate(tiles, 1))
    cols = 2
    while len(rows_) % cols:
        rows_.append(np.full_like(rows_[0], 255))
    grid = np.concatenate([np.concatenate(rows_[i:i + cols], 1) for i in range(0, len(rows_), cols)], 0)
    head = np.full((26, grid.shape[1], 3), 255, np.uint8)
    cv2.putText(head, f"{hand.key['name']} carried with the object: source | the camera's view (the object hides what is behind it) "
                      f"| x-ray. off: from the frame's reading, hand sizes; hidden: % of each digit (T I M R P) the object hides",
                (6, 18), cv2.FONT_HERSHEY_SIMPLEX, .45, (20, 20, 20), 1, cv2.LINE_AA)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.concatenate([head, grid], 0), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return m


def curves(bench, hands, frames, path, by=None):
    """Per frame, for several hands: how far each lands from the frame's reading and how much of its thumb the object
    hides. Which hand holds where; where none does, the hand moved on the object."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True)
    out = {}
    for hand in hands:
        m = measures(bench, hand, frames, by)
        out[hand.key['name']] = m
        f = [g for g in frames if m[g]['off'] is not None]
        ax[0].plot(f, [m[g]['off'] for g in f], '.-', label=hand.key['name'])
        ax[1].plot(frames, [m[g]['hidden']['thumb'] for g in frames], '-', label=hand.key['name'])
    ax[0].set_ylabel('off the reading\n(hand sizes)'); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
    ax[1].set_ylabel('thumb hidden\nby the object'); ax[1].set_xlabel('frame'); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=100); plt.close(fig)
    return out


def cut(image, c, half):
    x0, y0, s = int(round(c[0] - half)), int(round(c[1] - half)), int(round(2 * half))
    big = cv2.copyMakeBorder(np.ascontiguousarray(image), s, s, s, s, cv2.BORDER_CONSTANT, value=(40, 40, 40))
    return cv2.resize(big[y0 + s:y0 + 2 * s, x0 + s:x0 + 2 * s], (TILE, TILE), interpolation=cv2.INTER_CUBIC)


def tag(image, text):
    image = image.copy()
    cv2.putText(image, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1, cv2.LINE_AA)
    return image
