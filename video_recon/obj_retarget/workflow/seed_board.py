"""A main-preparation check of one video's FP+SAM3 seed: source, unmasked seed overlay and pure seed mesh at the first,
middle, last and seed frames (or the frames asked for), with one fixed crop. Uses the object stage's Blender renderer.
`board` reads a workflow episode, `handoff_board` a handoff (the seed video_task/depth.py tracked on MoGe depth).

The board is evidence for the main conversation's own records; it never enters the handoff."""
from pathlib import Path
import time

import cv2
import numpy as np

from .io import read, write


def board(engine, episode, frames=None, output=None):
    deps = {k: engine.result(episode, k) for k in ('fp_sam', 'asset', 'observations')}
    return render(episode, engine.videos[episode]['video'], deps['observations']['path'], deps['asset'], deps['fp_sam'],
                  Path(output) if output else engine.ep(episode)/'seed_boards'/str(time.time_ns()), frames)


def handoff_board(handoff, output, frames=None):
    """The same board for a video's handoff (its seed, observations and asset)."""
    h = read(handoff)
    return render(h['episode_id'], h['video']['path'], h['observations']['path'], h['asset'], h['object_seed'],
                  output, frames)


def render(episode, video, observations, asset, seed, output, frames=None):
    from ..common import sha256
    from ..object_refinement.boards import common_crop
    from ..object_refinement.review import render_frames
    from ..object_refinement.visual import compose, tile
    from ..video_frames import SourceVideo
    started = time.monotonic()
    paths = dict(video=video, observations=observations, mesh=asset['mesh'])
    if asset.get('mesh_colors'):
        paths['mesh_colors'] = asset['mesh_colors']
    with np.load(seed['path'], allow_pickle=False) as z:
        motion = dict(z)
    with np.load(paths['observations'], allow_pickle=False) as obs:
        masks = obs['masks']
    n = len(motion['frame_ids'])
    frames = sorted(set(frames or {0, n // 2, n - 1, int(seed.get('initial_frame', 0))}))
    if any(not 0 <= f < n for f in frames):
        raise ValueError('Frames outside the video')
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    rendered, timing = render_frames(out, paths, motion, frames)
    cap = SourceVideo(paths['video'])
    W, H = int(cap.get(3)), int(cap.get(4))
    crop = common_crop(paths, [motion], frames, W, H, masks)
    rows, members = [], []
    try:
        for f in frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, src = cap.read()
            if not ok:
                raise ValueError(f'Cannot read source frame {f}')
            overlay, pure = compose(src, rendered[f])
            # the unmasked overlay shows gross pose and size errors even behind the person
            row = np.hstack([tile(im, crop, label, (600, 680)) for im, label in
                             ((src, f'SOURCE f{f}'), (overlay, 'FP+SAM3 SEED'), (pure, 'SEED MESH'))])
            path = out/f'frame_{f:06d}.jpg'
            cv2.imwrite(str(path), row, [cv2.IMWRITE_JPEG_QUALITY, 95])
            members.append(dict(frame=f, path=str(path), sha256=sha256(path)))
            rows.append(row)
    finally:
        cap.release()
    path = out/'board.jpg'
    cv2.imwrite(str(path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 95])
    packet = dict(episode_id=episode, seed=seed['path'], mesh=paths['mesh'], scale=float(motion['scale']),
                  frames=frames, members=members, board=str(path), board_sha256=sha256(path),
                  columns=['source', 'unmasked seed overlay', 'pure seed mesh'], crop=crop, render=timing,
                  failed_frames=seed.get('failed_frames', []),
                  unobserved_frames=seed.get('unobserved_frames', []),
                  seconds=round(time.monotonic() - started, 1), actually_viewed=False)
    write(out/'packet.json', packet)
    return dict(board=str(path), packet=str(out/'packet.json'), frames=frames, seconds=packet['seconds'],
                next='Open the board; note gross misses (wrong object, lost track, wrong size) in the main report, '
                     'never in the handoff')
