"""A humanfit run as one MP4: per frame the source with the fit over it, the scene from the side and from the front
at an angle, and both hands up close; a header with the frame, each hand's state and the hand keys.

python -B -m obj_retarget.humanfit video RUN OUT.mp4 [--frames A B]  (frames at the clip's average rate; the
video_task render stage retimes it to the source's own timestamps)"""
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

PANEL = 360


def tag(image, text):
    image = image.copy()
    cv2.rectangle(image, (0, 0), (image.shape[1], 22), (30, 30, 30), -1)
    cv2.putText(image, text, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
    return image


def comparison_box(clip):
    """A fixed source crop that includes the observed person and object throughout the shot."""
    union = np.any(clip.people, axis=0) | np.any(clip.object_mask, axis=0)
    y, x = np.where(union)
    size = np.asarray(clip.frame_size)
    if not len(x):
        return np.zeros(2, int), size
    factor = size / np.asarray(clip.size)
    lo = np.array([x.min(), y.min()]) * factor
    hi = (np.array([x.max(), y.max()]) + 1) * factor
    margin = np.maximum(.1 * (hi - lo), 12)
    return np.maximum(0, np.floor(lo - margin)).astype(int), np.minimum(size, np.ceil(hi + margin)).astype(int)


def comparison_frame(scene, frame, box, device):
    """Raw source and actual fitted meshes in identical source-camera crops."""
    from .render import render as rasterize
    x0, y0 = box[0]
    x1, y1 = box[1]
    full_size = np.asarray(scene.clip.frame_size)
    extent = box[1] - box[0]
    zoom = min(720 / extent[0], 620 / extent[1])
    size = tuple(map(int, np.maximum(1, np.rint(extent * zoom))))
    K = scene.clip.K[frame].copy()
    K[:2] *= (full_size / np.asarray(scene.clip.size))[:, None]
    K[:2, 2] -= box[0]
    K[:2] *= (np.asarray(size) / extent)[:, None]
    source = cv2.resize(scene.frame(frame)[y0:y1, x0:x1], size)
    colors = dict(left=(.99, .56, .21), right=(.77, .35, .90))
    meshes = scene.meshes(frame, floor=True, hand_colors=colors)
    fitted = rasterize(meshes, K, np.eye(3), np.zeros(3), size, device=device)
    scene._frames.pop(frame, None)
    return np.concatenate([tag(source, 'SOURCE'), tag(fitted, 'SMPL-X   L orange   R violet   object green')], 1)


def render(run, out, frames=None, device='cuda', title=None, layout='boards', summary_path=None):
    """Write the MP4 of run (a humanfit output folder) to out; frames: (first, last) or all."""
    from .body import load_body_or_archived
    from .boards import Scene, fit_to
    from .clip import Clip
    run = Path(run)
    summary = json.loads(Path(summary_path or run / 'summary.json').read_text()); src = summary['clip']['sources']
    title = title or f"{Path(src['session']).parent.name}  humanfit {run.name}"
    if layout not in ('boards', 'comparison'):
        raise ValueError('Video layout must be boards or comparison')
    tmp = Path(tempfile.mkdtemp(prefix='humanfit_video_'))
    try:
        settings = summary.get('options', {})
        clip = Clip.from_session(src['session'], src['object_motion'], tmp / 'scene', settings.get('depth'), src.get('parts', False),
                                 src.get('contact_mesh'), recover=settings.get('recover', False),
                                 complete_legs=settings.get('complete_legs', False), need_keypoints=False)
        from .pipeline import parts_motion
        clip.strap_lines = parts_motion(run / 'parts_motion.npz')[0]
        with np.load(run / 'motion.npz', allow_pickle=False) as z:
            motion_data = dict(z)
        clip.valid = motion_data['human_valid'] if 'human_valid' in motion_data else clip.valid
        if 'shape' in motion_data:
            clip.betas = motion_data['shape'][0]
        body = load_body_or_archived(clip, motion_data, device)
        scene = Scene(clip, body, motion_data)
        keys = {(k['side'], k['frame']) for k in json.loads((run / 'keys.json').read_text())['keys']}
        first, last = frames or (0, clip.n - 1)
        box = comparison_box(clip) if layout == 'comparison' else None
        for i, f in enumerate(range(first, last + 1)):
            if box is not None:
                frame = comparison_frame(scene, f, box, device)
            else:
                source = fit_to(scene.source(f, None, 2 * PANEL, alpha=.5), 600, 2 * PANEL)
                views = [tag(fit_to(scene.side(f, PANEL), 400, PANEL, 245), 'camera view turned 90 deg'),
                         tag(fit_to(scene.side(f, PANEL, -35.), 400, PANEL, 245), 'camera view turned 35 deg')]
                hands = []
                for side in ('left', 'right'):
                    if not clip.valid[f]:
                        hands.append(tag(np.full((PANEL, 400, 3), 245, np.uint8), f'{side} hand: no person in the frame'))
                        continue
                    state = 'holds' if clip.holding(side)[f] else str(clip.hands[side][f])
                    key = ' KEY' if (side, f) in keys else ''
                    hands.append(tag(fit_to(scene.hand_close(f, side, PANEL)[0], 400, PANEL, 245), f'{side} hand: {state}{key}'))
                frame = np.concatenate([source, np.concatenate(views, 0), np.concatenate(hands, 0)], 1)
            head = np.full((30, frame.shape[1], 3), 30, np.uint8)
            cv2.putText(head, f"{title}  frame {f}/{clip.n - 1}", (8, 21), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1,
                        cv2.LINE_AA)
            cv2.imwrite(str(tmp / f'{i:06d}.jpg'), np.concatenate([head, frame], 0), [cv2.IMWRITE_JPEG_QUALITY, 92])
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', f'{clip.fps:.6f}', '-i', str(tmp / '%06d.jpg'),
                        '-c:v', 'libx264', '-threads', '4', '-pix_fmt', 'yuv420p', '-crf', '20', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2',
                        str(out)], check=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return dict(path=str(out), frames=last - first + 1, fps=clip.fps)
