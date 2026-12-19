"""SAM3 video inference producing the public frame-aligned HDF5 mask contract.

The person is the union of what the person prompt finds in each frame. The object is one instance followed through
the whole video: SAM3 finds the object prompt's instances frame by frame, and its tracker, seeded at one frame, follows
that instance forward and backward through every frame. The seed is the strongest text detection (its box and the
point deepest inside it), or explicit anchors: frames with a pixel box and/or clicks, all of which the tracker keeps
to. A text detection alone misses the object in frames the concept does not recognise (lying flat, against a door of
its colour, half hidden) and unions every instance that matches; the tracker keeps the one object through them.

Writes <name>_masks_k0.h5 (group <name>: NNNNNN-k0.obj_rend_mask.png the tracked object, NNNNNN-k0.person_mask.png,
NNNNNN-k0.obj_text_mask.png what the text detection alone found) and object.json (the anchors; per frame the tracked
and the text-detected area).
"""
import argparse
import json
from pathlib import Path
import tempfile
import cv2
import h5py
import numpy as np


def seed(mask):
    """Tracker prompt from a detected mask: its box (labels 2, 3) and the point deepest inside it (label 1), in pixels."""
    ys, xs = np.nonzero(mask)
    inside = np.unravel_index(np.argmax(cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)), mask.shape)
    return dict(box=[int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
                points=[[int(inside[1]), int(inside[0])]], labels=[1])


def tracker_prompt(anchor, width, height):
    """add_prompt arguments for an anchor {frame, box?: [x0, y0, x1, y1], points?: [[x, y]...], labels?: [1|0...]}
    in pixels: the box first as two corner points (labels 2, 3), then the clicks, all relative to the frame."""
    clicks = list(anchor.get('points', []))
    points = ([anchor['box'][:2], anchor['box'][2:]] if anchor.get('box') else []) + clicks
    labels = ([2, 3] if anchor.get('box') else []) + list(anchor.get('labels', [1] * len(clicks)))
    if not points or len(labels) != len(points) or not set(labels) <= {0, 1, 2, 3}:
        raise ValueError('An anchor needs a box and/or clicks with one label each (1 on the object, 0 off it)')
    return dict(frame_index=int(anchor['frame']), obj_id=1, point_labels=labels,
                points=[[float(x) / width, float(y) / height] for x, y in points])


def directions(frame, count):
    """Propagation from a seed frame: forward from frame 0, or both ways otherwise (SAM3's
    reverse pass begins at start_frame_idx - 1 and relies on the forward pass to emit the seed
    frame itself, including when frame == count - 1)."""
    return 'forward' if frame == 0 else 'both'


def propagate(predictor, frames, prompts, direction='forward', start=None):
    """Yield (frame, outputs) once per frame of a fresh session with one prompt, or several (one per frame)."""
    session = predictor.handle_request({'type': 'start_session', 'resource_path': frames})['session_id']
    try:
        for prompt in prompts if isinstance(prompts, list) else [prompts]:
            predictor.handle_request({'type': 'add_prompt', 'session_id': session, **prompt})
        request = {'type': 'propagate_in_video', 'session_id': session, 'propagation_direction': direction}
        if start is not None:
            request['start_frame_index'] = start
        seen = set()
        for result in predictor.handle_stream_request(request):
            i = int(result['frame_index'])
            if i not in seen:
                seen.add(i)
                yield i, result['outputs']
    finally:
        predictor.handle_request({'type': 'close_session', 'session_id': session})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video', required=True)
    p.add_argument('--human_prompt', required=True)
    p.add_argument('--object_prompt', required=True)
    p.add_argument('--object_anchors', help='JSON [{"frame": f, "box": [x0, y0, x1, y1], "points": [[x, y]], "labels": [1]}]'
                   ' in pixels: seed the tracker instead of the strongest text detection')
    p.add_argument('--output_dir', required=True)
    p.add_argument('--checkpoint', required=True)
    a = p.parse_args()
    from sam3.model_builder import build_sam3_video_predictor
    out = Path(a.output_dir); out.mkdir(parents=True, exist_ok=True)
    video = Path(a.video)
    name = video.name.removesuffix('.0.color.mp4') if video.name.endswith('.0.color.mp4') else video.stem
    predictor = build_sam3_video_predictor(checkpoint_path=a.checkpoint, gpus_to_use=[0])
    try:
        with tempfile.TemporaryDirectory(prefix='sam3_frames_', dir=out) as temporary:
            cap = cv2.VideoCapture(str(video)); count = 0
            if not cap.isOpened(): raise ValueError(f'Cannot open video: {video}')
            try:
                while True:
                    ok, frame = cap.read()
                    if not ok: break
                    if not cv2.imwrite(str(Path(temporary)/f'{count:06d}.jpg'), frame):
                        raise IOError('Failed to write decoded SAM3 frame')
                    height, width = frame.shape[:2]; count += 1
            finally:
                cap.release()
            if not count: raise ValueError('No decoded frames')

            def found(outputs, obj_id=None):
                """The frame's masks (one per instance, or only obj_id's) and their probabilities."""
                masks = np.asarray(outputs['out_binary_masks'], dtype=bool)
                probs = np.asarray(outputs['out_probs'], float)
                if len(masks) and masks.shape[1:] != (height, width): raise ValueError('SAM3 mask grid changed')
                if obj_id is not None:
                    keep = np.asarray(outputs['out_obj_ids']) == obj_id
                    masks, probs = masks[keep], probs[keep]
                return masks, probs

            area = dict(tracked=[0] * count, text=[0] * count)
            with h5py.File(out/f'{name}_masks_k0.h5', 'w') as handle:
                group = handle.create_group(name)

                def run(suffix, prompt, direction='forward', start=None, obj_id=None):
                    """Write one mask per frame (the union of what the prompt finds); return the strongest instance."""
                    seen, best = set(), None                      # best: (probability, frame, mask)
                    for i, outputs in propagate(predictor, temporary, prompt, direction, start):
                        masks, probs = found(outputs, obj_id)
                        mask = masks.any(0) if len(masks) else np.zeros((height, width), bool)
                        group.create_dataset(f'{i:06d}-k0.{suffix}.png', data=mask.astype(np.uint8)*255, compression='gzip')
                        seen.add(i)
                        if suffix in ('obj_text_mask', 'obj_rend_mask'):
                            area['text' if suffix == 'obj_text_mask' else 'tracked'][i] = int(mask.sum())
                        for k in range(len(masks)):
                            if masks[k].any() and (best is None or probs[k] > best[0]):
                                best = (float(probs[k]), i, masks[k].copy())
                    if seen != set(range(count)):
                        raise ValueError(f'SAM3 returned {len(seen)}/{count} frames for {suffix}')
                    return best

                run('person_mask', {'frame_index': 0, 'text': a.human_prompt})
                best = run('obj_text_mask', {'frame_index': 0, 'text': a.object_prompt})
                if a.object_anchors:
                    anchors = [dict(anchor, source='explicit') for anchor in json.loads(a.object_anchors)]
                elif best is not None:
                    anchors = [dict(frame=best[1], probability=round(best[0], 4), source='strongest text detection', **seed(best[2]))]
                else:
                    anchors = []
                if not anchors:                                   # nothing found and no anchor: an empty object
                    for i in range(count):
                        group.create_dataset(f'{i:06d}-k0.obj_rend_mask.png', data=np.zeros((height, width), np.uint8), compression='gzip')
                else:
                    frames = sorted(int(anchor['frame']) for anchor in anchors)
                    if len(set(frames)) != len(frames) or not 0 <= frames[0] <= frames[-1] < count:
                        raise ValueError('Anchors need distinct frames inside the video')
                    run('obj_rend_mask', [tracker_prompt(anchor, width, height) for anchor in anchors],
                        directions(frames[0], count), frames[0], obj_id=1)
            (out/'object.json').write_text(json.dumps(dict(
                prompt=a.object_prompt, anchors=anchors, frames=count, tracked_area=area['tracked'], text_area=area['text'],
                method="one instance tracked forward and backward from the anchor by SAM3's tracker"), indent=1))
    finally:
        predictor.shutdown()


if __name__ == '__main__': main()
