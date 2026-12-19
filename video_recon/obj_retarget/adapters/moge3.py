"""Isolated MoGe v3 worker: native source frames -> point/depth/normal/mask NPZs.

Intrinsics are normalized, points are in each frame's camera coordinates. This
is not a temporally registered trajectory and does not replace DA3 cameras.
"""
from pathlib import Path
import argparse
import cv2
import numpy as np
from ..workflow.io import write
from ..video_frames import SourceVideo


def frame_ids(count, stride=1):
    if type(stride) is not int or stride < 1:
        raise ValueError('frame_stride must be a positive integer')
    return sorted(set([*range(0, count, stride), count-1]))


def pack(prediction, native_size, frame):
    arrays = {k: v for k, v in prediction.items() if k in ('points', 'depth', 'mask', 'normal', 'intrinsics')}
    if not {'points', 'depth', 'mask', 'intrinsics'} <= arrays.keys():
        raise ValueError('MoGe v3 output is incomplete')
    h, w = arrays['depth'].shape
    if (arrays['points'].shape != (h,w,3) or arrays['mask'].shape != (h,w) or
            arrays['intrinsics'].shape != (3,3) or not np.isfinite(arrays['intrinsics']).all()):
        raise ValueError('MoGe v3 array shapes/intrinsics are invalid')
    valid = arrays['mask'].astype(bool)
    if not np.isfinite(arrays['points'][valid]).all() or not np.isfinite(arrays['depth'][valid]).all():
        raise ValueError('Nonfinite MoGe geometry in valid pixels')
    return dict(arrays, frame_id=np.asarray(frame), native_size=np.asarray(native_size),
                image_size=np.asarray([w,h]), intrinsics_normalized=np.asarray(True))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video', required=True); p.add_argument('--output', required=True)
    p.add_argument('--checkpoint', required=True); p.add_argument('--frames', required=True)
    p.add_argument('--num-tokens', type=int, default=2400)
    p.add_argument('--refine-steps', type=int, default=3)
    a = p.parse_args()
    ids = [int(x) for x in a.frames.split(',')]
    if not ids or ids != sorted(set(ids)) or min(ids)<0 or a.num_tokens<=0 or a.refine_steps<0:
        raise ValueError('Invalid frame list or MoGe settings')
    import torch
    from moge.model.v3 import MoGeModel
    torch.set_num_threads(4)
    state = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
    model = MoGeModel(**state['model_config'])
    model.load_state_dict(state['model'], strict=True); del state
    model = model.cuda().eval()
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    cap = SourceVideo(a.video); records = []
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, ids[0]); current = ids[0]
        for frame in ids:
            while current < frame:
                if not cap.grab(): raise ValueError('Cannot skip source frame')
                current += 1
            ok, bgr = cap.read(); current += 1
            if not ok: raise ValueError(f'Cannot decode frame {frame}')
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            x = torch.from_numpy(rgb.copy()).cuda().float().permute(2,0,1)/255
            with torch.inference_mode():
                pred = model.infer(x, num_tokens=a.num_tokens, refine_steps=a.refine_steps, use_fp16=True)
            arrays = pack({k:v.cpu().numpy() for k,v in pred.items()}, bgr.shape[1::-1], frame)
            name = f'{frame:06d}.npz'; np.savez_compressed(out/name, **arrays)
            records.append(dict(frame=frame, file=name))
            print(f'frame={frame} complete', flush=True)
    finally:
        cap.release()
    write(out/'index.json', dict(schema='moge3-frames/v1', video=a.video, frames=records,
          num_tokens=a.num_tokens, refine_steps=a.refine_steps, intrinsics='normalized',
          coordinates='per-frame camera; not registered across frames', resize=False))


if __name__ == '__main__': main()
