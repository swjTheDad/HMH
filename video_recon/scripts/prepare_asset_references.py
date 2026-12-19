"""Extract source RGB crops and mask diagnostics for asset reference selection.

This does not inpaint or invent pixels. Image edits are supplied separately.
"""
import argparse
import json
from pathlib import Path

import cv2
import h5py
import numpy as np
from PIL import Image, ImageDraw


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video', required=True)
    p.add_argument('--masks', required=True)
    p.add_argument('--group', required=True)
    p.add_argument('--frames', required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    ids = sorted(set(int(v) for v in a.frames.split(',')))
    cap = cv2.VideoCapture(a.video)
    decoded = {}
    frame_id = 0
    while frame_id <= max(ids):
        ok, bgr = cap.read()
        if not ok:
            raise ValueError(f'Cannot sequentially decode frame {frame_id}')
        if frame_id in ids:
            decoded[frame_id] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        frame_id += 1
    cap.release()
    records, panels = [], []
    with h5py.File(a.masks, 'r') as h:
        group = h[a.group]
        for frame_id in ids:
            rgb = decoded[frame_id]
            mask = group[f'{frame_id:06d}-k0.obj_rend_mask.png'][:] > 0
            yy, xx = np.where(mask)
            if not len(xx):
                raise ValueError(f'Empty object mask: {frame_id}')
            margin = max(16, int((xx.max()-xx.min()+1)*0.12))
            x0, x1 = max(0, int(xx.min())-margin), min(rgb.shape[1], int(xx.max())+margin+1)
            y0, y1 = max(0, int(yy.min())-margin), min(rgb.shape[0], int(yy.max())+margin+1)
            crop = Image.fromarray(rgb[y0:y1, x0:x1])
            crop.save(a.output/f'frame_{frame_id:04d}_rgb.png')
            Image.fromarray(mask[y0:y1, x0:x1].astype(np.uint8)*255).save(a.output/f'frame_{frame_id:04d}_mask.png')
            panel = Image.new('RGB', (480, 220), '#eeeeee')
            shown = crop.copy(); shown.thumbnail((456, 178))
            panel.paste(shown, ((480-shown.width)//2, 32+(178-shown.height)//2))
            ImageDraw.Draw(panel).text((12, 10), f'Original frame {frame_id} | {crop.width}x{crop.height}', fill='black')
            panels.append(panel)
            records.append(dict(frame_id=frame_id, bbox_xyxy=[x0,y0,x1,y1],
                                original_rgb=f'frame_{frame_id:04d}_rgb.png',
                                observed_mask=f'frame_{frame_id:04d}_mask.png'))
    columns = 3
    sheet = Image.new('RGB', (480*columns, 220*((len(panels)+columns-1)//columns)), 'white')
    for i, panel in enumerate(panels): sheet.paste(panel, ((i%columns)*480, (i//columns)*220))
    sheet.save(a.output/'source_contact_sheet.jpg', quality=95)
    (a.output/'sources.json').write_text(json.dumps(dict(video=a.video,masks=a.masks,group=a.group,frames=records),indent=2)+'\n')
    print(a.output/'source_contact_sheet.jpg')


if __name__ == '__main__':
    main()
