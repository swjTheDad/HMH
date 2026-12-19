"""Explicit, source-reviewed image-region exclusions on a derived SAM3 file.

Useful for mirrors or other independently observed distractors. Never edit raw
network output, invent positive pixels, or infer a review from mask size.
"""
from pathlib import Path
import shutil

import cv2
import h5py
import numpy as np

from .cache import materialize, implementation
from .common import sha256, write_json
from .video_frames import read_frames


def select(sources, selection, cache_root):
    if (not str(selection.get('reviewer') or '').strip()
            or not selection.get('notes') or selection.get('video_sha256') != sha256(sources['video'])):
        raise ValueError('Mask exclusions require a source-bound actual review and notes')
    evidence = selection.get('evidence', [])
    if not evidence or not selection.get('regions'):
        raise ValueError('Mask exclusions require original-frame evidence and explicit regions')
    cap = cv2.VideoCapture(sources['video'])
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    frames = [e.get('frame_id') for e in evidence]
    if any(type(i) is not int or not 0 <= i < n for i in frames):
        raise ValueError('Mask selection evidence identity changed')
    decoded = read_frames(sources['video'], frames)
    try:
        for item in evidence:
            frame = item.get('frame_id')
            path = Path(item['path'])
            if type(frame) is not int or not 0 <= frame < n or sha256(path) != item.get('sha256'):
                raise ValueError('Mask selection evidence identity changed')
            original = decoded[frame]
            image = cv2.imread(str(path))
            if image is None or image.shape != original.shape or not np.array_equal(image, original):
                raise ValueError('Mask selection evidence must be an exact original full-resolution frame')
    finally:
        decoded.clear()
    regions = []
    for region in selection['regions']:
        bounds = region.get('range_frame_ids', [])
        polygon = np.asarray(region.get('polygon_xy', []), float)
        targets = region.get('targets', [])
        if (len(bounds) != 2 or any(type(i) is not int for i in bounds) or not 0 <= bounds[0] <= bounds[1] < n
                or polygon.ndim != 2 or polygon.shape[1:] != (2,) or len(polygon) < 3
                or not np.isfinite(polygon).all() or np.any(polygon < 0)
                or np.any(polygon[:, 0] >= w) or np.any(polygon[:, 1] >= h)
                or not targets or not set(targets) <= {'object', 'person'} or not region.get('reason')):
            raise ValueError('Declare valid pixel polygons, frame ranges, targets and observed reasons')
        if not any(bounds[0] <= e['frame_id'] <= bounds[1] for e in evidence):
            raise ValueError('Each excluded interval requires actually reviewed source evidence')
        excluded = np.zeros((h, w), np.uint8)
        cv2.fillPoly(excluded, [np.rint(polygon).astype(np.int32)], 1)
        regions.append((bounds, targets, excluded.astype(bool)))
    raw = Path(sources['masks'])
    inputs = dict(raw_sha256=sha256(raw), video_sha256=selection['video_sha256'],
                  group=sources['mask_group'], kid=sources.get('mask_kid', 0), selection=selection,
                  code=implementation('mask_selection.py'))
    def build(dest):
        output = dest / 'selected_masks.h5'
        shutil.copyfile(raw, output)
        changes = []
        with h5py.File(output, 'r+') as handle:
            group = handle[sources['mask_group']]
            for frame in range(n):
                row = dict(frame_id=frame)
                for target, suffix in [('object', 'obj_rend_mask'), ('person', 'person_mask')]:
                    name = f'{frame:06d}-k{sources.get("mask_kid", 0)}.{suffix}.png'
                    mask = group[name][:]
                    if mask.shape != (h, w):raise ValueError('Raw masks do not match the source grid')
                    before = int(np.count_nonzero(mask))
                    for bounds, targets, excluded in regions:
                        if bounds[0] <= frame <= bounds[1] and target in targets:mask[excluded] = 0
                    group[name][...] = mask
                    row[target + '_removed_pixels'] = before - int(np.count_nonzero(mask))
                changes.append(row)
        write_json(dest / 'selection.json', dict(inputs=inputs, raw_masks=str(raw),
                    derived_masks_sha256=sha256(output), changes=changes,
                    policy='Only explicitly reviewed excluded pixels removed; raw network file unchanged; no visual acceptance inferred'))
    output = materialize(cache_root, 'mask_selection', inputs, build)
    return dict(sources, raw_masks=str(raw), masks=str(output / 'selected_masks.h5'),
                mask_selection=str(output / 'selection.json'))
