"""CARI4D SAM3 HDF5 layout adapter; instance/camera identifier is configurable."""
import cv2
import numpy as np


def diagnose(path, group, kid=0):
    """Read-only mask health, before expensive dependent models or depth fitting.

    Empty frames may be legitimate occlusions. Fewer than two nonempty object
    frames cannot support this pipeline; never silently pick a different target.
    """
    import h5py
    with h5py.File(path, 'r') as handle:
        masks = handle[group]
        suffix = f'-k{kid}.obj_rend_mask.png'
        names = sorted(name for name in masks if name.endswith(suffix))
        counts = [int(np.count_nonzero(masks[name][:])) for name in names]
    frame_ids = [int(name.split('-')[0]) for name in names]
    nonempty = [frame for frame, count in zip(frame_ids, counts) if count]
    return dict(frames=len(names), nonempty_object_frames=len(nonempty),
                nonempty_frame_ids=nonempty,
                empty_frame_ids=[frame for frame, count in zip(frame_ids, counts) if not count],
                foreground_pixels=counts,
                status='needs_source_review' if len(nonempty) < 2 else 'mask_content_present',
                scope='Mask presence only; not instance, contour or visual acceptance')


def read_frame(group, frame, native_size, size, kid=0):
    result = []
    for suffix in ['obj_rend_mask', 'person_mask']:
        name = f'{frame:06d}-k{kid}.{suffix}.png'
        if name not in group:
            raise ValueError(f'Missing SAM3 frame: {name}')
        mask = group[name][:].astype(np.uint8)
        if mask.shape != (native_size[1], native_size[0]):
            raise ValueError('SAM3 masks must use the original full-frame video grid')
        result.append(cv2.resize(mask, tuple(size), interpolation=cv2.INTER_NEAREST))
    return result
