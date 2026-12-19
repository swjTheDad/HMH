"""The camera's focal length: DA3's and MoGe's estimates from the images, and the one the scene uses.

Both models read a focal length from the pictures, and both miss. On 46 clips with known intrinsics (three datasets,
14 cameras: rooms with whole people in them, and table-top close-ups):
- DA3 ran long: median +6.5%, worst +21%.
- MoGe ran short: median -11%, worst -18%. In the rooms it was within 3.5% on every clip.
- The geometric mean of the two stayed within 10% on every clip, with a mean error of 3.8%.

So the geometric mean is the default. A focal that is off makes the scene sideways too narrow or too wide for its
depth: the person, sized by depth, then disagrees with the object and the floor, sized by their image extent.

A camera that does not zoom has one focal length, so each estimate is its median over the video's frames.
Only K changes: DA3's depth and camera poses are kept, which is exact for a still camera. For a moving camera the poses
were solved with DA3's focal; the evidence records how far the camera turns, so the reviewer can see it.

evidence(K_da3, size, moge_index) -> both medians (pixels of `size`), their spreads over the frames, their ratio, the
geometric mean.
choose(evidence, choice) -> the focal for 'geo', 'da3', 'moge', or a number of pixels of `size`.
"""
import json
from pathlib import Path

import numpy as np

CHOICES = ('geo', 'da3', 'moge')


def moge_focal(index, width):
    """Per-frame focal lengths of a MoGe run (adapters/moge3.py), in pixels of an image `width` wide."""
    rows = json.loads(Path(index).read_text())['frames']
    out = []
    for row in rows:
        with np.load(row['path'], allow_pickle=False) as z:
            k = np.asarray(z['intrinsics'], float)
            normalized = bool(z['intrinsics_normalized']) if 'intrinsics_normalized' in z.files else True
            native = float(z['image_size'][0]) if 'image_size' in z.files else None
        if not normalized and not native:
            raise ValueError('MoGe intrinsics in pixels need the image size they belong to')
        out.append(k[0, 0] * (width if normalized else width / native))
    return np.asarray(out)


def spread(values):
    values = np.asarray(values, float)
    return float(np.percentile(values, 90) / np.percentile(values, 10))


def evidence(K_da3, size, moge_index=None, c2w=None):
    K = np.asarray(K_da3, float)
    if K.ndim != 3 or K.shape[1:] != (3, 3) or not np.isfinite(K).all() or (K[:, 0, 0] <= 0).any():
        raise ValueError('DA3 intrinsics must be finite (n, 3, 3) with a positive focal length')
    da3 = K[:, 0, 0]
    out = dict(size=[int(size[0]), int(size[1])], da3=float(np.median(da3)), da3_spread=spread(da3), frames=len(K))
    if c2w is not None:
        R = np.asarray(c2w, float)[:, :3, :3]
        turn = np.degrees(np.arccos(np.clip((np.einsum('ij,nij->n', R[0], R) - 1) / 2, -1, 1)))
        out['camera_turn_deg'] = float(turn.max())
    if moge_index:
        moge = moge_focal(moge_index, size[0])
        if not len(moge) or not np.isfinite(moge).all() or (moge <= 0).any():
            raise ValueError('MoGe focal lengths must be finite and positive')
        out.update(moge=float(np.median(moge)), moge_spread=spread(moge), moge_frames=len(moge),
                   da3_over_moge=float(np.median(da3) / np.median(moge)),
                   geo=float(np.sqrt(np.median(da3) * np.median(moge))))
    return out


def choose(found, choice='geo'):
    """The focal length (pixels of found['size']) for a choice; 'geo' falls back to DA3 when MoGe is missing."""
    if isinstance(choice, (int, float)) and not isinstance(choice, bool):
        if not np.isfinite(choice) or choice <= 0:
            raise ValueError('A given focal length must be a positive number of pixels')
        return float(choice), 'given'
    if choice not in CHOICES:
        raise ValueError(f'focal must be one of {CHOICES} or a number of pixels')
    if choice != 'da3' and 'moge' not in found:
        if choice == 'moge':
            raise ValueError('No MoGe run to take the focal length from')
        return found['da3'], 'da3 (no MoGe run)'
    return float(found[choice]), choice


def rescaled(K, focal):
    """K with its focal lengths scaled so the median fx is `focal` (fy keeps its ratio to fx; the centre stays)."""
    K = np.asarray(K, float).copy()
    factor = focal / float(np.median(K[:, 0, 0]))
    K[:, 0, 0] *= factor
    K[:, 1, 1] *= factor
    return K, factor
