"""Canonical video/depth/mask observations, independent of geometry and humans."""
from contextlib import closing
import hashlib
from pathlib import Path

import cv2
import h5py
import numpy as np
from scipy.ndimage import gaussian_filter1d

from .common import sha256, write_json
from .adapters.da3 import read as read_da3
from .adapters.sam3 import read_frame
from .threaded_io import ordered


def mean_absolute_difference(a, b):
    """mean(|a - b|) of two images, the value np.mean(np.abs(a.astype(float) - b)) gives. For two 8-bit images of one
    shape it is computed in integers: every |a - b| and every partial sum of them is a whole number far below 2**53,
    so the float sum is exact in any order and both ways give the same total over the same count. A full-size frame
    took 50 ms in floats."""
    if a.dtype == np.uint8 and b.dtype == np.uint8 and a.shape == b.shape and a.ndim in (2, 3) and a.size:
        return float(cv2.absdiff(a, b).sum(dtype=np.int64)) / a.size
    return float(np.mean(np.abs(a.astype(float) - b)))


def object_depth(masks, depth, conf, sigma):
    """Reliable object depth pixels (eroded object mask, upper 65 % of the confidence), their
    median depth per frame, and that median filled and smoothed over time (center_depth)."""
    n = len(masks)
    measured_depth = []
    reliable = np.zeros_like(masks)
    for i in range(n):
        valid = (masks[i] > 0) & np.isfinite(depth[i]) & (depth[i] > 0) & np.isfinite(conf[i])
        eroded = cv2.erode(valid.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        valid = eroded if eroded.sum() >= 12 else valid
        if valid.any():
            valid &= conf[i] >= np.quantile(conf[i][valid], 0.35)
        reliable[i] = valid
        measured_depth.append(float(np.median(depth[i][valid])) if valid.any() else np.nan)
    measured_depth = np.array(measured_depth)
    good = np.isfinite(measured_depth)
    if good.sum() < 2:
        nonempty = int(np.count_nonzero(masks.sum((1, 2))))
        raise ValueError(f"Insufficient valid object depth observations: {int(good.sum())}/{n} valid-depth frames, "
                         f"{nonempty}/{n} nonempty object masks. Review source masks/depth; preserve predictions and repair in a new input version.")
    filled = np.interp(np.arange(n), np.where(good)[0], measured_depth[good])
    return reliable, measured_depth, gaussian_filter1d(filled, sigma, mode="nearest")


def build(c):
    src = c["sources"]
    da3 = Path(src["da3_dir"])
    depth, conf, k, e = read_da3(da3)
    n, dh, dw = depth.shape
    if not np.isfinite(k).all() or not np.isfinite(e).all() or (k[:, [0, 1], [0, 1]] <= 0).any():
        raise ValueError("Invalid DA3 cameras")
    w, h = c["image_size"]
    k[:, 0] *= w / dw
    k[:, 1] *= h / dh
    w2c = np.tile(np.eye(4), (n, 1, 1))
    w2c[:, :3] = e
    c2w = np.linalg.inv(w2c)
    cap = cv2.VideoCapture(src["video"])
    fps = cap.get(cv2.CAP_PROP_FPS)
    native_size = [int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))]
    if not cap.isOpened() or fps <= 0:
        raise ValueError("Cannot open source video or read its frame rate")
    rgb, masks, people, hashes, da3_rgb_errors = [], [], [], [], []
    frame_files = sorted(Path(src["da3_rgb_dir"]).glob("*.png"))
    if len(frame_files) != n:
        raise ValueError("DA3 source frame count does not match prediction arrays")
    # the frames DA3 saw, read and decoded by a few threads ahead of the loop (one after the other, a full-size PNG
    # on the network filesystem took 150 ms): the same images in the same order
    references = ordered(cv2.imread, [str(p) for p in frame_files])
    with h5py.File(src["masks"], "r") as f, closing(references):
        group = f[src["mask_group"]]
        for i in range(n):
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Video ended before DA3 frame {i}")
            reference = next(references)
            if reference is None:
                raise ValueError(f"Missing DA3 RGB source {frame_files[i]}")
            comparison = cv2.resize(frame, (reference.shape[1], reference.shape[0]))
            error = mean_absolute_difference(comparison, reference)
            da3_rgb_errors.append(error)
            if error > 3:
                raise ValueError(f"DA3/video frame alignment mismatch at {i}: MAE={error:.2f}")
            if c.get("integrity_mode") != "stat":
                hashes.append(hashlib.sha256(frame.tobytes()).hexdigest())
            rgb.append(cv2.cvtColor(cv2.resize(frame, (w, h)), cv2.COLOR_BGR2RGB))
            obj_mask, person_mask = read_frame(group, i, native_size, [w,h], src.get('mask_kid', 0))
            masks.append(obj_mask)
            people.append(person_mask)
        if cap.read()[0]:
            raise ValueError("Video has more frames than DA3 predictions")
    cap.release()
    masks, people = np.stack(masks), np.stack(people)
    depth = np.stack([cv2.resize(a, (w, h)) for a in depth])
    conf = np.stack([cv2.resize(a, (w, h)) for a in conf])
    reliable, measured_depth, smooth = object_depth(masks, depth, conf, c["initialize"]["depth_smoothing_sigma"])
    reliable_counts = reliable.reshape(n, -1).sum(1).tolist()
    good = np.isfinite(measured_depth)
    arrays = dict(rgb=np.stack(rgb), masks=masks, people=people, depth=depth, conf=conf,
                  reliable=reliable, K=k, c2w=c2w, measured_depth=measured_depth,
                  center_depth=smooth, frame_ids=np.arange(n), fps=np.array(fps))
    paths = [Path(src["video"]), Path(src["masks"])]
    paths.extend(da3 / f"{name}.npy" for name in ["depth", "conf", "intrinsics", "extrinsics"])
    manifest = dict(
        frames=n, fps=fps, native_size=native_size, image_size=[w, h], da3_size=[dw, dh],
        da3_model=src["da3_model"], da3_preprocess=src["da3_preprocess"],
        frame_mapping="sequential video frame i = DA3 array i = SAM3 six-digit frame i",
        da3_rgb_mae_max=max(da3_rgb_errors), unique_video_frames=len(set(hashes)) if hashes else None,
        frame_sha256=hashes or None, integrity_mode=c.get("integrity_mode","sha256"), reliable_depth_pixels=reliable_counts,
        depth_missing_frames=np.where(~good)[0].tolist(),
        empty_mask_frames=np.where(masks.sum((1, 2)) == 0)[0].tolist(),
        source_sha256=({str(p): sha256(p) for p in paths} if c.get("integrity_mode") != "stat" else {}),
        mask_policy="all components retained; person minus object is a potential occluder")
    return arrays, manifest
