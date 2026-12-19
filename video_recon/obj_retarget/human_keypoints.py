"""How much bigger the prepared body is drawn than the person in the image, from 2D body keypoints.

Human3R places its body by the head and its own camera. Reproducing that projection in the observation camera keeps
any size error of Human3R's overlay. On three clips with ground truth, the overlay was 11-13% bigger than the person;
the keypoints of the true body fitted at 0.99-1.01. The depth calibration then scales the body about the camera,
which keeps the projection, so the error went straight into the person's size.

Per frame with enough confident keypoints, `factor` fits the 2D scale that best maps the body's projected joints onto
the keypoints, with a free shift and weighted by the scores. It returns a = 1/scale: how many times further along its
rays the body must move to look as big as the person. Only the body joints are used (shoulders, elbows, wrists, hips,
knees, ankles); SMPL-X and the COCO detector share them. The video gets one value: the median over the frames.

One value per video, not per frame. On a clip with ground truth, per-frame values smoothed over 15 or 61 frames made
the body's track worse: the person's error went from 9.9 to 16-17 cm. A single value improved it to 9.2 cm and
brought the feet from 20 cm under the floor to 8 cm.
"""
import numpy as np

COCO_BODY = tuple(range(5, 17))                      # shoulders, elbows, wrists, hips, knees, ankles
SMPLX_BODY = (16, 17, 18, 19, 20, 21, 1, 2, 4, 5, 7, 8)


def project(points, K):
    uv = points @ K.T
    return uv[..., :2] / uv[..., 2:]


def scale_fit(projected, keypoints, weights):
    """The 2D scale s (free shift) that best maps `projected` onto `keypoints`, weighted."""
    w = weights / weights.sum()
    p = projected - (w[:, None] * projected).sum(0)
    k = keypoints - (w[:, None] * keypoints).sum(0)
    return float((w * (p * k).sum(1)).sum() / max((w * (p * p).sum(1)).sum(), 1e-12))


def factor(joints, K, keypoints, scores, min_score=.5, min_joints=6, min_frames=10):
    """The video's size factor a (move the body a times further) and its evidence; factor None when too few frames."""
    joints, K = np.asarray(joints, float), np.asarray(K, float)
    keypoints, scores = np.asarray(keypoints, float), np.asarray(scores, float)
    n = len(joints)
    if K.shape != (n, 3, 3) or keypoints.shape != (n, 17, 2) or scores.shape != (n, 17):
        raise ValueError('Joints, cameras and keypoints must cover the same frames')
    per_frame = np.full(n, np.nan)
    before, after = np.full(n, np.nan), np.full(n, np.nan)
    for i in range(n):
        w = scores[i, list(COCO_BODY)]
        good = w >= min_score
        if good.sum() < min_joints:
            continue
        w = np.where(good, w, 0.)
        p = project(joints[i][list(SMPLX_BODY)], K[i])
        k = keypoints[i, list(COCO_BODY)]
        s = scale_fit(p, k, w)
        if not np.isfinite(s) or s <= 0:
            continue
        per_frame[i] = 1 / s
        c = (w[:, None] * p).sum(0) / w.sum()
        shift = (w[:, None] * k).sum(0) / w.sum() - c
        before[i] = np.median(np.linalg.norm(p + shift - k, axis=1)[good])
        after[i] = np.median(np.linalg.norm(c + (p - c) * s + shift - k, axis=1)[good])
    used = np.isfinite(per_frame)
    record = dict(frames=n, frames_used=int(used.sum()), min_score=min_score, min_joints=min_joints,
                  per_frame=[None if not np.isfinite(x) else round(float(x), 4) for x in per_frame])
    if used.sum() < min_frames:
        return None, dict(record, reason=f'only {int(used.sum())} frames with {min_joints}+ confident body keypoints')
    a = float(np.median(per_frame[used]))
    return a, dict(record, factor=a, p10_p90=np.percentile(per_frame[used], [10, 90]).round(4).tolist(),
                   shape_residual_px_before=float(np.median(before[used])), shape_residual_px_after=float(np.median(after[used])))


def moved(points, centres, a):
    """Every frame's points moved a times further along the ray through that frame's centre (the size the image shows,
    the shape and the image position of the centre kept)."""
    return np.asarray(points, float) + (a - 1) * np.asarray(centres, float)[:, None, :]
