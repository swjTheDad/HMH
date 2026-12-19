"""Small loss helpers shared by the fit and the track."""
import numpy as np
import torch


def spread_points(points, count, seed=0):
    """Farthest-point subset of indices (even coverage of a surface)."""
    rng = np.random.default_rng(seed)
    chosen = [int(rng.integers(len(points)))]
    distance = np.linalg.norm(points - points[chosen[0]], axis=1)
    for _ in range(min(count, len(points)) - 1):
        chosen.append(int(distance.argmax()))
        distance = np.minimum(distance, np.linalg.norm(points - points[chosen[-1]], axis=1))
    return np.asarray(chosen)


def silhouette_targets(people, object_mask, cover_points, margin=2, seed=0):
    """Distance (px) outside person-or-object per pixel, and person pixels to cover (n, M, 2) + weights."""
    from scipy.ndimage import binary_dilation, distance_transform_edt
    ring = np.ones((2 * margin + 1, 2 * margin + 1), bool)
    outside = np.stack([distance_transform_edt(~binary_dilation(p | o, ring)) for p, o in zip(people, object_mask)])
    rng = np.random.default_rng(seed)
    cover, weight = np.zeros((len(people), cover_points, 2)), np.zeros((len(people), cover_points))
    for f, (p, o) in enumerate(zip(people, object_mask)):
        ys, xs = np.nonzero(p & ~binary_dilation(o, ring))
        if len(ys):
            pick = rng.choice(len(ys), size=min(cover_points, len(ys)), replace=False)
            cover[f, :len(pick)] = np.c_[xs[pick], ys[pick]]
            weight[f, :len(pick)] = 1.
    return outside, cover, weight


def robust(r2, limit=9.):
    """Squared residual that saturates at limit: evidence that is far off (a swapped side) stops pulling."""
    return r2 / (1 + r2 / limit)


def linear_tail(r2):
    """Squared residual near zero, linear far out: far-off silhouette parts still pull back."""
    return 2 * (torch.sqrt(1 + r2) - 1)


def masked_mean(x, w):
    return (x * w).sum() / w.sum().clamp(min=1.)


def soft_min(x, dim, temperature=.005):
    return -temperature * torch.logsumexp(-x / temperature, dim=dim)
