"""How far a mask's boundary lies from the object's edge in the image, and the mask corrected by it.

Along each boundary point's outward normal, the mask's boundary is where the smoothed mask falls through one half
and the image's edge is the outermost strong colour step within `pick` of it (a local peak of the colour gradient
at least half the strongest; sub-pixel, a parabola through the peak): an object's own colour bands lie inside its
outline, so the strongest step is not always the outline. The offset is the mask's boundary minus the image's
edge: positive where the mask reaches past the object. Points next to a person or the image border, or without a
clear colour step, are not used. A mask is then corrected by moving its whole boundary inwards by a given offset,
at sub-pixel precision (a soft mask from the signed distance to the boundary).
"""
import cv2
import numpy as np
from scipy.ndimage import map_coordinates


def boundary_points(mask, people=None, margin=4):
    """(xs, ys, outward unit normals) of the mask's inner boundary pixels, away from people and the border."""
    sm = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.)
    gy, gx = np.gradient(sm)
    edge = mask & ~cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    if people is not None:
        edge &= ~(cv2.dilate(people.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
    edge[:margin] = edge[-margin:] = False
    edge[:, :margin] = edge[:, -margin:] = False
    ys, xs = np.nonzero(edge)
    n = -np.stack([gx[ys, xs], gy[ys, xs]], 1)
    ok = np.linalg.norm(n, axis=1) > 1e-3
    return xs[ok], ys[ok], n[ok] / np.linalg.norm(n[ok], axis=1, keepdims=True)


def offsets(mask, rgb, xs, ys, normals, reach=3.5, pick=2.5, step=.25, min_contrast=24.):
    """Per point: mask boundary minus image edge along the outward normal (pixels), NaN where unclear."""
    mask = mask.astype(bool)
    sm = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.)
    s = np.arange(-reach, reach + step / 2, step)
    px, py = xs[:, None] + s[None] * normals[:, :1], ys[:, None] + s[None] * normals[:, 1:]
    m = map_coordinates(sm, [py, px], order=1)
    c = np.stack([map_coordinates(rgb[..., k].astype(np.float32), [py, px], order=1) for k in range(3)], -1)
    rows = np.arange(len(xs))
    below = m < .5
    first = np.argmax(below, axis=1)
    i0 = np.clip(first - 1, 0, len(s) - 2)
    a, b = m[rows, i0], m[rows, i0 + 1]
    at_mask = s[i0] + (a - .5) / np.maximum(a - b, 1e-6) * step
    grad = np.linalg.norm(np.gradient(c, step, axis=1), axis=2)
    peaks = np.zeros_like(grad, bool)
    peaks[:, 1:-1] = (grad[:, 1:-1] >= grad[:, :-2]) & (grad[:, 1:-1] > grad[:, 2:])
    peaks &= (grad >= .5 * grad.max(1, keepdims=True)) & (np.abs(s[None] - at_mask[:, None]) <= pick)
    has_peak = peaks.any(1)
    j = np.clip(len(s) - 1 - np.argmax(peaks[:, ::-1], axis=1), 1, len(s) - 2)   # the outermost
    g0, g1, g2 = grad[rows, j - 1], grad[rows, j], grad[rows, j + 1]
    curve = g0 - 2 * g1 + g2
    at_image = s[j] + .5 * (g0 - g2) / np.where(np.abs(curve) > 1e-6, curve, -1e-6) * step
    k = lambda shift: np.clip(np.round((at_image + shift - s[0]) / step).astype(int), 0, len(s) - 1)
    contrast = np.linalg.norm(c[rows, k(1.5)] - c[rows, k(-1.5)], axis=1)
    good = below.any(1) & (first > 0) & has_peak & (contrast >= min_contrast)
    return np.where(good, at_mask - at_image, np.nan)


def corrected(mask, offset):
    """The mask with its boundary moved inwards by `offset` pixels (outwards when negative), as a soft mask in
    [0, 1] (sub-pixel), and its binary half."""
    mask = mask.astype(bool)
    inside = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5) - .5
    outside = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5) - .5
    signed = np.where(mask, inside, -outside)
    soft = np.clip(.5 + signed - offset, 0, 1).astype(np.float32)
    return soft, soft >= .5
