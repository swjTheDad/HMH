"""DA3-LARGE-1.1 array reader and isolated inference worker."""
from pathlib import Path
import numpy as np

# DA3 takes every frame at once; on a 24 GB card that held ~300 frames of 16:9 (504 x 283 at process_res 504) and
# ran out of memory at 300 of 4:3 (504 x 378). Longer videos go in overlapping windows of this many pixels at most.
PIXEL_BUDGET = 43e6
OVERLAP = 40


def read(directory):
    root = Path(directory)
    depth, conf, k, e = [np.load(root / f'{name}.npy') for name in ['depth','conf','intrinsics','extrinsics']]
    n = len(depth)
    if conf.shape != depth.shape or k.shape != (n,3,3) or e.shape != (n,3,4):
        raise ValueError('DA3 depth/confidence/camera shapes are inconsistent')
    return depth, conf, k.astype(float), e.astype(float)


def windows(n, size, overlap=OVERLAP):
    """[start, stop) windows of at most `size` frames covering 0..n, each sharing `overlap` frames with the previous."""
    if n <= size:
        return [(0, n)]
    out, start = [], 0
    while True:
        stop = min(start + size, n)
        out.append((start, stop))
        if stop == n:
            return out
        start = stop - overlap


def join(prev, new, shared):
    """`new` (depth, conf, K, E of one window) brought into `prev`'s world and depth scale through the frames both
    hold (`shared`: their indices in prev and in new): the scale from the depth ratio where both are confident (a still
    camera gives its centres nothing to measure), the world change from the shared frames' cameras (chordal mean of the
    rotations, mean of the offsets). Returns the new window's arrays in prev's frame."""
    pi, ni = shared
    dp, cp, _, Ep = prev
    dn, cn, Kn, En = new
    good = (dp[pi] > 0) & (dn[ni] > 0) & np.isfinite(dp[pi]) & np.isfinite(dn[ni])
    good &= (cp[pi] >= np.quantile(cp[pi][good], .35)) & (cn[ni] >= np.quantile(cn[ni][good], .35))
    s = float(np.median(dp[pi][good] / dn[ni][good]))
    Rp, tp, Rn, tn = Ep[pi, :, :3], Ep[pi, :, 3], En[ni, :, :3], En[ni, :, 3]
    A = np.einsum('fji,fjk->fik', Rn, Rp).sum(0)                       # R_n^T R_p over the shared frames
    u, _, vt = np.linalg.svd(A)
    A = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    b = np.einsum('fji,fj->fi', Rn, tp / s - tn).mean(0)                # R_n^T (t_p / s - t_n)
    R = np.einsum('fij,jk->fik', En[:, :, :3], A)
    t = s * (np.einsum('fij,j->fi', En[:, :, :3], b) + En[:, :, 3])
    return dn * s, cn, Kn, np.concatenate([R, t[:, :, None]], 2), s


def infer(model, paths, size, overlap=OVERLAP, log=print):
    """Depth, confidence, intrinsics, extrinsics for every frame, in windows of `size` frames when there are more;
    each window joined to the one before (join), the shared frames taken from the earlier window up to their middle."""
    parts = []
    for start, stop in windows(len(paths), size, overlap):
        p = model.inference(paths[start:stop], process_res=504, process_res_method='upper_bound_resize', use_ray_pose=False)
        arrays = [np.asarray(getattr(p, k), dtype=np.float32) for k in ('depth', 'conf', 'intrinsics', 'extrinsics')]
        if any(a is None for a in arrays):
            raise ValueError('DA3 did not return every array')
        parts.append((start, stop, arrays))
    out = parts[0][2]
    for (s0, e0, _), (s1, e1, arrays) in zip(parts[:-1], parts[1:]):
        shared = np.arange(s1, e0)
        joined = join(out, arrays, (shared, shared - s1))
        log(f'DA3 window {s1}-{e1}: joined on {len(shared)} shared frames, depth scale {joined[4]:.4f}')
        cut = s1 + len(shared) // 2
        out = [np.concatenate([a[:cut], b[cut - s1:]]) for a, b in zip(out, joined[:4])]
    if len(parts) > 1:                       # one camera: each window guesses its own focal; the median of them all
        K = np.median(np.concatenate([arrays[2] for _, _, arrays in parts]), axis=0)
        out[2] = np.repeat(K[None], len(out[2]), 0).astype(np.float32)
    return out


def main():
    import argparse
    from depth_anything_3.api import DepthAnything3
    from PIL import Image
    p = argparse.ArgumentParser()
    p.add_argument('--frames', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--window', type=int, default=0, help='frames per window (default: from PIXEL_BUDGET and the frame size)')
    a = p.parse_args()
    paths = sorted(str(p) for p in Path(a.frames).glob('*.png'))
    if not paths:
        raise ValueError('No input frames')
    w, h = Image.open(paths[0]).size
    pixels = 504 * 504 * min(w, h) / max(w, h)                           # process_res 504, upper bound resize
    size = a.window or max(2 * OVERLAP + 1, int(PIXEL_BUDGET // pixels))
    model = DepthAnything3.from_pretrained(a.model, local_files_only=True).to(device='cuda')
    arrays = infer(model, paths, size)
    root = Path(a.output); root.mkdir(parents=True, exist_ok=True)
    for name, value in zip(['depth','conf','intrinsics','extrinsics'], arrays):
        np.save(root / f'{name}.npy', np.asarray(value, dtype=np.float32))


if __name__ == '__main__':
    main()
