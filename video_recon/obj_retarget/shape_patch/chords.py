"""Size of a larger part (head, blade, box side) from object-mask chords at accepted poses.

A chord is the run of mask pixels along the projected canonical `direction`
through the part's projected centre. The same chord of the mesh silhouette at
the same pose gives the observed/mesh ratio for that part and direction. Frames
are skipped where a person touches the chord, the image border cuts it, the
direction is foreshortened (its component across the viewing ray below
`min_visibility`, so the chord would also measure other dimensions) or the chord
is shorter than `min_px` observation pixels.
"""
import numpy as np

from .silhouette import Silhouette


def run_length(mask, centre, direction, reach, step=.25):
    """Length of the run of True pixels through centre along direction; None if absent or cut."""
    h, w = mask.shape
    o = np.arange(-reach, reach + step / 2, step)
    pts = centre[None] + o[:, None] * direction[None]
    x, y = np.round(pts[:, 0]).astype(int), np.round(pts[:, 1]).astype(int)
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    on = np.zeros(len(o), bool)
    on[inside] = mask[y[inside], x[inside]]
    k = len(o) // 2
    if not on[k]:
        return None, None
    a = b = k
    while a > 0 and on[a - 1]: a -= 1
    while b < len(o) - 1 and on[b + 1]: b += 1
    if a == 0 or b == len(o) - 1 or not inside[a] or not inside[b]:
        return None, None
    pad = int(2 / step)  # two pixels past each end, where an occluder would cut the run
    a, b = max(a - pad, 0), min(b + pad, len(o) - 1)
    keep = inside[a:b + 1]
    return (b - a + 1 - 2 * pad) * step, (x[a:b + 1][keep], y[a:b + 1][keep])


def part_frame(vertices, axis, span):
    """Centre of the part and its vertex selection: vertices with axis coordinate in span x length."""
    a = vertices[:, axis]
    t = (a - a.min()) / np.ptp(a)
    part = vertices[(t >= span[0]) & (t <= span[1])]
    return (part.min(0) + part.max(0)) / 2, part


def samples(track, axis, span, direction, step=1, min_px=16., min_visibility=.75):
    """Observed vs mesh chord through the part centre along canonical `direction` (0, 1 or 2)."""
    centre, part = part_frame(track.vertices, axis, span)
    reach = float(np.ptp(part[:, direction])) * 3
    sil = Silhouette(track.vertices, track.faces)
    rows = []
    for i in range(0, len(track.poses), step):
        K = track.intrinsics(i, track.obs_size)
        cam = track.camera_points(i, [centre, centre + np.eye(3)[direction] * 1e-3])
        axis_cam = track.poses[i][:3, :3][:, direction]
        if np.sqrt(max(0., 1 - float(axis_cam @ (cam[0] / np.linalg.norm(cam[0]))) ** 2)) < min_visibility:
            continue
        uv = (cam @ K.T)[:, :2] / cam[:, 2:]
        d = uv[1] - uv[0]
        if np.linalg.norm(d) < 1e-9:
            continue
        d /= np.linalg.norm(d)
        px_per_unit = float(np.linalg.norm(uv[1] - uv[0]) / 1e-3)
        observed, path = run_length(track.masks[i], uv[0], d, reach * px_per_unit)
        if observed is None or observed < min_px or track.people[i][path[1], path[0]].any():
            continue
        rendered, _ = run_length(sil.render(track.poses[i], track.scale, K, track.obs_size), uv[0], d,
                                 reach * px_per_unit)
        if rendered is None or rendered < min_px:
            continue
        rows.append(dict(index=i, frame=int(track.frame_ids[i]), observed_px=observed, mesh_px=rendered,
                         ratio=observed / rendered))
    return rows
