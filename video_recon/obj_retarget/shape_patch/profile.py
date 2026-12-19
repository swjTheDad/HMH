"""Where the parts are: cross-section extents along one canonical axis, with a ruler image.

Use it to choose part ranges for a plan: a rod shows as a long run of constant
small extents, a head or blade as a jump. Ranges in plans are the fractions
printed here (0 = minimum of the axis, 1 = maximum).
"""
import json
from pathlib import Path

import cv2
import numpy as np
import trimesh

HEIGHT = 1100


def table(vertices, axis, step=.01):
    a = vertices[:, axis]
    t = (a - a.min()) / np.ptp(a)
    others = [k for k in range(3) if k != axis]
    rows = []
    for lo in np.arange(0, 1, step):
        sel = vertices[(t >= lo) & (t < lo + step + 1e-9)]
        if len(sel):
            ext = np.ptp(sel[:, others], 0) / np.ptp(a)
            rows.append(dict(t=round(float(lo), 3), **{f'extent_{k}': round(float(e), 4) for k, e in zip(others, ext)},
                             vertices=int(len(sel))))
    return rows


def silhouette(vertices, faces, axes, scale, size):
    """Orthographic silhouette on (axes[0] right, axes[1] up)."""
    w, h = size
    p = vertices[:, axes]
    lo = p.min(0)
    q = np.stack([(p[:, 0] - lo[0]) * scale + 20, h - 20 - (p[:, 1] - lo[1]) * scale], 1)
    img = np.zeros((h, w), np.uint8)
    for tri in np.round(q[faces] * 4).astype(np.int32):
        cv2.fillPoly(img, [tri], 255, shift=2)
    return img


def ruler_image(vertices, faces, axis, path):
    others = [k for k in range(3) if k != axis]
    length = float(np.ptp(vertices[:, axis]))
    scale = (HEIGHT - 40) / length
    panels = []
    for other in others:
        width = max(int(np.ptp(vertices[:, other]) * scale) + 40, 300)
        sil = silhouette(vertices, faces, (other, axis), scale, (width, HEIGHT))
        panel = np.full((HEIGHT, width + 70, 3), 255, np.uint8)
        panel[:, 70:][sil > 0] = (150, 150, 150)
        for k in range(21):
            y = int(HEIGHT - 20 - k * .05 * length * scale)
            cv2.line(panel, (60 if k % 2 == 0 else 64, y), (width + 70, y), (210, 210, 255) if k % 2 else (120, 120, 255), 1)
            if k % 2 == 0:
                cv2.putText(panel, f'{k * .05:.1f}', (8, y + 5), cv2.FONT_HERSHEY_SIMPLEX, .45, (40, 40, 160), 1, cv2.LINE_AA)
        cv2.putText(panel, f'axis {other} (right) vs axis {axis} (up)', (75, 16), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 1,
                    cv2.LINE_AA)
        panels.append(panel)
    cv2.imwrite(str(path), np.concatenate(panels, 1))
    return str(path)


def profile(mesh_path, out, axis=2):
    mesh = trimesh.load(mesh_path, force='mesh', process=False)
    v, f = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    rows = table(v, axis)
    image = ruler_image(v, f, axis, out / 'profile.jpg')
    (out / 'profile.json').write_text(json.dumps(dict(mesh=str(Path(mesh_path).resolve()), axis=axis,
                                                      extents=np.ptp(v, 0).tolist(), rows=rows, image=image), indent=1))
    return rows, image
