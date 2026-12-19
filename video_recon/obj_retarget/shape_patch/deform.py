"""Part-wise edits of a canonical mesh that keep its topology, vertex order and frame.

A part is the slab of the mesh whose coordinate along `axis` lies in `range`
(fractions of the object's extent along that axis). Edits fade out linearly over
`blend` (same fraction units) beyond the slab, so attached geometry bends instead
of tearing. Operations, applied in order:

  {"op": "radial", "axis": 2, "range": [lo, hi], "diameter_ratio": r | "factor": k,
   "round": true, "max_radius": 1.6, "blend": .01}
      Rod-like part about its own (fitted) axis: target mean diameter = r x object length
      along axis, or the current section times k; round equalises both directions,
      otherwise the section keeps its aspect; "section_ratios": [rx, ry] sets both diameters
      (ordered like the two other canonical axes) from an elliptic fit. "reference": [lo, hi]
      takes the current section from that sub-range only (where it was measured), so a
      part whose section varies along its length gets the target where it was measured.
      Only vertices within max_radius x the section half-extent move (keeps attachments).
  {"op": "scale", "axis": 2, "range": [lo, hi], "factor": k | "factors": [kx, ky, kz],
   "anchor": [ax, ay, az], "blend": .01}
      Scale of the part (uniform or per canonical axis) about an anchor given as fractions
      of the part's own bounding box (e.g. [.5, .5, 0] = bottom centre, kept on its support).
  {"op": "stretch", "axis": 2, "range": [lo, hi], "factor": k, "anchor": "lo" | "hi"}
      Lengthen or shorten the part along `axis` about its lo (or hi) end; geometry beyond
      the other end moves rigidly with it, so attached parts keep their shape.
  {"op": "normalize", "extents": [ex, ey, ez]}
      The box centre to the origin and one uniform scale so the extents' product is that of `extents` (the source's):
      what a shape edit hands P7 is the shape alone, P7 fits the one size (a local edit changes the box).
"""
from pathlib import Path

import numpy as np


def _weights(t, lo, hi, blend):
    if blend <= 0:
        return ((t >= lo) & (t <= hi)).astype(float)
    return np.clip(np.minimum((t - (lo - blend)) / blend, ((hi + blend) - t) / blend), 0, 1)


def _slab(vertices, axis, lo, hi):
    a = vertices[:, axis]
    t = (a - a.min()) / np.ptp(a)
    return t, (t >= lo) & (t <= hi), float(np.ptp(a))


def radial(vertices, axis, range, diameter_ratio=None, factor=None, round=True, max_radius=1.6, blend=.01,
           section_ratios=None, reference=None):
    v = np.asarray(vertices, float).copy()
    t, inside, length = _slab(v, axis, *range)
    others = [k for k in (0, 1, 2) if k != axis]
    bins = np.linspace(range[0], range[1], 13)
    ts, centres, halves = [], [], []
    for a, b in zip(bins[:-1], bins[1:]):
        p = v[inside & (t >= a) & (t < b)][:, others]
        if len(p) >= 8:
            ts.append((a + b) / 2); centres.append((p.min(0) + p.max(0)) / 2); halves.append(np.ptp(p, 0) / 2)
    if len(ts) < 2:
        raise ValueError('radial: the rod range needs vertices along its length')
    slope, offset = np.polyfit(ts, np.array(centres), 1)
    near = [h for x, h in zip(ts, halves) if reference is None or reference[0] <= x <= reference[1]]
    half = np.median(near or halves, 0)  # the section the target refers to: where it was measured
    if section_ratios is not None:  # measured diameters / length along the two other axes
        target = np.asarray(section_ratios, float) * length / 2
    elif diameter_ratio is not None:
        mean = diameter_ratio * length / 2
        target = np.full(2, mean) if round else half * (mean / half.mean())
    else:
        target = (np.full(2, half.mean()) if round else half) * factor
    gain = target / half
    centre = np.outer(t, slope) + offset
    offset_xy = v[:, others] - centre
    near = np.sqrt(((offset_xy / half) ** 2).sum(1)) <= max_radius
    w = _weights(t, *range, blend) * near
    v[:, others] = centre + offset_xy * (1 + w[:, None] * (gain - 1))
    return v, dict(op='radial', section_before=(2 * half / length).tolist(), section_after=(2 * target / length).tolist(),
                   gain=gain.tolist(), moved=int((w > 0).sum()))


def scale(vertices, axis, range, factor=None, factors=None, anchor=(.5, .5, 0.), blend=.01):
    v = np.asarray(vertices, float).copy()
    gains = np.asarray(factors if factors is not None else [factor] * 3, float)
    t, inside, _ = _slab(v, axis, *range)
    part = v[inside]
    lo, hi = part.min(0), part.max(0)
    pivot = lo + np.asarray(anchor) * (hi - lo)
    w = _weights(t, *range, blend)
    v += w[:, None] * (gains - 1) * (v - pivot)
    return v, dict(op='scale', factors=gains.tolist(), pivot=pivot.tolist(), extent_before=(hi - lo).tolist(),
                   moved=int((w > 0).sum()))


def stretch(vertices, axis, range, factor, anchor='lo'):
    v = np.asarray(vertices, float).copy()
    a = v[:, axis]
    lo, hi = a.min() + np.asarray(range) * np.ptp(a)
    grow = (factor - 1) * (hi - lo)
    if anchor == 'lo':
        v[:, axis] = np.where(a <= lo, a, np.where(a >= hi, a + grow, lo + (a - lo) * factor))
    else:
        v[:, axis] = np.where(a >= hi, a, np.where(a <= lo, a - grow, hi - (hi - a) * factor))
    moved = (a > lo) if anchor == 'lo' else (a < hi)
    return v, dict(op='stretch', factor=factor, part_length_before=float(hi - lo), moved=int(moved.sum()))


def normalize(vertices, extents):
    v = np.asarray(vertices, float)
    lo, hi = v.min(0), v.max(0)
    gain = float((np.prod(np.asarray(extents, float)) / np.prod(hi - lo)) ** (1 / 3))
    return (v - (lo + hi) / 2) * gain, dict(op='normalize', gain=gain, centre_before=((lo + hi) / 2).tolist())


OPS = dict(radial=radial, scale=scale, stretch=stretch, normalize=normalize)


def apply(vertices, ops):
    """Apply the ops in order; returns new vertices and one report per op."""
    reports = []
    for op in ops:
        args = {k: v for k, v in op.items() if k != 'op'}
        vertices, report = OPS[op['op']](vertices, **args)
        reports.append(report)
    return vertices, reports


def save_like(source, target, vertices):
    """Write `target` as a copy of the mesh file `source` with new vertex positions, same order.

    Text OBJ: only the `v` lines change. Other formats (PLY, GLB, ...): trimesh keeps
    faces and vertex attributes such as colours.
    """
    vertices = np.asarray(vertices, float)
    if Path(source).suffix.lower() != '.obj':
        import trimesh
        mesh = trimesh.load(source, force='mesh', process=False)
        if mesh.vertices.shape != vertices.shape:
            raise ValueError('Vertex count differs from the source mesh')
        mesh.vertices = vertices
        mesh.export(target)
        return str(target)
    lines, rows = [], iter(vertices)
    for line in open(source):
        lines.append('v {:.8f} {:.8f} {:.8f}\n'.format(*next(rows)) if line.startswith('v ') else line)
    if next(rows, None) is not None:
        raise ValueError('Vertex count differs from the source OBJ')
    with open(target, 'w') as f:
        f.writelines(lines)
    return str(target)
