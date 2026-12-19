"""Part sizes of a canonical mesh as one differentiable map (torch), for the joint fit.

The parts are the slabs of the plan along its axis (fractions of the object's
extent), its measured and omitted parts alike. Each part has three log factors:
its section along the two other canonical axes, about the part's own centre line,
and its length along the axis. A section factor is constant inside its part and
changes linearly across the gap to the next part (at least `blend` wide). Lengths
re-space the axis from its low end, so geometry beyond a part moves rigidly with
its end. Topology, vertex order and the canonical frame are kept, so vertex
groups and face colours stay valid.
"""
import numpy as np
import torch



def slabs(plan):
    """Every part of the plan (measured and omitted), sorted along the axis."""
    rows = [dict(name=p['name'], range=[float(x) for x in p['range']])
            for p in [*plan['parts'], *plan.get('omitted_parts', [])]]
    rows.sort(key=lambda r: r['range'][0])
    for a, b in zip(rows, rows[1:]):
        if a['range'][1] > b['range'][0] + 1e-9:
            raise ValueError(f"parts {a['name']} and {b['name']} overlap")
    if len({r['name'] for r in rows}) != len(rows):
        raise ValueError('part names must be unique')
    return rows


def centre_line(points, t, lo, hi):
    """Section centre of a slab as a line over t: bounding-box centres of 12 bins, least squares."""
    edges = np.linspace(lo, hi, 13)
    ts, centres = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        p = points[(t >= a) & (t <= b)]
        if len(p) >= 4:
            ts.append((a + b) / 2); centres.append((p.min(0) + p.max(0)) / 2)
    if len(ts) >= 2:
        slope, offset = np.polyfit(ts, np.array(centres), 1)
        return lambda x: offset + slope * x
    inside = points[(t >= lo) & (t <= hi)]
    if not len(inside):
        raise ValueError(f'no vertices in the part range {lo}-{hi}')
    centre = (inside.min(0) + inside.max(0)) / 2
    return lambda x: centre


class PartShape:
    """vertices(theta): theta (parts, 3) holds per part the log factors of its section along
    the two other canonical axes (ascending) and of its length along the axis."""

    def __init__(self, vertices, plan, blend=.01):
        v = np.asarray(vertices, float)
        self.axis = int(plan.get('axis', 2))
        self.others = [k for k in (0, 1, 2) if k != self.axis]
        self.parts = slabs(plan)
        self.names = [p['name'] for p in self.parts]
        a = v[:, self.axis]
        self.low, self.extent = float(a.min()), float(np.ptp(a))
        t = (a - self.low) / self.extent
        # Knots: two per part, inset by half the blend; linear in between, constant outside.
        knots, owner, centres = [], [], []
        for i, p in enumerate(self.parts):
            lo, hi = p['range']
            line, inset = centre_line(v[:, self.others], t, lo, hi), min(blend / 2, (hi - lo) / 4)
            for x in (lo + inset, hi - inset):
                knots.append(x); owner.append(i); centres.append(line(x))
        knots, owner, centres = np.array(knots), np.array(owner), np.array(centres)
        j = np.clip(np.searchsorted(knots, t, side='right') - 1, 0, len(knots) - 2)
        w = np.clip((t - knots[j]) / np.maximum(knots[j + 1] - knots[j], 1e-12), 0, 1)
        # per-vertex section factor = interpolation over the parts' factors: (n, parts)
        weights = np.zeros((len(v), len(self.parts)))
        np.add.at(weights, (np.arange(len(v)), owner[j]), 1 - w)
        np.add.at(weights, (np.arange(len(v)), owner[j + 1]), w)
        centre = (1 - w)[:, None] * centres[j] + w[:, None] * centres[j + 1]
        # length of each part below each vertex, in fractions: (n, parts)
        lo, hi = np.array([p['range'] for p in self.parts]).T
        below = np.clip(t[:, None] - lo, 0, hi - lo)
        self.base = v
        self.t = t
        self.tensors = {}
        self.arrays = dict(weights=weights, centre=centre, below=below)

    def _get(self, device, dtype):
        key = (str(device), dtype)
        if key not in self.tensors:
            self.tensors[key] = {k: torch.as_tensor(x, device=device, dtype=dtype)
                                 for k, x in dict(self.arrays, base=self.base).items()}
        return self.tensors[key]

    def __call__(self, theta):
        """Deformed canonical vertices (n, 3) for log factors theta (parts, 3)."""
        g = self._get(theta.device, theta.dtype)
        gain = torch.exp(g['weights'] @ theta[:, :2])                         # (n, 2)
        section = g['centre'] + (g['base'][:, self.others] - g['centre']) * gain
        along = g['base'][:, self.axis] + self.extent * (g['below'] @ (torch.exp(theta[:, 2]) - 1))
        columns = [None] * 3
        columns[self.others[0]], columns[self.others[1]], columns[self.axis] = section[:, 0], section[:, 1], along
        return torch.stack(columns, 1)

    def position(self, theta, fractions):
        """Axial fractions of the canonical mesh -> fractions of the mesh with these lengths."""
        lengths = np.exp(np.asarray(theta, float)[:, 2])
        lo, hi = np.array([p['range'] for p in self.parts]).T
        moved = lambda x: x + float(((lengths - 1) * np.clip(x - lo, 0, hi - lo)).sum())
        return [round(moved(float(x)) / moved(1.), 6) for x in fractions]

    def ranges(self, theta):
        return {p['name']: self.position(theta, p['range']) for p in self.parts}

    def numpy(self, theta):
        theta = torch.as_tensor(np.asarray(theta, float), dtype=torch.float64)
        return self(theta).numpy()

    def report(self, theta, scale=1.):
        """Per part: factor per canonical axis (the plan axis is its length), the same times a
        scale change (its size in the scene) and its extent before/after (canonical units)."""
        theta = np.asarray(theta, float)
        after = self.numpy(theta)
        axes = [*self.others, self.axis]
        rows = {}
        for i, p in enumerate(self.parts):
            inside = (self.t >= p['range'][0]) & (self.t <= p['range'][1])
            factors = {'xyz'[k]: round(float(np.exp(x)), 4) for k, x in sorted(zip(axes, theta[i]))}
            rows[p['name']] = dict(range=p['range'], factors=factors, length_axis='xyz'[self.axis],
                                   scene_factors={k: round(x * scale, 4) for k, x in factors.items()},
                                   extent_before=np.ptp(self.base[inside], 0).round(5).tolist(),
                                   extent_after=np.ptp(after[inside], 0).round(5).tolist())
        return rows
