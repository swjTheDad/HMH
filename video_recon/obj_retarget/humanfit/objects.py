"""The object's geometry in its own frame (scene units): exact signed distance (positive
outside), ray hits, surface normals, and differentiable trilinear distance grids on boxes."""
import numpy as np
import torch

from ..fields import ObjectField


class Geometry:
    def __init__(self, vertices, faces):
        self.vertices, self.faces = np.asarray(vertices, float), np.asarray(faces, np.int64)
        self.field = ObjectField(self.vertices, self.faces)
        self.lo, self.hi = self.vertices.min(0), self.vertices.max(0)
        self.extent = float(np.ptp(self.vertices, 0).max())

    def distance(self, points):
        return self.field.distance(points)

    def normal(self, points, eps=1e-4):
        """Outward unit normals at points near the surface (signed-distance gradient)."""
        points = np.asarray(points, float).reshape(-1, 3)
        grad = np.stack([self.distance(points + eps * e) - self.distance(points - eps * e) for e in np.eye(3)], -1)
        return grad / np.maximum(np.linalg.norm(grad, axis=1, keepdims=True), 1e-12)

    def surface(self, count=20000):
        """Points spread over the surface (cached), for choosing where a hand may sit."""
        if not hasattr(self, '_surface'):
            import trimesh
            mesh = trimesh.Trimesh(self.vertices, self.faces, process=False)
            self._surface = np.asarray(trimesh.sample.sample_surface_even(mesh, count, seed=0)[0])
        return self._surface

    def hits(self, origin, directions):
        """Distance along rays from origin (object frame) to the first surface hit; inf if none."""
        return self.field.ray_hits(directions, origin)

    def closest_to_ray(self, origin, direction, near, far, samples=400):
        """Point of the object nearest to a ray segment (object frame): (surface point, gap)."""
        t = np.linspace(near, far, samples)
        points = origin + t[:, None] * direction
        d = self.distance(points)
        i = int(np.argmin(d))
        p = points[i]
        surface = p - max(float(d[i]), 0.) * self.normal(p)[0]
        return surface, float(d[i])

    def grid(self, lo, hi, step, device):
        """Distance grid on the box [lo, hi] (object frame) with about `step` spacing."""
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        shape = np.maximum(np.ceil((hi - lo) / step).astype(int) + 1, 2)
        axes = [np.linspace(a, b, k) for a, b, k in zip(lo, hi, shape)]
        if int(np.prod(shape)) <= 4_000_000:
            points = np.stack(np.meshgrid(*axes, indexing='ij'), -1).reshape(-1, 3)
            values = self.distance(points).reshape(*shape)
        else:                                            # slab by slab: a fine grid's points do not fit memory at once
            values = np.empty(tuple(shape), np.float32)
            rest = np.stack(np.meshgrid(axes[1], axes[2], indexing='ij'), -1).reshape(-1, 2).astype(np.float32)
            for i, x in enumerate(axes[0]):
                points = np.concatenate([np.full((len(rest), 1), x, np.float32), rest], 1)
                values[i] = self.distance(points).reshape(shape[1], shape[2])
        return Grid(torch.tensor(values, dtype=torch.float32, device=device), lo, hi)

    def body_grid(self, margin, step, device):
        """Coarse grid around the whole object, for body-against-object terms."""
        return self.grid(self.lo - margin, self.hi + margin, step, device)

    def person_grid(self, scale_s, device, step_mm=2.5, margin_mm=100., cells=64e6):
        """The grid around the whole object the fit reads the body's and the hands' depth in it from, laid out in the
        person's millimetres (scale_s: scene units per metre of the person), so a thin part is resolved alike at every
        scene scale: `step_mm` a cell, `margin_mm` round the object. An object too large for `cells` cells at that
        step gets the finest step that fits. Returns (grid, dict(step_mm, margin_mm, shape, cells, coarsened))."""
        margin = margin_mm / 1000 * scale_s
        lo, hi = self.lo - margin, self.hi + margin
        step = step_mm / 1000 * scale_s
        count = lambda h: float(np.prod(np.maximum(np.ceil((hi - lo) / h) + 1, 2)))
        coarsened = count(step) > cells
        while count(step) > cells:
            step *= max(1.02, (count(step) / cells) ** (1 / 3))
        grid = self.grid(lo, hi, step, device)
        shape = [int(k) for k in grid.values.shape[2:]]
        return grid, dict(step_mm=round(step / scale_s * 1000, 3), margin_mm=float(margin_mm), shape=shape,
                          cells=int(np.prod(shape)), coarsened=bool(coarsened))


class Bent:
    """The object's surface at one frame for distances: the rigid geometry, and each strap bent as it is then (a cord
    along its centreline, strap.py). Same calls as Geometry."""

    def __init__(self, geometry, cords):
        self.geometry, self.cords = geometry, cords                           # [(strap, centreline)]
        self.vertices, self.faces = geometry.vertices, geometry.faces

    def distance(self, points):
        points = np.asarray(points, float).reshape(-1, 3)
        d = self.geometry.distance(points)
        for strap, line in self.cords:
            d = np.minimum(d, strap.distance(points, line))
        return d

    def normal(self, points, eps=1e-4):
        points = np.asarray(points, float).reshape(-1, 3)
        grad = np.stack([self.distance(points + eps * e) - self.distance(points - eps * e) for e in np.eye(3)], -1)
        return grad / np.maximum(np.linalg.norm(grad, axis=1, keepdims=True), 1e-12)

    def surface(self, count=20000):
        return np.concatenate([self.geometry.surface(count)] + [strap.surface(line) for strap, line in self.cords])

    def hits(self, origin, directions):
        """Ray hits on the rigid geometry (a strap hides little)."""
        return self.geometry.hits(origin, directions)


class Grid:
    """Trilinear signed distance on an axis-aligned box. Outside the box: the value at the nearest
    box point plus the distance to it, so far points still pull toward the object."""

    def __init__(self, values, lo, hi):
        self.values = values[None, None]
        self.lo = torch.tensor(lo, dtype=torch.float32, device=values.device)
        self.hi = torch.tensor(hi, dtype=torch.float32, device=values.device)
        self.size = self.hi - self.lo

    def __call__(self, points):
        shape = points.shape[:-1]
        p = points.reshape(-1, 3)
        inner = torch.maximum(torch.minimum(p, self.hi), self.lo)
        u = (inner - self.lo) / self.size * 2 - 1
        g = u[:, [2, 1, 0]].view(1, -1, 1, 1, 3)       # grid_sample reads x as the last volume axis
        d = torch.nn.functional.grid_sample(self.values, g, align_corners=True, padding_mode='border').view(-1)
        return (d + ((p - inner).square().sum(-1) + 1e-12).sqrt() - 1e-6).view(shape)   # smooth at the box
