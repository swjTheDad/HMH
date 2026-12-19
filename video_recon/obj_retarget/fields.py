"""Object signed distance and camera projection."""
import numpy as np
import torch


def project(points, K):
    """Pinhole projection of (...,3) camera points; works for numpy and torch."""
    q = points @ K.T
    return q[..., :2] / q[..., 2:]


class ObjectField:
    """Exact signed distance of a closed mesh (positive outside), Open3D-backed."""

    def __init__(self, vertices, faces):
        import open3d as o3d
        self._o3d = o3d
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.core.Tensor(np.asarray(vertices, np.float32)),
                                 o3d.core.Tensor(np.asarray(faces, np.uint32)))

    def distance(self, points):
        points = np.asarray(points, np.float32).reshape(-1, 3)
        # Three sign rays per point: a single ray grazing an edge can flip the sign.
        return self.scene.compute_signed_distance(self._o3d.core.Tensor(points), nsamples=3).numpy()

    def ray_hits(self, directions, origin=(0., 0., 0.)):
        """Distance along rays from origin (a camera, by default at the origin) to the first surface hit; inf if none."""
        directions = np.asarray(directions, np.float32).reshape(-1, 3)
        rays = np.concatenate([np.broadcast_to(np.asarray(origin, np.float32), directions.shape), directions], 1)
        return self.scene.cast_rays(self._o3d.core.Tensor(rays))['t_hit'].numpy()

    def grid(self, center, half, step, device):
        """Differentiable trilinear SDF on a cube around center."""
        n = int(np.ceil(2 * half / step)) + 1
        axes = [np.linspace(c - half, c + half, n) for c in center]
        points = np.stack(np.meshgrid(*axes, indexing='ij'), -1).reshape(-1, 3)
        values = self.distance(points).reshape(n, n, n)
        return SdfGrid(torch.tensor(values, dtype=torch.float32, device=device),
                       np.asarray(center, float) - half, 2 * half)


class SdfGrid:
    def __init__(self, values, origin, extent):
        self.values = values[None, None]
        self.origin = torch.tensor(origin, dtype=torch.float32, device=values.device)
        self.extent = float(extent)

    def __call__(self, points):
        u = (points - self.origin) / self.extent * 2 - 1
        # grid_sample reads the last coordinate as the first volume axis.
        g = u[:, [2, 1, 0]].view(1, -1, 1, 1, 3)
        return torch.nn.functional.grid_sample(self.values, g, align_corners=True,
                                               padding_mode='border').view(-1)
