"""Mesh silhouettes at accepted poses (ray cast) and their agreement with the object masks."""
import numpy as np


class Silhouette:
    """Ray-cast binary silhouette of a mesh (object units) for any pose/intrinsics."""

    def __init__(self, vertices, faces):
        import open3d as o3d
        self.o3d = o3d
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.core.Tensor(np.asarray(vertices, np.float32)),
                                 o3d.core.Tensor(np.asarray(faces, np.uint32)))

    def render(self, pose, scale, K, size):
        """Mask (h, w) of the mesh scaled by `scale` and placed by camera-from-object `pose`."""
        w, h = size
        u, v = np.meshgrid(np.arange(w) + .5, np.arange(h) + .5)
        rays_cam = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1).reshape(-1, 3)
        R, t = pose[:3, :3], pose[:3, 3]
        origin = -(R.T @ t) / scale                      # camera centre in object units
        directions = rays_cam @ R                        # R.T @ d for every ray
        rays = np.concatenate([np.broadcast_to(origin, directions.shape), directions], 1).astype(np.float32)
        hit = self.scene.cast_rays(self.o3d.core.Tensor(rays))['t_hit'].numpy()
        return np.isfinite(hit).reshape(h, w)


def agreement(track, vertices, frames=None, step=2):
    """Per-frame IoU of the mesh silhouette with the object mask, ignoring person pixels."""
    sil = Silhouette(vertices, track.faces)
    rows = []
    for i in (frames if frames is not None else range(0, len(track.poses), step)):
        K = track.intrinsics(i, track.obs_size)
        rendered = sil.render(track.poses[i], track.scale, K, track.obs_size)
        valid = ~track.people[i]
        mask = track.masks[i]
        union = ((rendered | mask) & valid).sum()
        if union:
            rows.append(dict(index=int(i), frame=int(track.frame_ids[i]),
                             iou=float(((rendered & mask) & valid).sum() / union)))
    return rows
