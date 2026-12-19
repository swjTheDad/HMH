"""Small mesh renderer for review boards (PyTorch3D rasterizer, flat Lambert shading).

Scenes are lists of (vertices (V,3), faces (F,3), rgb 0-1) in the source camera frame.
Views: the source camera (overlaid on the frame) and virtual cameras looking at a
point from a direction, e.g. from above along the floor normal or from the side.
"""
import numpy as np
import torch


BIN_BYTES = 1.5e9          # the bins' memory a rasterizer call may take before it falls back to the naive pass


def raster_settings(image_size, faces, meshes=1, device='cuda', named=False):
    """Settings for the front-most face of every pixel, by coarse-to-fine bins where they can be used: PyTorch3D then
    tests a pixel against the faces of its bin, not against every face of the mesh (the naive pass, bin_size=0: 37 s
    for 600 frames of the body at 640 x 480, and a fit refreshed its depth with it twelve times).

    What is the same as the naive pass, always: which pixels a mesh covers and the depth there (zbuf). Binning changes
    those only by leaving out the faces a full bin has no room for, and a bin here has room for every face
    (max_faces_per_bin = the mesh's face count). What is not guaranteed: WHICH face is named (pix_to_face) at a pixel
    whose centre two faces reach at exactly the same depth (on their shared edge): the naive pass names the lower
    index, the binned pass either, and not the same one every run (measured on a board's scene at 2048 x 1536: one
    pixel of 3.1 million in one of four frames, the depth identical). So a caller that reads the faces' identity for
    a number asks with named=True and gets the naive pass; a picture shaded per face may differ from the naive one in
    such isolated pixels by the neighbouring face's shade.
    faces: the face count of the largest mesh in the call; meshes: how many meshes the call takes. The naive pass
    is also kept where bins cannot be used (off CUDA, where PyTorch3D has no fine pass) or would not fit
    (meshes x bins x faces x 4 bytes over BIN_BYTES)."""
    from pytorch3d.renderer import RasterizationSettings
    height, width = (image_size, image_size) if isinstance(image_size, int) else image_size
    bin_size = 16
    while 1 + (max(height, width) - 1) // bin_size >= 22:        # PyTorch3D takes fewer than 22 bins a side
        bin_size *= 2
    bins = (1 + (height - 1) // bin_size) * (1 + (width - 1) // bin_size)
    if named or torch.device(device).type != 'cuda' or meshes * bins * int(faces) * 4 > BIN_BYTES:
        return RasterizationSettings(image_size=image_size, faces_per_pixel=1, bin_size=0)
    return RasterizationSettings(image_size=image_size, faces_per_pixel=1, bin_size=bin_size, max_faces_per_bin=int(faces))


def look_at(target, direction, distance, image_up):
    """OpenCV world->camera (R, t) of a camera at target + direction*distance looking at target,
    with the world direction image_up shown upward."""
    position = np.asarray(target) + np.asarray(direction) / np.linalg.norm(direction) * distance
    z = np.asarray(target) - position; z /= np.linalg.norm(z)
    x = np.cross(-np.asarray(image_up), z); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    return R, -R @ position


def render(scene, K, R, t, size, device='cuda', background=None, alpha=1., depth=None, occlusion=.15, hidden_alpha=.15):
    """Shaded RGB uint8 (H, W, 3); with background, meshes are blended over it at alpha. With the background's depth
    (H, W, camera z, 0 = unknown), mesh pixels more than `occlusion` behind it (hidden by something nearer, such as a
    cabinet the person walks out from behind) are blended only at hidden_alpha."""
    from pytorch3d.renderer import MeshRasterizer
    from pytorch3d.structures import Meshes
    from pytorch3d.utils import cameras_from_opencv_projection
    width, height = size
    if not scene:                                                    # nothing to draw (no person, no object)
        return np.full((height, width, 3), 245, np.uint8) if background is None else background.copy()
    verts, faces, colors, offset = [], [], [], 0
    for v, f, rgb in scene:
        verts.append(np.asarray(v, np.float32)); faces.append(np.asarray(f, np.int64) + offset)
        colors.append(np.repeat(np.asarray(rgb, np.float32)[None], len(f), 0)); offset += len(v)
    T = lambda x: torch.as_tensor(np.asarray(x, np.float32), device=device)
    v, f = T(np.concatenate(verts)), torch.as_tensor(np.concatenate(faces), device=device)
    camera = cameras_from_opencv_projection(T(R)[None], T(t)[None], T(K)[None], torch.tensor([[height, width]], device=device))
    fragments = MeshRasterizer(cameras=camera, raster_settings=raster_settings((height, width), len(f), 1, device)
                               ).forward(Meshes(verts=[v], faces=[f]))
    face = fragments.pix_to_face[0, ..., 0].cpu().numpy()
    tri = (v[f] @ T(R).T + T(t)).cpu().numpy()                      # camera-frame triangles
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    shade = .35 + .65 * np.abs(normal[:, 2])                        # facing the camera = bright
    rgb = np.concatenate(colors) * shade[:, None]
    hit = face >= 0
    image = np.full((height, width, 3), 245, np.float32) if background is None else background.astype(np.float32).copy()
    drawn = rgb[face[hit]][:, ::-1] * 255                            # BGR for cv2
    if background is None:
        image[hit] = drawn
    else:
        a = np.full(len(drawn), alpha, np.float32)
        if depth is not None:
            z = fragments.zbuf[0, ..., 0].cpu().numpy()[hit]
            d = np.asarray(depth, np.float32)[hit]
            a[(d > 0) & (d < z * (1 - occlusion))] = hidden_alpha
        image[hit] = (1 - a[:, None]) * image[hit] + a[:, None] * drawn
    return image.clip(0, 255).astype(np.uint8)


def box_mesh(center, rotation, half):
    """Triangles of an oriented box."""
    import trimesh
    box = trimesh.creation.box(extents=2 * np.asarray(half))
    return box.vertices @ np.asarray(rotation).T + center, box.faces


def floor_patch(point, normal, center, half=1.5, cells=12):
    """A square floor mesh under a point, as a checker of two shades (two meshes)."""
    normal = np.asarray(normal) / np.linalg.norm(normal)
    a = np.cross(normal, [1., 0, 0]); a /= np.linalg.norm(a); b = np.cross(normal, a)
    base = np.asarray(center) - ((np.asarray(center) - point) @ normal) * normal
    light, dark = ([], []), ([], [])
    step = 2 * half / cells
    for i in range(cells):
        for j in range(cells):
            o = base + a * (-half + i * step) + b * (-half + j * step)
            quad = [o, o + a * step, o + a * step + b * step, o + b * step]
            target = light if (i + j) % 2 else dark
            k = len(target[0]) * 4
            target[0].append(quad); target[1].append([[k, k + 1, k + 2], [k, k + 2, k + 3]])
    return [(np.concatenate(m[0]).reshape(-1, 3), np.concatenate(m[1]), c)
            for m, c in ((light, (.86, .86, .82)), (dark, (.74, .74, .70))) if m[0]]
