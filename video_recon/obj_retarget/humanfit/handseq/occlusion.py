"""What the image says about where the hand can be, beyond its joints: a mask of the person's (or hand's) visible pixels
and the object's known place give, per frame, a window round the hand with
  mask   [R,R] the person/hand seen (dilated and softened for blur), 0..1
  cover  [R,R] the object's silhouette, 0..1
  depth  [R,R] the object's nearest surface (camera z, scene units; 0 where it is absent)
Where the object covers a pixel and no hand is seen there, no hand surface there can lie in front of the object: the
hand is behind it (or not there). This holds for any object and any hand; it does not say where a seen hand is.
A reading's joint that falls where the object covers and no hand is seen was guessed, not seen: its sigma grows."""
import numpy as np
import torch

RES = 64             # window pixels
WINDOW = 3.          # window side / the hand's image size
DILATE = .08         # mask dilation (share of the hand's image size): blur and a mask's thin misses
UNSEEN_SIGMA = 3.    # sigma factor of a guessed joint


def windows(ev):
    """Per frame (x0, y0, side) in image pixels, round the fused reading's joints."""
    uv, px = ev['uv'], ev['px']
    centre = (uv.max(1) + uv.min(1)) / 2
    side = np.maximum(WINDOW * px, 16.)
    return np.c_[centre - side[:, None] / 2, side]


def crop_K(K, win):
    x0, y0, side = win
    k = RES / side
    return np.array([[K[0, 0] * k, 0, (K[0, 2] - x0) * k], [0, K[1, 1] * k, (K[1, 2] - y0) * k], [0, 0, 1.]])


def object_depth(scene, wins, batch=16):
    """The object rendered in each frame's window: depth [T,R,R] (0 = none), cover [T,R,R]."""
    from pytorch3d.renderer import MeshRasterizer
    from ..render import raster_settings
    from pytorch3d.structures import Meshes
    from pytorch3d.utils import cameras_from_opencv_projection
    dev = scene.device
    v = torch.as_tensor(scene.geo.vertices, dtype=torch.float32, device=dev)
    f = torch.as_tensor(scene.geo.faces, dtype=torch.int64, device=dev)
    depth = np.zeros((scene.T, RES, RES), np.float32)
    for a in range(0, scene.T, batch):
        ids = range(a, min(a + batch, scene.T))
        R = torch.as_tensor(np.stack([scene.pose[t][:, :3] for t in ids]), dtype=torch.float32, device=dev)
        t = torch.as_tensor(np.stack([scene.pose[t][:, 3] for t in ids]), dtype=torch.float32, device=dev)
        K = torch.as_tensor(np.stack([crop_K(scene.K[t], wins[t]) for t in ids]), dtype=torch.float32, device=dev)
        cams = cameras_from_opencv_projection(R, t, K, torch.tensor([[RES, RES]] * len(ids), device=dev))
        frag = MeshRasterizer(cameras=cams, raster_settings=raster_settings(RES, len(f), len(ids), dev))(
            Meshes(verts=[v] * len(ids), faces=[f] * len(ids)))
        z = frag.zbuf[..., 0].cpu().numpy()
        depth[a:a + len(ids)] = np.where(z > 0, z, 0)
    return depth, (depth > 0).astype(np.float32)


def camera_depth(vertices, faces, K, size):
    """Nearest camera z for batches of a mesh already in camera coordinates."""
    from pytorch3d.renderer import MeshRasterizer
    from pytorch3d.structures import Meshes
    from pytorch3d.utils import cameras_from_opencv_projection
    from ..render import raster_settings

    device = vertices.device
    n = len(vertices)
    width, height = size
    faces = torch.as_tensor(faces, dtype=torch.int64, device=device).expand(n, -1, -1)
    K = vertices.new_tensor(K).expand(n, -1, -1)
    R = torch.eye(3, device=device).expand(n, -1, -1)
    camera = cameras_from_opencv_projection(R, vertices.new_zeros((n, 3)), K, vertices.new_tensor([[height, width]]).expand(n, -1))
    settings = raster_settings((height, width), faces.shape[1], n, device)
    return MeshRasterizer(cameras=camera, raster_settings=settings)(Meshes(verts=vertices, faces=faces)).zbuf[..., 0].clamp_min_(0)


def visible_in_front(hand_depth, object_depth):
    """The hand owns these pixels when composited with the fixed object."""
    return (hand_depth > 0) & ((object_depth <= 0) | (hand_depth < object_depth))


def mask_windows(masks, wins, px, sure=False):
    """Each frame's mask in its window, dilated and softened (where the hand may be); with sure=True eroded instead
    (where it surely is); frames without a mask: None (no evidence)."""
    import cv2
    out = []
    for m, (x0, y0, side), p in zip(masks, wins, px):
        if m is None:
            out.append(None)
            continue
        k = RES / side
        M = np.array([[k, 0, -x0 * k], [0, k, -y0 * k]])
        w = cv2.warpAffine(np.asarray(m, np.float32), M, (RES, RES), flags=cv2.INTER_LINEAR, borderValue=0.)
        r = max(int(round(DILATE * p * k)), 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        if sure:
            out.append(cv2.erode((w > .5).astype(np.float32), kernel))
            continue
        w = cv2.dilate(w, kernel)
        out.append(cv2.GaussianBlur(w, (0, 0), r / 2 + .5).clip(0, 1))
    return out


OCC_PIXELS = 192     # occluded object pixels kept per frame
HAND_REACH = .25     # the hand's region: its readings' joints' hull grown by this share of its size


def hand_region(uvw, px_w):
    """Window pixels within the convex hull of the fused joints [21,2] grown by HAND_REACH of the hand's size."""
    import cv2
    hull = cv2.convexHull(np.round(uvw).astype(np.int32))
    m = np.zeros((RES, RES), np.uint8)
    cv2.fillConvexPoly(m, hull, 1)
    r = max(int(round(HAND_REACH * px_w)), 1)
    return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0


def object_evidence(cover, depth, objmasks, wins, ev):
    """What the object's own mask says, per frame window: seen [R,R] the object surely seen (rendered there and in its
    eroded mask): nothing of the hand lies in front of it there; and the occluded pixels near the hand (rendered
    surely there, absent even from the dilated mask): something in front, the hand when it is within the hand's
    region. Returns dict(obj_seen [T,R,R], occ_uv [T,N,2], occ_z [T,N], occ_ok [T,N], has_obj [T])."""
    import cv2
    T = len(wins)
    dil = mask_windows(objmasks, wins, ev['px'])
    sure = mask_windows(objmasks, wins, ev['px'], sure=True)
    seen = np.zeros((T, RES, RES), np.float32)
    occ_uv, occ_z, occ_ok = np.zeros((T, OCC_PIXELS, 2), np.float32), np.zeros((T, OCC_PIXELS), np.float32), np.zeros((T, OCC_PIXELS), bool)
    has = np.array([m is not None for m in dil])
    rng = np.random.default_rng(0)
    uvw = (ev['uv'] - wins[:, None, :2]) * (RES / wins[:, 2])[:, None, None]
    for t in np.flatnonzero(has):
        k = RES / wins[t, 2]
        r = max(int(round(DILATE * ev['px'][t] * k)), 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        cov_sure = cv2.erode((cover[t] > .5).astype(np.uint8), kernel) > 0          # the pose's edge error is not occlusion
        seen[t] = (cov_sure & (sure[t] > .5)).astype(np.float32)
        if not ev['has'][t]:
            continue
        hidden = cov_sure & (dil[t] < .5) & hand_region(uvw[t], ev['px'][t] * k)
        ys, xs = np.nonzero(hidden)
        if len(ys) > OCC_PIXELS:
            keep = rng.choice(len(ys), OCC_PIXELS, replace=False); ys, xs = ys[keep], xs[keep]
        occ_uv[t, :len(ys)] = np.c_[xs, ys]; occ_z[t, :len(ys)] = depth[t][ys, xs]; occ_ok[t, :len(ys)] = True
    return dict(obj_seen=seen, occ_uv=occ_uv, occ_z=occ_z, occ_ok=occ_ok, has_obj=has)


def build(scene, ev, masks, objmasks=None):
    """The windows, the object's depth and cover, the masks; and the readings' joints that were guessed; with the
    object's own masks, what they say (object_evidence)."""
    wins = windows(ev)
    masks = [m if seen else None for m, seen in zip(masks, ev['has'])]
    if objmasks is not None:
        objmasks = [m if seen else None for m, seen in zip(objmasks, ev['has'])]
    depth, cover = object_depth(scene, wins)
    mw = mask_windows(masks, wins, ev['px'])
    has_mask = np.array([m is not None for m in mw])
    mask = np.stack([m if m is not None else np.ones((RES, RES), np.float32) for m in mw])
    sure = np.stack([m if m is not None else np.zeros((RES, RES), np.float32) for m in mask_windows(masks, wins, ev['px'], sure=True)])
    # joints of each reading in its window: seen if the mask has hand there or the object does not cover it
    uvw = (ev['uv'] - wins[:, None, :2]) * (RES / wins[:, 2])[:, None, None]
    ij = np.clip(np.round(uvw).astype(int), 0, RES - 1)
    T = np.arange(len(wins))[:, None]
    m_at, c_at = mask[T, ij[..., 1], ij[..., 0]], cover[T, ij[..., 1], ij[..., 0]]
    unseen = (m_at < .5) & (c_at > .5) & has_mask[:, None]
    # how far (window pixels) each pixel lies outside the (dilated) mask: the visible hand must lie within it
    import cv2
    outside = np.stack([np.minimum(cv2.distanceTransform((m < .5).astype(np.uint8), cv2.DIST_L2, 5), RES / 4) if (m >= .5).any()
                        else np.zeros((RES, RES)) for m in mask]).astype(np.float32)
    has_outline = has_mask & np.array([(m >= .5).any() for m in mask])          # an empty mask says nothing of the outline
    out = dict(windows=wins, depth=depth, cover=cover, mask=mask, sure=sure, has_mask=has_mask, unseen=unseen, outside=outside,
               has_outline=has_outline)
    if objmasks is not None:
        out.update(object_evidence(cover, depth, objmasks, wins, ev))
    return out


def sample(maps_t, uv, mode='bilinear'):
    """Values of window maps [T,R,R] at window pixels uv [T,N,2] -> [T,N]."""
    g = (uv + .5) / RES * 2 - 1
    return torch.nn.functional.grid_sample(maps_t[:, None], g[:, :, None], mode=mode, padding_mode='zeros',
                                           align_corners=False)[:, 0, :, 0]
