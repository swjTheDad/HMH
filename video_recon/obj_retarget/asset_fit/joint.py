"""One trajectory and the part sizes of its object, fitted together (asset_fit joint).

A trajectory shows the object from many sides while it moves, so sizes that one
static view cannot pin (lengths along the axis, depths no view sees side-on) meet
the whole video at once: a wrong size shows up as frames that no rigid pose can
explain. The fit starts from an accepted object trajectory of the video (its mesh
is the canonical mesh to edit) and changes, with the same evidence everywhere:

  - one rigid world pose per frame (one per reviewed static interval),
  - three log factors per part of the plan (shape.py: section along the two other
    axes and length), measured and omitted parts alike, with a weak prior: its size in
    the scene. Sizes under min_px pixels in the masks share one factor (one pixel of
    mask bias is too large a share of them; the record lists them under 'held'), so
    they follow the object's scale without being measured one by one. The overall
    change (geometric mean) is the video's scale (its depth units); the record gives
    each part's size in the scene (scene_factors) and the proportions (factors).

Evidence, all from the video and the reviewed session inputs:
  silhouette   the rendered silhouette against the object mask, wherever no person can
               hide the object, both slightly blurred, per mask boundary pixel; the
               antialiased render gives the derivative of the binary one;
  inside       projected surface points stay in the object or person mask (person
               pixels may hide the object), distance-transform pixels, robust;
  cover        every object-mask pixel the rendered object misses pulls the nearest
               projected surface point (sampled on the mask boundary and interior);
  depth        the depth map on the visible object interior (no edge or person-adjacent
               pixels, spread along the image axis, confidence weighted), log ratio,
               quadratic near zero and linear far out. The map is first put in the
               units of the fixed environment (its planes, away from object and person).
               'relative' (default) compares only the depth profile along the object in
               each frame (about its weighted mean): monocular depth tends to pull a
               small object towards the camera by an amount that changes from frame to
               frame, which contact_depth() measures where the object rests on a reviewed
               support. 'absolute' also compares the distance;
  environment  the reviewed relations (support, separation, barriers) and the scene
               boxes, exactly as object_refinement scores them;
  smooth       acceleration of points spread over the object, robust.

Poses settle alone first, then the sizes join (phases()). On export the overall change
moves into the video's scale and the mesh keeps the proportions.
Options say which parts or axes stay fixed. Every number is reported before and after
per frame and per part; the boards show the rest (joint_show.py). The result is a
candidate: the review decides, and publishing goes through a new asset version.
"""
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import trimesh

from ..object_refinement.source import along_axis, boundary
from ..object_refinement.storage import sha
from ..object_units import LEGACY
from ..shape_patch.source import session_inputs
from ..workflow.object_environment import EnvironmentPriors
from .shape import PartShape
from .task import read, write

DEFAULTS = dict(
    iterations=1500, settle=300, device='cuda', seed=0,
    lr=dict(rotation=.002, translation=.001, shape=.004, scale=.002),
    surface_points=8000, cover_points=400, depth_points=64,
    blur_px=1., inside_px=1.5, cover_px=1.5, depth='relative', depth_sigma='auto', smooth=.01, shape_sigma=.5,
    min_px=12.,                     # sizes narrower than this in the masks keep their factor
    depth_source=None,              # a MoGe prediction folder (adapters/moge3.py) instead of the observations' map
    weights=dict(silhouette=2., inside=1., cover=1., depth=.5, environment=1., smooth=.5, shape=1.),
    depth_units='environment',      # or a number: depth map / environment depth
    fixed=[],                       # 'part' or 'part.x' (canonical axis letter) held at 1
    # depth_sigma 'auto': the depth profile's own spread in this video (at least .03)
    free_shape=True, free_scale=True)


def merged(options):
    o = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULTS.items()}
    for k, v in (options or {}).items():
        if k not in o:
            raise ValueError(f'unknown option {k}')
        o[k] = dict(o[k], **v) if isinstance(o[k], dict) else v
    return o


def rodrigues(w):
    theta = torch.linalg.norm(w, dim=-1, keepdim=True).clamp_min(1e-12)
    k = w / theta
    K = torch.zeros(*w.shape[:-1], 3, 3, dtype=w.dtype, device=w.device)
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -k[..., 2], k[..., 1], -k[..., 0]
    K = K - K.transpose(-1, -2)
    s, c = torch.sin(theta)[..., None], torch.cos(theta)[..., None]
    return torch.eye(3, dtype=w.dtype, device=w.device) + s * K + (1 - c) * K @ K


def pseudo_huber(r):
    """2(sqrt(1+r^2)-1): r^2 near zero, 2|r| far out."""
    return 2 * (torch.sqrt(1 + r * r) - 1)


def blur(images, sigma):
    """Gaussian blur of (n, h, w) images: compared blurred, two silhouettes differ smoothly with
    sub-pixel edge shifts (rasterized edges alone give a rough, biased landscape)."""
    if sigma <= 0:
        return images
    r = int(np.ceil(3 * sigma))
    k = torch.exp(-torch.arange(-r, r + 1, device=images.device, dtype=images.dtype) ** 2 / (2 * sigma ** 2))
    k = k / k.sum()
    x = torch.nn.functional.conv2d(images[:, None], k.view(1, 1, 1, -1), padding=(0, r))
    return torch.nn.functional.conv2d(x, k.view(1, 1, -1, 1), padding=(r, 0))[:, 0]


def signed_box(points, half):
    q = points.abs() - half
    return torch.linalg.norm(q.clamp_min(0), dim=-1) + q.max(-1).values.clamp_max(0)


class Video:
    """An accepted object trajectory and the frozen evidence of its session."""
    depth_source = dict(kind='observations')

    def __init__(self, definition):
        self.definition = str(Path(definition).resolve())
        d = read(definition)
        self.inputs = session_inputs(definition)
        self.mesh_path = d['mesh']
        with np.load(d['source_motion'], allow_pickle=False) as m:
            self.poses_world = m['poses_world'].astype(float)
            self.K, self.c2w = m['intrinsics'].astype(float), m['camera_to_world'].astype(float)
            self.frame_ids, self.scale, self.fps = m['frame_ids'], float(m['scale']), float(m['fps'])
            if not np.allclose(self.c2w @ m['poses_camera'], self.poses_world, atol=1e-6):
                raise ValueError('poses_world is not camera_to_world @ poses_camera')
        with np.load(self.inputs['observations'], allow_pickle=False) as obs:
            if not (np.array_equal(obs['frame_ids'], self.frame_ids) and np.allclose(obs['K'], self.K)
                    and np.allclose(obs['c2w'], self.c2w)):
                raise ValueError('the trajectory and the observations have another timeline or camera')
            self.masks, self.people = obs['masks'] > 0, obs['people'] > 0
            self.depth, self.conf = obs['depth'].astype(np.float32), obs['conf'].astype(np.float32)
            self.rgb = obs['rgb']
        self.n, self.size = len(self.frame_ids), (self.masks.shape[2], self.masks.shape[1])
        mesh = trimesh.load(self.mesh_path, force='mesh', process=False)
        self.vertices, self.faces = np.asarray(mesh.vertices, float), np.asarray(mesh.faces)
        self.priors = EnvironmentPriors(self.inputs['environment_priors'], mesh, self.scale, self.c2w)
        states = read(self.inputs['states'])
        self.static = [tuple(map(int, s)) for s in states.get('static_intervals', [])]
        self.video = read(self.inputs['handoff'])['video']['path']
        self.depth_source = dict(kind='observations', path=self.inputs['observations'])

    def slots(self):
        """Pose slot of every frame: one per reviewed static interval, one per other frame."""
        slot, seed, k = np.full(self.n, -1), [], 0
        for a, b in self.static:
            area = self.masks[a:b + 1].sum((1, 2))
            seed.append(a + int(np.argmax(area))); slot[a:b + 1] = k; k += 1
        for f in range(self.n):
            if slot[f] < 0:
                seed.append(f); slot[f] = k; k += 1
        return slot, np.array(seed)

    def planes(self):
        """The reviewed fixed planes: one per distinct surface of the environment relations."""
        planes, seen = [], set()
        for row in self.priors.relations:
            key = tuple(np.round(np.r_[row['normal'], row['offset']], 6))
            if key not in seen:
                seen.add(key); planes.append(row)
        return planes

    def plane_pixels(self, f, stride=4, margin=11):
        """Pixels (iy, ix) of frame f whose ray meets a reviewed fixed plane inside its bounds,
        `margin` pixels away from the object and the person: the camera depth of that plane
        there (the nearest plane the ray meets) and its index in planes()."""
        planes = self.planes()
        w, h = self.size
        u, v = np.meshgrid(np.arange(0, w, stride) + .5, np.arange(0, h, stride) + .5)
        rays = np.stack([(u - self.K[f, 0, 2]) / self.K[f, 0, 0], (v - self.K[f, 1, 2]) / self.K[f, 1, 1],
                         np.ones_like(u)], -1).reshape(-1, 3)
        R, origin = self.c2w[f, :3, :3], self.c2w[f, :3, 3]
        world = rays @ R.T
        best, owner = np.full(len(rays), np.inf), np.full(len(rays), -1)
        for i, row in enumerate(planes):
            denom = world @ row['normal']
            with np.errstate(divide='ignore', invalid='ignore'):
                lam = -(origin @ row['normal'] + row['offset']) / denom
            hit = origin + lam[:, None] * world
            ok = np.isfinite(lam) & (lam > 0)
            if row['surface'].get('bounds_uv') is not None:
                lo, hi = np.asarray(row['surface']['bounds_uv']).reshape(2, 2)
                uv = (hit - row['surface']['point']) @ row['B'].T
                ok &= ((uv >= lo) & (uv <= hi)).all(1)
            closer = ok & (lam < best)
            best[closer], owner[closer] = lam[closer], i
        away = cv2.dilate((self.masks[f] | self.people[f]).astype(np.uint8), np.ones((margin, margin), np.uint8)) == 0
        iy, ix = (v.ravel() - .5).astype(int), (u.ravel() - .5).astype(int)
        keep = (owner >= 0) & away[iy, ix]
        return iy[keep], ix[keep], best[keep], owner[keep]

    def depth_units(self, step=8, band=.15):
        """Depth map / environment depth on the reviewed fixed planes (median of per-pixel
        ratios), away from the object and the person."""
        planes = self.planes()
        ratios, by_plane = [], {}
        for f in range(0, self.n, step):
            iy, ix, plane, owner = self.plane_pixels(f)
            observed = self.depth[f][iy, ix]
            keep = np.isfinite(observed) & (observed > 0)
            r = observed[keep] / plane[keep]
            close = np.abs(r - 1) < band
            ratios.append(r[close])
            for i in np.unique(owner[keep][close]):
                by_plane.setdefault(planes[i]['name'], []).append(r[close][owner[keep][close] == i])
        pooled = np.concatenate(ratios) if ratios else np.empty(0)
        if len(pooled) < 100:
            return 1., dict(pixels=int(len(pooled)), note='too few environment pixels; depth map used as is')
        return float(np.median(pooled)), dict(pixels=int(len(pooled)), planes={
            k: dict(pixels=int(sum(map(len, x))), ratio=float(np.median(np.concatenate(x)))) for k, x in by_plane.items()})

    def use_moge(self, directory):
        """Replace the depth map by per-frame MoGe predictions scaled onto the fixed scene
        (scene_depth.align); cameras and scene stay."""
        from ..scene_depth import align, scene_boxes
        depth, valid, fit = align(self.masks, self.people, self.K, self.c2w, self.frame_ids, directory,
                                  scene_boxes(self.inputs['scene']))
        self.depth, self.conf = depth, np.where(valid, 10., 0.).astype(np.float32)
        self.depth_source = dict(kind='moge', directory=str(Path(directory).resolve()),
                                 scale_median=float(np.median(fit['scales'])),
                                 scale_p10_p90=np.percentile(fit['scales'], [10, 90]).tolist(),
                                 deviation_median=float(np.nanmedian(fit['spreads'])),
                                 interpolated_frames=int(fit['missing'].sum()))


class Targets:
    """Per-frame image evidence on the device: distance outside the allowed mask, cover
    samples, depth samples."""

    def __init__(self, video, units, options, device):
        o, rng = options, np.random.default_rng(options['seed'])
        n, (w, h) = video.n, video.size
        outside = np.zeros((n, h, w), np.float32)
        cover, depth = [], []
        self.has_mask = video.masks.reshape(n, -1).any(1)
        for f in range(n):
            mask, people = video.masks[f], video.people[f]
            if self.has_mask[f]:
                allowed = cv2.dilate((mask | people).astype(np.uint8), np.ones((3, 3), np.uint8))
                outside[f] = cv2.distanceTransform(1 - allowed, cv2.DIST_L2, 5)
            edge = boundary(mask)
            ys, xs = np.nonzero(edge)
            pick = rng.permutation(len(xs))[:o['cover_points']]
            rest = o['cover_points'] - len(pick)
            iy, ix = np.nonzero(mask & ~edge)
            fill = rng.permutation(len(ix))[:max(rest, 0)]
            cover.append(np.r_[np.c_[xs[pick], ys[pick]], np.c_[ix[fill], iy[fill]]].reshape(-1, 2))
            near_person = cv2.dilate(people.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            inside = mask & ~edge & ~near_person & np.isfinite(video.depth[f]) & (video.depth[f] > 0)
            px = along_axis(inside, o['depth_points'])
            c = video.conf[f][px[:, 1], px[:, 0]] if len(px) else np.empty(0)
            depth.append((px.reshape(-1, 2), video.depth[f][px[:, 1], px[:, 0]] / units if len(px) else np.empty(0),
                          c / (c + 2.)))
        pad = lambda rows, width: np.stack([np.pad(r, [(0, width - len(r))] + [(0, 0)] * (r.ndim - 1)) for r in rows])
        t = lambda x, dtype=torch.float32: torch.as_tensor(x, dtype=dtype, device=device)
        self.outside = t(outside)[:, None]
        m = max(1, max(map(len, cover)))
        self.cover_px, self.cover_ok = t(pad(cover, m), torch.long), t(pad([np.ones(len(c)) for c in cover], m)) > 0
        k = max(1, max(len(d[0]) for d in depth))
        self.depth_px = t(pad([d[0] for d in depth], k), torch.long)
        self.depth_obs = t(pad([d[1] for d in depth], k))
        self.depth_w = t(pad([d[2] for d in depth], k))
        self.depth_ok = t(pad([np.ones(len(d[0])) for d in depth], k)) > 0
        self.has_mask_t = t(self.has_mask) > 0
        # pixel silhouette: the object mask where no person (dilated) can hide the object
        self.mask = blur(t(video.masks), o['blur_px'])
        self.visible = ~torch.as_tensor(np.stack([cv2.dilate(p.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                                                  for p in video.people]), device=device)
        self.perimeter = t([max(1, int(boundary(m).sum())) for m in video.masks])


class Environment:
    """Reviewed relations and scene boxes of EnvironmentPriors on the device."""

    def __init__(self, priors, device):
        t = lambda x: torch.as_tensor(np.asarray(x, float), dtype=torch.float32, device=device)
        self.rows = []
        for r in priors.relations:
            bounds = r['surface'].get('bounds_uv')
            self.rows.append(dict(name=r['name'], kind=r['kind'], active=torch.as_tensor(r['active'], device=device),
                                  ids=torch.as_tensor(r['ids'], device=device), normal=t(r['normal']),
                                  offset=float(r['offset']), B=t(r['B']), point=t(r['surface']['point']),
                                  bounds=None if bounds is None else t(np.asarray(bounds).reshape(2, 2)),
                                  minimum=r['minimum'], maximum=r['maximum'], sigma=r['sigma'], weight=r['weight'],
                                  hard=r['hard']))
        self.boxes = [dict(name=b['name'], center=t(b['center']), R=t(b['R']), half=t(b['half'])) for b in priors.boxes]
        self.sampled = torch.as_tensor(priors.sampled, device=device)
        self.tolerance, self.collision = priors.tolerance, float(priors.spec.get('collision_weight', 2.))
        self.collision_sigma = getattr(priors, 'collision_sigma', LEGACY['contact_sigma'])

    def __call__(self, world):
        """Per-frame loss (n,) and per-relation gaps {name: (n,) NaN where inactive}."""
        n = len(world)
        loss, gaps = torch.zeros(n, device=world.device), {}
        for r in self.rows:
            points = world[:, r['ids']]
            d = points @ r['normal'] + r['offset']
            if r['bounds'] is not None:
                uv = (points - r['point']) @ r['B'].T
                inside = ((uv >= r['bounds'][0]) & (uv <= r['bounds'][1])).all(-1)
                d = torch.where(inside, d, torch.full_like(d, float('inf')))
            gap = d.min(1).values
            seen = torch.isfinite(gap) & r['active']
            low = (r['minimum'] - gap).clamp_min(0)
            high = (gap - r['maximum']).clamp_min(0) if r['maximum'] is not None else torch.zeros_like(gap)
            violation = torch.where(seen, low + high, torch.zeros_like(gap))
            if r['kind'] == 'patch':
                top = torch.where(torch.isfinite(d), d, torch.full_like(d, -float('inf'))).max(1).values
                violation = torch.maximum(violation, torch.where(seen, (top - r['maximum']).clamp_min(0), violation))
            if r['kind'] != 'barrier':   # a contact out of its face is a failure, a barrier is inactive
                violation = torch.where(r['active'] & ~torch.isfinite(gap), torch.full_like(gap, 10 * r['sigma']), violation)
            loss = loss + r['weight'] * (violation / r['sigma']) ** 2
            gaps[r['name']] = torch.where(seen, gap, torch.full_like(gap, float('nan'))).detach()
        points = world[:, self.sampled]
        worst = torch.zeros(n, device=world.device)
        for b in self.boxes:
            depth = (-signed_box((points - b['center']) @ b['R'], b['half'])).clamp_min(0).max(1).values
            worst = torch.maximum(worst, depth)
        loss = loss + self.collision * ((worst - self.tolerance).clamp_min(0) / self.collision_sigma) ** 2
        return loss, gaps, worst.detach()


class ImageEvidence:
    """Rendered silhouettes against the masks: what joint.py and scene_fit.py share. Needs o (options),
    dr, ctx, faces, K (n, 3, 3), size (w, h), sample_faces, sample_bary and targets (Targets). Targets
    with normal-map samples (face_px, face_obs, face_ok) add the faces term (o['face_tolerance_deg'])."""

    def rasterize(self, camera, size=None, K=None):
        w, h = size or self.size
        K = self.K if K is None else K
        x, y, z = camera.unbind(-1)
        near, far = .01, 100.
        clip = torch.stack([(2 * K[:, 0, 0, None] * x + (2 * K[:, 0, 2, None] - w) * z) / w,
                            (2 * K[:, 1, 1, None] * y + (2 * K[:, 1, 2, None] - h) * z) / h,
                            (far + near) / (far - near) * z - 2 * far * near / (far - near), z], -1)
        rast, _ = self.dr.rasterize(self.ctx, clip.contiguous(), self.faces, resolution=[h, w])
        return rast, clip

    def project(self, points, K=None):
        uv = torch.einsum('fij,fnj->fni', self.K if K is None else K, points)
        return uv[..., :2] / uv[..., 2:].clamp_min(1e-6)

    def image_terms(self, camera, T=None, K=None):
        """Per frame: silhouette (rendered vs mask where no person can hide the object), inside
        (projected surface points stay in the object or person mask) and cover (every object pixel
        the render misses pulls the nearest projected point); and the rasterization, the projected
        samples, their distance outside and the missed cover pixels. T and K: those of these frames
        (default: every frame's)."""
        o, T = self.o, self.targets if T is None else T
        n, (w, h) = len(camera), self.size
        corners = camera[:, self.faces[self.sample_faces].long()]                    # (n, P, 3, 3)
        points = (corners * self.sample_bary[None, :, :, None]).sum(2)
        uv = self.project(points, K)
        grid = torch.stack([2 * uv[..., 0] / w - 1, 2 * uv[..., 1] / h - 1], -1)[:, :, None]
        outside = torch.nn.functional.grid_sample(T.outside, grid, align_corners=False, padding_mode='zeros')[:, 0, :, 0]
        inside = pseudo_huber(outside / o['inside_px']).mean(1) * T.has_mask_t
        rast, clip = self.rasterize(camera, K=K)
        # Residual between the binary rendered silhouette and the mask (exactly zero at the true
        # state); the antialiased silhouette only supplies its derivative (Gauss-Newton style).
        # Comparing the antialiased image itself with a binary mask pulls every edge outwards.
        covered = (rast[..., 3:] > 0).float()
        alpha = blur(self.dr.antialias(covered, rast, clip, self.faces)[..., 0], o['blur_px'])
        residual = ((blur(covered[..., 0], o['blur_px']) - T.mask) * T.visible).detach()
        linear = 2 * (residual * alpha).sum((1, 2))
        silhouette = ((residual ** 2).sum((1, 2)) + linear - linear.detach()) / T.perimeter * T.has_mask_t
        frame = torch.arange(n, device=camera.device)[:, None]
        cx, cy = T.cover_px[..., 0], T.cover_px[..., 1]
        missed = (rast[frame, cy, cx, 3] == 0) & T.cover_ok
        cover = torch.zeros(n, device=camera.device)
        target = T.cover_px.float() + .5
        for a in range(0, n, 32):
            d = torch.cdist(target[a:a + 32], uv[a:a + 32]).min(-1).values
            cover[a:a + 32] = (pseudo_huber(d / o['cover_px']) * missed[a:a + 32]).sum(1) / T.cover_ok[a:a + 32].sum(1).clamp_min(1)
        terms = dict(silhouette=silhouette, inside=inside, cover=cover)
        if hasattr(T, 'face_px'):
            terms['faces'] = self.faces_seen(camera, rast, T, K)[0]
        return terms, dict(rast=rast, uv=uv, outside=outside, missed=missed)

    def normal_image(self, camera, rast, K=None):
        """(n, h, w, 3) the posed mesh's smooth (area-weighted vertex) normals per pixel, facing the camera as the
        normal maps do; zero off the object."""
        K = self.K if K is None else K
        faces = self.faces.long()
        corners = [camera[:, faces[:, j]] for j in range(3)]
        cross = torch.cross(corners[1] - corners[0], corners[2] - corners[0], dim=-1)
        normal = torch.zeros_like(camera)
        for j in range(3):
            normal.index_add_(1, faces[:, j], cross)
        image, _ = self.dr.interpolate(torch.nn.functional.normalize(normal, dim=-1).contiguous(), rast, self.faces)
        image = torch.nn.functional.normalize(image, dim=-1)
        h, w = image.shape[1:3]
        u = ((torch.arange(w, device=image.device) + .5)[None, None] - K[:, 0, 2, None, None]) / K[:, 0, 0, None, None]
        v = ((torch.arange(h, device=image.device) + .5)[None, :, None] - K[:, 1, 2, None, None]) / K[:, 1, 1, None, None]
        towards = image[..., 0] * u + image[..., 1] * v + image[..., 2]   # along the pixel's ray
        return image * -torch.sign(towards).detach()[..., None] * (rast[..., 3:] > 0)

    def faces_seen(self, camera, rast, T, K=None):
        """Per frame: the faces term, relu(cos tol - cos) / cos tol of the rendered normals against the normal map at
        the sampled object pixels (mean; normals.py: a pixel further than the tolerance is on a wrong face, nearer
        ones do not pull; one the render leaves uncovered counts 1, its coverage is the silhouette's), the share of
        the samples uncovered or further than the tolerance, and the samples' count."""
        image = self.normal_image(camera, rast, K)
        frame = torch.arange(len(camera), device=camera.device)[:, None]
        x, y = T.face_px[..., 0], T.face_px[..., 1]
        covered = rast[frame, y, x, 3] > 0
        cos, c = (image[frame, y, x] * T.face_obs).sum(-1), float(np.cos(np.radians(self.o['face_tolerance_deg'])))
        penalty = torch.where(covered, (c - cos).clamp_min(0) / c, torch.ones_like(cos))
        count = T.face_ok.sum(1)
        term = (penalty * T.face_ok).sum(1) / count.clamp_min(1)
        return term, (((cos < c) | ~covered) & T.face_ok).sum(1) / count.clamp_min(1), count


class Problem(ImageEvidence):
    def __init__(self, video, plan, options, mesh_vertices=None):
        import nvdiffrast.torch as dr
        self.dr, o = dr, options
        self.video, self.o, self.size = video, options, video.size
        self.device = torch.device(o['device'])
        dev = self.device
        torch.manual_seed(o['seed'])
        base = video.vertices if mesh_vertices is None else np.asarray(mesh_vertices, float)
        self.shape = PartShape(base, plan)
        self.interaction = {p['name'] for p in plan['parts'] if p.get('interaction')}
        if video.depth_source['kind'] == 'moge':
            self.units, self.units_report = 1., dict(note='MoGe depth scaled per frame onto the planes')
        else:
            self.units, self.units_report = (video.depth_units() if o['depth_units'] == 'environment'
                                             else (float(o['depth_units']), dict(note='given')))
        self.targets = Targets(video, self.units, o, dev)
        self.env = Environment(video.priors, dev)
        self.ctx = dr.RasterizeCudaContext(device=dev)
        self.faces = torch.as_tensor(video.faces, dtype=torch.int32, device=dev)
        self.slot_np, seed = video.slots()
        self.slot = torch.as_tensor(self.slot_np, device=dev)
        P0 = video.poses_world[seed]
        self.R0 = torch.as_tensor(P0[:, :3, :3], dtype=torch.float32, device=dev)
        self.t0 = torch.as_tensor(P0[:, :3, 3], dtype=torch.float32, device=dev)
        self.cam = torch.as_tensor(np.linalg.inv(video.c2w), dtype=torch.float32, device=dev)
        self.K = torch.as_tensor(video.K, dtype=torch.float32, device=dev)
        # surface samples: half by area, half evenly along the plan axis (thin parts get their share)
        mesh = trimesh.Trimesh(base, video.faces, process=False)
        half = o['surface_points'] // 2
        rng = np.random.default_rng(o['seed'])
        area = mesh.area_faces / mesh.area_faces.sum()
        by_area = rng.choice(len(area), half, p=area)
        t_face = self.shape.t[video.faces].mean(1)
        bins = np.minimum((t_face * 100).astype(int), 99)
        per_bin = [np.flatnonzero(bins == b) for b in range(100)]
        along = np.concatenate([rng.choice(ids, half // 100, p=area[ids] / area[ids].sum()) for ids in per_bin if len(ids)])
        self.sample_faces = torch.as_tensor(np.r_[by_area, along], device=dev)
        bary = rng.dirichlet(np.ones(3), len(self.sample_faces))
        self.sample_bary = torch.as_tensor(bary, dtype=torch.float32, device=dev)
        if o['depth_sigma'] == 'auto':
            self.depth_sigma = self.depth_noise()
        else:
            self.depth_sigma = float(o['depth_sigma'])
        # face -> part (the nearest one in a gap), indexed by rasterizer id (0 = background)
        lo, hi = np.array([p['range'] for p in self.shape.parts]).T
        distance = np.maximum(lo - t_face[:, None], 0) + np.maximum(t_face[:, None] - hi, 0)
        self.face_part = torch.as_tensor(np.r_[-1, distance.argmin(1)], device=dev)
        # smoothness anchors: vertices nearest to points spread over the canonical box
        lo, hi = base.min(0), base.max(0)
        grid = np.stack(np.meshgrid(*[np.linspace(0, 1, 3)] * 3, indexing='ij'), -1).reshape(-1, 3)
        targets = lo + grid * (hi - lo)
        self.anchors = torch.as_tensor(np.unique([np.argmin(((base - p) ** 2).sum(1)) for p in targets]), device=dev)
        consecutive = np.diff(video.frame_ids) == 1
        self.accel_ok = torch.as_tensor(consecutive[:-1] & consecutive[1:], device=dev)
        self.length = float(np.ptp(base[:, self.shape.axis]) * video.scale)
        # parameters
        S, P = len(seed), len(self.shape.parts)
        self.omega = torch.zeros(S, 3, device=dev, requires_grad=True)
        self.delta = torch.zeros(S, 3, device=dev, requires_grad=True)
        self.theta = torch.zeros(P, 3, device=dev, requires_grad=True)
        self.log_scale = torch.zeros((), device=dev, requires_grad=True)
        self.held_log = torch.zeros((), device=dev, requires_grad=True)
        free = np.ones((P, 3), bool)
        axes = [*self.shape.others, self.shape.axis]
        for item in o['fixed']:
            name, _, axis = item.partition('.')
            if name not in self.shape.names:
                raise ValueError(f'fixed: unknown part {name}')
            cols = [axes.index('xyz'.index(axis))] if axis else [0, 1, 2]
            free[self.shape.names.index(name), cols] = False
        # A size a few pixels wide in the masks is not measured by them: a pixel of mask
        # bias is already a large fraction of it. Such sizes share one factor (factors()).
        self.pixels = self.part_pixels(base)
        self.held = {}
        for i, name in enumerate(self.shape.names):
            for k, axis in enumerate(axes):
                px = self.pixels[name]['xyz'[axis]]
                if px is not None and px < o['min_px'] and free[i, k]:
                    free[i, k] = False
                    self.held.setdefault(name, []).append('xyz'[axis])
        self.free = torch.as_tensor(free, device=dev, dtype=torch.float32)

    def part_pixels(self, base):
        """Median image size (observation pixels) of every part along each canonical axis over
        the observed frames, at the starting trajectory: the segment through the part's centre
        spanning its extent along that axis."""
        v, out = self.video, {}
        observed = np.flatnonzero(self.targets.has_mask)
        cam = np.linalg.inv(v.c2w[observed]) @ v.poses_world[observed]
        for name, part in zip(self.shape.names, self.shape.parts):
            inside = (self.shape.t >= part['range'][0]) & (self.shape.t <= part['range'][1])
            points = base[inside] * v.scale
            lo, hi = points.min(0), points.max(0)
            centre, sizes = (lo + hi) / 2, {}
            for axis in range(3):
                ends = np.stack([centre, centre]); ends[0, axis], ends[1, axis] = lo[axis], hi[axis]
                camera = np.einsum('fij,nj->fni', cam[:, :3, :3], ends) + cam[:, None, :3, 3]
                uv = np.einsum('fij,fnj->fni', v.K[observed], camera)
                ok = (camera[..., 2] > 1e-6).all(1)
                uv = uv[ok, :, :2] / uv[ok, :, 2:]
                sizes['xyz'[axis]] = round(float(np.median(np.linalg.norm(uv[:, 0] - uv[:, 1], axis=1))), 1) if ok.any() else None
            out[name] = sizes
        return out

    # --- geometry -------------------------------------------------------------------------
    def vertices(self):
        """Canonical vertices of the current sizes, in scene units (not yet posed)."""
        return self.shape(self.factors()) * (self.video.scale * torch.exp(self.log_scale))

    def factors(self):
        """Log factor of every part and axis: its size in the scene. Held sizes share one factor
        (the scale of what the masks cannot measure), when the scale is free; otherwise they
        stay. The global scale parameter moves only when the sizes are fixed: freed together
        with them, the two trade along a flat valley."""
        held = self.held_log if self.o['free_scale'] else 0.
        return self.theta * self.free + (1 - self.free) * held

    def poses(self):
        R = rodrigues(self.omega) @ self.R0
        return R[self.slot], (self.t0 + self.delta)[self.slot]

    def posed(self, state=None):
        """Canonical vertices (scene units), world and camera vertices of every frame, at the
        current parameters or at an explicit state {poses_world, theta, scale}."""
        if state is None:
            V = self.vertices()
            R, t = self.poses()
        else:
            V = self.shape(torch.as_tensor(state['theta'], dtype=torch.float32, device=self.device)) * state['scale']
            P = torch.as_tensor(state['poses_world'], dtype=torch.float32, device=self.device)
            R, t = P[:, :3, :3], P[:, :3, 3]
        world = torch.einsum('fij,nj->fni', R, V) + t[:, None]
        camera = torch.einsum('fij,fnj->fni', self.cam[:, :3, :3], world) + self.cam[:, None, :3, 3]
        return V, world, camera

    def depth_noise(self, floor=.03):
        """Robust spread of the depth map against the starting object along the object in each
        frame (1.4826 x median absolute deviation of the log ratio, median over frames), at
        least `floor`: how far the map's profile can be trusted in this video."""
        T = self.targets
        with torch.no_grad():
            _, _, camera = self.posed(self.initial())
            rast, _ = self.rasterize(camera)
            z, _ = self.dr.interpolate(camera[..., 2:].contiguous(), rast, self.faces)
        frame = torch.arange(self.video.n, device=self.device)[:, None]
        dx, dy = T.depth_px[..., 0], T.depth_px[..., 1]
        hit = ((rast[frame, dy, dx, 3] > 0) & T.depth_ok).cpu().numpy()
        ratio = torch.log(z[frame, dy, dx, 0].clamp_min(1e-6) / T.depth_obs.clamp_min(1e-6)).cpu().numpy()
        spreads = [np.median(np.abs(r[h] - np.median(r[h]))) for r, h in zip(ratio, hit) if h.sum() >= 8]
        return max(floor, 1.4826 * float(np.median(spreads))) if spreads else floor

    def initial(self):
        """The accepted trajectory with the unchanged mesh and scale."""
        return dict(poses_world=self.video.poses_world.copy(), theta=np.zeros((len(self.shape.parts), 3)),
                    scale=self.video.scale)

    def render(self, state, frames, size):
        """Silhouettes and depth (k, h, w) of the given frames at a state, in an image of `size`."""
        with torch.no_grad():
            _, _, camera = self.posed(state)
            frames = torch.as_tensor(frames, device=self.device)
            K = self.K[frames].clone()
            K[:, 0] *= size[0] / self.video.size[0]; K[:, 1] *= size[1] / self.video.size[1]
            rast, _ = self.rasterize(camera[frames].contiguous(), size, K)
            depth, _ = self.dr.interpolate(camera[frames][..., 2:].contiguous(), rast, self.faces)
        return (rast[..., 3] > 0).cpu().numpy(), depth[..., 0].cpu().numpy()

    def image_points(self, state, frames, ids, size):
        """Pixels (image of `size`) of the given vertices in the given frames at a state."""
        with torch.no_grad():
            _, _, camera = self.posed(state)
            frames = torch.as_tensor(frames, device=self.device)
            uv = self.project(camera[:, torch.as_tensor(ids, device=self.device)])[frames]
        return (uv * torch.tensor([size[0] / self.video.size[0], size[1] / self.video.size[1]], device=self.device)).cpu().numpy()

    # --- objective --------------------------------------------------------------------------
    def terms(self, measure=False, state=None):
        o, T = self.o, self.targets
        V, world, camera = self.posed(state)
        n = self.video.n
        image, extra = self.image_terms(camera)
        rast, outside, missed = extra['rast'], extra['outside'], extra['missed']
        zmap, _ = self.dr.interpolate(camera[..., 2:].contiguous(), rast, self.faces)
        frame = torch.arange(n, device=self.device)[:, None]
        dx, dy = T.depth_px[..., 0], T.depth_px[..., 1]
        hit = (rast[frame, dy, dx, 3] > 0) & T.depth_ok
        z = zmap[frame, dy, dx, 0]
        wgt = T.depth_w * hit
        log_ratio = torch.log(z.clamp_min(1e-6) / T.depth_obs.clamp_min(1e-6))
        if o['depth'] == 'relative':   # the profile along the object only: free distance per frame
            log_ratio = log_ratio - (log_ratio * wgt).sum(1, keepdim=True) / wgt.sum(1, keepdim=True).clamp_min(1e-6)
            wgt = wgt * (hit.sum(1, keepdim=True) >= 8)
        depth = (pseudo_huber(log_ratio / self.depth_sigma) * wgt).sum(1) / wgt.sum(1).clamp_min(1e-6)
        env, gaps, penetration = self.env(world)
        a = world[2:, self.anchors] - 2 * world[1:-1, self.anchors] + world[:-2, self.anchors]
        acc = pseudo_huber(torch.linalg.norm(a, dim=-1) / (o['smooth'] * self.length)).mean(1) * self.accel_ok
        smooth = torch.zeros(n, device=self.device); smooth[1:-1] = acc
        terms = dict(image, depth=depth, environment=env, smooth=smooth)
        if not measure:
            return terms
        with torch.no_grad():
            silhouette = rast[..., 3] > 0
            ratio = torch.where(hit, z / T.depth_obs - 1, torch.full_like(z, float('nan')))
            part = self.face_part[rast[frame, dy, dx, 3].long()]
            rows = dict(terms={k: v.detach() for k, v in terms.items()}, silhouette=silhouette, ratio=ratio, part=part,
                        weight=T.depth_w * hit, outside_px=outside.detach(), missed=missed, gaps=gaps,
                        penetration=penetration, zmap=zmap[..., 0].detach(), world=world.detach())
        return terms, rows

    def loss(self, terms):
        """Data terms averaged over frames, plus a weak size prior that counts once for the whole
        video (per frame of mask evidence), so consistent evidence over many frames outweighs it."""
        o = self.o
        total = sum(o['weights'][k] * v.mean() for k, v in terms.items())
        prior = (self.factors() ** 2).sum() / o['shape_sigma'] ** 2 / max(1, int(self.targets.has_mask.sum()))
        return total + o['weights']['shape'] * prior

    # --- solve ------------------------------------------------------------------------------
    def phases(self):
        """(first, last, moving parameters): poses settle alone, then the sizes (or, with fixed
        sizes, the scale) join."""
        o = self.o
        moving = 'shape' if o['free_shape'] else 'scale' if o['free_scale'] else None
        if moving is None:
            return [(0, o['iterations'], ('poses',))]
        return [(0, o['settle'], ('poses',)), (o['settle'], o['iterations'], ('poses', moving))]

    @staticmethod
    def overall(theta):
        """The change of all parts together (geometric mean of every factor): it belongs to the
        video's scale; the exported mesh keeps the proportions."""
        return float(np.exp(np.mean(theta)))

    def solve(self, log=None):
        """One Adam over every parameter; a parameter joins at its phase (its moments start
        there, the others keep theirs, so a joining parameter does not kick the settled ones)."""
        o = self.o
        groups = dict(rotation=[self.omega], translation=[self.delta], shape=[self.theta, self.held_log],
                      scale=[self.log_scale])
        opt = torch.optim.Adam([dict(params=x, lr=o['lr'][name], name=name) for name, x in groups.items()])
        history, start = [], time.time()
        for first, last, moving in self.phases():
            self.theta.requires_grad_('shape' in moving)
            self.held_log.requires_grad_('shape' in moving)
            self.log_scale.requires_grad_('scale' in moving)
            for it in range(first, last):
                late = (it - first) > .85 * (last - first)
                for g in opt.param_groups:
                    g['lr'] = o['lr'][g['name']] * (.1 if late else 1.)
                opt.zero_grad(set_to_none=True)
                terms = self.terms()
                loss = self.loss(terms)
                loss.backward()
                opt.step()
                if it % 50 == 0 or it == last - 1:
                    row = dict(iteration=it, phase='+'.join(moving), loss=float(loss), seconds=round(time.time() - start, 1),
                               **{k: float(v.mean()) for k, v in terms.items()},
                               scale=float(torch.exp(self.log_scale)),
                               factors=np.exp(self.factors().detach().cpu().numpy()).round(4).tolist())
                    history.append(row)
                    if log:
                        log(row)
        return history

    # --- results ------------------------------------------------------------------------------
    def state(self):
        with torch.no_grad():
            R, t = self.poses()
        world = np.tile(np.eye(4), (self.video.n, 1, 1))
        world[:, :3, :3], world[:, :3, 3] = R.cpu().numpy(), t.cpu().numpy()
        theta = self.factors().detach().cpu().double().numpy()
        return dict(poses_world=world, theta=theta, scale=self.video.scale * float(torch.exp(self.log_scale)))

    def seat(self, state):
        """The state with every frame moved (translation only) onto its reviewed contacts and
        barriers, as object_refinement seats its candidates (EnvironmentPriors.project_pose with
        the new mesh and scale); returns it and the largest move per frame."""
        v = self.video
        mesh = trimesh.Trimesh(self.shape.numpy(state['theta']), v.faces, process=False)
        priors = EnvironmentPriors(v.priors.spec, mesh, state['scale'], v.c2w)
        camera = np.linalg.inv(v.c2w) @ state['poses_world']
        seated = np.stack([priors.project_pose(f, camera[f]) for f in range(v.n)])
        moved = np.linalg.norm(seated[:, :3, 3] - camera[:, :3, 3], axis=1)
        return dict(state, poses_world=v.c2w @ seated), moved

    def measure(self, state=None):
        """Per-frame numbers at the current parameters or a state (IoU without person pixels,
        image and depth residuals, contacts)."""
        T, v = self.targets, self.video
        with torch.no_grad():
            terms, rows = self.terms(measure=True, state=state)
        silhouette = rows['silhouette'].cpu().numpy()
        out = []
        ratio, part, weight = (rows[k].cpu().numpy() for k in ('ratio', 'part', 'weight'))
        for f in range(v.n):
            valid = ~v.people[f]
            mask = v.masks[f]
            union = ((silhouette[f] | mask) & valid).sum()
            row = dict(frame=int(v.frame_ids[f]), index=f, observed=bool(T.has_mask[f]),
                       iou=float(((silhouette[f] & mask) & valid).sum() / union) if T.has_mask[f] and union else None,
                       **{k: float(x[f]) for k, x in rows['terms'].items()},
                       outside_px_p90=float(np.percentile(rows['outside_px'][f].cpu().numpy(), 90)) if T.has_mask[f] else None,
                       missed=float(rows['missed'][f].float().sum() / max(1, int(T.cover_ok[f].sum()))) if T.has_mask[f] else None,
                       penetration=float(rows['penetration'][f]),
                       gaps={k: (None if not np.isfinite(float(g[f])) else float(g[f])) for k, g in rows['gaps'].items()})
            ok = np.isfinite(ratio[f]) & (weight[f] > 0)
            log_ratio = np.log1p(ratio[f][ok])
            centre = np.median(log_ratio) if ok.sum() >= 4 else np.nan
            row['depth_offset'] = float(np.expm1(centre)) if ok.sum() >= 4 else None     # model / map - 1
            row['depth_spread'] = float(np.median(np.abs(log_ratio - centre))) if ok.sum() >= 8 else None
            # part offset relative to the frame's own offset (what the relative term sees)
            row['depth_profile_by_part'] = {name: float(np.median(log_ratio[part[f][ok] == i]) - centre)
                                            for i, name in enumerate(self.shape.names) if (part[f][ok] == i).sum() >= 3}
            row['depth_offset_by_part'] = {name: float(np.expm1(np.median(log_ratio[part[f][ok] == i])))
                                           for i, name in enumerate(self.shape.names) if (part[f][ok] == i).sum() >= 3}
            out.append(row)
        self.contact_depth(rows, out)
        return out

    def contact_depth(self, rows, out, reach=.01):
        """Depth map / model depth at the visible object pixels within `reach` (scene units)
        of an active support (gap or patch relation with a finite maximum): where the object
        rests on a reviewed surface the map should agree there, so this measures the map's
        own error on the object in that frame (out[f]['contact_depth'])."""
        v = self.video
        supports = [r for r in self.env.rows if r['kind'] in ('gap', 'patch') and r['maximum'] is not None]
        zmap, silhouette = rows['zmap'].cpu().numpy(), rows['silhouette'].cpu().numpy()
        w, h = v.size
        u, vv = np.meshgrid(np.arange(w) + .5, np.arange(h) + .5)
        for f, row in enumerate(out):
            row['contact_depth'] = None
            active = [r for r in supports if bool(r['active'][f])]
            if not active or not row['observed']:
                continue
            pixels = silhouette[f] & v.masks[f] & ~v.people[f]
            if pixels.sum() < 5:
                continue
            z = zmap[f][pixels]
            K = v.K[f]
            camera = np.stack([(u[pixels] - K[0, 2]) / K[0, 0] * z, (vv[pixels] - K[1, 2]) / K[1, 1] * z, z], -1)
            world = camera @ v.c2w[f, :3, :3].T + v.c2w[f, :3, 3]
            near = np.zeros(len(z), bool)
            for r in active:
                near |= np.abs(world @ r['normal'].cpu().numpy() + r['offset']) <= reach
            if near.sum() >= 3:
                observed = v.depth[f][pixels][near] / self.units
                row['contact_depth'] = float(np.median(observed / z[near]))


def violations(problem, rows, hard=True):
    """Frames where a hard (or soft) relation is outside its band by more than 1e-4 scene
    units, per relation."""
    out = {}
    for r in problem.env.rows:
        if r['hard'] != hard:
            continue
        bad = []
        for row in rows:
            gap = row['gaps'].get(r['name'])
            if gap is None:
                continue
            if gap < r['minimum'] - 1e-4 or (r['maximum'] is not None and gap > r['maximum'] + 1e-4):
                bad.append(row['frame'])
        out[r['name']] = bad
    return out


def summary(problem, rows):
    static = np.zeros(problem.video.n, bool)
    for a, b in problem.video.static:
        static[a:b + 1] = True
    median = lambda key, keep=lambda r: True: (lambda x: float(np.median(x)) if x else None)(
        [r[key] for r in rows if r.get(key) is not None and keep(r)])
    return dict(iou=median('iou'), iou_p10=float(np.percentile([r['iou'] for r in rows if r['iou'] is not None], 10)),
                iou_static=median('iou', lambda r: static[r['index']]), iou_moving=median('iou', lambda r: not static[r['index']]),
                depth_spread=median('depth_spread'), depth_offset=median('depth_offset'), contact_depth=median('contact_depth'),
                profile_by_part={n: float(np.median(x)) for n in problem.shape.names
                                 if (x := [r['depth_profile_by_part'][n] for r in rows if n in r['depth_profile_by_part']])},
                max_penetration=float(max(r['penetration'] for r in rows)),
                broken=violations(problem, rows), soft_outside=violations(problem, rows, hard=False))


def run(definition, plan, out, options=None, mesh=None, log=print):
    """Joint fit of one accepted trajectory. Writes OUT/joint.json (record), mesh_centered.obj
    (same topology and canonical frame), trajectory.npz (object_motion_source convention, the
    new scale), plan.json (part ranges after the length changes) and boards/."""
    from ..shape_patch.deform import save_like
    from . import joint_show
    out = Path(out)
    if out.exists():
        raise ValueError(f'{out} exists; use a new folder')
    o = merged(options)
    video = Video(definition)
    if o['depth_source']:
        video.use_moge(o['depth_source'])
    base = None
    if mesh:
        loaded = trimesh.load(mesh, force='mesh', process=False)
        if not np.array_equal(np.asarray(loaded.faces), video.faces):
            raise ValueError('the mesh must have the topology of the trajectory mesh (same faces)')
        base = np.asarray(loaded.vertices, float)
    plan_content = read(plan)
    started = time.time()
    problem = Problem(video, plan_content, o, base)
    before = problem.initial()
    rows = dict(before=problem.measure(before))
    history = problem.solve(log)
    after, moved = problem.seat(problem.state())
    rows['after'] = problem.measure(after)
    out.mkdir(parents=True)
    source_mesh = mesh or video.mesh_path
    overall = problem.overall(after['theta'])
    save_like(source_mesh, out / 'mesh_centered.obj', problem.shape.numpy(after['theta']) / overall)
    exported = after['scale'] * overall     # mesh / overall x scale x overall: the fitted object
    with np.load(read(definition)['source_motion'], allow_pickle=False) as m:
        carried = {k: m[k] for k in ('source_video', 'source_pts', 'source_time_base') if k in m.files}
    np.savez_compressed(out / 'trajectory.npz', poses_world=after['poses_world'],
                        poses_camera=np.linalg.inv(video.c2w) @ after['poses_world'], intrinsics=video.K,
                        camera_to_world=video.c2w, frame_ids=video.frame_ids, fps=video.fps, scale=exported,
                        theta=after['theta'], version='asset_fit_joint_v1', **carried)
    ranges = problem.shape.ranges(after['theta'])
    remap = lambda part: dict(part, range=ranges[part['name']], **(
        {'span': problem.shape.position(after['theta'], part['span'])} if 'span' in part else {}))
    write(out / 'plan.json', dict(plan_content, parts=[remap(p) for p in plan_content['parts']],
                                  omitted_parts=[remap(p) for p in plan_content.get('omitted_parts', [])],
                                  derived_from=dict(plan=str(Path(plan).resolve()), sha256=sha(plan),
                                                    note='part ranges of the joint mesh (lengths changed)')))
    report = problem.shape.report(after['theta'] - np.log(overall), exported / before['scale'])
    boards = joint_show.boards(problem, [before, after], rows, out / 'boards', report, (before['scale'], exported))
    record = dict(
        schema='asset-fit-joint/v1', definition=video.definition, plan=str(Path(plan).resolve()), plan_sha256=sha(plan),
        mesh_before=dict(path=str(Path(source_mesh).resolve()), sha256=sha(source_mesh)),
        mesh_after=dict(path=str(out / 'mesh_centered.obj'), sha256=sha(out / 'mesh_centered.obj')),
        observations=dict(path=video.inputs['observations'], sha256=sha(video.inputs['observations'])),
        environment_priors=video.inputs['environment_priors'], states=video.inputs['states'],
        options=o, depth_source=video.depth_source, depth_units=dict(factor=problem.units, **problem.units_report),
        depth_sigma=problem.depth_sigma,
        scale=dict(before=before['scale'], after=exported, factor=exported / before['scale']),
        parts=report, theta=after['theta'], part_pixels=problem.pixels, held=problem.held, summary=dict(before=summary(problem, rows['before']), after=summary(problem, rows['after'])),
        seated=dict(frames=int((moved > 1e-9).sum()), max_move=float(moved.max())),
        frames=rows, history=history, boards=boards, seconds=round(time.time() - started, 1),
        trajectory=str(out / 'trajectory.npz'), plan_after=str(out / 'plan.json'))
    write(out / 'joint.json', record)
    return dict(record=str(out / 'joint.json'), scale=record['scale'], parts={k: v['factors'] for k, v in report.items()},
                summary=record['summary'], boards=boards)
