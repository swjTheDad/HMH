"""Which alike pose of a near-symmetric object the tracker holds: the asset's colours propose one, over the whole video.

A box with a nearly square cross-section draws one outline in every quarter roll about its long axis and in every
end-over-end flip (object_refinement.audit.symmetries: the turns that map its surface onto itself). FoundationPose's
mask rerank and the SAM feedback score outline and depth, so a seed takes any of them: a lifted box's side handle
drawn upright, its printed end put on the next face. The asset's colours (asset_fit colors: each face as the videos
showed it) tell them apart where the print shows. Per frame, each alike turn of the tracked pose is drawn as points
spread over the coloured surface; the points the camera sees on the object's mask are compared with the frame
(correlation of CIELAB over those points, so a constant change of light or white balance does not count). One frame's
print may be hidden, blurred or plain; the evidence adds up over the video: one turn for each run of frames, chosen by
dynamic programming with a cost for leaving the tracker's branch and for every change, so the track changes only where
many frames say so. The colours are only as consistent as the poses they were painted from: asset_fit paints them
from a few frames fitted one by one, whose alike poses can differ, and then a confident choice can be wrong. So the
workflow proposes by default (alike_turns.json + a board of every alike pose at the frames that argue most) and
turns the seed only when asked (fp_alike_turns: apply; changed frames are then refitted to the outline and depth).
The report keeps every scored frame's correlations and the runs."""
import cv2
import numpy as np
import trimesh

START = 1.           # evidence (correlation gained, summed over frames, weighted by the observation) to leave the
                     # tracker's branch for the whole video
SWITCH = 8.          # ... to change it within the video: the colours of two alike poses can agree over a few seconds
                     # of one view (a box's two ends), and the tracker rarely flips
NOISE = .05          # a frame's correlation gap that counts nothing (alike poses of a plain surface differ by less)
LEAST = 200          # points a pose must show on the mask for its frame to count
FRAMES = 120         # frames scored at most (evenly spread); the runs cover the frames between


def lab(rgb):
    """sRGB uint8 (..., 3) -> CIELAB (L 0-100)."""
    a = np.ascontiguousarray(rgb, np.uint8)
    out = cv2.cvtColor(a.reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).astype(float).reshape(a.shape)
    return out * [100 / 255, 1, 1] - [0, 128, 128]


def turn(pose, T):
    """The pose with the object turned by T (mesh frame, about its origin)."""
    out = np.array(pose, float)
    out[:3, :3] = out[:3, :3] @ T
    return out


class Surface:
    """Points spread over the coloured mesh (vertices as posed: scaled), each with its face's colour."""

    def __init__(self, vertices, faces, face_rgb, count=20000, seed=0):
        mesh = trimesh.Trimesh(np.asarray(vertices, float), faces, process=False)
        self.points, face = trimesh.sample.sample_surface(mesh, count, seed=seed)
        self.normals = mesh.face_normals[face]
        self.lab = lab(np.asarray(face_rgb)[face])
        self.extent = float(np.ptp(mesh.vertices, 0).max())
        self.mesh = mesh

    def recesses(self, depth=.003):
        """The points below the convex hull by more than `depth` of the extent: holes, recesses, a handle's inside:
        the shape's own marks, which the painted colours may have put elsewhere."""
        if not hasattr(self, '_recess'):
            below = trimesh.proximity.closest_point(self.mesh.convex_hull, self.points)[1]
            self._recess = below > depth * self.extent
        return self._recess

    def correlation(self, pose, K, depth, observed, image, least=LEAST):
        """(correlation, points): of the points this pose puts in front (at the rendered depth `depth`) on the observed
        mask, their colours against the image's (CIELAB `image`), the correlation of each channel averaged; nan when
        fewer than `least` points show."""
        cam = self.points @ pose[:3, :3].T + pose[:3, 3]
        uvw = cam @ np.asarray(K, float).T
        z = cam[:, 2]; h, w = depth.shape
        with np.errstate(divide='ignore', invalid='ignore'):
            u = np.rint(uvw[:, 0] / uvw[:, 2]); v = np.rint(uvw[:, 1] / uvw[:, 2])
        ok = (z > 0) & np.isfinite(u) & np.isfinite(v) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        u, v = np.where(ok, u, 0).astype(int), np.where(ok, v, 0).astype(int)
        ok &= np.abs(z - depth[v, u]) < .01 * self.extent
        ok &= observed[v, u]
        n = int(ok.sum())
        if n < least:
            return np.nan, n
        a, b = image[v[ok], u[ok]], self.lab[ok]
        a, b = a - a.mean(0), b - b.mean(0)
        den = np.sqrt((a * a).sum(0) * (b * b).sum(0))
        return float(np.mean(np.where(den > 1e-9, (a * b).sum(0) / np.maximum(den, 1e-9), 0.))), n


def runs(score, weight, switch=SWITCH, start=START, noise=NOISE):
    """Turn index per frame (0: the tracker's own) minimising, over frames, weight x (the frame's best correlation -
    the turn's), plus `start` for starting off the tracker's branch and `switch` for every change of turn. Only the
    colours move the track off its branch: the tracker's own motion is never charged (an object may turn fast, and a
    near-symmetric one's alike poses would otherwise "explain" real motion away). Frames with weight 0 cost nothing;
    ties keep the tracker's branch. A frame's gap below `noise` counts nothing: a constant trickle of
    indistinguishable frames must not add up to a change because there are many of them."""
    n, k = score.shape
    good = weight > 0
    best = np.full(n, 0.)
    best[good] = score[good].max(1)
    gap = np.maximum(best[:, None] - np.nan_to_num(score) - noise, 0.)
    cost = np.where(good[:, None], weight[:, None] * gap, 0.)
    acc = cost[0] + start * (np.arange(k) > 0)
    back = np.zeros((n, k), int)
    for f in range(1, n):
        j = int(acc.argmin())
        stay = acc <= acc[j] + switch
        back[f] = np.where(stay, np.arange(k), j)
        acc = np.where(stay, acc, acc[j] + switch) + cost[f]
    path = [int(acc.argmin())]
    for f in range(n - 1, 0, -1):
        path.append(int(back[f][path[-1]]))
    return np.array(path[::-1])


def settle(obs, poses, vertices, faces, face_rgb, depth_of, refit=None, size=None, switch=SWITCH, start=START,
           least=LEAST, frames=FRAMES, min_confidence=.35, apply=True, board=None):
    """(poses, report): the alike turn the colours agree with per run of frames (see the module); with `apply`, `poses`
    (camera, per frame) each turned to it and refit(pose, frame) -> a pose run on the frames whose turn changed;
    otherwise `poses` unchanged and the turns only proposed. depth_of(pose, K) -> the rendered depth of the object
    alone, at `size` (width, height; the frames are scored at that size, default theirs). `board`: a JPG path for the
    frames where the colours prefer another turn most, each drawn in every alike pose (draw())."""
    from ..object_refinement.audit import alike_turns
    from .fp_feedback import observation_quality
    poses = np.asarray(poses, float)
    turns = alike_turns(vertices, faces)
    report = dict(schema='fp-alike-turns/v1', switch=switch, start=start, noise=NOISE, least=least,
                  turns=[dict(matrix=np.round(T, 6).tolist(), degrees=round(float(np.degrees(np.arccos(np.clip(
                      (np.trace(T) - 1) / 2, -1, 1)))), 1)) for T in turns])
    if len(turns) == 1:
        return poses, dict(report, changed=False, note='the mesh has no alike turns')
    confidence = observation_quality(obs)[0]
    surface = Surface(vertices, faces, face_rgb)
    n = len(poses)
    scored = [f for f in range(0, n, max(1, -(-n // frames))) if confidence[f] >= min_confidence]
    score = np.full((n, len(turns)), np.nan)
    h, w = obs['masks'].shape[1:]
    size = tuple(size or (w, h)); factor = size[0] / w
    for f in scored:
        observed = cv2.resize((obs['masks'][f] > 0).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
        image = lab(cv2.resize(cv2.GaussianBlur(np.ascontiguousarray(obs['rgb'][f]), (0, 0), 1.), size,
                               interpolation=cv2.INTER_AREA))
        K = np.diag([factor, factor, 1.]) @ obs['K'][f]
        for k, T in enumerate(turns):
            pose = turn(poses[f], T)
            score[f, k] = surface.correlation(pose, K, depth_of(pose, K), observed, image, least * factor ** 2)[0]
    weight = np.where(np.isfinite(score).all(1), confidence, 0.)
    path = runs(score, weight, switch, start)
    changed = np.flatnonzero(path > 0)
    out = poses.copy()
    if apply:
        out = np.array([turn(P, turns[k]) for P, k in zip(poses, path)])
        for f in changed if refit is not None else ():
            out[f] = refit(out[f], int(f))
    edges = np.flatnonzero(np.diff(path)) + 1
    spans = []
    for a, b in zip(np.r_[0, edges], np.r_[edges, n]):
        k = int(path[a]); w = weight[a:b]
        total = (w[:, None] * np.nan_to_num(score[a:b])).sum(0)            # each turn's evidence over the run
        spans.append(dict(start=int(a), stop=int(b), turn=k, degrees=report['turns'][k]['degrees'],
                          frames_with_evidence=int((w > 0).sum()),
                          gained_over_tracker=round(float(total[k] - total[0]), 3),
                          margin_over_next=round(float(total[k] - np.delete(total, k).max()), 3)))
    report.update(changed=bool(len(changed)), applied=bool(apply and len(changed)), runs=spans, frames_scored=len(scored),
                  frames_with_evidence=int((weight > 0).sum()), refitted=bool(apply and refit is not None and len(changed)),
                  scores={str(f): [None if not np.isfinite(x) else round(float(x), 3) for x in score[f]] for f in scored})
    if board:
        gap = np.where(weight > 0, np.nan_to_num(score).max(1) - np.nan_to_num(score[:, 0]), -1.)
        shown = []
        for f in np.argsort(-gap):                      # the frames that argue most for another turn, spread out
            if gap[f] < 0 or len(shown) == 3:
                break
            if all(abs(int(f) - g) >= n // 8 for g in shown):
                shown.append(int(f))
        if scored and scored[0] not in shown:
            shown.insert(0, scored[0])
        report['board'] = draw(board, obs, poses, turns, surface, score, path, sorted(shown), depth_of, size)
    return out, report


def draw(path, obs, poses, turns, surface, score, path_turns, frames, depth_of, size, height=150):
    """One row per frame: the source, then the tracked pose turned by every alike turn, drawn as the coloured surface
    points the camera sees (shaded by their facing; the shape's recesses in magenta, the geometry to check against the
    source, since painted colours can sit on the wrong face); the colour correlation over the label, the proposed
    turn boxed."""
    h, w = obs['masks'].shape[1:]
    factor = size[0] / w
    rows = []
    for f in frames:
        image = cv2.resize(np.ascontiguousarray(obs['rgb'][f]), size, interpolation=cv2.INTER_AREA)
        mask = cv2.resize((obs['masks'][f] > 0).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
        ys, xs = np.nonzero(mask)
        if not len(ys):
            continue
        pad = int(.3 * max(np.ptp(ys), np.ptp(xs)) + 4)
        y0, y1, x0, x1 = max(0, ys.min() - pad), min(size[1], ys.max() + pad), max(0, xs.min() - pad), min(size[0], xs.max() + pad)
        K = np.diag([factor, factor, 1.]) @ obs['K'][f]
        tiles = [(image, f'f{f} source', False)]
        for k, T in enumerate(turns):
            pose = turn(poses[f], T)
            depth = depth_of(pose, K)
            cam = surface.points @ pose[:3, :3].T + pose[:3, 3]
            uvw = cam @ K.T
            with np.errstate(divide='ignore', invalid='ignore'):
                u, v = np.rint(uvw[:, 0] / uvw[:, 2]), np.rint(uvw[:, 1] / uvw[:, 2])
            ok = (cam[:, 2] > 0) & np.isfinite(u) & np.isfinite(v) & (u >= 0) & (u < size[0]) & (v >= 0) & (v < size[1])
            u, v = np.where(ok, u, 0).astype(int), np.where(ok, v, 0).astype(int)
            ok &= np.abs(cam[:, 2] - depth[v, u]) < .01 * surface.extent
            shade = .45 + .55 * np.clip(-(surface.normals @ pose[:3, :3].T * cam).sum(1) / np.linalg.norm(cam, axis=1), 0, 1)
            rgb = cv2.cvtColor(np.clip((surface.lab + [0, 128, 128]) / [100 / 255, 1, 1], 0, 255).astype(np.uint8)[None],
                               cv2.COLOR_LAB2RGB)[0]
            layer, hit = np.zeros_like(image), np.zeros(image.shape[:2], np.uint8)
            order = np.argsort(-cam[ok, 2])                     # far first: the near points overwrite
            colour = np.clip(rgb * shade[:, None], 0, 255).astype(np.uint8)
            colour[surface.recesses()] = (np.array([255, 0, 255]) * shade[surface.recesses(), None]).astype(np.uint8)
            layer[v[ok][order], u[ok][order]] = colour[ok][order]
            hit[v[ok], u[ok]] = 1
            grow = np.ones((3, 3), np.uint8)                     # close the gaps between the points
            filled = cv2.dilate(layer, grow) * (1 - hit[..., None]) + layer * hit[..., None]
            pic = np.where(cv2.dilate(hit, grow)[..., None] > 0, filled, (image * .35).astype(np.uint8))
            r = score[f, k]
            tiles.append((pic, f't{k} {round(np.degrees(np.arccos(np.clip((np.trace(T) - 1) / 2, -1, 1))))}deg '
                               + ('r --' if not np.isfinite(r) else f'r {r:.2f}'), k == path_turns[f]))
        line = []
        for pic, label, chosen in tiles:
            crop = pic[y0:y1, x0:x1]
            crop = cv2.resize(crop, (max(1, round(height * crop.shape[1] / crop.shape[0])), height), interpolation=cv2.INTER_NEAREST)
            if chosen:
                cv2.rectangle(crop, (0, 0), (crop.shape[1] - 1, crop.shape[0] - 1), (255, 220, 0), 3)
            crop = cv2.copyMakeBorder(crop, 18, 0, 0, 3, cv2.BORDER_CONSTANT, value=(20, 20, 20))
            cv2.putText(crop, label, (3, 13), cv2.FONT_HERSHEY_SIMPLEX, .38, (255, 255, 255), 1, cv2.LINE_AA)
            line.append(crop)
        rows.append(np.concatenate(line, 1))
    if not rows:
        return None
    width = max(r.shape[1] for r in rows)
    sheet = np.concatenate([np.pad(r, ((0, 0), (0, width - r.shape[1]), (0, 0))) for r in rows], 0)
    title = np.full((24, width, 3), 20, np.uint8)
    cv2.putText(title, 'alike poses (t0 = the tracker; boxed = the colours\' run choice; r = colour correlation, a hint: '
                       'the asset colours may mix alike poses; magenta = the shape\'s own recesses)', (4, 16),
                cv2.FONT_HERSHEY_SIMPLEX, .42, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), cv2.cvtColor(np.concatenate([title, sheet], 0), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return str(path)
