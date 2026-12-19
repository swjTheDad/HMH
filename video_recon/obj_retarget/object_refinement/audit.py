"""Audit of an object trajectory from general angles, before anyone compares it with another run.

Every check is a measurement; findings name the frames, the numbers and the change to make, with
boards of the evidence. Viewing the source still decides. The audit points at what a review in the
source camera cannot see: overlays show where the object projects, not how far each part of it is.

- lean: an elongated object leaning toward the camera and one leaning away project almost alike.
  The observed depth along the object tells them apart: every moving frame's mirrored lean (the long
  axis reflected about the plane square to the viewing ray, turned about the object's centre) is
  measured against the depth profile. Where it fits clearly better over a stretch, that window,
  widened to where the lean crosses the image plane, is mirrored and solved again: a candidate run.
- depth: stretches whose depth profile fits far worse than the video's typical frame while the
  mirror is no better: a wrong placement or turn, a mesh mismatch, or depth not to be trusted there.
- alignment: stretches whose outline fits the mask far worse than the video's typical frame (IoU),
  static ones included: a static pose whose few support frames gave way to its moving neighbours
  shows here, not in its contacts. A video's own typical frame says nothing when every frame is off, so
  two more measures stand beside it: stretches that fit worse than the raw seed did there (seed: the
  solve lost outline it started with, which needs a reason), and a median IoU that is poor in itself.
  Each of these findings also gives the IoU near the object's contact part and away from it (parts:
  the vertices its declared contacts and held points name), so "the base is right, the top is not"
  is a pair of numbers and a wrong pose is told from a shape the mesh cannot draw.
- occlusion: where a person hides the object in the image (a hand around a grip, an arm in front),
  the object lies behind that person; a model clearly in front of them contradicts the image. Only a
  gross violation counts: monocular depth of a person can be some 10 % off.
- branch: a mesh drawn the same after a turn (a half turn about its long axis, say) has several poses
  for one outline. The tracker keeps to one of them; a run that changes to another within a shot has
  turned the object where nothing in the image asks for it (a static pose on the other branch, joined
  to its moving neighbours, did this). The frames on one side of the change are turned onto the other
  branch, which draws the same outline, and the seam is solved again: a candidate run.
- statics: each static interval's pose among the scene boxes (what it touches, whether it can rest),
  and the shared-size stage's pose of a frame inside it (init `static_poses`, else the asset's shared
  export), which it should match: the size was measured in that pose.
- held (with `held` points: where an independent estimate, such as humanfit's body-only pass, puts the
  hands that hold the object): the object should pass within each point's gap. Stretches where it
  stays more than `held_sigmas` of the point's uncertainty farther are recorded as limitations
  (HELD_LIMITATION) with a board, never a candidate: the object keeps what its own evidence shows and
  the person adapts to it (humanfit's held_depth and pulled checks show the cost to the body). A
  reason given for one in `limitations` replaces the audit's.

- physical: every frame against the declared relations and the scene's boxes (all vertices). A stretch that is not
  physical is one finding naming the relation or box and by how much; what the other angles see of the same static
  interval (it does not stand, it tips, it differs from the shared-size pose) is that finding's `parts`, not three
  more findings: one cause, one finding.
- support: how each static interval stands on what holds it (support.py: a face or a leaning edge down, not
  afloat, not sunk into its surface), and how fast the point under each horizontal contact travels along it:
  a contact declared not to slip that skates, and one whose motion nobody declared.

Every check says in `checks` whether it ran, had nothing to look at (not_applicable), or could not run and why
(skipped). What was skipped is one finding (coverage): clean means every check that had something to look at
ran, never that nothing was looked at. One cause is one finding: a static interval compared with several
shared-size samples lists them in one finding, and finding ids and board names are unique.

Findings that cannot be fixed are recorded with `limitations` ({finding id: reason with evidence});
the status is then clean_with_limitations.
"""
from pathlib import Path
import itertools

import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

from .. import object_units as units
from ..workflow.io import read, write
from .storage import code_identity, digest, sha, source_identity

TOLERANCES = dict(
    outline_gain=.02,  # or the whole object mirrored fits both: its profile no worse and its IoU this much higher
    mirror=.6,      # the mirrored lean's depth-profile error at most this fraction of the current one (each frame,
                    # and the stretch's medians) ...
    elevated=1.5,   # ... where the current one is at least this multiple of the video's typical (median) frame
    lean_seconds=.25,  # ... in at least this long a stretch, flagged in at least `dense` of its measured frames:
    dense=.5,          # a wrong lean persists, scattered frames are blur
    outlier=3.,     # depth: a profile error at least this multiple of the typical one ...
    depth_seconds=.3,  # ... over at least this long (shorter blips are motion blur)
    frames=3,       # a stretch needs at least this many flagged frames
    join_seconds=.134,  # flagged frames this close in time form one stretch
    level_deg=1.,   # a mirror window ends where the lean crosses the image plane (or comes within this angle of it):
                    # a wrong branch starts with small leans that are already wrong
    widen_seconds=1.,  # at most this far beyond the stretch
    elongated=2.5,  # the lean angle applies when the longest extent is this multiple of the second
    touch=.035, margin=.025, friction=.07, reach=.6,  # statics, as fractions of the object extent
    agree_deg=5., agree_shift=.03,  # a static pose matches the shared-size pose within this turn (of the long axis
    agree_iou=.05,                  # when elongated) and shift, touching what it touches, its outline no worse by this
    held_sigmas=2.,                 # held: the object farther from a held point than its gap plus this many of its sigma ...
    misfit_iou=.1, misfit_mad=3.,   # alignment: IoU below the video's median by this much (and this many MADs), over depth_seconds
    seed_iou=.1,                    # seed: IoU below the raw seed's on the same frames by this much, over depth_seconds
    poor_iou=.5,                    # ... and a median IoU below this over the whole video is poor in itself
    part_reach=.08, part_frames=12,  # parts: the image within this share of the model's projected size of its contact
                                     # part, measured on this many frames spread over the video (and each finding's frames)
    occlusion=.2, hidden_pixels=20,  # occlusion: the model this fraction of its depth in front of the person hiding it,
                                     # on at least this many hidden pixels, over lean_seconds
    settle_deg=30.,  # branch: the run within this angle of one of the tracker's equivalent poses on both sides of a change
    slide_rate=60., slide_seconds=.1)  # support: the point under a horizontal contact travelling faster than this % of the
                               # object's length a second for this long slides (support.py says how a rest must stand)
CANDIDATE_PASSES = 24  # outer passes of a mirrored window's solve (it starts farther from its optimum than a baseline)
CHANGED_POSE = 1e-6  # a candidate that moves no pose entry more than this is the run itself (its solve found no better step)
HELD_LIMITATION = ('recorded by the audit: the object keeps what its own evidence shows and the person adapts to it, not the '
                   'other way round (the object does not move for the body-only hands); humanfit puts the hands on the object, '
                   'and its held_depth and pulled checks show what that costs the body. The board shows both from the side')
CANDIDATE_HOLD = 8.  # its inside held near the mirrored seed (request hold): unheld, the joins to the unmirrored neighbours
                     # pull a mirrored window halfway back to the lean it had; held about this much it keeps the mirrored
                     # lean with the outline no worse; held several times harder, a jump stays at its ends


def profile_error(row):
    """Spread of the observed depth along the object about the model's: weighted RMS of the log ratio
    after removing its mean, so the lean toward or away from the camera counts, not the distance.
    None with fewer than eight interior samples."""
    t, m, w = (np.asarray(row[k], float) for k in ('surface_target', 'surface_model', 'surface_weight'))
    if len(t) < 8 or w.sum() <= 0:
        return None
    r = np.log(np.maximum(m, 1e-9) / t)
    r -= np.sum(w * r) / w.sum()
    return float(np.sqrt(np.sum(w * r * r) / w.sum()))


def lean(pose, axis, centre):
    """Angle (degrees) of the long axis out of the plane square to the viewing ray through the centre."""
    a, c = pose[:3, axis], pose[:3, :3] @ centre + pose[:3, 3]
    return float(np.degrees(np.arcsin(np.clip(a @ c / np.linalg.norm(c), -1, 1))))


def symmetries(vertices, tol=.025, share=.95):
    """Sign flips of the mesh's own axes (the file's, and those of its oriented bounding box) that map `share` of its
    vertices within `tol` of its extent onto it, about its origin: (reflections, turns with the identity first), as
    matrices in the mesh frame. Nearly is enough: a bag turned half round about its handle draws the same outline but
    for a fold or the handle's bend, and the tracker takes either pose. The file's axes alone miss a box modelled a
    few degrees off them: its rest pose then keeps the end the tracker does not, the solve swings it end over end into
    the rest, and no branch change is found."""
    vertices = np.asarray(vertices, float)
    tree = cKDTree(vertices); extent = np.ptp(vertices, 0).max(); out = ([], [np.eye(3)])
    frames = [np.eye(3)]
    try:
        frames.append(trimesh.bounds.oriented_bounds(vertices)[0][:3, :3].T)     # columns: the box's edges
    except Exception:                                                            # a degenerate hull
        pass
    for Q in frames:
        for signs in itertools.product((1., -1.), repeat=3):
            M = Q @ np.diag(signs) @ Q.T
            if signs == (1., 1., 1.) or any(np.allclose(M, X, atol=1e-3) for X in out[0] + out[1]):
                continue
            if np.quantile(tree.query(vertices @ M.T)[0], share) <= tol * extent:
                out[int(np.linalg.det(M) > 0)].append(M)
    return out


def alike_turns(vertices, faces, tol=.025, share=.95, swap=.10):
    """The turns to try for a near-symmetric object (identity first; rotations in the mesh frame, about its origin):
    the sign flips and swaps of its own axes (the file's and its oriented bounding box's) that map `share` of its
    surface, by area, within `tol` of its extent onto the surface. A swap also needs the edges it swaps within `swap`
    of each other: a quarter turn of a box whose end is nearly square, a third of a turn of a nearly cubic one; not of a
    flat bar, whose surface a quarter turn moves by little against its length while its outline changes. These are the
    poses a tracker can confuse (its proposals, the repair's alternatives), and every turn of symmetries() too, which
    constraints use (a static pose's alignment, the contacts it shares): a simplified mesh's vertices crowd at its edges
    and holes, so the vertex test can miss a box's half turns that move its surface by 1.6 % of its length, while the
    area test can miss a pole's turn that leaves the pole in place but not all of its head."""
    mesh = trimesh.Trimesh(np.asarray(vertices, float), faces, process=False)
    points = trimesh.sample.sample_surface(mesh, 4000, seed=0)[0]
    tree = cKDTree(np.concatenate([mesh.vertices, trimesh.sample.sample_surface(mesh, 200000, seed=1)[0]]))
    extent, out = np.ptp(points, 0).max(), list(symmetries(vertices)[1])
    frames = [(np.eye(3), np.ptp(points, 0))]
    try:
        T, edges = trimesh.bounds.oriented_bounds(points)
        frames.append((T[:3, :3].T, np.asarray(edges, float)))                  # columns: the box's edges
    except Exception:                                                            # a degenerate hull
        pass
    for Q, edges in frames:
        for axes in itertools.permutations(range(3)):
            moved = [i for i in range(3) if axes[i] != i]
            if moved and np.ptp(edges[moved]) > swap * edges[moved].max():
                continue
            for signs in itertools.product((1., -1.), repeat=3):
                P = np.zeros((3, 3)); P[np.arange(3), axes] = signs
                M = Q @ P @ Q.T
                if np.linalg.det(M) < 0 or any(np.allclose(M, X, atol=.05) for X in out):
                    continue
                if np.mean(tree.query(points @ M.T, distance_upper_bound=tol * extent)[0] <= tol * extent) >= share:
                    out.append(M)
    return out


def mirrored(pose, axis, centre, reflection=None, turns=(np.eye(3),), full=15.):
    """The other lean, about the object's centre: the long axis reflected about the plane square to the
    viewing ray. The smallest turn that does it keeps the twist about the axis (and is the pose itself at
    no lean). With a reflection symmetry of the mesh that keeps the long axis, the mirror image of the
    whole object is a pose of it too, drawing nearly the same outline; from `full` degrees of lean on
    that one is taken, and below it the twist moves between them, so mirrored windows join their
    neighbours without a turn. Of the mirror image's equivalent poses (the mesh's own turns) the one
    nearest the smallest turn is used: another would sweep the twist through a half turn."""
    a, c = pose[:3, axis], pose[:3, :3] @ centre + pose[:3, 3]
    r = c / np.linalg.norm(c); b = a - 2 * (a @ r) * r; n = np.cross(a, b); s = np.linalg.norm(n)
    turn = Rotation.from_rotvec(n / s * np.arccos(np.clip(a @ b, -1, 1))).as_matrix() if s > 1e-9 else np.eye(3)
    R = turn @ pose[:3, :3]
    if reflection is not None:
        image = min(((np.eye(3) - 2 * np.outer(r, r)) @ pose[:3, :3] @ reflection @ S for S in turns),
                    key=lambda Q: -np.trace(R.T @ Q))  # each takes a to b, or to -b for a turn that reverses it
        weight = min(1., abs(np.degrees(np.arcsin(np.clip(a @ r, -1, 1)))) / full)
        R = Slerp([0, 1], Rotation.from_matrix([R, image]))(weight).as_matrix()
    out = pose.copy(); out[:3, :3] = R; out[:3, 3] = c - R @ centre
    return out


def branches(run, tracker, turns):
    """Per frame, which of the mesh's turns takes the tracker's rotation nearest the run's, and the angle left
    (degrees). The tracker is first made continuous, each frame at its equivalent nearest the frame before, so
    its own jumps between equivalent poses do not count."""
    path = [tracker[0]]
    for R in tracker[1:]:
        path.append(max((R @ T for T in turns), key=lambda Q: np.trace(path[-1].T @ Q)))
    traces = np.array([[np.trace(R.T @ S @ T) for T in turns] for R, S in zip(run, path)])
    k = traces.argmax(1)
    return k, np.degrees(np.arccos(np.clip((traces.max(1) - 1) / 2, -1, 1)))


def switches(k, left, shot, settle, run=None):
    """[first, last, frame, before, after] for each change of branch within a shot with the run settled (within
    `settle` degrees of the tracker on its branch) on both sides: from the last settled frame before the change
    to the first after it. With the run's rotations, only changes it turns through (by more than `settle`): a
    run that keeps still while the tracker takes another branch (a person in front of a standing object) has not
    turned."""
    from .session import angle
    out = []
    for f in np.flatnonzero(k[1:] != k[:-1]) + 1:
        if shot[f] != shot[f - 1]:
            continue
        a, b = f - 1, f
        while a > 0 and shot[a - 1] == shot[f] and left[a] > settle:
            a -= 1
        while b < len(k) - 1 and shot[b + 1] == shot[f] and left[b] > settle:
            b += 1
        if run is not None and angle(run[a], run[b]) <= settle:
            continue
        if left[a] <= settle and left[b] <= settle and k[a] != k[b] and not any(r[:2] == [a, b] for r in out):
            out.append([int(a), int(b), int(f), int(k[a]), int(k[b])])
    return out


def stretches(flags, join, minimum):
    """[first, last] of runs of flagged frames (gaps up to `join`) holding at least `minimum` flags."""
    runs = []
    for f in np.flatnonzero(flags):
        if runs and f - runs[-1][-1] <= join + 1:
            runs[-1].append(int(f))
        else:
            runs.append([int(f)])
    return [[r[0], r[-1]] for r in runs if len(r) >= minimum]


def widen(a, b, angles, level, shot, blocked, reach):
    """[a, b] grown on each side, by at most `reach` frames, to the first frame whose lean lies within
    `level` degrees of the image plane (there the mirror is almost the same pose). A lean that crosses
    the plane between two frames stops before the crossing; the end of its shot ends it there; else
    (reach, blocked frames) the frame of least lean on the way."""
    sign = np.sign(np.median(angles[a:b + 1])); out = []
    for step, start in ((-1, a), (1, b)):
        f = best = start
        while True:
            g = f + step
            if not 0 <= g < len(angles) or shot[g] != shot[f]:
                break
            if abs(g - start) > reach or blocked[g]:
                f = best
                break
            if abs(angles[g]) <= level:
                f = g
                break
            if sign * angles[g] < 0:
                break
            f = g
            best = f if sign * angles[f] < sign * angles[best] else best
        out.append(f)
    return tuple(out)


def median(values):
    values = [v for v in values if v is not None and v >= 0]
    return float(np.median(values)) if values else None


def shared_poses(p, frame_ids, scale):
    """[(timeline index, world pose, sample id)] of the shared-size stage for this video: the session's
    static poses, else the samples of the asset's shared export (when the mesh belongs to an asset)."""
    if p.get('static_poses'):
        return [(r['frame'], np.asarray(r['pose_world']), r['sample']) for r in read(p['static_poses'])['poses']]
    asset = Path(p['mesh']).parents[1]
    if not (asset / 'object' / 'asset.json').is_file():
        return []
    from ..asset_fit.static_poses import shared_samples
    rows = []
    for s in shared_samples(asset, p['video'])[1]:
        index = np.flatnonzero(np.asarray(frame_ids) == s['frame'])
        if len(index) and np.isclose(s['source_scale'], scale, rtol=1e-6):
            rows.append((int(index[0]), np.asarray(s['pose_source'], float), s['id']))
    return rows


NO_DEPTH = 'no frame has enough depth samples on the object'


def ran(**numbers):
    """A check that ran, with what it looked at."""
    return dict(status='ran', **numbers)


def skip(status, reason):
    """A check that did not run: not_applicable (nothing for it to look at) or skipped (it should have, and could not)."""
    return dict(status=status, reason=reason)


def unique(findings):
    """Findings with ids made unique (a repeat gets #2, #3): a limitation or a candidate is recorded against one id."""
    seen = {}
    for f in findings:
        k = seen[f['id']] = seen.get(f['id'], 0) + 1
        if k > 1:
            f['id'] = f"{f['id']}#{k}"
    return findings


def contact_part(priors, world, length, held=None):
    """(vertex ids, what named them): the part of the object its contacts are about. A contact relation with a vertex
    group of its own names that group; one on the whole mesh names the vertices that reach its surface at these poses
    (a few of its frames); held points name the surface within their gap and uncertainty."""
    from .support import contact
    V = priors.vertices; ids, named = set(), []
    for r in priors.relations:
        if not contact(r):
            continue
        named.append(r['name'])
        if len(r['ids']) < len(V):
            ids.update(int(i) for i in r['ids']); continue
        frames = np.flatnonzero(r['active'])
        band = max(r['maximum'] - r['minimum'], .025 * length)
        for f in frames[np.linspace(0, len(frames) - 1, min(8, len(frames))).astype(int)]:
            h = (V @ world[f][:3, :3].T + world[f][:3, 3]) @ r['normal'] + r['offset']
            ids.update(np.flatnonzero(h <= h.min() + band).tolist())
    if held is not None and len(held['frame']):
        tree = cKDTree(V); f = held['frame']
        local = np.einsum('nji,nj->ni', world[f, :3, :3], held['point'] - world[f, :3, 3])
        for q, reach in zip(local, held['gap'] + held['sigma'] + .025 * length):
            ids.update(tree.query_ball_point(q, reach))
        named.append('held points')
    return sorted(ids), named


def part_overlap(source, poses, frames, vertices, ids, reach):
    """{frame: (IoU near the contact part, IoU away from it)}: the outline's IoU inside the image region around the
    model's contact part (within `reach` of the model's projected size of its vertices `ids`) and outside it; None where
    a side has too few pixels to say."""
    import cv2
    out = {}; pick = vertices[ids][::max(1, len(ids) // 400)]
    for f in frames:
        pose = poses[f]; K = source.obs['K'][f]; observed = source.obs['masks'][f] > 0
        _, _, visible, _ = source.silhouette(pose, f)
        project = lambda X: (X[X[:, 2] > 1e-6][:, :2] / X[X[:, 2] > 1e-6][:, 2:]) * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
        whole = project(vertices @ pose[:3, :3].T + pose[:3, 3]); near = project(pick @ pose[:3, :3].T + pose[:3, 3])
        if not len(whole) or not len(near):
            out[int(f)] = (None, None); continue
        radius = max(2, int(round(reach * float(np.linalg.norm(np.ptp(whole, axis=0))))))
        region = np.zeros(observed.shape, np.uint8)
        for u, w in np.round(near).astype(int):
            if -radius <= u < region.shape[1] + radius and -radius <= w < region.shape[0] + radius:
                cv2.circle(region, (int(u), int(w)), radius, 1, -1)
        region = region > 0; union = visible | observed
        share = lambda where: (round(float((visible & observed & where).sum() / (union & where).sum()), 3)
                               if (union & where).sum() >= 20 else None)
        out[int(f)] = (share(region), share(~region))
    return out


def audit(root, run, limitations=None, candidates=True, held=None):
    from ..asset_fit.audit import split_limitations
    from ..render import Renderer
    from ..shared_object_scale.statics import assess, leaning_on, scene_boxes, surface_centroid
    from ..workflow.object_environment import EnvironmentPriors
    from .review import resolve_run
    from .session import inputs, solve
    from .solver import DEFAULTS
    from .source import Source
    root = Path(root).resolve(); s, p = inputs(root); run = resolve_run(root, run)
    motion = run / 'object_motion.npz'; tol = TOLERANCES
    limited = read(limitations) if limitations else {}
    # the cache follows every module the audit reads (support.py's rule changed and an old audit was served again)
    code = code_identity('obj_retarget.object_refinement.audit:audit')
    identity = digest([sha(motion), code, tol, limited, candidates] + ([sha(held)] if held else []))
    out = root / 'audits' / identity[:16]
    if (out / 'audit.json').exists():
        return summary(read(out / 'audit.json'), out)
    out.mkdir(parents=True, exist_ok=True)
    with np.load(motion, allow_pickle=False) as raw:
        z = dict(raw)
    with np.load(p['observations'], allow_pickle=False) as raw:
        obs = dict(raw)
    states = read(p['states']); n = len(z['poses_camera']); scale = float(z['scale'])
    mesh = trimesh.load(p['mesh'], force='mesh', process=False); v = mesh.vertices * scale
    extents = np.sort(np.ptp(mesh.vertices, 0))[::-1]; extent = float(extents[0] * scale)
    axis = int(np.argmax(np.ptp(mesh.vertices, 0))); centre = surface_centroid(v, mesh.faces)
    reflections, turns = symmetries(mesh.vertices)
    reflection = next((D for D in reflections if D[axis, axis] > 0), None)
    static = np.zeros(n, bool)
    for a, b in states.get('static_intervals', []):
        static[a:b + 1] = True
    shot = np.cumsum(np.isin(np.arange(n), states.get('cuts', [])))
    size = list(obs['masks'].shape[2:0:-1]); findings, boards, checks = [], [], {}
    fps = float(z['fps']); join = units.frames(tol['join_seconds'], fps)
    with Renderer(p['mesh'], scale, [384, 384]) as renderer:
        source = Source(obs, renderer, root / 'cache' / 'source', source_identity(s, scale, size), DEFAULTS['samples'], v, scene=p['scene'])
        rows = source.evaluate(z['poses_camera'])
        profile = np.array([np.nan if (e := profile_error(r)) is None else e for r in rows])
        typical = float(np.nanmedian(profile)) if np.isfinite(profile).any() else None
        angles = np.array([lean(P, axis, centre) for P in z['poses_camera']])
        mirror_profile = np.full(n, np.nan); flagged = np.zeros(n, bool)
        reflected_profile = np.full(n, np.nan); reflected_iou = np.full(n, np.nan)
        iou_now = np.array([float(r['iou']) for r in rows])
        elongated = extents[0] >= tol['elongated'] * extents[1]
        moving = np.flatnonzero(~static & np.isfinite(profile))
        if elongated and typical and len(moving):
            mirrors = np.array([mirrored(P, axis, centre, reflection, turns) for P in z['poses_camera']])
            for f, r in zip(moving, source.evaluate(mirrors, moving)):
                mirror_profile[f] = np.nan if (e := profile_error(r)) is None else e
            flagged = (mirror_profile <= tol['mirror'] * profile) & (profile >= tol['elevated'] * typical)
            # the whole object mirrored (the other lean with the facing turned too) draws nearly the same outline; under
            # perspective the right one fits it better. Both fitting better is the same finding at small leans.
            reflections_ = np.array([mirrored(P, axis, centre, reflection, turns, full=1e-9) for P in z['poses_camera']])
            if reflection is not None:
                for f, r in zip(moving, source.evaluate(reflections_, moving)):
                    reflected_profile[f] = np.nan if (e := profile_error(r)) is None else e; reflected_iou[f] = float(r['iou'])
            both = (reflected_profile <= profile) & (reflected_iou >= iou_now + tol['outline_gain'])
            found = []
            for test, value in ((flagged, mirror_profile), (both, reflected_profile)):
                for a, b in stretches(test, join, max(tol['frames'], round(tol['lean_seconds'] * fps))):
                    measured = np.isfinite(value[a:b + 1])
                    if test[a:b + 1].sum() >= tol['dense'] * measured.sum() and (
                            test is both or np.nanmedian(value[a:b + 1]) <= tol['mirror'] * np.nanmedian(profile[a:b + 1])):
                        found.append(widen(a, b, angles, tol['level_deg'], shot, static, round(tol['widen_seconds'] * fps)))
            flagged = flagged | both
            windows = []
            for a, b in sorted(found):
                if windows and a <= windows[-1][1] + 1:
                    windows[-1][1] = max(windows[-1][1], b)
                else:
                    windows.append([a, b])
            for a, b in windows:
                window = slice(a, b + 1)
                # the seed: the mirror whose outline fits the window better (the depth already prefers either)
                whole = reflection is not None and np.nanmedian(reflected_iou[window]) > np.nanmedian(
                    [float(r['iou']) for r in source.evaluate(mirrors, range(a, b + 1))])
                numbers = dict(lean_deg=round(float(np.median(angles[window])), 1),
                               profile=round(float(np.nanmedian(profile[window])), 4),
                               mirror_profile=round(float(np.nanmedian(mirror_profile[window])), 4),
                               reflected_profile=None if np.isnan(reflected_profile[window]).all() else round(float(np.nanmedian(reflected_profile[window])), 4),
                               typical_profile=round(typical, 4),
                               iou=round(median(float(r['iou']) for r in rows[a:b + 1]), 3),
                               reflected_iou=None if np.isnan(reflected_iou[window]).all() else round(float(np.nanmedian(reflected_iou[window])), 3),
                               seed='whole object mirrored' if whole else 'lean mirrored')
                candidate = None
                if candidates:
                    poses = z['poses_camera'].copy(); poses[window] = (reflections_ if whole else mirrors)[window]
                    seed = out / f'mirror_{a}_{b}.npz'
                    np.savez_compressed(seed, **dict(z, poses_camera=poses, poses_world=z['camera_to_world'] @ poses))
                    result = solve(root, dict(id=f'audit_mirror_{a}_{b}', motion=str(seed), intervals=[[a, b]], hold=CANDIDATE_HOLD,
                                              options=dict(outer_iterations=CANDIDATE_PASSES)))
                    with np.load(result['motion'], allow_pickle=False) as c:
                        refit = c['poses_camera']
                    crows = source.evaluate(refit, range(a, b + 1))
                    report = read(Path(result['run']) / 'report.json')
                    candidate = dict(run=result['run'], moved=bool(np.max(np.abs(refit - z['poses_camera'])) > CHANGED_POSE),
                                     profile=round(median(profile_error(r) for r in crows), 4),
                                     iou=round(median(float(r['iou']) for r in crows), 3),
                                     lean_deg=round(float(np.median([lean(P, axis, centre) for P in refit[window]])), 1),
                                     physical_failed_frames=len(report['physical_failed_frames']))
                    boards.append(depth_board(out / f'lean_{a}_{b}.jpg', p, z, obs, mesh, {'current': z['poses_camera'], 'mirrored refit': refit},
                                              [a, (a + b) // 2, b]))
                findings.append(dict(
                    id=f'lean:{a}-{b}', angle='lean', severity='high', interval=[a, b], frames=int(flagged[window].sum()),
                    numbers=numbers, candidate=candidate,
                    message=f"frames {a}-{b}: the observed depth along the object fits its mirrored lean (tilted the other way "
                            f"toward or away from the camera) better: profile error {numbers['profile']} against "
                            f"{numbers['mirror_profile']} (the whole object mirrored: {numbers['reflected_profile']}, IoU "
                            f"{numbers['reflected_iou']} against {numbers['iou']}; video typical profile {numbers['typical_profile']})",
                    route=('compare the candidate (refit from the mirrored window) with the best on frames '
                           f'{[a, (a + b) // 2, b]} and look at the side views of its board; select it if the source agrees. '
                           'The depth chooses the lean, the outline is fitted within it: where the candidate\'s outline is off, '
                           'fit those frames (candidates/adjust on the candidate run, keeping its lean) rather than going back '
                           'to the other lean. Only depth that cannot be trusted there (blur, occlusion), or no pose with this lean '
                           'that matches the outline, is a limitation')))
        checks['lean'] = (ran(frames=int(len(moving))) if elongated and typical and len(moving) else
                          skip('not_applicable', 'the object is not elongated: its mirrored lean draws another outline') if not elongated else
                          skip('not_applicable', 'every frame is static') if static.all() else skip('skipped', NO_DEPTH))
        checks['depth'] = ran(frames=int(np.isfinite(profile).sum())) if typical else skip('skipped', NO_DEPTH)
        covered = np.zeros(n, bool)
        for f in findings:
            covered[f['interval'][0]:f['interval'][1] + 1] = True
        if typical:
            outliers = (profile >= tol['outlier'] * typical) & ~covered & ~static
            for a, b in stretches(outliers, join, max(tol['frames'], round(tol['depth_seconds'] * fps))):
                window = slice(a, b + 1)
                numbers = dict(profile=round(float(np.nanmedian(profile[window])), 4), typical_profile=round(typical, 4),
                               mirror_profile=None if np.isnan(mirror_profile[window]).all() else round(float(np.nanmedian(mirror_profile[window])), 4))
                boards.append(depth_board(out / f'depth_{a}_{b}.jpg', p, z, obs, mesh, {'current': z['poses_camera']}, [a, (a + b) // 2, b]))
                findings.append(dict(
                    id=f'depth:{a}-{b}', angle='depth', severity='medium', interval=[a, b], numbers=numbers,
                    message=f"frames {a}-{b}: the depth profile along the object fits {numbers['profile']}, over "
                            f"{tol['outlier']:g}x the video's typical {numbers['typical_profile']}, and the mirrored lean is no better",
                    route='look at the side views of its board and the source: a wrong placement or turn (adjust/candidates), a mesh '
                          'that cannot match both, or depth not to be trusted there (record that as a limitation)'))
        iou = np.array([float(r['iou']) for r in rows]); seen = iou >= 0
        with np.load(p['motion'], allow_pickle=False) as raw:
            seed_poses = raw['poses_camera']
        seed_iou = np.array([float(r['iou']) for r in source.evaluate(seed_poses)])
        minimum = max(tol['frames'], round(tol['depth_seconds'] * fps)); outline = []
        if seen.any():
            typical_iou = float(np.median(iou[seen])); spread = float(np.median(np.abs(iou[seen] - typical_iou)))
            low = seen & (iou < typical_iou - max(tol['misfit_iou'], tol['misfit_mad'] * spread)) & ~covered
            against = lambda window: None if not (seed_iou[window] >= 0).any() else round(median(seed_iou[window]), 3)
            for a, b in stretches(low, join, minimum):
                window = slice(a, b + 1); value = round(median(iou[window]), 3)
                outline.append(dict(
                    id=f'alignment:{a}-{b}', angle='alignment', severity='medium' if not static[window].any() else 'high',
                    interval=[a, b], numbers=dict(iou=value, typical_iou=round(typical_iou, 3), seed_iou=against(window),
                                                  static=bool(static[window].any())),
                    message=f"frames {a}-{b}: the outline fits the mask far worse (IoU {value}) than the video's typical frame "
                            f"({typical_iou:.3f}; the raw seed there: {against(window)})",
                    route='compare it with the source and the raw seed (compare, show the raw column): a pose error is fixed with '
                          'candidates/adjust (a static interval: from its static pose); a mask cut by occlusion or blur is '
                          'recorded as a limitation'))
            taken = covered.copy()
            for f in outline:
                taken[f['interval'][0]:f['interval'][1] + 1] = True
            # Against the raw seed: a video's own typical frame is no measure when every frame is off.
            worse = seen & (seed_iou >= 0) & (iou < seed_iou - tol['seed_iou']) & ~taken
            for a, b in stretches(worse, join, minimum):
                window = slice(a, b + 1); value, before = round(median(iou[window]), 3), round(median(seed_iou[window]), 3)
                outline.append(dict(
                    id=f'seed:{a}-{b}', angle='seed', severity='medium' if not static[window].any() else 'high', interval=[a, b],
                    numbers=dict(iou=value, seed_iou=before, frames=int(worse[window].sum()), static=bool(static[window].any())),
                    message=f'frames {a}-{b}: the outline fits the mask worse (IoU {value}) than the raw seed did there ({before}): '
                            'the solve gave up outline it started with',
                    route='compare it with the raw seed on these frames (compare, show the raw column) and look at a side view. '
                          'Where the seed sits right, the solve lost it: start those frames from the seed (candidates/adjust), and '
                          'see what pulled them in report.json (support, held, physical_failures). Where the seed only draws '
                          'the outline from a pose that cannot be (through the scene, in the air, on an alike turn), or the '
                          'mesh cannot draw this outline from any pose that can, record that as a limitation with the board: '
                          'contact_iou and rest_iou say whether the part the contacts are about still fits'))
                taken[window] = True
            if typical_iou < tol['poor_iou'] and (taken & seen).sum() < .5 * seen.sum():
                outline.append(dict(
                    id='alignment:overall', angle='alignment', severity='medium', interval=[0, n - 1],
                    numbers=dict(iou=round(typical_iou, 3), seed_iou=against(slice(0, n))),
                    message=f'the outline fits the mask poorly over the whole video (median IoU {typical_iou:.3f}; the raw seed: '
                            f'{against(slice(0, n))}): no frame stands out because every frame is off',
                    route='look at the overlay on frames spread over the video: a pose that is off throughout (a wrong size, '
                          'turn or place) goes back to where it was made; a mesh that cannot draw the object, or a mask that '
                          'does not show it, is recorded as a limitation with what contact_iou and rest_iou say'))
        checks['alignment'] = ran(frames=int(seen.sum())) if seen.any() else skip('skipped', 'no frame shows the object in its mask')
        checks['seed'] = (ran(frames=int((seen & (seed_iou >= 0)).sum())) if (seen & (seed_iou >= 0)).any() else
                          skip('skipped', 'no frame shows the object in its mask'))
        # The IoU near the object's contact part and away from it, over the video and on each outline finding.
        held_points_ = None
        if held:
            from .session import held_points as load_held
            held_points_ = load_held(held, mesh, scale, n)
        physics_ = (EnvironmentPriors(p['environment_priors'], mesh, scale, z['camera_to_world'], fps=fps)
                    if Path(p['environment_priors']).is_file() else None)
        for f in outline:                    # a seed that is not physical there is no standard: say how much of it is not
            if f['angle'] == 'seed' and physics_ is not None:
                a, b = f['interval']; sample = np.unique(np.linspace(a, b, min(40, b - a + 1)).astype(int))
                off = sum(1 for g in sample if not physics_.measure(int(g), seed_poses[g], full=True)['physical_valid'])
                f['numbers']['seed_unphysical_share'] = round(off / len(sample), 2)
                if off:
                    f['message'] += (f"; the seed itself is not physical in {100 * off / len(sample):.0f} % of these frames "
                                     '(through the scene or off a declared contact), where its outline is no standard')
        from .session import physical_failures
        unphysical = (physical_failures(physics_.audit(z['poses_camera']), extent, physics_.tolerance, kept=False)
                      if physics_ is not None else [])
        checks['physical'] = (ran(frames=n, unphysical=sum(row['frames'] for row in unphysical)) if physics_ is not None else
                              skip('skipped', 'the environment priors could not be read'))
        part, named = (contact_part(physics_, z['poses_world'], extent, held_points_) if physics_ is not None else ([], []))
        parts = None
        if part and len(part) < len(v) and seen.any() and hasattr(source, 'silhouette'):
            shown = np.flatnonzero(seen)
            spread_frames = shown[np.linspace(0, len(shown) - 1, min(tol['part_frames'], len(shown))).astype(int)].tolist()
            wanted = {f['id']: [g for g in (f['interval'][0], sum(f['interval']) // 2, f['interval'][1]) if seen[g]] for f in outline}
            measured = part_overlap(source, z['poses_camera'], sorted(set(spread_frames) | {g for fs in wanted.values() for g in fs}),
                                    v, part, tol['part_reach'])
            both = lambda fs: tuple(None if not [measured[g][k] for g in fs if measured[g][k] is not None] else
                                    round(float(np.median([measured[g][k] for g in fs if measured[g][k] is not None])), 3) for k in (0, 1))
            for f in outline:
                f['numbers']['contact_iou'], f['numbers']['rest_iou'] = both(wanted[f['id']])
                f['message'] += (f"; near the contact part the IoU is {f['numbers']['contact_iou']}, elsewhere "
                                 f"{f['numbers']['rest_iou']}")
            parts = dict(named=named, vertices=len(part), share=round(len(part) / len(v), 3), frames=spread_frames,
                         contact_iou=both(spread_frames)[0], rest_iou=both(spread_frames)[1])
        checks['parts'] = (ran(frames=len(parts['frames'])) if parts else
                           skip('not_applicable', 'no declared contact or held point names a part of the object'
                                if not part else 'the contacts name the whole object'))
        findings += outline
        depth = np.array([(P[:3, :3] @ centre + P[:3, 3])[2] for P in z['poses_camera']])
        front = np.array([float(r.get('occluded_front', 0.)) if int(r.get('occluded', 0)) >= tol['hidden_pixels'] else np.nan
                          for r in rows]) / depth
        for a, b in stretches(front > tol['occlusion'], join, max(tol['frames'], round(tol['lean_seconds'] * fps))):
            value = round(float(np.nanmedian(front[a:b + 1])), 3)
            findings.append(dict(
                id=f'occlusion:{a}-{b}', angle='occlusion', severity='high', interval=[a, b], numbers=dict(in_front=value),
                message=f'frames {a}-{b}: where the person hides the object in the image, the model lies {100 * value:.0f} % of its '
                        'depth in front of them; the person would be hidden instead',
                route='move it behind (often the end the hand holds): adjust or candidates on these frames; if the depth of the '
                      'person there cannot be trusted, record that as a limitation'))
        checks['occlusion'] = (ran(frames=int(np.isfinite(front).sum())) if np.isfinite(front).any() else
                               skip('not_applicable', 'no person hides the object in any frame'))
        with np.load(p['motion'], allow_pickle=False) as raw:
            tracker = raw['camera_to_world'][:, :3, :3] @ raw['poses_camera'][:, :3, :3]
        branch, off_tracker = branches(z['poses_world'][:, :3, :3], tracker, turns)
        found = switches(branch, off_tracker, shot, tol['settle_deg'], z['poses_world'][:, :3, :3])
        checks['branch'] = ran(turns=len(turns)) if len(turns) > 1 else skip('not_applicable', 'the mesh has no alike turn')
        for i, (a, b, f, before, after) in enumerate(found):
            # the side without a static interval is turned: from the change to the next one (or the shot's end), or back
            later = range(f, next((g for _, _, g, _, _ in found[i + 1:]), int(np.flatnonzero(shot == shot[f])[-1]) + 1))
            earlier = range(found[i - 1][2] if i else int(np.flatnonzero(shot == shot[f])[0]), f)
            side = later if not static[later].any() else earlier if not static[earlier].any() else None
            T = np.eye(4)            # onto the other side's branch: the run is the tracker turned by turns[branch]
            T[:3, :3] = turns[after].T @ turns[before] if side is later else turns[before].T @ turns[after]
            numbers = dict(frame=f, turn=np.round(T[:3, :3], 4).tolist(), off_tracker_deg=round(float(off_tracker[a:b + 1].max()), 1),
                           iou=round(median(float(r['iou']) for r in rows[a:b + 1]), 3))
            candidate = None
            if candidates and side is not None:
                poses = z['poses_camera'].copy(); poses[side] = poses[side] @ T
                # the mesh is symmetric only to a fraction of its extent: seat the turned frames on what they touch
                physics = EnvironmentPriors(p['environment_priors'], mesh, scale, z['camera_to_world'])
                for g in side:
                    poses[g] = physics.project_pose(g, poses[g])
                seed = out / f'branch_{a}_{b}.npz'
                np.savez_compressed(seed, **dict(z, poses_camera=poses, poses_world=z['camera_to_world'] @ poses))
                result = solve(root, dict(id=f'audit_branch_{a}_{b}', motion=str(seed), intervals=[[a, b]],
                                          options=dict(outer_iterations=CANDIDATE_PASSES)))
                with np.load(result['motion'], allow_pickle=False) as c:
                    refit, refit_world = c['poses_camera'], c['poses_world']
                crows = source.evaluate(refit, range(a, b + 1))
                report = read(Path(result['run']) / 'report.json')
                candidate = dict(run=result['run'], moved=bool(np.max(np.abs(refit - z['poses_camera'])) > CHANGED_POSE),
                                 turned=[side.start, side.stop - 1],
                                 iou=round(median(float(r['iou']) for r in crows), 3),
                                 changes=len(switches(*branches(refit_world[:, :3, :3], tracker, turns), shot, tol['settle_deg'],
                                                      refit_world[:, :3, :3])),
                                 physical_failed_frames=len(report['physical_failed_frames']))
                boards.append(depth_board(out / f'branch_{a}_{b}.jpg', p, z, obs, mesh, {'current': z['poses_camera'], 'one branch': refit},
                                          [a, (a + b) // 2, b]))
            findings.append(dict(
                id=f'branch:{a}-{b}', angle='branch', severity='high', interval=[a, b], numbers=numbers, candidate=candidate,
                message=f'frames {a}-{b}: the object turns onto another of its symmetric poses (they draw the same outline) at '
                        f'frame {f}, which the tracker does not: nothing in the image asks for this turn',
                route=(f'compare the candidate (frames {side.start}-{side.stop - 1} on the other branch, the seam solved again) with '
                       f'the best on frames {[a, (a + b) // 2, b]}; select it unless the source shows the object really turning. '
                       if side is not None else 'both sides hold static intervals: ') +
                      'A static pose on another branch than the tracker does this; a session initialised before init chose the '
                      'branch needs a new init'))
        held_excess, held_limits = np.full(n, np.nan), {}
        points = None
        if held:
            from .session import held_distances, held_points
            points = held_points(held, mesh, scale, n)          # None: the file holds no point (no held evidence)
        if points is not None:

            def farther(world):                                          # per frame: the farther hand, in its sigmas
                out = np.full(n, np.nan)
                for f, e in zip(points['frame'], (held_distances(world, points) - points['gap']) / points['sigma']):
                    out[f] = e if np.isnan(out[f]) else max(out[f], e)
                return out
            held_excess = farther(z['poses_world'])
            far = np.nan_to_num(held_excess) > tol['held_sigmas']
            for a, b in stretches(far, join, max(tol['frames'], round(tol['lean_seconds'] * fps))):
                window = slice(a, b + 1)
                numbers = dict(excess_sigmas=round(float(np.nanmedian(held_excess[window])), 2),
                               worst_sigmas=round(float(np.nanmax(held_excess[window])), 2),
                               sigma_of_extent=round(float(np.median(points['sigma']) / extent), 3))
                boards.append(depth_board(out / f'held_{a}_{b}.jpg', p, z, obs, mesh, {'current': z['poses_camera']}, [a, (a + b) // 2, b],
                                          points))
                findings.append(dict(
                    id=f'held:{a}-{b}', angle='held', severity='medium', interval=[a, b], numbers=numbers,
                    message=f"frames {a}-{b}: the object passes {numbers['excess_sigmas']} sigma (worst {numbers['worst_sigmas']}) beyond "
                            'where the body-only pass holds it (sigma is that estimate\'s own uncertainty)'))
                held_limits[f'held:{a}-{b}'] = HELD_LIMITATION
        checks['held'] = (ran(points=int(len(points['frame']))) if points is not None else
                          skip('not_applicable', 'the held-points file holds no point' if held else 'no held points were given'))
        boxes, up = scene_boxes(p['scene'])
        if up is None:
            raise ValueError('the scene needs coordinates.up_axis for the statics angle')
        shared = shared_poses(p, z['frame_ids'], scale)
        from .support import stands
        priors = (EnvironmentPriors(p['environment_priors'], mesh, scale, z['camera_to_world'])
                  if shared and Path(p['environment_priors']).is_file() else None)
        intervals = states.get('static_intervals', [])
        checks['statics'] = (ran(intervals=len(intervals), shared_samples=sum(1 for f, _, _ in shared if any(a <= f <= b for a, b in intervals)))
                             if intervals else skip('not_applicable', 'no static interval is declared'))
        for a, b in intervals:
            P = z['poses_world'][a]; world = v @ P[:3, :3].T + P[:3, 3]; com = P[:3, :3] @ centre + P[:3, 3]
            here = assess(world, com, boxes, up, tol['touch'] * extent, tol['margin'] * extent, tol['friction'] * extent)
            if not here['stable']:
                towards = leaning_on(world, com, boxes, here['tip'], tol['reach'] * extent) if here['tip'] else (None, None)
                what = (f"tips toward {towards[0]} ({towards[1]:.3f} away)" if towards[0] else
                        'touches nothing' if not here['contacts'] else 'tips, with nothing there to lean on')
                findings.append(dict(
                    id=f'statics:{a}-{b}', angle='statics', severity='high', interval=[a, b], contacts=here['contacts'],
                    numbers=dict(support_distance=here['support_distance'], gaps=here['gaps']),
                    message=f'static frames {a}-{b}: the pose cannot rest: it {what}',
                    route='start the interval from the shared-size pose with its contacts (init static_poses; asset_fit rebase writes '
                          'them), or declare in the environment priors the contact the source shows, and solve again'))
            differing = []                    # the shared-size samples of this interval that the trajectory does not match
            for f, Q, sample in shared:
                if not a <= f <= b:
                    continue
                # The turn about the long axis of an elongated object is left to the trajectory's many frames.
                turn = (float(np.degrees(np.arccos(np.clip(abs(P[:3, axis] @ Q[:3, axis]), 0, 1)))) if elongated else
                        min(float(np.degrees(Rotation.from_matrix(P[:3, :3].T @ Q[:3, :3] @ S).magnitude())) for S in turns))
                shift = float(np.linalg.norm((P[:3, :3] - Q[:3, :3]) @ centre + P[:3, 3] - Q[:3, 3]) / extent)
                Wq = v @ Q[:3, :3].T + Q[:3, 3]
                them = assess(Wq, Q[:3, :3] @ centre + Q[:3, 3], boxes, up, tol['touch'] * extent, tol['margin'] * extent, tol['friction'] * extent)
                poses = z['poses_camera'].copy(); poses[f] = np.linalg.inv(z['camera_to_world'][f]) @ Q
                theirs, ours = source.evaluate(poses, [f])[0], rows[f]
                evidence = {k: dict(trajectory=round(float(x(ours)), 4), shared=round(float(x(theirs)), 4)) for k, x in
                            (('iou', lambda r: r['iou']), ('depth_error', lambda r: r['depth_error']),
                             ('profile', lambda r: profile_error(r) or -1.))}
                if (turn <= tol['agree_deg'] and shift <= tol['agree_shift'] and set(them['contacts']) <= set(here['contacts'])
                        and evidence['iou']['shared'] - evidence['iou']['trajectory'] <= tol['agree_iou']):
                    continue
                board = static_board(out / f'static_{a}_{b}_{len(differing)}.jpg', p, z, mesh, f,
                                     {'trajectory': P, f'shared size ({sample})': Q}, boxes, up, tol['reach'] * extent)
                boards.append(board)
                # A shared-size pose that does not stand (support.py: a corner up, or leaning away from what holds it) is
                # no evidence against a rest that does; the size measured in it may carry that tilt, which is main prep's
                # to check.
                rested = z['poses_world'].copy(); rested[a:b + 1] = Q
                ours, theirs = (stands(priors, w, (a, b)) if priors is not None else None for w in (z['poses_world'], rested))
                differing.append(dict(
                    frame=f, sample=sample, turn_deg=round(turn, 1), shift=round(shift, 3), board=board,
                    contacts=them['contacts'], evidence=evidence, unsteady=bool(ours and theirs and ours[0] and not theirs[0]),
                    **({'support_pct': dict(trajectory=ours[1], shared=theirs[1])} if ours and theirs else {})))
            if differing:                     # one finding for the interval, its samples inside
                unsteady = all(d['unsteady'] for d in differing); worst = max(differing, key=lambda d: (d['turn_deg'], d['shift']))
                each = '; '.join(
                    f"frame {d['frame']} ({d['sample']}): {d['turn_deg']:.1f} deg ({'long axis' if elongated else 'turn'}) and "
                    f"{100 * d['shift']:.1f} % of the object extent, touching {', '.join(d['contacts']) or 'nothing'}, IoU there "
                    f"{d['evidence']['iou']['shared']} against {d['evidence']['iou']['trajectory']}" +
                    (f" (that pose does not stand: its support corners {', '.join(f'{h:.1f}' for h in d['support_pct']['shared'])} % "
                     'of the length off)' if d['unsteady'] else '') for d in differing)
                findings.append(dict(
                    id=f'statics:shared:{a}-{b}', angle='statics', severity='medium' if unsteady else 'high', interval=[a, b],
                    frame=worst['frame'], sample=worst['sample'], samples=differing,
                    numbers=dict(turn_deg=worst['turn_deg'], shift=worst['shift'],
                                 contacts=dict(trajectory=here['contacts'], shared=worst['contacts']), evidence=worst['evidence'],
                                 **({'support_pct': worst['support_pct']} if 'support_pct' in worst else {})),
                    message=f"static frames {a}-{b} (touching {', '.join(here['contacts']) or 'nothing'}) differ from the shared-size "
                            f"pose of {len(differing)} sample{'s' if len(differing) > 1 else ''}: {each}. The size was measured in "
                            'those poses' + ('; but none of them stands and this rest does: their tilt is no evidence against it, '
                                             'and the size may carry it' if unsteady else ''),
                    route=('keep this rest if the source agrees (the side view of the board shows the lean); record the difference as '
                           'a limitation with that board; the shared size is main prep\'s to check' if unsteady else
                           'start the interval from that pose with its contacts (init static_poses; asset_fit rebase writes them) and '
                           'solve again; or, if the source shows otherwise, record why as a limitation')))
    from .support import NO_SLIP, report as standing
    intervals = states.get('static_intervals', [])
    stands = (standing(EnvironmentPriors(p['environment_priors'], mesh, scale, z['camera_to_world'], fps=fps),
                       z['camera_to_world'] @ z['poses_camera'], intervals)
              if Path(p['environment_priors']).is_file() else None)
    for rest in (stands or {}).get('rests', []):
        a, b = rest['interval']
        if rest.get('floating'):
            findings.append(dict(
                id=f'support:{a}-{b}', angle='support', severity='medium', interval=[a, b], numbers=rest,
                message=f"static frames {a}-{b} stand {rest['heights_pct'][0]:.1f} % of the object's length above {rest['surface']}, "
                        f"the nearest surface the scene has: nothing holds them",
                route='if the source shows the object held still or on something the scene lacks, record it as a limitation; '
                      'otherwise start the interval from a pose on the surface and solve again'))
        elif rest.get('sunk'):
            findings.append(dict(
                id=f'support:{a}-{b}', angle='support', severity='high', interval=[a, b], numbers=rest,
                message=f"static frames {a}-{b} sink {-rest['lowest_pct']:.1f} % of the object's length below {rest['surface']} "
                        f"(within {stands['touch_pct']:.1f} % counts as on it): the object passes through what it stands on",
                route='solve the interval again from a pose on the surface (a floor barrier in the priors keeps it above; the '
                      'template writes one); if the surface is not where the scene puts it, that is the scene\'s to correct'))
        elif rest.get('unclear'):
            if abs(rest['lowest_pct']) > stands['touch_pct']:
                findings.append(dict(
                    id=f'support:{a}-{b}', angle='support', severity='medium', interval=[a, b], numbers=rest,
                    message=f"static frames {a}-{b}: the object's lowest point is {rest['lowest_pct']:.1f} % of its length off "
                            f"{rest['surface']}, and which face it stands on is not clear from its pose (the one pointing most down "
                            f"is {rest['face_deg']:.0f} deg from down, another {rest['next_deg']:.0f}): nothing was pulled",
                    route='look at the level side view: seat the rest on what the source shows it standing on (repair view, then '
                          'keys) and solve again, or record what holds it as a limitation'))
        elif not rest['down']:
            findings.append(dict(
                id=f'support:{a}-{b}', angle='support', severity='high', interval=[a, b], numbers=rest,
                message=f"static frames {a}-{b} do not stand on {rest['surface']}: it needs "
                        f"{'the bottom edge by ' + ', '.join(rest['lean']) if rest['needs'] == 'edge' else 'its bottom face'} down, whose "
                        f"corners stand {', '.join(f'{h:.1f}' for h in rest['heights_pct'])} % of its length off it, its lowest point "
                        f"{rest['lowest_pct']:.1f} % (within {stands['slack_pct']:.1f} and {stands['touch_pct']:.1f} % count as down). A lean "
                        f"toward or away from the camera the outline cannot see does this, or a rest set afloat",
                route='solve the interval again (the solver weighs support with the outline, and gives up at most a little '
                      'outline for it); if the outline holds it off, turn the rest by eye until the edge or face the source '
                      'shows is down (repair view, then keys), and keep the source the judge; a face the object never stands '
                      'on (the pose is right, the hull\'s facet is not its base) is recorded as a limitation'))
    missed = (stands or {}).get('skipped', [])
    checks['support'] = (skip('skipped', 'the environment priors could not be read') if stands is None else
                         skip('not_applicable', 'no static interval is declared') if not intervals else
                         skip('skipped', '; '.join(f"frames {m['interval'][0]}-{m['interval'][1]}: {m['reason']}" for m in missed)) if missed else
                         ran(intervals=len(stands['rests'])))
    # How the point under each horizontal contact travels: held by the solve only where the agent declared no slip.
    slides = (stands or {}).get('slides', [])
    checks['slide'] = (ran(pairs=len(slides), undeclared=sum(1 for r in slides if r['motion'] is None)) if slides else
                       skip('not_applicable', 'no contact with a horizontal surface is declared across moving frames'))
    for declared in (True, False):
        fast = np.zeros(len(z['poses_camera']), bool); rate = np.zeros(len(fast)); names = {}
        for row in slides:
            if (row['motion'] in NO_SLIP) != declared or row['motion'] == 'sliding':
                continue
            if row['rate_pct'] > tol['slide_rate']:
                fast[row['frame']] = True; rate[row['frame']] = max(rate[row['frame']], row['rate_pct'])
                names.setdefault(row['frame'], set()).add(row['relation'])
        for a, b in stretches(fast, 0, units.frames(tol['slide_seconds'], fps)):
            worst = float(rate[a:b + 1].max()); contacts = sorted({name for f in range(a, b + 1) for name in names.get(f, ())})
            findings.append(dict(
                id=f'slide:{a}-{b}', angle='support', severity='high' if declared else 'medium', interval=[a, b],
                numbers=dict(max_slide_pct_per_second=round(worst, 1), contacts=contacts, declared=declared),
                message=(f"frames {a}-{b}: the point the object stands on under {', '.join(contacts)} travels up to {worst:.0f} % of "
                         "its length a second" + (', where the priors declare that it does not slip: it skates where it should '
                                                  'roll or pivot' if declared else
                                                  ', and the priors do not say how this contact moves')),
                route=('solve the window again (support holds a contact declared pinned or rolling); if the source shows the '
                       'object dragged there, the declaration is wrong: declare it sliding' if declared else
                       'if the source shows the object dragged or pushed along the surface there, that is how it moved: '
                       'record it as a fact (a limitation naming the frames; motion: sliding on the relation in priors written '
                       'from now on). If it shows the object turning or rolling on that point, declare the relation pinned or '
                       'rolling in the priors and solve again: only a declared contact is held')))
    # What is not physical, one finding a stretch; a static interval's other findings of the same pose go inside it.
    for row in unphysical:
        a, b = row['interval']
        same = [f for f in findings if f['angle'] in ('statics', 'support') and f['interval'][0] >= a and f['interval'][1] <= b]
        findings = [f for f in findings if not any(f is g for g in same)]
        findings.append(dict(
            id=f'physical:{a}-{b}', angle='physical', severity='high', interval=[a, b],
            numbers=dict(frames=row['frames'], relations=row['relations'], boxes=row['boxes']),
            parts=[dict(id=f['id'], message=f['message'], numbers=f.get('numbers'), samples=f.get('samples')) for f in same],
            message=row['message'] + (': the same pose also shows as ' + ', '.join(f['id'] for f in same) + ' (parts)' if same else ''),
            route=row['route']))
    missing = {name: c['reason'] for name, c in checks.items() if c['status'] == 'skipped'}
    if missing:
        findings.append(dict(
            id='coverage', angle='coverage', severity='medium', interval=[0, n - 1], numbers=dict(skipped=missing),
            message='the audit could not run every check: ' + '; '.join(f'{name} ({why})' for name, why in missing.items()),
            route='what a skipped check measures is yours to look at instead (the side views for depth and lean, the level view '
                  'for how a rest stands): record what you saw as this finding\'s limitation, or supply what the check lacked '
                  'and audit again. Clean means every check that had something to look at ran'))
    findings = unique(findings)
    findings, recorded = split_limitations(findings, {**held_limits, **limited})
    record = dict(schema='object-trajectory-audit/v1', session=str(root), run=str(run), motion=dict(path=str(motion), sha256=sha(motion)),
                  tolerances=tol, typical_profile=typical, elongated=bool(elongated), checks=checks, parts=parts,
                  frames=dict(iou=np.round(iou, 3).tolist(), seed_iou=np.round(seed_iou, 3).tolist(),
                              profile=np.round(profile, 4).tolist(), mirror_profile=np.round(mirror_profile, 4).tolist(),
                              lean_deg=np.round(angles, 1).tolist(), occlusion_front=np.round(front, 3).tolist(),
                              branch=branch.tolist(), off_tracker_deg=np.round(off_tracker, 1).tolist(),
                              reflected_profile=np.round(reflected_profile, 4).tolist(), reflected_iou=np.round(reflected_iou, 3).tolist(),
                              held_excess_sigmas=np.round(held_excess, 2).tolist()),
                  held=dict(path=str(held), sha256=sha(held)) if held else None,
                  findings=findings, limitations=recorded,
                  status='findings' if findings else 'clean_with_limitations' if recorded else 'clean',
                  boards=[str(b) for b in boards])
    write(out / 'audit.json', clean(record))
    return summary(record, out)


def clean(value):
    """JSON-safe: NaN to None, arrays to lists."""
    if isinstance(value, dict):
        return {k: clean(x) for k, x in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(x) for x in value]
    if isinstance(value, (float, np.floating)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    return value


def summary(record, out):
    findings = record['findings']
    # a candidate whose solve found no step (moved false) is the run itself: nothing to compare or compose
    # (compose refused the request for such a candidate)
    compare = [dict(finding=f['id'], compare_request=dict(run=f['candidate']['run'], frames=[f['interval'][0], sum(f['interval']) // 2, f['interval'][1]]))
               for f in findings if f.get('candidate') and f['candidate'].get('moved', True)]
    value = dict(audit=str(out / 'audit.json'), status=record['status'], findings=[f['id'] for f in findings],
                 limitations=[f['id'] for f in record['limitations']], boards=record['boards'], candidates=compare,
                 next='each finding says what to change; fix it, select the result and audit that run again' if findings else
                 'the trajectory passed its audit' + (' with the recorded limitations' if record['limitations'] else ''))
    # Several windows' candidates are taken together, else selecting one drops the others; but two whose windows overlap
    # propose different poses for the same frames (a mirror and a held candidate over one stretch, say): those are
    # compared and one chosen, so the request composes only candidates of disjoint windows (findings in order).
    windows_of = {f['id']: f['interval'] for f in findings}
    kept, conflicts = [], []
    for c in compare:
        a, b = windows_of[c['finding']]
        other = next((k for k in kept if not (b < windows_of[k['finding']][0] or windows_of[k['finding']][1] < a)), None)
        if other is None:
            kept.append(c)
        else:
            conflicts.append([other['finding'], c['finding']])
    if conflicts:
        value['conflicts'] = conflicts
        value['next'] += ('; candidates whose windows overlap (conflicts): compare them on those frames and choose one, '
                          'then audit again')
    if len(kept) > 1:
        value['compose_request'] = dict(run=record['run'], candidates=[c['compare_request']['run'] for c in kept])
        value['next'] += ('; candidates of different windows: compose them (compose_request as it is), compare the '
                          'result and select it or not')
    return value


def latest(root, run):
    """The newest audit of this run's current motion (with its path), or None."""
    motion = sha(Path(run) / 'object_motion.npz')
    rows = [dict(read(f), path=str(f)) for f in sorted((Path(root) / 'audits').glob('*/audit.json'), key=lambda f: f.stat().st_mtime_ns)]
    rows = [r for r in rows if Path(r['run']).resolve() == Path(run).resolve() and r['motion']['sha256'] == motion]
    return rows[-1] if rows else None


def depth_board(path, p, z, obs, mesh, tracks, frames, held=None):
    """Per frame: the source with each track's outline, then a side view and a view from above in the camera
    frame, with MoGe's points of the person (grey) and of the object (green), and the held points (black crosses:
    where the body-only pass puts the holding hands)."""
    import cv2
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from ..video_frames import read_frames
    colors = ['#eb6834', '#2a78d6', '#1baf7a']
    scale = float(z['scale']); v = mesh.vertices * scale; k = np.linspace(0, len(v) - 1, 1500).astype(int)
    images = read_frames(p['video'], sorted({int(z['frame_ids'][f]) for f in frames}))
    fig, axes = plt.subplots(len(frames), 3, figsize=(16, 5 * len(frames)), squeeze=False,
                             gridspec_kw=dict(width_ratios=[1.2, 1, 1]))
    for row, f in enumerate(frames):
        im = images[int(z['frame_ids'][f])][:, :, ::-1].copy(); H, W = im.shape[:2]; factor = W / obs['masks'].shape[2]
        boxes = []
        for (name, poses), c in zip(tracks.items(), colors):
            K = np.asarray(z['intrinsics'][f], float).copy(); K[:2] *= factor
            X = v @ poses[f][:3, :3].T + poses[f][:3, 3]; uv = X[:, :2] / X[:, 2:] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
            sil = np.zeros((H, W), np.uint8); cv2.fillPoly(sil, list(np.round(uv[mesh.faces] * 8).astype(np.int32)), 1, shift=3)
            outline, _ = cv2.findContours(sil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(im, outline, -1, tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)), 2)
            ys, xs = np.nonzero(sil)
            if len(xs):
                boxes.append((xs.min(), ys.min(), xs.max(), ys.max()))
        hands = np.zeros((0, 3))
        if held is not None and np.any(held['frame'] == f):
            world_to_camera = np.linalg.inv(np.asarray(z['camera_to_world'][f], float))
            hands = held['point'][held['frame'] == f] @ world_to_camera[:3, :3].T + world_to_camera[:3, 3]
            uv = hands[:, :2] / hands[:, 2:] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
            for u, w in np.round(uv).astype(int):
                cv2.drawMarker(im, (int(u), int(w)), (0, 0, 0), cv2.MARKER_TILTED_CROSS, 18, 3)
            boxes += [(u - 12, w - 12, u + 12, w + 12) for u, w in np.round(uv).astype(int)]
        if boxes:
            x0, y0 = max(min(b[0] for b in boxes) - 40, 0), max(min(b[1] for b in boxes) - 40, 0)
            x1, y1 = min(max(b[2] for b in boxes) + 40, W), min(max(b[3] for b in boxes) + 40, H)
            im = im[y0:y1, x0:x1]
        axes[row, 0].imshow(im); axes[row, 0].set_axis_off()
        axes[row, 0].set_title(f'frame {f}: ' + ', '.join(f'{name} ({c})' for name, c in zip(tracks, ('orange', 'blue', 'green'))), fontsize=10, loc='left')
        K = obs['K'][f]; depth = obs['depth'][f]
        points = {}
        for name, mask in (('person (MoGe)', obs['people'][f] > 0), ('object (MoGe)', (obs['masks'][f] > 0) & ~(obs['people'][f] > 0))):
            ys, xs = np.nonzero(mask & np.isfinite(depth) & (depth > 0)); step = max(1, len(xs) // 4000)
            d = depth[ys[::step], xs[::step]]
            points[name] = np.c_[(xs[::step] - K[0, 2]) / K[0, 0] * d, (ys[::step] - K[1, 2]) / K[1, 1] * d, d]
        for col, (i, j, sign, xlabel, ylabel, title) in enumerate(((2, 1, -1, 'depth from the camera', 'height (up)', 'side view, camera on the left'),
                                                                   (2, 0, 1, 'depth from the camera', 'right', 'view from above'))):
            ax = axes[row, col + 1]
            for (name, X), c in zip(points.items(), ('#b9b8b2', '#7fd3b2')):
                ax.scatter(X[:, i], sign * X[:, j], s=1, color=c, label=name)
            for (name, poses), c in zip(tracks.items(), colors):
                X = v[k] @ poses[f][:3, :3].T + poses[f][:3, 3]
                ax.scatter(X[:, i], sign * X[:, j], s=1.5, color=c, label=name)
            if len(hands):
                ax.scatter(hands[:, i], sign * hands[:, j], s=90, marker='x', linewidths=2.5, color='black', label='held (body-only hands)')
            ax.set_aspect('equal', adjustable='datalim'); ax.grid(color='#e6e5e0', lw=.8)
            ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.set_title(f'frame {f}: {title}', fontsize=10, loc='left')
            if row == 0 and col == 0:
                legend = ax.legend(fontsize=8, loc='best', frameon=False)
                for handle in legend.legend_handles:                  # one readable size for points and crosses
                    handle.set_sizes([30])
    fig.suptitle('Where each pose is in depth: the hand-held end belongs at the hands, the rest near the observed object depth', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, .98)); fig.savefig(path, dpi=80); plt.close(fig)
    return str(path)


def static_board(path, p, z, mesh, f, poses, boxes, up, reach):
    """The static pose and the shared-size pose: on the source, and seen from the side (the camera's
    viewing direction across, up upwards) with the slices of the scene objects within reach."""
    import cv2
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from scipy.spatial import ConvexHull
    from ..video_frames import read_frames
    colors = ['#eb6834', '#2a78d6']
    scale = float(z['scale']); v = mesh.vertices * scale; up = np.asarray(up, float)
    im = read_frames(p['video'], [int(z['frame_ids'][f])])[int(z['frame_ids'][f])][:, :, ::-1].copy(); H, W = im.shape[:2]
    with np.load(p['observations'], allow_pickle=False) as obs:
        factor = W / obs['masks'].shape[2]
    C = z['camera_to_world'][f]; boxes_xy = []
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(14, 7), gridspec_kw=dict(width_ratios=[.8, 1.2]))
    worlds = {name: v @ P[:3, :3].T + P[:3, 3] for name, P in poses.items()}
    pivot = np.mean([w.mean(0) for w in worlds.values()], 0); view = pivot - C[:3, 3]
    h = view - up * (view @ up); h /= np.linalg.norm(h); across = np.cross(up, h)
    flat = lambda x: np.c_[(x - pivot) @ h, (x - pivot) @ up]
    for (name, world), c in zip(worlds.items(), colors):
        cam = (world - C[:3, 3]) @ C[:3, :3]; K = np.asarray(z['intrinsics'][f], float).copy(); K[:2] *= factor
        uv = cam[:, :2] / cam[:, 2:] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
        sil = np.zeros((H, W), np.uint8); cv2.fillPoly(sil, list(np.round(uv[mesh.faces] * 8).astype(np.int32)), 1, shift=3)
        outline, _ = cv2.findContours(sil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(im, outline, -1, tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)), 2)
        ys, xs = np.nonzero(sil); boxes_xy.append((xs.min(), ys.min(), xs.max(), ys.max()))
        q = flat(world); hull = ConvexHull(q).vertices
        a1.fill(q[hull, 0], q[hull, 1], color=c, alpha=.45, label=name)
    x0, y0 = max(min(b[0] for b in boxes_xy) - 40, 0), max(min(b[1] for b in boxes_xy) - 40, 0)
    x1, y1 = min(max(b[2] for b in boxes_xy) + 40, W), min(max(b[3] for b in boxes_xy) + 40, H)
    a0.imshow(im[y0:y1, x0:x1]); a0.set_axis_off(); a0.set_title(f'frame {f}: ' + ', '.join(f'{n} ({c})' for n, c in zip(poses, ('orange', 'blue'))), fontsize=10, loc='left')
    grid = np.stack(np.meshgrid(*[np.linspace(-1, 1, 21)] * 3), -1).reshape(-1, 3)
    width = max(np.ptp((w - pivot) @ across) for w in worlds.values())
    for b in boxes:
        inside = b['centre'] + (grid * b['half']) @ b['R'].T
        inside = inside[(np.abs((inside - pivot) @ across) <= width / 2 + .02 * reach) & (np.linalg.norm(inside - pivot, axis=1) <= 2 * reach)]
        if len(inside) < 3:
            continue
        q = flat(inside)
        try:
            hull = ConvexHull(q).vertices
        except Exception:
            continue
        a1.fill(q[hull, 0], q[hull, 1], color='#7d8a99', alpha=.35, lw=0)
        a1.text(*q.mean(0), b['name'], fontsize=8, color='#333', ha='center')
    q = np.concatenate([flat(w) for w in worlds.values()]); lo, hi = q.min(0), q.max(0); pad = .15 * (hi - lo).max()
    a1.set_xlim(lo[0] - 2 * pad, hi[0] + 2 * pad); a1.set_ylim(lo[1] - pad, hi[1] + pad); a1.set_aspect('equal')
    a1.legend(fontsize=9, loc='upper left', frameon=False); a1.grid(color='#e6e5e0', lw=.8)
    a1.set_title('side view: camera on the left, up is up; grey: scene objects', fontsize=10, loc='left')
    fig.tight_layout(); fig.savefig(path, dpi=85); plt.close(fig)
    return str(path)
