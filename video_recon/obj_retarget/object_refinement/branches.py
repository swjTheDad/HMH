"""Discrete material identity, measured independently and selected over a shot.

Geometry proposes rotations; images, reviewed poses and independent measurements
decide them. Missing observations never count against a candidate. Continuity is
a cost on *changes of correction*, not on object motion, so a real turn in the
input is preserved. Ties retain the input and produce review material, not a gate.
"""
from pathlib import Path

import cv2
import numpy as np
import trimesh
from scipy.spatial import cKDTree

from .audit import alike_turns


def discover(vertices, faces, tolerance=.025, share=.95, limit=24, partial_limit=6):
    """Mesh-frame rigid transforms, identity first, including non-axis rotations.

    In addition to the established symmetry test, match frames made from the
    mesh's area-weighted surface normals. Their angles come from the mesh, not
    an angle grid. Keep a few approximate matches as occlusion hypotheses: an
    asymmetric object can have ambiguous visible parts. Every hypothesis still
    competes against the actual visible mask/depth before any pose is changed.
    Transforms rotate about the surface centroid, including off-origin meshes.
    """
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    centre = mesh.centroid
    v = np.asarray(vertices, float) - centre
    extent = float(np.ptp(v, 0).max())
    if not extent > 0:
        raise ValueError('Branch discovery needs a nonzero mesh extent')
    points, _ = trimesh.sample.sample_surface(mesh, 4000, seed=0)
    points -= centre
    dense, _ = trimesh.sample.sample_surface(mesh, 60000, seed=1)
    tree = cKDTree(np.r_[v, dense - centre])
    rotations = alike_turns(v, faces, tol=tolerance, share=share)
    modes = []
    for i in np.argsort(-mesh.area_faces):
        normal = mesh.face_normals[i]
        if not any(normal @ n > .995 for n in modes):
            modes.append(normal)
        if len(modes) == 24:
            break
    if len(modes) > 1:
        a = modes[0]
        b = min(modes[1:], key=lambda n: abs(a @ n))
        cosine = float(a @ b)

        def frame(x, y):
            y = y - (x @ y) * x
            y /= np.linalg.norm(y)
            return np.c_[x, y, np.cross(x, y)]

        if abs(cosine) < .95:
            source = frame(a, b)
            for x in modes:
                for y in modes:
                    if abs(float(x @ y) - cosine) < .03:
                        rotation = frame(x, y) @ source.T
                        if not any(np.allclose(rotation, r, atol=.03) for r in rotations):
                            rotations.append(rotation)
    rows = []
    for r in rotations:
        forward = tree.query(points @ r.T)[0]
        backward = tree.query(points @ r)[0]
        fraction = float(min(np.mean(forward <= tolerance * extent), np.mean(backward <= tolerance * extent)))
        error = float(max(np.quantile(forward, share), np.quantile(backward, share)) / extent)
        if any(np.max(np.abs(r - row['rotation'])) < .04 for row in rows):
            continue
        rows.append(dict(rotation=r, surface_share=fraction, surface_error=error,
                         geometric_symmetry=bool(fraction >= share)))
    # The strongest geometric aliases plus a bounded set of partial matches.
    identity, others = rows[0], sorted(rows[1:], key=lambda row: (-row['surface_share'], row['surface_error']))
    exact = [r for r in others if r['geometric_symmetry']]
    partial = []
    for row in others:
        if row['geometric_symmetry']:
            continue
        # Partial-shape proposals should explore different material placement,
        # not use the budget on small normal-estimation perturbations.
        separated = all(np.mean(np.linalg.norm(points @ (row['rotation'] - other['rotation']).T, axis=1))
                        > .15 * extent for other in [identity, *exact, *partial])
        if separated:
            partial.append(row)
        if len(partial) == partial_limit:
            break
    kept = [identity, *(exact + partial)[:limit - 1]]
    transforms = []
    for row in kept:
        r = row.pop('rotation')
        t = np.eye(4); t[:3, :3] = r; t[:3, 3] = centre - r @ centre
        transforms.append(t)
        row['transform'] = t.tolist()
        row['degrees'] = float(np.degrees(np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1))))
    return np.asarray(transforms), dict(candidates=kept, centre=centre.tolist(), tolerance=tolerance,
                                       share=share, partial_limit=partial_limit,
                                       truncated=len(exact) + len(partial) + 1 > limit,
                                       method='surface normal frames and bidirectional surface overlap')


def sequence(cost, switch=8.):
    """Minimum-cost correction labels and cost; exact ties keep label zero."""
    cost = np.asarray(cost, float)
    n, k = cost.shape
    if not n or not k or np.any(np.isnan(cost)):
        raise ValueError('Expected a nonempty frame/candidate cost array without NaN')
    transition = switch * (np.arange(k)[:, None] != np.arange(k)[None])
    acc = cost[0].copy()
    back = np.zeros((n, k), int)
    for f in range(1, n):
        options = acc[:, None] + transition
        back[f] = options.argmin(0)
        acc = options.min(0) + cost[f]
    path = np.empty(n, int); path[-1] = int(acc.argmin())
    total = float(acc[path[-1]])
    for f in range(n - 1, 0, -1):
        path[f - 1] = back[f, path[f]]
    return path, total


def costs(scores, confidence, noise):
    """One-sided, noise-normalized evidence; missing scores are unconstrained.

    A hidden feature does not become a negative observation, even when another
    candidate has a score. Positive, independently located marks are represented
    by a score for every candidate, including those predicting them elsewhere.
    """
    scores = np.asarray(scores, float)
    finite = np.isfinite(scores)
    best = np.max(np.where(finite, scores, -np.inf), axis=1)
    best[~finite.any(1)] = 0.
    gap = np.where(finite, best[:, None] - scores, 0.)
    return np.clip((gap - noise) / max(noise, 1e-9), 0., 5.) * np.asarray(confidence)[:, None]


def choose(channels, confidence, cuts=(), switch=8., margin=2., splits=None):
    """Select shot paths, counterfactual margins and split-observation stability.

    ``channels`` maps a name to (score array, noise scale). A clear choice must
    survive odd/even evidence splits. Strong disagreement between independent
    channels is reported even if their sum happens to have a clear winner.
    """
    n, k = next(iter(channels.values()))[0].shape
    pieces = {name: costs(value[0], value[2] if len(value) > 2 else confidence, value[1])
              for name, value in channels.items()}
    total_cost = sum(pieces.values())
    selected, adopted = np.zeros(n, int), np.zeros(n, int)
    reports = []
    for lo, hi in zip([0, *cuts], [*cuts, n]):
        local = total_cost[lo:hi]
        path, optimum = sequence(local, switch)
        selected[lo:hi] = path
        informative = np.ptp(local, 1) > 1e-9
        split_paths = []
        for parity in (0, 1):
            # Split actual observations, not timeline indices: subsampling can
            # otherwise put every measured image into the same partition.
            keep = np.zeros(hi - lo, bool)
            keep[np.flatnonzero(informative)[parity::2]] = True
            anchor = pieces.get('static', np.zeros_like(total_cost))[lo:hi]
            if informative.sum() == 1 and splits is not None:
                partition = sum(costs(value[0], value[2] if len(value) > 2 else confidence, value[1])
                                for value in splits[parity].values())[lo:hi]
            else:
                partition = anchor + (local - anchor) * (2 * keep[:, None])
            split_paths.append(sequence(partition, switch)[0])
        edges = [0, *(np.flatnonzero(np.diff(path)) + 1), hi - lo]
        shot_rows = []
        for a, b in zip(edges[:-1], edges[1:]):
            label = int(path[a])
            counter = local.copy(); counter[a:b, label] = np.inf
            alternate, other_cost = sequence(counter, switch) if k > 1 else (path, np.inf)
            gap = float(max(0., other_cost - optimum))
            info = informative[a:b]
            stability = [bool(info.any() and np.all(p[a:b][info] == label)) for p in split_paths]
            votes, conflicts = {}, []
            for name, value in pieces.items():
                aggregate = value[lo + a:lo + b].sum(0)
                ranking = np.argsort(aggregate, kind='stable')
                difference = float(aggregate[ranking[1]] - aggregate[ranking[0]]) if k > 1 else 0.
                votes[name] = dict(best=int(ranking[0]), margin=difference,
                                   frames=int(np.count_nonzero(np.ptp(value[lo + a:lo + b], 1) > 1e-9)))
                if difference >= margin and int(ranking[0]) != label:
                    conflicts.append(name)
            equivalent_evidence = np.allclose(local[np.arange(a, b), label],
                                              local[np.arange(a, b), alternate[a:b]], atol=1e-9, rtol=0)
            if k == 1:
                status = 'no_alternative'
            elif not info.any() or (gap <= 1e-9 and equivalent_evidence and not conflicts):
                status = 'unidentifiable'
            elif gap < margin or not all(stability) or conflicts:
                status = 'ambiguous'
            else:
                status = 'resolved'
            shot_rows.append(dict(start=lo + int(a), stop=lo + int(b), best=label,
                                  runner_up=int(alternate[a]), margin=gap if np.isfinite(gap) else None,
                                  decision_margin=gap if status == 'resolved' else 0.,
                                  status=status, split_stable=stability, conflicts=conflicts,
                                  evidence=votes, frames_with_evidence=int(info.sum()), applied=False))
        # Apply a whole coherent shot or leave its input intact. Partial adoption
        # next to an unresolved run could introduce an unsupported material jump.
        if all(row['status'] in ('resolved', 'no_alternative') for row in shot_rows):
            adopted[lo:hi] = path
            for row in shot_rows:
                row['applied'] = row['best'] != 0
        reports.extend(shot_rows)
    return selected, adopted, reports


def _visible(points, pose, K, depth, observed, extent):
    camera = points @ pose[:3, :3].T + pose[:3, 3]
    projected = camera @ K.T
    with np.errstate(divide='ignore', invalid='ignore'):
        uv = projected[:, :2] / projected[:, 2:]
    h, w = depth.shape
    valid = np.isfinite(uv).all(1) & (camera[:, 2] > 0)
    valid &= (uv[:, 0] >= 0) & (uv[:, 0] < w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < h - 1)
    xy = np.rint(np.where(valid[:, None], uv, 0.)).astype(int)
    x, y = xy.T
    valid &= observed[y, x] & (np.abs(camera[:, 2] - depth[y, x]) <= .015 * extent)
    return camera, xy, valid


def evaluate(obs, poses, vertices, faces, render, *, face_rgb=None, static=(), held=None,
             marks=None, normals=None, cuts=(), frames=96, size=None, apply=True, board=None,
             transforms=None, candidate_poses=None, fit_check=None, matches=None):
    """Score frozen inputs and return (poses, JSON report).

    ``render(pose, K)`` returns mask/depth/optional camera normals at ``size``.
    Poses and held points use the same units. Reviewed static poses additionally
    use obs['c2w']; unreviewed static fits do not claim material identity.
    """
    from ..workflow.fp_alike import Surface, lab
    from ..workflow.fp_feedback import observation_quality
    poses = np.asarray(poses, float)
    n = len(poses)
    if transforms is None:
        turns, discovery = discover(vertices, faces)
    else:
        turns = np.asarray(transforms, float)
        discovery = dict(candidates=[dict(transform=t.tolist()) for t in turns], method='provided mesh hypotheses')
    k = len(turns)
    candidates = (poses[:, None] @ turns[None] if candidate_poses is None else
                  np.asarray(candidate_poses, float))
    if candidates.shape != (n, k, 4, 4) or not np.array_equal(candidates[:, 0], poses):
        raise ValueError('Candidate poses must include the unchanged input as label zero')
    h, w = obs['masks'].shape[1:]
    size = tuple(size or (w, h))
    scaling = np.diag([size[0] / w, size[1] / h, 1.])
    extent = float(np.ptp(vertices, 0).max())
    color = np.full((len(faces), 3), 180, np.uint8) if face_rgb is None else face_rgb
    surface = Surface(vertices, faces, color)
    confidence = np.zeros(n)
    for lo, hi in zip([0, *cuts], [*cuts, n]):
        confidence[lo:hi] = observation_quality({key: value[lo:hi] for key, value in obs.items()
                                               if np.asarray(value).ndim and len(value) == n})[0]
    sampled = sorted(set(np.linspace(0, n - 1, min(n, frames)).round().astype(int).tolist()
                         + [int(r['frame']) for r in static if 0 <= int(r['frame']) < n]
                         + list(cuts)))
    arrays = {name: np.full((n, k), np.nan) for name in
              ('silhouette', 'depth', 'colour', 'normal', 'static', 'held', 'mark', *(matches or {}))}
    spatial = [{name: np.full((n, k), np.nan) for name in arrays} for _ in (0, 1)]
    pixel_parity = np.indices((size[1], size[0])).sum(0) % 2
    valid_pixels = np.zeros((n, k), int)
    for f in sampled:
        if confidence[f] <= 0:
            continue
        mask = cv2.resize((obs['masks'][f] > 0).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
        person = cv2.resize(np.asarray(obs.get('people', np.zeros_like(obs['masks']))[f], np.uint8), size,
                            interpolation=cv2.INTER_NEAREST) > 0
        hidden = person & ~mask
        clear = mask & ~cv2.dilate(person.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        image = (lab(cv2.resize(np.ascontiguousarray(obs['rgb'][f]), size, interpolation=cv2.INTER_AREA))
                 if face_rgb is not None else None)
        target = cv2.resize(obs['depth'][f].astype(np.float32), size, interpolation=cv2.INTER_NEAREST)
        reliable = cv2.resize(np.asarray(obs.get('reliable', np.isfinite(obs['depth']))[f], np.uint8), size,
                              interpolation=cv2.INTER_NEAREST) > 0
        K = scaling @ obs['K'][f]
        normal = cv2.resize(np.asarray(normals[f], np.float32), size) if normals is not None else None
        for j, turn in enumerate(turns):
            pose = candidates[f, j]
            rendered, depth, rendered_normal = render(pose, K)
            shown = (rendered > 0) & ~hidden
            arrays['silhouette'][f, j] = (shown & mask).sum() / max(1, (shown | mask).sum())
            for parity in (0, 1):
                part = pixel_parity == parity
                spatial[parity]['silhouette'][f, j] = (shown & mask & part).sum() / max(1, ((shown | mask) & part).sum())
            measured = shown & clear & reliable & np.isfinite(target) & (target > 0) & (depth > 0)
            valid_pixels[f, j] = int(measured.sum())
            if measured.sum() >= 20:
                residual = np.log(depth[measured] / target[measured])
                arrays['depth'][f, j] = -float(np.median(np.abs(residual - np.median(residual))))
                for parity in (0, 1):
                    selected = measured & (pixel_parity == parity)
                    if selected.sum() >= 20:
                        residual_part = np.log(depth[selected] / target[selected])
                        spatial[parity]['depth'][f, j] = -float(np.median(np.abs(residual_part - np.median(residual_part))))
            camera, xy, visible = _visible(surface.points, pose, K, depth, clear, extent)
            if face_rgb is not None and visible.sum() >= 50:
                a, b = image[xy[visible, 1], xy[visible, 0]], surface.lab[visible]
                a, b = a - a.mean(0), b - b.mean(0)
                use = (a.std(0) > 1.) & (b.std(0) > 1.)
                if use.any():
                    denominator = np.sqrt((a * a).sum(0) * (b * b).sum(0))
                    arrays['colour'][f, j] = float(np.mean(((a * b).sum(0) / np.maximum(denominator, 1e-9))[use]))
                for parity in (0, 1):
                    selected = visible & (pixel_parity[xy[:, 1], xy[:, 0]] == parity)
                    if selected.sum() < 50:
                        continue
                    a, b = image[xy[selected, 1], xy[selected, 0]], surface.lab[selected]
                    a, b = a - a.mean(0), b - b.mean(0)
                    use = (a.std(0) > 1.) & (b.std(0) > 1.)
                    if use.any():
                        denominator = np.sqrt((a * a).sum(0) * (b * b).sum(0))
                        spatial[parity]['colour'][f, j] = float(np.mean(((a * b).sum(0) / np.maximum(denominator, 1e-9))[use]))
            if normal is not None and rendered_normal is not None:
                from ..asset_fit.normals import agreement, region
                fit = agreement(rendered_normal, normal, region(mask, person))
                if fit:
                    arrays['normal'][f, j] = -fit['wrong']
                for parity in (0, 1):
                    fit = agreement(rendered_normal, normal, region(mask, person) & (pixel_parity == parity))
                    if fit:
                        spatial[parity]['normal'][f, j] = -fit['wrong']
    # Reviewed static orientations are independent material references, not
    # nearest-symmetry versions of the current tracker. Their budget is per pose.
    for reference in static:
        if reference.get('orientation') != 'reviewed':
            continue
        f = int(reference['frame'])
        if not 0 <= f < n:
            continue
        wanted = np.asarray(reference['pose_world'])[:3, :3]
        for j, turn in enumerate(turns):
            relative = wanted.T @ (np.asarray(obs['c2w'][f]) @ candidates[f, j])[:3, :3]
            arrays['static'][f, j] = -float(np.arccos(np.clip((np.trace(relative) - 1) / 2, -1, 1)))
    if held is not None and len(held['frame']):
        dense, _ = trimesh.sample.sample_surface(surface.mesh, 60000, seed=2)
        tree = cKDTree(dense)
        for f in sorted(set(held['frame'])):
            ids = np.asarray(held['frame']) == f
            if not 0 <= f < n:
                continue
            for j, turn in enumerate(turns):
                candidate = np.asarray(obs['c2w'][f]) @ candidates[f, j]
                local = (np.asarray(held['point'])[ids] - candidate[:3, 3]) @ candidate[:3, :3]
                error = np.maximum(0., tree.query(local)[0] - np.asarray(held['gap'])[ids]) / np.asarray(held['sigma'])[ids]
                arrays['held'][f, j] = -float(np.average(np.minimum(error, 5.), weights=np.asarray(held['weight'])[ids])) if np.asarray(held['weight'])[ids].sum() > 0 else np.nan
    for name, feature in dict(mark=marks, **(matches or {})).items():
        if feature is None:
            continue
        for f in sorted(set(feature['frame'])):
            ids = np.asarray(feature['frame']) == f
            for j, turn in enumerate(turns):
                candidate = candidates[f, j]
                xyz = np.asarray(feature['local'])[ids] @ candidate[:3, :3].T + candidate[:3, 3]
                uvw = xyz @ obs['K'][f].T
                uv = uvw[:, :2] / np.maximum(uvw[:, 2:], 1e-9)
                error = np.linalg.norm(uv - np.asarray(feature['pixels'])[ids], axis=1) / np.asarray(feature['size'])[ids]
                away = np.sum((np.asarray(feature['normal'])[ids] @ candidate[:3, :3].T) * xyz, 1) >= 0
                arrays[name][f, j] = -float(np.average(np.minimum(error, 5.) + away, weights=np.asarray(feature['weight'])[ids]))
    noise = dict(silhouette=.03, depth=.015, colour=.05, normal=.10, static=np.radians(5), held=.5, mark=.25)
    noise.update({name: noise['mark'] for name in (matches or {})})
    anchored = {'static', 'held', 'mark', *(matches or {})}
    channels = {name: (value, noise[name], np.ones(n) if name in anchored else confidence)
                for name, value in arrays.items() if np.isfinite(value).any()}
    if not channels:
        channels = {'silhouette': (arrays['silhouette'], noise['silhouette'])}
    partitions = [{name: (arrays[name] if name in anchored else split[name],
                           noise[name], channel[2] if len(channel) > 2 else confidence)
                   for name, channel in channels.items()} for split in spatial]
    proposed, adopted, runs = choose(channels, confidence, cuts, splits=partitions)
    from ..workflow.fp_feedback import DEFAULTS as feedback_defaults
    for row in runs:
        samples = arrays['silhouette'][row['start']:row['stop'], row['best']]
        samples = samples[np.isfinite(samples)]
        row['median_visible_iou'] = float(np.median(samples)) if len(samples) else None
        row['split_basis'] = ('disjoint image pixels' if row['frames_with_evidence'] == 1 else
                              'alternating informative observations')
        if fit_check is not None:
            indices = np.arange(row['start'], row['stop'])
            values = np.asarray(fit_check['values'])[indices, row['best']]
            limits = np.asarray(fit_check['maximum'])[indices]
            adequate = bool(np.all(np.isfinite(values) & (values <= limits)))
            row['source_fit'] = dict(metric=fit_check['metric'], values=values.tolist(), maximum=limits.tolist(),
                                     passed=adequate)
        else:
            adequate = not len(samples) or np.median(samples) >= feedback_defaults['recovery_iou']
        if not adequate:
            row['status'] = 'ambiguous'
            row['decision_margin'] = 0.
            row['reason'] = 'No candidate adequately explains the visible object; candidate coverage is uncertain'
        if discovery.get('truncated'):
            row['status'] = 'ambiguous'
            row['decision_margin'] = 0.
            row['reason'] = 'The mesh has more material branches than the bounded search covers'
    for lo, hi in zip([0, *cuts], [*cuts, n]):
        if any(r['status'] in ('ambiguous', 'unidentifiable') for r in runs if lo <= r['start'] < hi):
            adopted[lo:hi] = 0
            for row in runs:
                if lo <= row['start'] < hi:
                    row['applied'] = False
    out = poses.copy()
    if apply:
        for f in np.flatnonzero(adopted):
            out[f] = candidates[f, adopted[f]]
    else:
        for row in runs:
            row['applied'] = False
    report = dict(schema='object-branch-sequence/v1', discovery=discovery, runs=runs,
                  changed=bool(np.any(proposed)), applied=bool(apply and np.any(adopted)),
                  proposed=proposed.tolist(), adopted=(adopted if apply else np.zeros(n, int)).tolist(),
                  sampled=sampled, coverage={name: int(np.isfinite(value).any(1).sum()) for name, value in arrays.items()},
                  confidence=confidence.tolist(),
                  spatial_scores=[{name: {str(f): [float(x) if np.isfinite(x) else None for x in value[f]]
                                         for f in sampled if np.isfinite(value[f]).any()}
                                   for name, value in split.items()} for split in spatial] if n == len(cuts) + 1 else None,
                  scores={name: {str(f): [float(x) if np.isfinite(x) else None for x in value[f]]
                                 for f in np.flatnonzero(np.isfinite(value).any(1))} for name, value in arrays.items()},
                  continuity='switch penalty on correction labels; input angular motion is never penalized',
                  missing='unobserved evidence contributes no cost', actually_viewed=False)
    report['findings'] = [dict(kind='material_identity', interval=[row['start'], row['stop'] - 1],
                               status=row['status'], margin=row['margin'], decision_margin=row['decision_margin'],
                               message='Cannot distinguish material identity; input retained' if row['status'] == 'unidentifiable'
                               else row.get('reason', 'Branch choice needs source comparison; input retained'))
                          for row in runs if row['status'] in ('ambiguous', 'unidentifiable')]
    if board:
        report['board'] = draw(board, obs, poses, turns, surface, render, arrays, proposed, runs, size, candidates)
    return out, report


def draw(path, obs, poses, turns, surface, render, scores, proposed, runs, size, candidates=None):
    """Source/current/best/runner-up at a run's most informative actual image."""
    from .. import board_layout as layout
    from ..workflow.fp_alike import lab
    h, w = obs['masks'].shape[1:]
    scaling = np.diag([size[0] / w, size[1] / h, 1.])
    rows = []
    shown = np.unique(np.linspace(0, len(runs) - 1, min(len(runs), 8)).round().astype(int))
    entries = []
    for number in shown:
        run = runs[number]
        a, b = run['start'], run['stop']
        weight = np.zeros(b - a)
        for value in scores.values():
            finite = np.isfinite(value[a:b])
            safe = np.where(finite, value[a:b], 0.)
            weight += np.ptp(safe, 1) * finite.any(1)
        f = a + int(weight.argmax())
        for frame in ([a] if number == 0 else []) + [f] + ([b - 1] if number == len(runs) - 1 else []):
            if not any(frame == previous[0] for previous in entries):
                entries.append((frame, run))
    for f, run in entries:
        image = cv2.resize(obs['rgb'][f], size, interpolation=cv2.INTER_AREA)
        mask = cv2.resize(np.asarray(obs['masks'][f] > 0, np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
        ys, xs = np.nonzero(mask)
        if not len(xs):
            continue
        side = max(np.ptp(xs), np.ptp(ys)) * 1.4 + 16
        crop = ((xs.min() + xs.max() - side) / 2, (ys.min() + ys.max() - side) / 2, side)
        panels = [(layout.source_crop(image[:, :, ::-1], crop),
                   f'source {f}; {run["status"]}; decision margin {run["decision_margin"]:.2f}')]
        rgb = cv2.cvtColor(np.clip((surface.lab + [0, 128, 128]) / [100 / 255, 1, 1], 0, 255).astype(np.uint8)[None], cv2.COLOR_LAB2RGB)[0]
        for label, j in [('input', 0), ('best', run['best']), ('alternative', run['runner_up'])]:
            pose = poses[f] @ turns[j] if candidates is None else candidates[f, j]
            alpha, depth, _ = render(pose, scaling @ obs['K'][f])
            camera, xy, visible = _visible(surface.points, pose, scaling @ obs['K'][f], depth, alpha > 0, surface.extent)
            picture = (image * .35).astype(np.uint8)
            colour = np.zeros_like(picture); hit = np.zeros(picture.shape[:2], np.uint8)
            order = np.argsort(-camera[visible, 2])
            x, y = xy[visible][order].T
            colour[y, x] = rgb[visible][order]
            hit[y, x] = 1
            kernel = np.ones((3, 3), np.uint8)
            fill = cv2.dilate(colour, kernel)
            shown = cv2.dilate(hit, kernel) > 0
            picture[shown] = fill[shown]
            panels.append((layout.source_crop(picture[:, :, ::-1], crop), f'{label}: branch {j}'))
        rows.append(panels)
    if not rows:
        return None
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    return layout.board(rows, path, title='Material identity hypotheses; unresolved shots keep the input')


def assess(paths, motion, out, *, states=None, held=None, identity_root=None, apply=False):
    """Default entry shared by initialization and the final object solve.

    All files are read-only inputs. Results and comparison images are written
    under ``out``; no asset, camera, scale or source observation is changed.
    """
    from ..asset_fit.fit import RayRenderer
    from ..asset_fit import normals as normal_maps
    from ..workflow.object_appearance import face_colours
    from ..workflow.io import read, write
    from .storage import sha, arrays_key
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    mesh = trimesh.load(paths['mesh'], process=False, force='mesh')
    with np.load(paths['observations'], allow_pickle=False) as z:
        obs = dict(z)
    z = motion
    scale = float(z['scale'])
    vertices = np.asarray(mesh.vertices) * scale
    size = (max(1, obs['masks'].shape[2] // 2), max(1, obs['masks'].shape[1] // 2))
    renderer = RayRenderer(vertices, mesh.faces, 1., size)
    colours = face_colours(paths['mesh'], paths['mesh_colors']) if paths.get('mesh_colors') else None
    static = read(paths['static_poses'])['poses'] if paths.get('static_poses') else []
    marks = None
    if identity_root:
        from .observations import marks as present_marks
        marks = present_marks(identity_root, scale, obs['K'], obs['c2w'])
    index = normal_maps.index_of(dict(observations=paths['observations']))
    normals = normal_maps.load(index, obs['frame_ids'], obs['masks'].shape[:0:-1]) if index else None
    result, report = evaluate(obs, z['poses_camera'], vertices, mesh.faces, renderer.render,
                              face_rgb=colours, static=static, marks=marks, normals=normals, held=held,
                              cuts=(states or {}).get('cuts', []), size=size, apply=apply,
                              board=out / 'branches.jpg')
    report['inputs'] = {key: dict(path=paths[key], sha256=sha(paths[key]))
                        for key in ('mesh', 'observations', 'mesh_colors', 'static_poses') if paths.get(key)}
    if index:
        report['inputs']['normals'] = dict(path=index, sha256=sha(index))
    report['input_poses'] = arrays_key(z['poses_camera'])
    report['scale'] = scale
    report['images'] = ([dict(path=report['board'], sha256=sha(report['board']))] if report.get('board') else [])
    write(out / 'branches.json', report)
    return result, report


def command(root, request):
    """Check a motion, or materialize a viewed branch choice for ordinary solve.

    A choice is a candidate, never an adopted trajectory. Existing solve/compare/
    select operations perform the physical, source and final visual checks.
    """
    from .session import inputs, held_points
    from .visual import parent
    from .storage import arrays_key, digest, evidence, sha
    from ..workflow.io import read, write
    r = read(request) if isinstance(request, (str, Path)) else dict(request)
    _, paths, motion_path, z = parent(root, r.get('motion'))
    states = read(paths['states'])
    out = Path(root) / 'branch_checks' / digest(r)[:20]
    out.mkdir(parents=True, exist_ok=True)
    if r.get('action', 'check') == 'check':
        mesh = trimesh.load(paths['mesh'], process=False, force='mesh')
        held = held_points(r['held_points'], mesh, float(z['scale']), len(z['poses_camera'])) if r.get('held_points') else None
        _, report = assess(paths, z, out, states=states, held=held, identity_root=root)
        return dict(report=str(out/'branches.json'), board=report['board'], findings=report['findings'])
    if r.get('action') != 'choose':
        raise ValueError('Branch action must be check or choose')
    evidence(r)
    report = read(r['report'])
    if report['input_poses'] != arrays_key(z['poses_camera']) or report['scale'] != float(z['scale']):
        raise ValueError('Branch report describes another motion')
    for key, binding in report['inputs'].items():
        if sha(binding['path']) != binding['sha256']:
            raise ValueError('Branch evidence changed: '+key)
    poses = z['poses_camera'].copy()
    touched = np.zeros(len(poses), bool)
    choices = r.get('choices', [])
    if not choices:
        raise ValueError('Choose at least one branch interval')
    for choice in choices:
        a, b = choice['interval']; label = choice['branch']
        if not (isinstance(a, int) and isinstance(b, int) and 0 <= a <= b < len(poses)):
            raise ValueError('Branch interval is outside the motion')
        if touched[a:b+1].any():
            raise ValueError('Branch choices overlap')
        if any(a < c <= b for c in states.get('cuts', [])):
            raise ValueError('Branch choices must not cross a cut')
        for lo, hi in states.get('static_intervals', []):
            if a <= hi and lo <= b and not (a <= lo and hi <= b):
                raise ValueError('Choose an entire static interval')
        candidates = report['discovery']['candidates']
        if type(label) is not int or not 0 <= label < len(candidates):
            raise ValueError('Unknown material branch')
        poses[a:b+1] = poses[a:b+1] @ np.asarray(candidates[label]['transform'])
        touched[a:b+1] = True
    path = out/'branch_seed.npz'
    np.savez_compressed(path, **dict(z, poses_camera=poses, poses_world=z['camera_to_world']@poses))
    write(out/'request.json', r)
    return dict(motion=str(path), adopted=False,
                solve_request=dict(motion=str(path), intervals=[c['interval'] for c in choices], hold=8.),
                next='Solve this candidate, then compare and select with the existing object workflow')
