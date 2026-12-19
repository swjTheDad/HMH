"""Whole-group pose hypotheses and independent frame checks, using the scene-fit objective."""
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree

from .. import board_layout as rv
from ..object_refinement.storage import sha
from .fit import contour, distance_to
from .task import write


def search(problem, log=print):
    """Compete starts on all fit views jointly; holdout pixels never choose or refine a branch.

    Per-sample poses are hypotheses only. No rotation averaging or independent pose
    selection: every candidate optimizes the same one world pose against the whole group.
    Near ties keep material-point identity, including geometrically symmetric turns.
    """
    p, o = problem, problem.o['group_search']
    rng, reports = np.random.default_rng(problem.o['seed']), {}
    zero = torch.zeros_like(p.theta)
    from ..object_refinement.branches import discover
    turns, discovery = discover(p.base, p.faces.cpu().numpy())
    for anchor in sorted(set(p.anchor_np)):
        slots = [s for s in range(len(p.ev.slots)) if p.anchor_np[s] == anchor]
        group = p.ev.slots[anchor].get('pose_group')
        fitted = [s for s in slots if p.is_fit[s]]
        if not group or not fitted:
            continue
        seeds = [np.asarray(P, float) for s in fitted for P in [p.ev.slots[s]['pose'], *p.ev.slots[s].get('starts', [])]]
        starts = []
        for seed in seeds:
            if not any(np.allclose(seed, other, atol=1e-6) for other in starts):
                starts.append(seed)
        for seed in list(starts):
            for _ in range(o['perturbations']):
                pose = seed.copy()
                pose[:3, :3] = Rotation.from_rotvec(rng.normal(size=3) * np.radians(o['turn_deg']) / np.sqrt(3)).as_matrix() @ seed[:3, :3]
                pose[:3, 3] += rng.normal(size=3) * o['shift'] * float(p.unit[anchor]) * p.length0
                starts.append(pose)
        established_starts = len(starts)
        trials = []
        w2c = np.linalg.inv(p.c2w0[anchor].detach().cpu().numpy())
        # Rank mesh-derived branches on the whole fit group before spending
        # local optimization on them. Holdout pixels never enter this ranking.
        branch_starts = []
        for branch, turn in enumerate(turns):
            transform = turn.copy(); transform[:3, 3] *= float(p.unit[anchor])
            pose = seeds[0] @ transform
            camera = w2c @ pose
            with torch.no_grad():
                p.R0[anchor].copy_(torch.as_tensor(camera[:3, :3], device=p.device))
                p.t0[anchor].copy_(torch.as_tensor(camera[:3, 3], device=p.device))
                p.omega.zero_(); p.delta.zero_(); p.log_size.zero_()
                cost = float(p.slot_losses(theta=zero)[fitted].sum())
            branch_starts.append(dict(branch=branch, cost=cost, pose_world=pose.tolist()))
        ranked = sorted(branch_starts, key=lambda row: row['cost'])
        initial_cost = branch_starts[0]['cost']
        for row in ranked:
            if len(starts) >= established_starts + 4:
                break
            if row['cost'] > max(initial_cost * o['tie'], initial_cost + .02):
                continue
            pose = np.asarray(row['pose_world'])
            if not any(np.allclose(pose, other, atol=1e-5) for other in starts):
                starts.append(pose)
        for index, seed in enumerate(starts):
            camera = w2c @ seed
            with torch.no_grad():
                p.R0[anchor].copy_(torch.as_tensor(camera[:3, :3], device=p.device))
                p.t0[anchor].copy_(torch.as_tensor(camera[:3, 3], device=p.device))
                p.omega.zero_(); p.delta.zero_(); p.log_size.zero_()
            p.run_adam(fitted, o['iterations'], ('poses', 'size'), theta=zero)
            with torch.no_grad():
                cost = float(p.slot_losses(theta=zero)[fitted].sum())
                R, t = (x[anchor].cpu().numpy() for x in p.pose_world())
                pose = np.eye(4); pose[:3, :3], pose[:3, 3] = R, t
                scale = float(torch.exp(p.log_size))
            if np.isfinite(cost) and np.isfinite(pose).all():
                trials.append(dict(start=index, cost=cost, pose_world=pose.tolist(), size_factor=scale))
        if not trials:
            raise ValueError(f'{group}: no finite whole-group pose hypothesis')
        trials.sort(key=lambda r: r['cost'])
        best = trials[0]
        original_best = next((r for r in trials if r['start'] < established_starts), best)
        if (best['start'] >= established_starts and
                original_best['cost'] <= max(best['cost'] * o['tie'], best['cost'] + .02)):
            best = original_best  # a near tie does not silently relabel material points
        placed = lambda r: (p.base * float(p.unit[anchor]) * r['size_factor']) @ np.asarray(r['pose_world'])[:3, :3].T + np.asarray(r['pose_world'])[:3, 3]
        extent = np.ptp(p.base, 0).max() * float(p.unit[anchor]) * best['size_factor']
        for row in trials:
            row['material_displacement_fraction'] = float(np.max(np.linalg.norm(placed(row) - placed(best), axis=1)) / extent)
        alternatives = [r for r in trials if r is not best and r['cost'] <= max(best['cost'] * o['tie'], best['cost'] + .02)
                        and r['material_displacement_fraction'] > o['distinct']]
        surface = cKDTree(placed(best))
        material_only = bool(alternatives) and all(
            max(np.quantile(surface.query(placed(r))[0], .95),
                np.quantile(cKDTree(placed(r)).query(placed(best))[0], .95)) <= .025 * extent
            for r in alternatives)
        camera = w2c @ np.asarray(best['pose_world'])
        with torch.no_grad():
            p.R0[anchor].copy_(torch.as_tensor(camera[:3, :3], device=p.device))
            # Rebase at the common input size. The final scene fit sizes all groups together.
            p.t0[anchor].copy_(torch.as_tensor(camera[:3, 3] / best['size_factor'], device=p.device))
            p.omega.zero_(); p.delta.zero_(); p.log_size.zero_()
        reports[group] = dict(status='ambiguous' if alternatives else 'resolved', fit_samples=[p.ev.slots[s]['id'] for s in fitted],
                              holdout_samples=[p.ev.slots[s]['id'] for s in slots if not p.is_fit[s]],
                              best=best, alternatives=alternatives, trials=trials, input_unit=float(p.unit[anchor]),
                              branch_discovery=discovery, branch_starts=branch_starts,
                              margin=min((r['cost']-best['cost'] for r in alternatives),default=None),
                              ambiguity_kind='material_only' if material_only else 'spatial' if alternatives else None,
                              basis='fixed input shape; silhouette, visible faces when available, scene contact; fit frames only')
        log(dict(stage='group search', group=group, status=reports[group]['status'], starts=len(trials),
                 cost=best['cost'], alternatives=len(alternatives)))
    return reports


def metrics(rendered, mask, people):
    """Visible outline residuals, sharing fit.py's person exclusion and pixel convention."""
    mask, people = mask > 0, people > 0
    near = cv2.dilate(people.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    r = rendered & ~(people & ~mask)
    mine, observed = contour(r) & ~near, contour(mask) & ~near
    forward = distance_to(contour(mask))[mine]
    back = distance_to(contour(r))[observed]
    px = float((np.minimum(forward, 12).mean() + np.minimum(back, 12).mean()) / 2) if len(forward) and len(back) else None
    keep = ~people
    return dict(contour_px=px, iou=float((r & mask & keep).sum() / max(((r | mask) & keep).sum(), 1)),
                visible_contour_px=int(observed.sum()))


def audit(task, sets, grouping, problem, search_report, vertices, out):
    """Every available frame of each static interval, including unsampled holdout frames.

    Boards show first/last/worst at identical crops, plus independent 3D views. This
    audit never changes targets, cameras, tolerances, grouping, or the fitted pose.
    """
    p, paths, rows = problem, [], []
    for source in task['sources']:
        mine = [g for g in grouping['groups'] if g['source'] == source['id'] and g['status'] in ('static', 'reviewed_static')]
        if not mine:
            continue
        with np.load(source['observations'], allow_pickle=False) as z:
            obs = {k: z[k] for k in ('rgb', 'masks', 'people', 'frame_ids', 'K', 'c2w')}
        for g in mine:
            slots = [i for i, s in enumerate(p.ev.slots) if s.get('pose_group') == g['id']]
            if not slots:
                rows.append(dict(id=g['id'], status='unmeasured', frames=g['frames']))
                continue
            anchor = slots[0]
            fit_frames = {int(f) for s in sets if s.get('pose_group') == g['id'] and s.get('role', 'fit') == 'fit' for f in s['frames']}
            ids = [i for i, f in enumerate(obs['frame_ids']) if g['frames'][0] <= f <= g['frames'][1]]
            evaluated, images = [], {}
            worst_i, worst_error = None, -1.
            with torch.no_grad():
                world = p.world()[anchor]
                for a in range(0, len(ids), p.o['chunk']):
                    chunk = ids[a:a + p.o['chunk']]
                    w2c = torch.as_tensor(np.linalg.inv(obs['c2w'][chunk]), dtype=torch.float32, device=p.device)
                    K = torch.as_tensor(obs['K'][chunk], dtype=torch.float32, device=p.device)
                    camera = torch.einsum('fij,nj->fni', w2c[:, :3, :3], world) + w2c[:, None, :3, 3]
                    rast, _ = p.rasterize(camera, K=K)
                    rendered = (rast[..., 3] > 0).cpu().numpy()
                    normal = p.normal_image(camera, rast, K).cpu().numpy()
                    for j, i in enumerate(chunk):
                        f = int(obs['frame_ids'][i])
                        row = dict(frame=f, split='fit' if f in fit_frames else 'holdout',
                                   **metrics(rendered[j], obs['masks'][i], obs['people'][i]))
                        evaluated.append(row)
                        if row['contour_px'] is not None and row['contour_px'] > worst_error:
                            if worst_i in images and worst_i not in (ids[0], ids[-1]):
                                images.pop(worst_i)
                            worst_i, worst_error = i, row['contour_px']
                        if i in (ids[0], ids[-1], worst_i):
                            images[i] = (rendered[j].copy(), normal[j].copy())
                R, t = (x[anchor].cpu().numpy() for x in p.pose_world())
                pose = np.eye(4); pose[:3, :3], pose[:3, 3] = R, t
                unit = float(p.unit[anchor] * torch.exp(p.log_size))
            measurable = [r for r in evaluated if r['contour_px'] is not None]
            worst = max(measurable, key=lambda r: r['contour_px']) if measurable else evaluated[0]
            chosen = [ids[0], ids[-1], next(i for i in ids if int(obs['frame_ids'][i]) == worst['frame'])]
            board = []
            for label, i in zip(('first', 'last', 'worst'), chosen):
                rendered, normal = images[i]
                image = obs['rgb'][i][:, :, ::-1].copy()
                overlay = image.copy()
                cv2.drawContours(overlay, cv2.findContours(obs['masks'][i].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, (50, 220, 50), 1)
                cv2.drawContours(overlay, cv2.findContours(rendered.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, (210, 50, 210), 1)
                shaded = np.full_like(image, 35)
                shaded[rendered] = np.clip((normal[rendered, ::-1] + 1) * 127, 0, 255).astype(np.uint8)
                yy, xx = np.nonzero(rendered | (obs['masks'][i] > 0))
                side = max(np.ptp(xx), np.ptp(yy)) * 1.4 + 12 if len(xx) else min(image.shape[:2])
                crop = ((float(xx.min() + xx.max()) - side) / 2, (float(yy.min() + yy.max()) - side) / 2, side) if len(xx) else (0, 0, side)
                row = next(r for r in evaluated if r['frame'] == int(obs['frame_ids'][i]))
                caption = f"{label} f{row['frame']} {row['split']}: IoU {row['iou']:.3f}, contour {row['contour_px']}"
                board.append([(rv.source_crop(im, crop), caption + suffix) for im, suffix in
                              ((image, ' source'), (overlay, ' green mask / magenta mesh'), (shaded, ' mesh normals'))])
            path = rv.board(board, Path(out) / f"{g['id']}_audit.jpg", title=f"{g['id']} one world pose; {search_report.get(g['id'], {}).get('status', 'frozen')}")
            paths.append(path)
            paths.append(views_3d(p, anchor, vertices, pose, unit, Path(out) / f"{g['id']}_3d.jpg"))
            hypothesis = search_report.get(g['id'])
            if hypothesis and hypothesis['alternatives']:
                paths.append(alternative_board(p, anchor, hypothesis, obs, ids[0], Path(out) / f"{g['id']}_alternatives.jpg"))
            splits = {split: dict(frames=len(rs), median_contour_px=float(np.median([r['contour_px'] for r in rs if r['contour_px'] is not None]))
                                 if any(r['contour_px'] is not None for r in rs) else None,
                                 median_iou=float(np.median([r['iou'] for r in rs])))
                      for split in ('fit', 'holdout') if (rs := [r for r in evaluated if r['split'] == split])}
            rows.append(dict(id=g['id'], frames=g['frames'], pose_world=pose.tolist(), scale=unit,
                             status=search_report.get(g['id'], {}).get('status', 'frozen'), residuals=evaluated,
                             splits=splits, worst=worst, support=problem.support_report()[anchor],
                             coverage=dict(available=len(ids), measured=len(measurable)), board=path))
    record = write(Path(out) / 'static_pose_audit.json', dict(schema='asset-static-pose-audit/v1', groups=rows,
                  hypotheses=search_report, boards=paths, automatic=True, actually_viewed=False,
                  inputs=dict(mesh=dict(path=str(Path(out) / 'mesh_centered.obj'), sha256=sha(Path(out) / 'mesh_centered.obj'))
                              if (Path(out) / 'mesh_centered.obj').is_file() else None,
                              observations={s['id']: dict(path=s['observations'], sha256=sha(s['observations'])) for s in task['sources']}),
                  images=[dict(path=b, sha256=sha(b)) for b in paths]))
    return dict(record=record, sha256=sha(record), boards=paths, ambiguous=[g['id'] for g in rows if g['status'] == 'ambiguous'],
                material_only=[name for name, value in search_report.items() if value.get('ambiguity_kind') == 'material_only'])


@torch.no_grad()
def alternative_board(p, slot, hypothesis, obs, i, path):
    chosen = [hypothesis['best']]
    for trial in hypothesis['alternatives']:
        if all(np.max(np.abs(np.asarray(trial['pose_world'])[:3, :3] - np.asarray(other['pose_world'])[:3, :3])) > .25 for other in chosen):
            chosen.append(trial)
        if len(chosen) == 4:
            break
    image = obs['rgb'][i][:, :, ::-1].copy()
    material = (p.base - p.base.min(0)) / np.maximum(np.ptp(p.base, 0), 1e-9)
    attribute = torch.as_tensor(material[None], device=p.device, dtype=torch.float32).contiguous()
    K = torch.as_tensor(obs['K'][i:i + 1], device=p.device, dtype=torch.float32)
    panels = []
    for trial in chosen:
        pose = np.linalg.inv(obs['c2w'][i]) @ np.asarray(trial['pose_world'])
        camera = p.base * hypothesis.get('input_unit', float(p.unit[slot])) * trial['size_factor'] @ pose[:3, :3].T + pose[:3, 3]
        rast, _ = p.rasterize(torch.as_tensor(camera[None], device=p.device, dtype=torch.float32), K=K)
        rgb, _ = p.dr.interpolate(attribute, rast, p.faces)
        rendered = (rast[0, ..., 3] > 0).cpu().numpy()
        colors = rgb[0].cpu().numpy()
        overlay, shaded = image.copy(), np.full_like(image, 35)
        overlay[rendered] = (.5 * overlay[rendered] + .5 * colors[rendered, ::-1] * 255).astype(np.uint8)
        shaded[rendered] = np.clip(colors[rendered, ::-1] * 255, 0, 255).astype(np.uint8)
        yy, xx = np.nonzero(rendered | (obs['masks'][i] > 0))
        side = max(np.ptp(xx), np.ptp(yy)) * 1.4 + 12
        crop = ((float(xx.min() + xx.max()) - side) / 2, (float(yy.min() + yy.max()) - side) / 2, side)
        label = f"cost {trial['cost']:.3f}; material displacement {trial['material_displacement_fraction']:.2f} x extent"
        panels.append([(rv.source_crop(im, crop), label + suffix) for im, suffix in ((image, ' source'), (overlay, ' overlay'), (shaded, ' canonical xyz colors'))])
    return rv.board(panels, path, title='Whole-group alternatives on input shape; canonical xyz colors show identity, not observed video color')


def views_3d(problem, slot, vertices, pose, unit, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    raw = vertices * unit @ pose[:3, :3].T + pose[:3, 3]
    up = np.asarray(problem.ev.slots[slot]['up'], float)
    u = np.eye(3)[np.argmin(np.abs(up))]; u = u - (u @ up) * up; u /= np.linalg.norm(u)
    basis = np.c_[u, np.cross(up, u), up]
    world = raw @ basis
    faces = problem.faces.cpu().numpy()
    triangles = world[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
    lighting = .35 + .65 * np.abs(normals @ (np.array([1., -1., 2.]) / np.sqrt(6)))
    colors = lighting[:, None] * np.array([.3, .6, .85])[None]
    fig = plt.figure(figsize=(10, 4))
    for number, azimuth in enumerate((25, 125), 1):
        ax = fig.add_subplot(1, 2, number, projection='3d')
        ax.add_collection3d(Poly3DCollection(triangles, facecolors=colors, edgecolor='none'))
        for b in problem.ev.slots[slot]['boxes']:
            centre = b['centre']
            if np.linalg.norm(centre - raw.mean(0)) > 3 * np.ptp(raw, 0).max():
                continue
            box = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * b['half'] @ b['R'].T + centre
            box = box @ basis
            for i in range(8):
                for j in range(i):
                    if (i ^ j) in (1, 2, 4):
                        ax.plot(*box[[i, j]].T, color='gray', linewidth=.6)
        centre, side = world.mean(0), np.ptp(world, 0).max() * .8
        ax.set_xlim(centre[0] - side, centre[0] + side); ax.set_ylim(centre[1] - side, centre[1] + side); ax.set_zlim(centre[2] - side, centre[2] + side)
        ax.set_box_aspect((1, 1, 1)); ax.view_init(25, azimuth)
        ax.set_xlabel('scene horizontal u'); ax.set_ylabel('scene horizontal v'); ax.set_zlabel('scene up')
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)
    return str(path)
