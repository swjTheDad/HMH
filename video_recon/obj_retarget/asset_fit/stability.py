"""Local support hypotheses and mass-proxy diagnostics, never publication gates.

Geometry supplies possible bearing patches, not semantic labels or measured mass.
The image objective decides whether a nearby settled pose is admissible. A distant
stable orientation is deliberately not a substitute for the observed orientation.
"""
import numpy as np
from scipy.spatial import ConvexHull, QhullError, cKDTree
from scipy.spatial.transform import Rotation
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ..support_surface import bearing_over_top, finite_top, TOUCH


def plane(box, up):
    axis = int(np.argmax(np.abs(box['R'].T @ up)))
    normal = box['R'][:, axis] * np.sign(box['R'][:, axis] @ up)
    tangent = np.eye(3)[np.argmin(np.abs(normal))]
    tangent -= (tangent @ normal) * normal
    tangent /= np.linalg.norm(tangent)
    return normal, box['centre'] + normal * box['half'][axis], np.c_[tangent, np.cross(normal, tangent)]


def mass_proxy(vertices, faces):
    """Uniform volume when closed; area centroid otherwise. Neither is measured mass."""
    import trimesh
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    if mesh.is_watertight and abs(mesh.volume) > np.finfo(float).eps * np.ptp(vertices, axis=0).max() ** 3:
        centre = np.asarray(mesh.center_mass)
        if np.isfinite(centre).all():
            return centre, 'uniform_volume'
    tri = np.asarray(vertices)[np.asarray(faces)]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    return np.average(tri.mean(1), axis=0, weights=area), 'surface_area'


def polygon(points, centre):
    """Signed inside margin; a centred point/line support is neutral, not failure."""
    points = np.unique(np.asarray(points, float).reshape(-1, 2), axis=0)
    if not len(points):
        return dict(margin=None, dimension=-1, polygon=[], area=0.)
    mean = points.mean(0)
    _, singular, axes = np.linalg.svd(points - mean, full_matrices=True)
    rank = int(np.sum(singular > max(np.ptp(points, axis=0).max(), 1.) * 1e-10))
    if rank < 2:
        if rank == 0:
            distance = np.linalg.norm(centre - mean)
            edge = points[:1]
        else:
            coordinate = (points - mean) @ axes[0]
            along = np.clip((centre - mean) @ axes[0], coordinate.min(), coordinate.max())
            distance = np.linalg.norm(centre - mean - along * axes[0])
            edge = points[[coordinate.argmin(), coordinate.argmax()]]
        return dict(margin=-float(distance), dimension=rank, polygon=edge.tolist(), area=0.)
    hull = ConvexHull(points)
    return dict(margin=-float(np.max(hull.equations[:, :2] @ centre + hull.equations[:, 2])),
                dimension=2, polygon=points[hull.vertices].tolist(), area=float(hull.volume))


def patches(vertices, faces, ids):
    """Connected pieces of a low surface; weld duplicate vertices without joining feet."""
    ids = np.asarray(ids, int)
    if not len(ids):
        return []
    lookup = np.full(len(vertices), -1, int); lookup[ids] = np.arange(len(ids))
    edges = np.asarray(faces)[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    edges = lookup[edges]; edges = edges[(edges >= 0).all(1)]
    epsilon = max(np.ptp(vertices, axis=0).max(), 1e-12) * 1e-7
    duplicates = cKDTree(np.asarray(vertices)[ids]).query_pairs(epsilon, output_type='ndarray')
    edges = np.concatenate([edges, duplicates.reshape(-1, 2)])
    graph = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(len(ids), len(ids)))
    count, labels = connected_components(graph, directed=False)
    return [ids[labels == k] for k in range(count)]


def hypotheses(vertices, faces, normal, max_angle, band, allowed=None, extent=None):
    """Nearby lower convex-hull planes, ordered by broad bearing area then turn.

    All mesh vertices define the hull; excluded parts cannot supply bearing evidence.
    Rounded objects may offer only narrow/neutral patches, which is valid.
    """
    vertices = np.asarray(vertices, float)
    extent = float(np.ptp(vertices, axis=0).max()) if extent is None else float(extent)
    allowed = np.arange(len(vertices)) if allowed is None else np.asarray(allowed, int)
    centre, _ = mass_proxy(vertices, faces)
    try:
        equations = ConvexHull(vertices).equations
    except QhullError:
        return []
    rows, seen = [], []
    for eq in equations:
        n = eq[:3]
        angle = float(np.degrees(np.arccos(np.clip(-n @ normal, -1, 1))))
        if angle > max_angle or any(np.linalg.norm(n - old) < 1e-7 for old in seen):
            continue
        seen.append(n)
        ids = allowed[np.abs(vertices[allowed] @ n + eq[3]) <= band * extent]
        if not len(ids):
            continue
        tangent = np.eye(3)[np.argmin(np.abs(n))]
        tangent -= (tangent @ n) * n; tangent /= np.linalg.norm(tangent)
        uv = np.c_[tangent, np.cross(n, tangent)]
        poly = polygon(vertices[ids] @ uv, centre @ uv)
        rows.append(dict(normal=n, vertices=ids, turn_deg=angle, **poly))
    return sorted(rows, key=lambda r: (-r['area'], r['turn_deg']))


def assess(vertices, faces, support, up, *, bearing=None, exclude=(), max_angle=8., band=.01, extent=None):
    """Audit a published rest in world coordinates, including separated low pieces.

    band (a share of the extent) is the one contact band of this check: a low piece touches when its lowest point is
    within it of the support's top, and the support polygon is drawn through the low points within it. It is the band
    the static export keeps a contact in and the audit allows below the top (support_surface.BAND), so a foot the
    export calls in contact is not reported as off the ground here: a generated mesh's feet are seldom level to a
    finer share, and a tighter band reported every still sample of a sound four-legged rest."""
    vertices = np.asarray(vertices, float)
    extent = float(np.ptp(vertices, axis=0).max()) if extent is None else float(extent)
    normal, top, uv = plane(support, up)
    centre, model = mass_proxy(vertices, faces)
    height, over, _ = finite_top(vertices, support, up, TOUCH * extent)
    allowed = np.setdiff1d(np.arange(len(vertices)), np.asarray(exclude, int))
    if bearing is not None:
        allowed = np.intersect1d(allowed, np.asarray(bearing, int))
    low = allowed[over[allowed]]
    lowest = float(height[low].min()) if len(low) else None
    contact = low[(height[low] <= lowest + band * extent) & (np.abs(height[low]) <= band * extent)] if len(low) else low
    poly = polygon((vertices[contact] - top) @ uv, (centre - top) @ uv)
    exact = low[height[low] <= lowest + extent * 1e-7] if len(low) and abs(lowest) <= band * extent else low[:0]
    strict = polygon((vertices[exact] - top) @ uv, (centre - top) @ uv)
    inferred = hypotheses(vertices, faces, normal, max_angle, band, allowed, extent)
    expected = np.asarray(bearing, int) if bearing is not None else (inferred[0]['vertices'] if inferred else low)
    parts = []
    for ids in patches(vertices, faces, expected):
        on = ids[over[ids]]
        minimum = float(height[on].min()) if len(on) else None
        parts.append(dict(vertices=ids.tolist(), minimum_height=minimum,
                          maximum_height=float(height[ids].max()),
                          height_fraction=None if minimum is None else minimum / extent,
                          over_support=bool(len(on)),
                          touching=minimum is not None and abs(minimum) <= band * extent))
    missing = [i for i, p in enumerate(parts) if not p['touching']]
    margin = poly['margin']
    neutral = strict['dimension'] in (0, 1) and strict['margin'] >= -TOUCH * extent
    status = ('unmeasured' if margin is None else 'unstable' if margin < -TOUCH * extent else
              'neutral' if neutral or poly['dimension'] < 2 else 'stable')
    footprint = bearing_over_top(vertices, faces, allowed, support, up, TOUCH * extent)
    return dict(status=status, extent=extent, touch_fraction=float(band), centre=centre.tolist(), mass_model=model,
                bearing_over_support=footprint,
                mass_is_measured=False, margin=margin, margin_fraction=None if margin is None else margin / extent,
                support_polygon=poly['polygon'], support_dimension=poly['dimension'],
                exact_support_dimension=strict['dimension'],
                lowest_height=lowest, components=parts, touching_components=sum(p['touching'] for p in parts),
                inferred_components=len(parts), missing_components=missing,
                inference='named_bearing' if bearing is not None else 'nearby_lower_hull',
                limitation='Uniform geometry is only a mass proxy; inferred low pieces are hypotheses, not observed contacts.')


def settle(problem, theta, log=print):
    """Compare local settled hypotheses at fixed shape/size against the fitted images.

    The ordinary fit is the immutable first baseline. Existing image tie, holdout,
    contact and penetration tolerances are reused, never widened. A rejected
    candidate remains evidence for P9. Explicitly unsupported/leaning modes skip.
    """
    import torch
    from .correct import SETTINGS
    from .static_audit import MAX_PENETRATION
    p = problem
    p.stability_search = {}
    if not p.o['stability']['enabled']:
        return
    vertices = p.shape.numpy(p.full(theta).detach().cpu().numpy())
    faces = p.faces.cpu().numpy()
    for anchor in sorted(set(p.anchor_np)):
        slots = [s for s in range(len(p.ev.slots)) if p.anchor_np[s] == anchor]
        if any(p.ev.slots[s]['kind'] != 'static' or p.contacts[s]['mode'] != 'rest' or
               p.contacts[s]['lean'] is not None or p.contacts[s]['support'] is None for s in slots):
            continue
        fitted = [s for s in slots if p.is_fit[s] and not p.excluded[s]]
        if not fitted:
            fitted = [s for s in slots if not p.excluded[s]] if p.o['holdout_contact'] else []
        if not fitted:
            continue
        s = fitted[0]; box = p.ev.slots[s]['boxes'][p.contacts[s]['support']]
        up = np.asarray(p.ev.slots[s]['up'])
        original = p.poses()
        with torch.no_grad():
            R, t = (x[s].cpu().numpy().copy() for x in p.pose_world())
            scale = float(p.unit[s] * p.log_size.exp())
            extent = float(np.ptp(vertices, axis=0).max() * scale)
            world = vertices * scale @ R.T + t
            old_image = _image_loss(p, theta)
            old_iou = p.agreement(theta)[0]
            old_outline = _outlines(p, theta, fitted)
            old_physics = p.contact(p.world(theta), fitted).cpu().numpy()
        before = assess(world, faces, box, up, bearing=p.o['bearing'], exclude=p.o['exclude'],
                        max_angle=p.o['group_search']['turn_deg'], band=MAX_PENETRATION, extent=extent)
        if before['status'] in ('stable', 'neutral') and not before['missing_components']:
            continue
        allowed = np.setdiff1d(np.arange(len(vertices)), np.asarray(p.o['exclude'], int))
        if p.o['bearing'] is not None:
            allowed = np.intersect1d(allowed, p.o['bearing'])
        normal, _, _ = plane(box, up)
        candidates = hypotheses(world, faces, normal, p.o['group_search']['turn_deg'], MAX_PENETRATION, allowed, extent)
        trials = []
        for candidate in candidates[:p.o['stability']['candidates']]:
            p.set_state(original)
            n = candidate['normal']; cross = np.cross(n, -normal)
            angle = np.arccos(np.clip(n @ -normal, -1, 1))
            Q = Rotation.from_rotvec(cross / max(np.linalg.norm(cross), 1e-12) * angle).as_matrix()
            _set_pose(p, anchor, Q @ R, t)
            _seat(p, anchor, vertices, box, up)
            p.run_adam(fitted, p.o['group_search']['iterations'], ('translation',), theta=theta)
            _seat(p, anchor, vertices, box, up)
            with torch.no_grad():
                trial_world = p.world(theta)[s].cpu().numpy()
                measured = assess(trial_world, faces, box, up, bearing=p.o['bearing'], exclude=p.o['exclude'],
                                  max_angle=p.o['group_search']['turn_deg'], band=MAX_PENETRATION, extent=extent)
                image = _image_loss(p, theta); iou = p.agreement(theta)[0]
                outline = _outlines(p, theta, fitted)
                physical = p.contact(p.world(theta), fitted).cpu().numpy()
                tr, tt = (x[s].cpu().numpy() for x in p.pose_world())
            reasons = []
            if any(image[j] > max(old_image[j] * p.o['group_search']['tie'], old_image[j] + .02) or
                   iou[j] < old_iou[j] - SETTINGS['holdout_tolerance'] for j in fitted):
                reasons.append('image_conflict')
            from .outline import MISFIT
            if any(new > max(old, MISFIT) for old, new in zip(old_outline, outline)):
                reasons.append('outline_conflict')
            if np.any(physical > old_physics + 1e-6):
                reasons.append('contact_regression')
            # Complete-mesh finite-top penetration is checked independently of the mass proxy.
            if any(_penetration(p.world(theta)[j].detach().cpu().numpy(), p.ev.slots[j]['boxes'][p.contacts[j]['support']],
                                p.ev.slots[j]['up'], float(np.ptp(vertices, axis=0).max() * p.unit[j] * p.log_size.exp()))
                   > MAX_PENETRATION for j in fitted):
                reasons.append('penetration')
            if measured['status'] not in ('stable', 'neutral') or measured['missing_components']:
                reasons.append('support_unresolved')
            pose = np.eye(4); pose[:3, :3], pose[:3, 3] = tr, tt
            trials.append(dict(pose_world=pose.tolist(), stability=measured, reasons=reasons,
                               image_loss=[float(image[j]) for j in fitted], iou=[float(iou[j]) for j in fitted],
                               outline_shares=outline,
                               turn_deg=candidate['turn_deg'], state=p.poses()))
        p.set_state(original)
        admissible = [trial for trial in trials if not trial['reasons']]
        best = min(admissible or trials, key=lambda r: (len(r['stability']['missing_components']), sum(r['image_loss']))) if trials else None
        if admissible:
            p.set_state(best['state'])
        pose = np.eye(4); pose[:3, :3], pose[:3, 3] = R, t
        report = dict(status='settled' if admissible else 'review', before=before, original_pose_world=pose.tolist(),
                      candidate=({k: v for k, v in best.items() if k != 'state'} if best else None),
                      trials=[{k: v for k, v in row.items() if k != 'state'} for row in trials],
                      scale=scale, slots=[p.ev.slots[j]['id'] for j in fitted],
                      original_image_loss=[float(old_image[j]) for j in fitted],
                      original_iou=[float(old_iou[j]) for j in fitted], boards=[])
        for j in slots:
            p.stability_search[p.ev.slots[j]['id']] = report
        log(dict(stage='support settlement', set=p.ev.slots[s]['id'], status=report['status'],
                 trials=len(trials), reasons=best['reasons'] if best else ['no_nearby_bearing_plane']))


def _image_loss(p, theta):
    import torch
    with torch.no_grad():
        loss = torch.zeros(len(p.ev.slots), device=p.device)
        for a in range(0, len(p.ev.slot), p.o['chunk']):
            f = torch.arange(a, min(a + p.o['chunk'], len(p.ev.slot)), device=p.device)
            loss.index_add_(0, p.slot[f], p.frame_data(theta, None, f))
        return loss.cpu().numpy()


def _outlines(p, theta, slots):
    import torch
    from .outline import misfit
    frames = np.flatnonzero(np.isin(p.ev.slot, slots))
    rows = []
    with torch.no_grad():
        world = p.world(theta)
        for a in range(0, len(frames), p.o['chunk']):
            f = torch.as_tensor(frames[a:a + p.o['chunk']], device=p.device)
            raster = p.rasterize(p.camera(world, f), K=p.K_all[f])[0]
            masks = (raster[..., 3] > 0).cpu().numpy()
            for mask, index in zip(masks, frames[a:a + p.o['chunk']]):
                share = misfit(mask, p.ev.masks[index], p.ev.people[index])[0]['share']
                rows.append(float(share) if share is not None else float('inf'))
    return rows


def _set_pose(p, anchor, R, t):
    import torch
    with torch.no_grad():
        camera = np.linalg.inv(p.c2w0[anchor].cpu().numpy())
        camera_R = camera[:3, :3] @ R
        omega = Rotation.from_matrix(camera_R @ p.R0[anchor].cpu().numpy().T).as_rotvec()
        delta = ((camera[:3, :3] @ t + camera[:3, 3]) / float(p.log_size.exp()) - p.t0[anchor].cpu().numpy())
        delta /= float(p.unit[anchor]) * p.length0
        p.omega[anchor].copy_(torch.as_tensor(omega, device=p.device))
        p.delta[anchor].copy_(torch.as_tensor(delta, device=p.device))


def _seat(p, anchor, vertices, box, up):
    import torch
    with torch.no_grad():
        R, t = (x[anchor].cpu().numpy() for x in p.pose_world())
        world = vertices * float(p.unit[anchor] * p.log_size.exp()) @ R.T + t
        extent = float(np.ptp(world, axis=0).max())
        height, over, _ = finite_top(world, box, up, TOUCH * extent)
        if not over.any():
            return
        normal, _, _ = plane(box, up)
        ray = t - p.c2w0[anchor, :3, 3].cpu().numpy()
        ray = ray / np.linalg.norm(ray)
        direction = ray / (ray @ normal) if abs(ray @ normal) > TOUCH else normal
        _set_pose(p, anchor, R, t - float(height[over].min()) * direction)


def _penetration(world, support, up, extent):
    height, over, _ = finite_top(world, support, up, TOUCH * extent)
    return max(0., -float(height[over].min())) / extent if over.any() else float('inf')


def boards(problem, theta, out):
    """Same-camera source comparison and orthogonal support views for every search."""
    from pathlib import Path
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import torch
    from ..object_refinement.storage import sha
    p = problem
    vertices = p.shape.numpy(p.full(theta).detach().cpu().numpy())
    paths, seen = [], set()
    for name, report in getattr(p, 'stability_search', {}).items():
        if id(report) in seen or report['candidate'] is None:
            continue
        seen.add(id(report))
        slot = next(i for i, s in enumerate(p.ev.slots) if s['id'] == name)
        frame = int(np.flatnonzero(p.ev.slot == slot)[0])
        box = p.ev.slots[slot]['boxes'][p.contacts[slot]['support']]
        normal, top, uv = plane(box, p.ev.slots[slot]['up'])
        worlds, masks = [], []
        for pose in (report['original_pose_world'], report['candidate']['pose_world']):
            pose = np.asarray(pose)
            world = vertices * report['scale'] @ pose[:3, :3].T + pose[:3, 3]
            worlds.append(world)
            camera = world @ p.ev.w2c[frame, :3, :3].T + p.ev.w2c[frame, :3, 3]
            with torch.no_grad():
                raster = p.rasterize(torch.as_tensor(camera[None], dtype=torch.float32, device=p.device),
                                     K=p.K_all[frame:frame + 1])[0]
                masks.append((raster[0, ..., 3] > 0).cpu().numpy())
        source = p.ev.rgb[frame] if p.ev.rgb is not None else np.zeros((*p.ev.masks.shape[1:], 3), np.uint8)
        y, x = np.nonzero(masks[0] | masks[1] | p.ev.masks[frame])
        if not len(x):
            continue
        pad = .15 * max(np.ptp(x), np.ptp(y)) + 5
        fig, axes = plt.subplots(2, 3, figsize=(14, 9))
        for ax, title in zip(axes[0], ('source', 'original fit', 'settled candidate')):
            ax.imshow(source); ax.set_title(title)
            ax.set_xlim(x.min() - pad, x.max() + pad); ax.set_ylim(y.max() + pad, y.min() - pad)
        for ax, mask in zip(axes[0, 1:], masks):
            ax.contour(p.ev.masks[frame], levels=[.5], colors=['lime'], linewidths=.8)
            ax.contour(mask, levels=[.5], colors=['magenta'], linewidths=.8)
        colors = ('tab:orange', 'tab:blue')
        for world, color, label in zip(worlds, colors, ('original', 'candidate')):
            local = world - top
            for i, tangent in enumerate(uv.T):
                axes[1, i].scatter(local @ tangent, local @ normal, s=.5, alpha=.35, color=color, label=label)
            centre, _ = mass_proxy(world, p.faces.cpu().numpy())
            axes[1, 2].scatter(*((centre - top) @ uv), marker='x', color=color, label=label + ' mass proxy')
        for diagnostic, color in zip((report['before'], report['candidate']['stability']), colors):
            hull = np.asarray(diagnostic['support_polygon'])
            if len(hull):
                hull = np.vstack([hull, hull[0]])
                axes[1, 2].plot(*hull.T, color=color)
        for ax in axes[1]:
            ax.set_aspect('equal', adjustable='datalim'); ax.legend(fontsize=7)
        for ax in axes[1, :2]:
            ax.axhline(0, color='black', linewidth=.7); ax.set_ylabel('height above support')
        axes[1, 2].set_title('actual support polygons and geometric mass proxy')
        fig.suptitle(f"{name}: {report['status']}; candidate {', '.join(report['candidate']['reasons']) or 'admissible'}")
        fig.tight_layout()
        path = Path(out) / f'{name}_stability.jpg'; path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=120); plt.close(fig)
        report['boards'] = [str(path)]
        report['images'] = [dict(path=str(path), sha256=sha(path))]
        report['actually_viewed'] = False
        paths.append(str(path))
    return paths
