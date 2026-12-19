"""Search a shared rigid correction for a held HandTrack with visible wrist conflict.

Only object-frame wrist translations and rotations move. Approximate queries
order the bounded search. The existing contact, skin, opposition and continuous
bone audit decides whether any proposed placement may replace the starting one.
"""
from time import monotonic

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import qmc
import torch

from ..audit import TOLERANCES
from .. import units
from ..hand_feasibility import verify
from ..handtrack import CHAINS, CONTACT, ContactPlan, oppose_energy, part_mean, patch_gap, spread_bins, touch_k, touching
from .forearm import evaluate, project
from .mesh_review import numbers
from .scene import contact_contract

GEOMETRY_CHECKS = ('geometry', 'opposition', 'bone_path')
LIMITS = np.array([46., 24., 20., 46., 46., 52.])  # edge, across, height in mm, then rotvec in degrees


def unit(value):
    return value / max(np.linalg.norm(value), 1e-12)


def edge_basis(centre, point, normal):
    across = point - centre
    across -= across @ normal * normal
    if np.linalg.norm(across) < 1e-8:
        axis = np.eye(3)[np.argmin(abs(normal))]
        across = axis - axis @ normal * normal
    across = unit(across)
    return np.column_stack([np.cross(across, normal), across, normal])


def holds(spec, active, contacts):
    """Uninterrupted holds with one set of movable surface contacts and an opposition."""
    for segment in spec.segments:
        if not segment.get('still') or not segment.get('oppose'):
            continue
        a, b = segment['span']
        ids = np.arange(a, b + 1)
        selected = active[a]
        if not selected.any() or not (active[ids] == selected).all():
            continue
        # Only some patches may slide. Skip explicit anchors and overlapping clauses.
        if any(other is not segment and other['span'][0] <= b and other['span'][1] >= a for other in spec.segments):
            continue
        if any(c.get('mode') == 'attach' for c, on in zip(contacts, selected) if on):
            continue
        yield ids, segment.get('facing'), [c for c, on in zip(contacts, selected) if on and c.get('mode') == 'surface'], [
            c for c, on in zip(contacts, selected) if on and c.get('relation') == 'oppose']


def boundary_failures(scene, old, proposal, ids, valid, *, within=False):
    """Check the transitions, optionally including motion inside the edited window."""
    moved = np.isin(np.arange(len(valid)), ids)
    P = scene.pose[:, :3]
    rate = units.rate(scene.bench)
    times = (moved[:-1] != moved[1:]) & valid[:-1] & valid[1:]
    accel = (moved[:-2] != moved[1:-1]) | (moved[1:-1] != moved[2:])
    if within:
        times |= (moved[:-1] | moved[1:]) & valid[:-1] & valid[1:]
        accel |= moved[:-2] | moved[1:-1] | moved[2:]
    accel &= valid[:-2] & valid[1:-1] & valid[2:]
    if not (times.any() or accel.any()):
        return dict(turn=[], acceleration=[])
    def measures(pose):
        wrist = np.einsum('tij,tj->ti', P[:, :, :3], pose['p']) + P[:, :, 3]
        rotation = P[:, :, :3] @ pose['R']
        steady = getattr(scene, 'steady', None)
        if steady is not None:
            wrist = np.einsum('tij,tj->ti', steady[:, :3, :3], wrist) + steady[:, :3, 3]
            rotation = steady[:, :3, :3] @ rotation
        turn = Rotation.from_matrix(rotation[:-1].swapaxes(1, 2) @ rotation[1:]).magnitude()
        return np.rad2deg(turn) * units.fps_of(scene.bench), np.linalg.norm(np.diff(wrist, n=2, axis=0), axis=1) * rate**2 / scene.s * 100
    speed0, accel0 = measures(old)
    speed1, accel1 = measures(proposal)
    return dict(turn=scene.frames[1:][times & (speed1 > np.maximum(speed0, TOLERANCES['wrist_speed_deg_s']))].tolist(),
                acceleration=scene.frames[1:-1][accel & (accel1 > np.maximum(accel0, TOLERANCES['acceleration_cm']))].tolist())


def preserves_facing(scene, solver, v, rotation, ids, facing):
    if facing is None:
        return True
    P = scene.pose[ids]
    centre = np.einsum('tij,tj->ti', P[:, :, :3], v[ids].mean(1)) + P[:, :, 3]
    normal = P[:, :, :3] @ rotation[ids] @ scene.hand.palm_normal
    sign = 1. if facing == 'palm' else -1.
    toward = -sign * (normal * centre).sum(1) / np.linalg.norm(centre, axis=1)
    return bool((toward >= solver.o['facing_cos']).all())


class RegionScreen:
    def __init__(self, surface):
        import open3d as o3d
        mesh = surface.mesh
        self.scene = o3d.t.geometry.RaycastingScene(nthreads=4)
        self.scene.add_triangles(o3d.core.Tensor(np.asarray(mesh.vertices, np.float32)),
                                 o3d.core.Tensor(np.asarray(mesh.faces, np.uint32)))
        self.normals = np.asarray(mesh.face_normals, np.float32)

    def nearest(self, points):
        result = self.scene.compute_closest_points(points, nthreads=4)
        return torch.from_numpy(result['points'].numpy()), torch.from_numpy(self.normals[result['primitive_ids'].numpy()])


class HoldSearch:
    def __init__(self, scene, plan, state, observed, active, ids, contacts, pairs):
        self.scene, self.ids, self.state = scene, ids, state
        self.contacts, self.pairs = contacts, pairs
        self.mm = scene.s / 1000.
        self.seen = seen = ids[observed['wrist_visible'][ids]]
        self.target, self.radius = observed['wrist_uv'][seen], observed['tolerance_px'][seen]
        self.pose, self.K = scene.pose[seen], scene.K[seen]
        T = lambda x: torch.as_tensor(x, dtype=torch.float32, device=scene.device)
        samples = T(state['v'][ids])
        _, detail = plan.evaluate(samples, active[ids], scene.s)
        self.pivot = np.median(np.concatenate([detail[c['id']]['contact'].cpu().numpy() for c in contacts]), axis=0)
        normals = detail[pairs[0]['a']]['mean_normal'].cpu().numpy()
        normal = unit(np.median(normals, axis=0))
        if np.linalg.norm(normal) < .5:
            normal = unit(normals[np.argmax(np.linalg.norm(normals, axis=1))])
        self.basis = edge_basis(scene.bench.regions.centre, self.pivot, normal if np.linalg.norm(normal) > .5 else np.eye(3)[2])
        self.wrist = (state['p'][seen] - self.pivot) / self.mm
        worst = np.argmax(self.image_error(self.wrist[None])[0])
        # A low maximum residual is useful for acceptance, but can lead the
        # initial search away from a good surface patch. Explore several
        # different view constraints before testing a transform on the hold.
        self.focus = np.unique(np.r_[np.linspace(0, len(seen)-1, 5).round().astype(int), worst])
        representative = np.unique([ids[0], seen[worst], ids[-1]])
        self.parts = {}
        self.regions = {c['region']: RegionScreen(plan.surfaces[c['region']]) for c in contacts}
        for c in contacts:
            patch = plan.patches[c['id']]
            v = patch.sample(T(state['v'][representative])).cpu().numpy()
            k = touch_k(patch, v.shape[-2])
            self.parts[c['id']] = ((v - self.pivot) / self.mm, k, spread_bins(patch, c.get('spread')))
        j = state['j'][representative][:, CHAINS]
        along = np.linspace(0, 1, 11)
        bone = j[:, :, :-1, None] + np.diff(j, axis=2)[:, :, :, None] * along[None, None, None, :, None]
        skin = state['v'][representative]
        self.bone_count = np.prod(bone.shape[1:-1])
        self.collision = (np.concatenate([bone.reshape(len(j), -1, 3), skin], 1) - self.pivot) / self.mm
        reach = min(180., max(90., np.linalg.norm(self.collision, axis=-1).max() + 35.))
        self.grid = scene.geo.grid(self.pivot - reach*self.mm, self.pivot + reach*self.mm, 1.6*self.mm, 'cpu')
        self.screened = 0

    def delta(self, x):
        R = Rotation.from_rotvec(np.deg2rad(x[:, 3:]) @ self.basis.T).as_matrix()
        return R, x[:, :3] @ self.basis.T

    def apply(self, x):
        R, t = self.delta(x[None])
        p, wrist = (self.state[k].copy() for k in ('p', 'R'))
        p[self.ids] = (p[self.ids] - self.pivot) @ R[0].T + self.pivot + t[0] * self.mm
        wrist[self.ids] = R[0] @ wrist[self.ids]
        return dict(p=p, R=wrist)

    def image_error(self, wrists):
        p = wrists * self.mm + self.pivot
        camera = np.einsum('fij,bfj->bfi', self.pose[:, :3, :3], p) + self.pose[:, :3, 3]
        return np.linalg.norm(project(camera, self.K[None]) - self.target, axis=-1) / self.radius

    def seeds(self):
        u = qmc.Sobol(8, scramble=True, seed=1889).random_base2(13)
        wide = (2*u[:, :6]-1) * LIMITS
        near = wide * [.64, .44, .38, .58, .58, .65]
        spin, slide, axis = np.meshgrid(np.arange(-45, 46, 5), np.arange(-42, 43, 3), np.arange(3), indexing='ij')
        sweep = np.zeros((spin.size, 6))
        sweep[:, 0] = slide.ravel()
        sweep[np.arange(len(sweep)), 3+axis.ravel()] = spin.ravel()
        angle = u[:, 6] * (2*np.pi)
        disk = np.sqrt(u[:, 7:8]) * np.column_stack([np.cos(angle), np.sin(angle)])
        R, t = self.delta(wide)
        rays = []
        for f in self.focus:
            pixels = self.target[f] + self.radius[f] * disk
            P = self.pose[f]
            wrist = (R @ self.wrist[f] + t)*self.mm + self.pivot
            camera = wrist @ P[:3, :3].T + P[:3, 3]
            ray = np.column_stack([pixels, np.ones(len(pixels))]) @ np.linalg.inv(self.K[f]).T
            ray_seeds = wide.copy()
            ray_seeds[:, :3] += ((ray * camera[:, 2:3] - camera) @ P[:3, :3]) @ self.basis / self.mm
            rays.append(ray_seeds[(np.abs(ray_seeds) <= LIMITS).all(1)])
        return np.vstack([np.zeros((1, 6)), sweep, near, wide, *rays])

    def metrics(self, x, collisions):
        R, t = self.delta(x)
        def rebase(points):
            return (np.einsum('bij,fpj->bfpi',R,points) + t[:,None,None])*self.mm + self.pivot
        errors = self.image_error(np.einsum('bij,fj->bfi', R, self.wrist) + t[:, None])
        image = errors.max(1) + .35 * errors.mean(1)
        details, gaps = {}, []
        for c in self.contacts:
            part, k, bins = self.parts[c['id']]
            pts = rebase(part).astype(np.float32)
            y, n = self.regions[c['region']].nearest(pts)
            pts = torch.from_numpy(pts)
            near = touching(pts, y, k=k, bins=bins)
            gaps.append(patch_gap(pts, y, k=k, bins=bins).numpy() / self.mm)
            details[c['id']] = (part_mean(y, near), torch.nn.functional.normalize(part_mean(n, near), dim=-1))
        oppose = [oppose_energy(details[c['a']][0], details[c['b']][0], details[c['a']][1], details[c['b']][1]).numpy()
                  for c in self.pairs]
        gap, opposition = np.max(gaps, axis=(0,2)), np.sqrt(np.max(oppose, axis=(0,2)))
        if collisions:
            xyz = torch.from_numpy(rebase(self.collision).astype(np.float32))
            depth = -self.grid(xyz).numpy() / self.mm
            bone = depth[:, :, :self.bone_count].max((1, 2)).clip(0)
            skin = depth[:, :, self.bone_count:].max((1, 2)).clip(0)
        else:
            bone = skin = np.zeros(len(x))
        return np.column_stack([image, gap, opposition, bone, skin, errors.max(1), errors[:, self.focus]])

    def screen(self, x, collisions=True):
        self.screened += len(x)
        return np.concatenate([self.metrics(block, collisions) for block in np.array_split(x,max(1,(len(x)+319)//320))])

    @staticmethod
    def scores(m):
        image, gap, opposition, bone, skin = m[:, :5].T
        violation = ((gap-CONTACT.gap_mm).clip(0)/1.1)**2 + ((opposition-.009).clip(0)/.035)**2
        violation += ((bone-.58).clip(0)/1.3)**2 + ((skin-4.7).clip(0)/1.7)**2
        # Search some placements for more skin clearance once the wrist is
        # close enough. The receiving body adds its own pose correctives.
        clearance = 4. * (m[:, 5] - .85).clip(0) + .45 * skin + .12 * gap + .05 * image
        goals = np.column_stack([image, clearance, m[:, 6:] + .1 * image[:, None]])
        return (goals[:, :, None] + violation[:, None, None]*np.array([.7, 4., 20.])).reshape(len(m), -1)

    def proposals(self):
        x = self.seeds()
        m = self.screen(x, collisions=False)
        close = (m[:,1] <= 5.5) & (m[:,2] <= .125)
        close[np.argsort(self.scores(m)[:, 1::3],axis=0,kind='stable')[:200]] = True
        x = x[close]
        m = self.screen(x)
        pool = []
        scoring = self.scores(m)
        for weight in range(scoring.shape[1]):
            picks = []
            for i in np.argsort(scoring[:,weight],kind='stable'):
                if all(np.linalg.norm((x[i]-x[j])/[8,5,4,8,8,8]) > 1. for j in picks):
                    picks.append(i)
                if len(picks) == 4:
                    break
            pool.extend((x[i],weight) for i in picks)
        centers = np.stack([v for v,_ in pool])
        weights = np.array([w for _,w in pool])
        rng = np.random.default_rng(9130)
        variants, metrics = [x], [m]
        axes = np.concatenate([np.eye(6),-np.eye(6)])
        for iteration in range(17):
            step = np.array([8.,5.,4.,7.,7.,8.]) * .82**iteration + .25
            jumps = rng.normal(size=(len(centers),30,6))
            jumps[:,:12] = axes
            points = np.concatenate([centers[:,None],(centers[:,None]+jumps*step).clip(-LIMITS,LIMITS)],1)
            measured = self.screen(points.reshape(-1,6))
            q = self.scores(measured).reshape(len(centers),points.shape[1],-1)
            best = np.argsort(q[np.arange(len(centers)),:,weights],axis=1,kind='stable')[:,:4]
            variants.append(points[np.arange(len(centers))[:,None],best].reshape(-1,6))
            metrics.append(measured.reshape(points.shape[:2]+(m.shape[-1],))[np.arange(len(centers))[:,None],best].reshape(-1,m.shape[-1]))
            centers = points[np.arange(len(centers)),best[:,0]]
        poses, found = np.concatenate(variants), np.concatenate(metrics)
        # Allow approximation error near a surface. No screen result alone can be adopted.
        near = (found[:,1] <= 3.45) & (found[:,2] <= .06) & (found[:,3] <= 1.6) & (found[:,4] <= 5.9) & (found[:,5] <= 1.)
        x = poses[near]
        safe = found[near]
        clearance = safe[:,4] / TOLERANCES['penetration_mm'] + .25 * safe[:,0] + .1 * safe[:,1] / CONTACT.gap_mm
        order = np.column_stack([np.argsort(clearance,kind='stable'), np.argsort(safe[:,0],kind='stable')]).ravel()
        unique = []
        for i in order:
            if all(np.linalg.norm((x[i]-other)/[.35,.35,.35,.65,.65,.65]) >= 1 for other in unique):
                unique.append(x[i])
            if len(unique) == 48:
                break
        return unique


def realign(scene, solver, spec, observed, *, assessment=None):
    """Return an optional rigid output and a receipt. No rejected pose leaves this step."""
    now = monotonic()
    if not any(s.get('still') and s.get('oppose') for s in spec.segments):
        return None, dict(status='no_opposing_hold', windows=[])
    if observed is None:
        return None, dict(status='no_source_wrist_observations', windows=[])
    state = solver.result()
    report = []
    visible = observed['wrist_visible']
    if not visible.any():
        return None, dict(status='no_visible_wrist', windows=report)
    before_arm = evaluate(observed, state['p'], state['R'], scene.pose, scene.K, scale_s=scene.s)
    if not (before_arm['point_conflict'] & spec.contact_frames(scene.T)).any():
        return None, dict(status='no_held_wrist_conflict', windows=report)
    contacts, active, anchors = contact_contract(scene, solver, spec)
    valid = solver.ev['has'] | spec.contact_frames(scene.T)
    for segment in spec.segments:
        if segment.get('free'):
            first, last = segment['span']
            valid[first:last + 1] = True
    T = lambda v: torch.as_tensor(v, dtype=torch.float32, device=scene.device)
    def audit(v, j):
        return verify(scene.hand, scene.geo, plan, v, j, active, scene.s, frame_ids=scene.frames, valid=valid)['assessment']['checks']
    checks = (assessment or {}).get('checks')
    plan = None
    if not checks:
        plan = ContactPlan(scene.hand, scene.bench.regions, contacts, anchors)
        checks = audit(state['v'], state['j'])
    adjusted = None
    for ids, facing, patches, pairs in holds(spec, active, contacts):
        if not patches or not pairs or not before_arm['point_conflict'][ids].any():
            continue
        trial = dict(span=scene.frames[ids[[0,-1]]].astype(int).tolist(),
                     wrist_before_px=numbers(before_arm['wrist_point_px'][ids]), tolerance_px=numbers(observed['tolerance_px'][ids]))
        report.append(trial)
        if any(np.any(np.asarray(checks[k]['status'])[ids] != 'pass') for k in GEOMETRY_CHECKS):
            trial['status'] = 'starting_grasp_not_verified'
            trial['initial_failures'] = {k: dict(failed=checks[k]['failed_frames'], unknown=checks[k]['unknown_frames'])
                                         for k in GEOMETRY_CHECKS}
            continue
        start = monotonic()
        if plan is None:
            plan = ContactPlan(scene.hand, scene.bench.regions, contacts, anchors)
        search = HoldSearch(scene, plan, state, observed, active, ids, patches, pairs)
        candidates = search.proposals()
        trial.update(status='no_verified_rigid_correction', screened=search.screened,
                     shortlisted=len(candidates), exact_audits=0, rejected={})
        rejected = trial['rejected']
        best = None
        for x in candidates:
            pose = search.apply(x)
            arm = evaluate(observed, pose['p'], pose['R'], scene.pose, scene.K, scale_s=scene.s)
            if arm['image_conflict'][ids].any():
                rejected['wrist'] = scene.frames[ids][arm['image_conflict'][ids]].tolist()
                continue
            edges = boundary_failures(scene, state, pose, ids, valid)
            if any(edges.values()):
                rejected['boundary'] = edges
                continue
            v, j = scene.hand.place(T(state['rows']), T(pose['R']), T(pose['p']), scene.s)
            if not preserves_facing(scene, solver, v.cpu().numpy(), pose['R'], ids, facing):
                rejected['facing'] = scene.frames[ids].tolist()
                continue
            tested = audit(v, j)
            trial['exact_audits'] += 1
            if any(np.any(np.asarray(tested[k]['status'])[ids] != 'pass') or
                   np.any((np.asarray(checks[k]['status']) == 'pass') & (np.asarray(tested[k]['status']) != 'pass'))
                   for k in GEOMETRY_CHECKS):
                rejected['geometry'] = {k: dict(failed=tested[k]['failed_frames'], unknown=tested[k]['unknown_frames'])
                                        for k in GEOMETRY_CHECKS}
                continue
            g = tested['geometry']['values']
            gap = max(value for i in ids for value in g['gap_mm'][i] if value is not None)
            skin = max(g['skin_mm'][i] for i in ids)
            flesh = max((g['flesh_mm'][i] for i in ids if g['flesh_mm'][i] is not None), default=0.)
            image = arm['wrist_point_px'][search.seen] / observed['tolerance_px'][search.seen]
            clearance = max(skin / TOLERANCES['penetration_mm'], flesh / TOLERANCES['swallow_mm'])
            score = clearance + .25 * (image.max() + .35 * image.mean()) + .1 * gap / CONTACT.gap_mm
            if best is None or score < best[0]:
                best = score, x, pose, arm, tested, v, j, gap, skin, flesh
        if best is not None:
            _, x, adjusted, before_arm, checks, v, j, gap, skin, flesh = best
            R, t = search.delta(x[None])
            trial.update(status='adopted', wrist_after_px=numbers(before_arm['wrist_point_px'][ids]),
                         visible=visible[ids].tolist(), rotation_deg=float(np.linalg.norm(x[3:])),
                         pivot_mm=(search.pivot/search.mm).tolist(), pivot_shift_mm=t[0].tolist(),
                         rotation_object=R[0].tolist(), max_gap_mm=gap, max_skin_mm=skin, max_flesh_mm=flesh)
            state.update(adjusted, v=v.cpu().numpy(), j=j.cpu().numpy())
        trial['seconds'] = round(monotonic()-start, 3)
    status = ('adopted' if adjusted is not None else
              'no_verified_rigid_correction' if any('screened' in r for r in report) else
              'starting_grasp_not_verified' if report else 'no_eligible_hold')
    return adjusted, dict(status=status, seconds=round(monotonic()-now, 3), windows=report)
