"""Move forearm twist out of an excessive wrist without changing the grip.

A rotation about the elbow-to-wrist rest axis leaves the wrist position fixed.
The inverse local wrist rotation preserves the entire hand's world transform.
Only the forearm's skin and pose correctives may move; both are measured again.
"""
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from pytorch3d.transforms import axis_angle_to_matrix

from .audit import TOLERANCES
from .body import DIGITS, ELBOWS, ELBOW_TWIST_DEG, FINGER_BASE, HANDS, TIPS, WRISTS
from .clip import runs
from .hand_feasibility import verify
from .handtrack import holding, plan_from_target, regions_for


def repair(clip, body, geometry, final, targets, *, margin=3, log=print):
    """Return guarded local proposals, leaving every feasible wrist unchanged."""
    result = dict(final)
    reports = []
    s = body.scale * float(final['size'])
    _, rest = body.rest()
    for side in HANDS:
        hand = body.hands[side]
        before_all = hand.wrist_excess(body.tensor(result['rotvec'][:, WRISTS[side]])).detach().cpu().numpy()
        bad = (np.rad2deg(before_all).max(1) > TOLERANCES['wrist_range_deg']) & clip.valid
        if not bad.any():
            continue
        window = bad.copy()
        for a, b in runs(bad):
            window[max(0, a - margin):min(clip.n, b + margin + 1)] = True
        window &= clip.valid
        regions = regions_for(clip, s)
        target = targets[side]
        plan = plan_from_target(hand, regions, target)
        active_all = np.asarray(target.get('contact_active', np.zeros((clip.n, 0), bool)))
        axis = rest[WRISTS[side]] - rest[ELBOWS[side]]
        axis /= np.linalg.norm(axis)
        axes, limits = hand.wrist_axes.cpu().numpy(), hand.wrist_limits.cpu().numpy()
        for a, b in runs(window):
            frames = np.arange(a, b + 1)
            original = result['rotvec'][frames]
            E = Rotation.from_rotvec(original[:, ELBOWS[side]]).as_matrix()
            W = Rotation.from_rotvec(original[:, WRISTS[side]]).as_matrix()
            def poses(angles):
                twist = Rotation.from_rotvec(angles[:, None] * axis).as_matrix()
                return (Rotation.from_matrix(E @ twist).as_rotvec(),
                        Rotation.from_matrix(twist.swapaxes(1, 2) @ W).as_rotvec())
            # Keep the audit's allowance; the small interior margin prevents a
            # float32 round trip from placing an optimum just past its boundary.
            allowance = np.deg2rad(TOLERANCES['wrist_range_deg'] - .05)
            def constraints(angles):
                elbow, wrist = poses(angles)
                c = wrist @ axes.T
                return np.r_[(limits[:, 1] + allowance - c).ravel(),
                             (c - limits[:, 0] + allowance).ravel(),
                             np.deg2rad(ELBOW_TWIST_DEG) - np.abs(elbow[:, 0])]
            def objective(angles):
                padded = np.pad(angles, (2, 2))
                return np.sum(angles ** 2) + np.sum(np.diff(padded, n=2) ** 2)
            bounds = [(-np.pi / 2, np.pi / 2) if bad[f] else (0., 0.) for f in frames]
            fitted = minimize(objective, np.zeros(len(frames)), method='SLSQP', bounds=bounds,
                              constraints=[dict(type='ineq', fun=constraints)], options=dict(maxiter=150, ftol=1e-10))
            elbow, wrist = poses(fitted.x)
            pose = original.copy()
            pose[:, ELBOWS[side]], pose[:, WRISTS[side]] = elbow, wrist
            pose[~bad[frames]] = original[~bad[frames]]
            with torch.no_grad():
                vertices, joints = body(axis_angle_to_matrix(body.tensor(pose[:, 0])), body.tensor(pose),
                                        body.tensor(result['translation'][frames]), torch.as_tensor(frames, device=body.device), final['size'])
                vertices[~bad[frames]] = body.tensor(result['vertices'][frames][~bad[frames]])
                joints[~bad[frames]] = body.tensor(result['joints'][frames][~bad[frames]])
            P = clip.object_pose[frames]
            local = lambda x: np.einsum('nji,nvj->nvi', P[:, :3, :3], x - P[:, None, :3, 3])
            ids = [WRISTS[side]] + list(range(FINGER_BASE[side], FINGER_BASE[side] + 15))
            def check(v, j, rv):
                from .hand_path import around, touching
                from .hand_playback import from_result
                js = np.concatenate([j[:, ids], v[:, [TIPS[side][d] for d in DIGITS]]], 1)
                wrist_value = hand.wrist_excess(body.tensor(rv[:, WRISTS[side]])).rad2deg().detach().cpu().numpy()
                candidate = dict(result, rotvec=result['rotvec'].copy())
                candidate['rotvec'][frames] = rv
                # frames a..b and the edges touching them, certified on a-2..b+2 only: the whole clip's verdict there
                path, first = around(from_result(clip, body, candidate, side), geometry, s, clip.valid, a, b)
                path = dict(path, status=path['status'][a - first:b - first + 1],
                            failures=touching(path['failures'], a, b), unresolved=touching(path['unresolved'], a, b))
                return verify(hand, geometry, plan, local(v[:, hand.vertices]), local(js), active_all[frames], s,
                              frame_ids=frames, wrist=dict(value=wrist_value, limit=TOLERANCES['wrist_range_deg']), path=path)
            # check()'s wrist evidence reads the compensated pose alone (a finite component past wrist_range_deg on a frame
            # whose hand is finite fails it): when it fails, the proposal is rejected whatever else is measured, so the
            # hand is not measured, certified and balanced twice more for it
            V, Jn = vertices.cpu().numpy(), joints.cpu().numpy()
            excess = hand.wrist_excess(body.tensor(pose[:, WRISTS[side]])).rad2deg().detach().cpu().numpy()
            finite = (np.isfinite(V[:, hand.vertices]).all((1, 2)) & np.isfinite(Jn[:, ids]).all((1, 2))
                      & np.isfinite(V[:, [TIPS[side][d] for d in DIGITS]]).all((1, 2)))
            if np.any(finite[:, None] & np.isfinite(excess) & (excess > TOLERANCES['wrist_range_deg'])):
                shift = np.linalg.norm(Jn[:, ids] - result['joints'][frames][:, ids], axis=-1)
                forearm = np.abs(pose[:, ELBOWS[side], 0]) > np.maximum(np.abs(original[:, ELBOWS[side], 0]), np.deg2rad(ELBOW_TWIST_DEG)) + 1e-6
                reasons = ['wrist_range'] + ['forearm_range'] * bool(forearm.any()) + ['grip_transform'] * bool(shift.max() > s * 1e-5)
                reports.append(dict(kind='wrist', side=side, frames=[int(a), int(b)], accepted=False, rejected_by=reasons,
                                    twist_deg=np.rad2deg(fitted.x), optimizer_success=bool(fitted.success),
                                    screened=dict(reason='the wrist stays past its range', wrist_excess_deg=float(np.nanmax(excess))),
                                    max_joint_shift_mm=float(shift.max() / s * 1000)))
                log(f'wrist repair {side} {a}..{b}: accepted False {reasons} (not measured further: the wrist stays past its range)')
                continue
            before = check(result['vertices'][frames], result['joints'][frames], original)
            after = check(vertices.cpu().numpy(), joints.cpu().numpy(), pose)
            reasons = []
            if after['assessment']['checks']['wrist']['failed_frames']:
                reasons.append('wrist_range')
            forearm_before = np.abs(original[:, ELBOWS[side], 0])
            forearm_after = np.abs(pose[:, ELBOWS[side], 0])
            if np.any(forearm_after > np.maximum(forearm_before, np.deg2rad(ELBOW_TWIST_DEG)) + 1e-6):
                reasons.append('forearm_range')
            # Receiving skin is rechecked: unchanged global hand transforms do
            # not imply unchanged skin when pose correctives are present.
            from .hand_feasibility import limits as thresholds
            for key, limit in thresholds().items():
                old, new = before['measurements'][key], after['measurements'][key]
                relevant = before['measurements']['active'] if old.ndim == 2 else np.ones(len(frames), bool)
                if np.any(relevant & np.isfinite(new) & (new > np.maximum(old, limit) + 1e-4)):
                    reasons.append(key)
            old_path, new_path = before['assessment']['checks']['bone_path'], after['assessment']['checks']['bone_path']
            if set(new_path['failed_frames']) - set(old_path['failed_frames']) or new_path['unknown_frames']:
                reasons.append('bone_path')
            shift = np.linalg.norm(joints.cpu().numpy()[:, ids] - result['joints'][frames][:, ids], axis=-1)
            if shift.max() > s * 1e-5:
                reasons.append('grip_transform')
            from .stability import evaluate as stability
            selected = np.zeros(clip.n, bool); selected[frames] = True
            held = {sd: holding(targets[sd]) & clip.valid & selected for sd in HANDS}
            candidate = result['vertices'].copy(); candidate[frames] = vertices.cpu().numpy()
            support_before = stability(clip, body, geometry, dict(vertices_camera=result['vertices']), held, s)
            support_after = stability(clip, body, geometry, dict(vertices_camera=candidate), held, s)
            if np.any(np.nan_to_num(support_after['support_residual']) > np.maximum(
                    np.nan_to_num(support_before['support_residual']), TOLERANCES['support']) + 1e-5):
                reasons.append('support')
            accepted = not reasons
            if accepted:
                result = {k: np.array(v, copy=True) if isinstance(v, np.ndarray) else v for k, v in result.items()}
                result['rotvec'][frames] = pose
                result['vertices'][frames] = vertices.cpu().numpy()
                result['joints'][frames] = joints.cpu().numpy()
            reports.append(dict(kind='wrist', side=side, frames=[int(a), int(b)], accepted=accepted, rejected_by=reasons,
                                twist_deg=np.rad2deg(fitted.x), optimizer_success=bool(fitted.success),
                                before=before['assessment'], after=after['assessment'], max_joint_shift_mm=float(shift.max() / s * 1000)))
            log(f'wrist repair {side} {a}..{b}: accepted {accepted} {reasons}')
    return result, reports


@torch.no_grad()
def repair_skin(clip, body, geometry, final, targets, log=print):
    """Clear a held hand's skin-only failure on the actual SMPL-X mesh.

    Try a small common object-frame rotation about each frame's wrist. The
    skeleton up to the wrist, finger rows and object motion stay fixed. Recheck
    the receiving skin, contacts, articulated path, wrist range and support.
    """
    from itertools import product

    from .hand_path import articulated_path
    from .hand_playback import from_result
    from .stability import evaluate as stability

    result = dict(final)
    reports = []
    scale_s = body.scale * float(final['size'])
    mm = scale_s / 1000
    held = {side: holding(targets[side]) & clip.valid for side in HANDS}
    regions = None
    directions = np.array([d for d in product((-1., 0., 1.), repeat=3) if any(d)])
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    wrist_ids = list(WRISTS.values())
    skin_limit = TOLERANCES['penetration_mm']

    for side in HANDS:
        target, hand, wrist = targets[side], body.hands[side], WRISTS[side]
        covered = np.asarray(target.get('coverage', np.zeros(clip.n, bool))) & held[side]
        if not covered.any():
            continue
        if regions is None:
            regions = regions_for(clip, scale_s)
        plan = plan_from_target(hand, regions, target)
        active = np.asarray(target['contact_active'])
        opposing = np.array([c.get('relation') == 'oppose' for c in plan.contacts], bool)
        joint_ids = [wrist] + list(range(FINGER_BASE[side], FINGER_BASE[side] + 15))
        tips = [TIPS[side][digit] for digit in DIGITS]
        other = body.hands[HANDS[1 - HANDS.index(side)]]

        for a, b in runs(covered & active[:, opposing].any(axis=1)):
            ids = np.arange(a, b + 1)
            if not (active[ids] == active[a]).all():
                continue
            P = clip.object_pose[ids]
            def local(x):
                return (x - P[:, None, :3, 3]) @ P[:, :3, :3]

            def judge(vertices, joints, pose):
                wrist_range = hand.wrist_excess(body.tensor(pose[:, wrist])).rad2deg().cpu().numpy()
                return verify(hand, geometry, plan, local(vertices[:, hand.vertices]),
                              local(np.concatenate([joints[:, joint_ids], vertices[:, tips]], axis=1)),
                              active[ids], scale_s, frame_ids=ids, wrist=dict(value=wrist_range, limit=TOLERANCES['wrist_range_deg']),
                              check_path=False)['assessment']['checks']

            old_v, old_j, old_pose = (result[k][ids] for k in ('vertices', 'joints', 'rotvec'))
            before = judge(old_v, old_j, old_pose)
            issues = before['geometry']['conflicts']
            if not issues or any(c['check'] != 'skin_mm' for c in issues):
                continue
            if any(before[k]['failed_frames'] for k in ('opposition', 'wrist')):
                continue
            old_path = articulated_path(from_result(clip, body, result, side), geometry, scale_s, valid=clip.valid)
            if np.any(old_path['status'][ids] != 'pass'):
                continue
            entry = dict(kind='skin_wrist', side=side, frames=[int(a), int(b)], accepted=False,
                         before_skin_mm=max(before['geometry']['values']['skin_mm']), proposals=0)
            reports.append(entry)
            root = axis_angle_to_matrix(body.tensor(old_pose[:, 0]))
            parent = body.rotation(root, body.tensor(old_pose), body.parents[wrist]).cpu().numpy()
            axes = P[:, :3, :3].swapaxes(1, 2) @ parent
            current = Rotation.from_rotvec(old_pose[:, wrist]).as_matrix()
            trans = body.tensor(result['translation'][ids])
            other_before = geometry.distance(local(old_v[:, other.vertices]).reshape(-1, 3))
            support_before = None

            for angle in (.5, 1., 2., 3.):
                if entry['accepted']:
                    break
                for direction in directions:
                    delta = Rotation.from_rotvec(np.deg2rad(angle) * direction).as_matrix()
                    moved = old_pose.copy()
                    moved[:, wrist] = Rotation.from_matrix(axes.swapaxes(1, 2) @ delta @ axes @ current).as_rotvec()
                    vertices, joints = body(root, body.tensor(moved), trans, torch.as_tensor(ids, device=body.device), final['size'])
                    v, j = vertices.cpu().numpy(), joints.cpu().numpy()
                    entry['proposals'] += 1
                    max_skin = float(-geometry.distance(local(v[:, hand.vertices]).reshape(-1, 3)).min() / mm)
                    other_after = geometry.distance(local(v[:, other.vertices]).reshape(-1, 3))
                    if max_skin > skin_limit or np.any(other_after < np.minimum(other_before, -skin_limit * mm) - 1.e-7):
                        continue
                    wrist_shift = float(np.linalg.norm(j[:, wrist_ids] - old_j[:, wrist_ids], axis=-1).max() / mm)
                    if wrist_shift > .01:
                        continue
                    measured = judge(v, j, moved)
                    if any(set(measured[k]['status']) != {'pass'} for k in ('geometry', 'opposition', 'wrist')):
                        continue
                    candidate = {k: result[k].copy() for k in ('rotvec', 'vertices', 'joints')}
                    candidate['rotvec'][ids], candidate['vertices'][ids], candidate['joints'][ids] = moved, v, j
                    new_path = articulated_path(from_result(clip, body, dict(result, **candidate), side),
                                                geometry, scale_s, valid=clip.valid)
                    if np.any(new_path['status'][ids] != 'pass') or np.any(
                            (old_path['status'] == 'pass') & (new_path['status'] != 'pass')):
                        continue
                    if support_before is None:
                        support_before = stability(clip, body, geometry, dict(vertices_camera=result['vertices']),
                                                   held, scale_s)['support_residual']
                    support_after = stability(clip, body, geometry, dict(vertices_camera=candidate['vertices']),
                                              held, scale_s)['support_residual']
                    if np.any(np.nan_to_num(support_after) > np.maximum(np.nan_to_num(support_before), TOLERANCES['support']) + 1.e-5):
                        continue
                    result.update(candidate)
                    entry.update(accepted=True, after_skin_mm=max_skin, wrist_shift_mm=wrist_shift,
                                 rotation_object_deg=(angle * direction).tolist())
                    break
            log(f"skin wrist {side} {a}..{b}: accepted {entry['accepted']} after {entry['proposals']} proposals")
    return result, reports
