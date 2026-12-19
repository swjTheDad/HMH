"""Local contact-preserving separation after a whole-body fit.

The exact mesh, rather than a coarse distance volume, detects bones passing through
material. Only the arm and fingers in a failing temporal neighbourhood may change.
Surface contacts remain surface contacts; an inactive contact exerts no attraction.
Each proposal is measured again before it can replace the original motion.
"""
import numpy as np
import torch
from pytorch3d.transforms import axis_angle_to_matrix

from .audit import TOLERANCES, inside_one
from .body import DIGITS, ELBOWS, FINGER_BASE, HANDS, ROTVEC_BASE, SHOULDERS, TIPS, WRISTS
from .clip import runs
from .handtrack import CHAINS, CONTACT, plan_from_target, regions_for


DEFAULTS = dict(margin=3, iterations=200, lr=.25, bone_mm=.5, flesh_mm=4.5,
                contact_slack_mm=.05, max_arm_deg=3., max_turn_deg=10., max_finger_deg=15.)


class _Distance(torch.autograd.Function):
    @staticmethod
    def forward(ctx, points, geometry, eps):
        p = points.detach().cpu().numpy()
        d = geometry.distance(p)
        normal = geometry.normal(p, eps=eps)
        ctx.save_for_backward(points.new_tensor(normal).reshape_as(points))
        return points.new_tensor(d).reshape(points.shape[:-1])

    @staticmethod
    def backward(ctx, grad):
        normal, = ctx.saved_tensors
        return grad[..., None] * normal, None, None


def distance(geometry, points, scale_s):
    """Exact positive-outside mesh distance with a local SDF derivative."""
    return _Distance.apply(points, geometry, float(scale_s) * 1e-4)


def bone_points(joints, samples=20):
    """Sample the audit's anatomical chains; keep all joints and fingertips."""
    u = torch.arange(samples, device=joints.device, dtype=joints.dtype) / samples
    out = []
    for chain in CHAINS:
        a, b = joints[:, chain[:-1]], joints[:, chain[1:]]
        x = a[:, :, None] + (b - a)[:, :, None] * u[None, None, :, None]
        out.append(torch.cat([x.flatten(1, 2), joints[:, chain[-1:]]], 1))
    return torch.stack(out, 1)


def _stats(hand, geometry, plan, vertices, joints, active, scale_s):
    with torch.no_grad():
        _, details = plan.evaluate(vertices, active, scale_s)
    n = len(vertices)
    stats = dict(skin=np.maximum(-geometry.distance(vertices.detach().cpu().numpy()).reshape(n, -1).min(1), 0) / scale_s * 1000,
                 flesh=np.zeros(n), crossing=np.zeros(n), crossing_digits=np.zeros((n, len(DIGITS)), bool),
                 gap={}, attach={}, oppose={})
    for i, j in enumerate(joints.detach().cpu().numpy()):
        stats['flesh'][i], stats['crossing'][i], located = inside_one(hand, j, geometry, scale_s, details=True)
        stats['crossing_digits'][i] = located['crossing_digits']
    for k, c in enumerate(plan.contacts):
        if c.get('mode') == 'free':
            continue
        d = details[c['id']]
        field, value = ('oppose', d['oppose']) if 'relation' in c else ('gap', d['gap_mm'])
        stats[field][k] = value.detach().cpu().numpy()
        if c.get('mode') == 'attach':
            stats['attach'][k] = d['slip_mm'].detach().cpu().numpy()
    return stats


def _numbers(values):
    return np.where(np.isfinite(values), values, None).tolist()


def _report_stats(stats):
    return {field: {k: _numbers(v) for k, v in values.items()} if isinstance(values, dict) else _numbers(values)
            for field, values in stats.items()}


def repair(clip, body, geometry, final, targets, options=None, log=print):
    """Return a motion and a recorded proposal for every detected material crossing.

    The original fit is the fallback, including all unmodified frame values.
    Feasibility is checked per contact and per frame, never by a sequence average.
    """
    o = dict(DEFAULTS, **(options or {}))
    audit_contacts = o.pop('audit_contacts', False)
    repair_wrist = o.pop('wrist', False)
    repair_skin_wrist = o.pop('skin_wrist', False)
    if o['margin'] < 0 or int(o['margin']) != o['margin'] or o['iterations'] <= 0:
        raise ValueError('separation needs a nonnegative integer margin and positive iterations')
    if any(not np.isfinite(o[k]) or o[k] <= 0 for k in DEFAULTS if k not in ('margin', 'iterations')):
        raise ValueError('separation distances, angular bounds and learning rate must be positive and finite')
    result = {k: np.array(v, copy=True) if isinstance(v, np.ndarray) else v for k, v in final.items()}
    s = body.scale * float(final['size'])
    regions = None
    reports = []
    for side in HANDS:
        target = targets[side]
        covered = np.asarray(target.get('coverage', np.zeros(clip.n, bool))) & clip.valid
        if not covered.any():
            continue
        if regions is None:
            regions = regions_for(clip, s)
        hand = body.hands[side]
        plan = plan_from_target(hand, regions, target)
        ids = np.flatnonzero(covered)
        jids = [WRISTS[side]] + list(range(FINGER_BASE[side], FINGER_BASE[side] + 15))

        def local(x, frames):
            P = body.tensor(clip.object_pose[frames])
            return (x - P[:, None, :3, 3]) @ P[:, :3, :3]

        def state(vertices, joints, frames):
            v = local(vertices[:, hand.vertices], frames)
            j = local(torch.cat([joints[:, jids], vertices[:, [TIPS[side][d] for d in DIGITS]]], 1), frames)
            return v, j

        V, J = state(body.tensor(result['vertices'][ids]), body.tensor(result['joints'][ids]), ids)
        playback = path_before = current = None
        if audit_contacts:
            from .hand_playback import from_result
            from .hand_path import articulated_path, changed_path
            playback = from_result(clip, body, result, side)
            # current: the whole clip's path of `result` as proposals are taken (path_before until the first is)
            path_before = current = articulated_path(playback, geometry, s, valid=clip.valid)
            fail = path_before['status'] == 'fail'
            if not fail.any():
                continue
        else:
            base = _stats(hand, geometry, plan, V, J, np.asarray(target['contact_active'])[ids], s)
            fail = np.zeros(clip.n, bool)
            fail[ids] = (base['crossing'] > 0) | (np.nan_to_num(base['flesh']) > TOLERANCES['swallow_mm'])
        window = fail.copy()
        for a, b in runs(fail):
            window[max(0, a - o['margin']):min(clip.n, b + o['margin'] + 1)] = True
        window &= clip.valid if audit_contacts else covered
        for a, b in runs(window):
            frames = np.arange(a, b + 1)
            if audit_contacts:
                # a frame next to a frame without a body is never certified, whatever its pose (articulated_path marks
                # both ends of that edge unknown): playback_path rejects every proposal holding one, so none is optimised
                pinned = [int(f) for f in frames if (f > 0 and not clip.valid[f - 1]) or (f + 1 < clip.n and not clip.valid[f + 1])]
                if pinned:
                    reports.append(dict(side=side, frames=[int(a), int(b)], accepted=False, rejected_by=['playback_path'],
                                        screened=dict(reason='next to frames without a body: never certified', frames=pinned)))
                    log(f'separation {side} {a}..{b}: accepted False [\'playback_path\'] (not optimised: {pinned} next to '
                        'frames without a body)')
                    continue
            tid = torch.as_tensor(frames, device=body.device)
            active = np.asarray(target['contact_active'])[frames]
            rv = body.tensor(result['rotvec'][frames])
            root = axis_angle_to_matrix(rv[:, 0])
            trans = body.tensor(result['translation'][frames])
            v0, j0 = state(body.tensor(result['vertices'][frames]), body.tensor(result['joints'][frames]), frames)
            before = _stats(hand, geometry, plan, v0, j0, active, s)
            witnesses = set()
            def add_witnesses(path):
                previous = len(witnesses)
                for item in path['failures']:
                    lo, hi = item['frames']
                    if a <= lo <= hi <= b:
                        bone = 4 * DIGITS.index(item['part']) + item['bone']
                        witnesses.add((lo, float(item['time_fraction']) if lo != hi else 0., bone, float(item['bone_fraction'])))
                return len(witnesses) > previous
            if path_before is not None:
                add_witnesses(path_before)
            rows = [SHOULDERS[side], ELBOWS[side], WRISTS[side]] + list(range(ROTVEC_BASE[side], ROTVEC_BASE[side] + 15))
            raw = torch.zeros(len(frames), len(rows), 3, device=body.device, requires_grad=True)
            cap = rv.new_tensor(np.deg2rad([o['max_arm_deg']] * 2 + [o['max_turn_deg']] + [o['max_finger_deg']] * 15))[None, :, None]
            points = geometry.surface()
            points = points[np.linalg.norm(points[:, None] - j0[:, 0].detach().cpu().numpy()[None], axis=-1).min(1) < .25 * s]
            points = body.tensor(points)[None].expand(len(frames), -1, -1)

            def proposal():
                change = cap * torch.tanh(raw)
                pose = rv.clone()
                pose[:, rows] = pose[:, rows] + change
                vertices, joints = body(root, pose, trans, tid, final['size'])
                v, j = state(vertices, joints, frames)
                return pose, vertices, joints, v, j, change

            def objective():
                pose, _, _, v, j, delta = proposal()
                d = distance(geometry, bone_points(j).flatten(1, 2), s) / s * 1000
                bone = torch.relu(-d - o['bone_mm']).square().reshape(len(frames), len(CHAINS), -1).amax(-1).sum(-1)
                skin = -distance(geometry, v, s).amin(1) / s * 1000
                flesh = hand.inside(points, j, s).amax(1) / s * 1000 if points.shape[1] else skin * 0
                flesh_limit = v.new_tensor(np.minimum(np.nan_to_num(before['flesh']) + o['contact_slack_mm'], o['flesh_mm']))
                collision = bone + torch.relu(flesh - flesh_limit).square()
                continuous = v.sum() * 0
                if witnesses:
                    edge, time, bones, fraction = map(np.asarray, zip(*sorted(witnesses)))
                    all_pose = body.tensor(result['rotvec']).clone()
                    all_pose[tid] = pose
                    swept = playback.at_torch(edge.astype(int), time, all_pose)
                    pairs = [(x, y) for chain in CHAINS for x, y in zip(chain[:-1], chain[1:])]
                    p, q = np.asarray(pairs)[bones.astype(int)].T
                    batch = torch.arange(len(edge), device=body.device)
                    points_at = swept[batch, p] + v.new_tensor(fraction)[:, None] * (swept[batch, q] - swept[batch, p])
                    continuous = torch.relu(-distance(geometry, points_at, s) / s * 1000 - o['bone_mm']).square().sum()
                _, detail = plan.evaluate(v, active, s)
                contact = v.sum((1, 2)) * 0
                for k, c in enumerate(plan.contacts):
                    if c.get('mode') == 'free':
                        continue
                    d = detail[c['id']]
                    field = 'oppose' if 'relation' in c else 'gap'
                    value = d['oppose' if field == 'oppose' else 'gap_mm']
                    threshold = TOLERANCES['opposition_energy'] if field == 'oppose' else CONTACT.gap_mm
                    if audit_contacts:
                        floor = threshold - (1e-4 if field == 'oppose' else o['contact_slack_mm'])
                        limit = v.new_tensor(np.where(before[field][k] > threshold, before[field][k], floor))
                    else:
                        limit = v.new_tensor(before[field][k]) + (1e-6 if field == 'oppose' else o['contact_slack_mm'])
                    contact = contact + torch.relu(value - limit).square() * v.new_tensor(active[:, k]) * (1000 if field == 'oppose' else 100)
                    if c.get('mode') == 'attach':
                        limit = v.new_tensor(before['attach'][k]) + o['contact_slack_mm']
                        contact = contact + 100 * torch.relu(d['slip_mm'] - limit).square() * v.new_tensor(active[:, k])
                contact = contact + 100 * torch.relu(skin - v.new_tensor(before['skin'] + o['contact_slack_mm'])).square()
                components = hand.components(rv[:, ROTVEC_BASE[side]:ROTVEC_BASE[side] + 15] + delta[:, 3:])
                original = hand.components(rv[:, ROTVEC_BASE[side]:ROTVEC_BASE[side] + 15])
                excess = lambda x: torch.relu(hand.limits[..., 0] - x) + torch.relu(x - hand.limits[..., 1])
                limits = torch.relu(excess(components) - excess(original)).square().sum((1, 2)) * 1e4
                # Corrections ease to zero at both ends, leaving the surrounding motion fixed.
                padded = torch.nn.functional.pad(delta, (0, 0, 0, 0, 2, 2))
                accel = padded[2:] - 2 * padded[1:-1] + padded[:-2]
                prior = (delta / np.deg2rad(5.)).square().mean() + (accel / np.deg2rad(2.)).square().mean()
                prior = prior + ((j[:, 0] - j0[:, 0]) / s / .005).square().mean()
                return (collision + contact + limits).mean() + continuous + .01 * prior

            optimizer = torch.optim.LBFGS([raw], lr=o['lr'], max_iter=o['iterations'], line_search_fn='strong_wolfe',
                                         tolerance_grad=1e-5, tolerance_change=1e-8)
            trace = []

            def closure():
                optimizer.zero_grad()
                loss = objective()
                loss.backward()
                trace.append(float(loss.detach()))
                return loss

            path_after = None
            for attempt in range(4 if audit_contacts else 1):
                optimizer.step(closure)
                with torch.no_grad():
                    pose, vertices, joints, v, j, delta = proposal()
                if not audit_contacts:
                    break
                candidate = dict(result, rotvec=result['rotvec'].copy())
                candidate['rotvec'][frames] = pose.cpu().numpy()
                # the candidate differs from `result` on a..b only: those frames' edges are certified again, the rest of
                # the clip's path is `current`'s (hand_path.changed_path): the whole clip's certification of the candidate
                path_after = changed_path(current, from_result(clip, body, candidate, side), geometry, s, clip.valid, a, b)
                if not add_witnesses(path_after):
                    break
                optimizer.state.clear()
            after = _stats(hand, geometry, plan, v, j, active, s)
            reasons = []
            if path_after is not None:
                if np.any(path_after['status'][frames] != 'pass'):
                    reasons.append('playback_path')
                neighbours = np.arange(max(0, a - 1), min(clip.n, b + 2))
                if np.any((path_after['status'][neighbours] == 'fail') & (path_before['status'][neighbours] != 'fail')):
                    reasons.append('new_playback_crossing')
            for field in ('gap', 'attach', 'oppose'):
                slack = 1e-5 if field == 'oppose' else 2 * o['contact_slack_mm']
                if audit_contacts:
                    slack = 1e-5 if field == 'oppose' else 1e-4
                for k in before[field]:
                    threshold = TOLERANCES['opposition_energy'] if field == 'oppose' else CONTACT.gap_mm
                    limit = before[field][k] + slack
                    if audit_contacts:
                        limit = np.where(before[field][k] <= threshold, threshold, limit)
                    if np.any(active[:, k] & (after[field][k] > limit)):
                        reasons.append(field)
            if np.any(after['crossing_digits'] & ~before['crossing_digits']):
                reasons.append('new_crossing')
            if np.any(after['skin'] > before['skin'] + 2 * o['contact_slack_mm']):
                reasons.append('skin')
            if np.any(np.nan_to_num(after['flesh']) > np.nan_to_num(before['flesh']) + 2 * o['contact_slack_mm']):
                reasons.append('flesh')
            # Both hands and the scene support the same object; do not trade a
            # collision for a grip that can no longer balance its weight.
            from .handtrack import holding
            from .stability import evaluate as stability
            selected = np.zeros(clip.n, bool)
            selected[frames] = True
            held = {sd: holding(targets[sd]) & clip.valid & selected for sd in HANDS}
            candidate_vertices = result['vertices'].copy()
            candidate_vertices[frames] = vertices.cpu().numpy()
            support_before = stability(clip, body, geometry, dict(vertices_camera=result['vertices']), held, s)
            support_after = stability(clip, body, geometry, dict(vertices_camera=candidate_vertices), held, s)
            sup_before = np.asarray(support_before['support_residual'], float)
            sup_after = np.asarray(support_after['support_residual'], float)
            if np.any(np.isfinite(sup_after) & (sup_after > np.maximum(np.nan_to_num(sup_before), TOLERANCES['support']) + 1e-5)):
                reasons.append('support')
            wrist_before = hand.wrist_excess(rv[:, WRISTS[side]])
            wrist_after = hand.wrist_excess(pose[:, WRISTS[side]])
            if torch.any(wrist_after > torch.maximum(wrist_before, wrist_before.new_tensor(np.deg2rad(TOLERANCES['wrist_range_deg'])))):
                reasons.append('wrist_range')
            old_components = hand.components(rv[:, ROTVEC_BASE[side]:ROTVEC_BASE[side] + 15])
            new_components = hand.components(pose[:, ROTVEC_BASE[side]:ROTVEC_BASE[side] + 15])
            excess = lambda x: torch.relu(hand.limits[..., 0] - x) + torch.relu(x - hand.limits[..., 1])
            from .body import FINGER_ORDER
            slack = rv.new_tensor(np.deg2rad([TOLERANCES['thumb_limit_deg' if d == 'thumb' else 'finger_limit_deg']
                                             for d in FINGER_ORDER for _ in range(3)]))[None, :, None]
            if torch.any(excess(new_components) > torch.maximum(excess(old_components), slack) + 1e-5):
                reasons.append('finger_range')
            old_bad = np.sum(before['crossing']) + np.maximum(np.nan_to_num(before['flesh']) - TOLERANCES['swallow_mm'], 0).sum()
            new_bad = np.sum(after['crossing']) + np.maximum(np.nan_to_num(after['flesh']) - TOLERANCES['swallow_mm'], 0).sum()
            if path_after is not None:
                old_bad += np.sum(path_before['status'][frames] == 'fail')
                new_bad += np.sum(path_after['status'][frames] != 'pass')
            accepted = bool(not reasons and new_bad < old_bad)
            if accepted:
                result['rotvec'][frames] = pose.cpu().numpy()
                result['vertices'][frames] = vertices.cpu().numpy()
                result['joints'][frames] = joints.cpu().numpy()
                if path_after is not None:
                    current = path_after
            reports.append(dict(side=side, frames=[int(a), int(b)], accepted=accepted, rejected_by=sorted(set(reasons)),
                                before=_report_stats(before), after=_report_stats(after), objective=trace,
                                support_before=_numbers(support_before['support_residual'][frames]),
                                support_after=_numbers(support_after['support_residual'][frames]),
                                max_change_deg=float(torch.rad2deg(delta.norm(dim=-1)).max())))
            if path_after is not None:
                reports[-1].update(path_before=dict(path_before, status=path_before['status'].tolist()),
                                   path_after=dict(path_after, status=path_after['status'].tolist()), witnesses=sorted(witnesses))
            log(f'separation {side} {a}..{b}: crossing {int(before["crossing"].sum())} -> {int(after["crossing"].sum())}, '
                f'flesh {np.nanmax(before["flesh"]):.2f} -> {np.nanmax(after["flesh"]):.2f} mm, accepted {accepted} {sorted(set(reasons))}')
    if repair_wrist:
        from .wrist_repair import repair as wrist_repair
        result, wrist_reports = wrist_repair(clip, body, geometry, result, targets, margin=o['margin'], log=log)
        reports.extend(wrist_reports)
    if repair_skin_wrist:
        from .wrist_repair import repair_skin
        result, skin_reports = repair_skin(clip, body, geometry, result, targets, log=log)
        reports.extend(skin_reports)
    return result, reports
