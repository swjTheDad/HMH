"""Reattach reviewed contacts on the receiving SMPL-X hand, preserving its shape.

The existing proposal is left bitwise unchanged when feasible. Otherwise a rigid
fit is tried before bounded finger corrections. Only a freshly verified result
can replace it; failed proposals remain diagnostics, never solved grips.
"""
import numpy as np
import torch
from scipy.optimize import minimize
from pytorch3d.transforms import axis_angle_to_matrix, matrix_to_axis_angle

from .audit import TOLERANCES
from .body import DIGITS, digit_joint
from .hand_feasibility import PartContactPlan, verify
from .hands import PALM_POINTS, openpose_of_skin
from .handtrack import CONTACT
from .separation import DEFAULTS as SEPARATION, bone_points, distance

OPENPOSE = openpose_of_skin()


def wrist_measure(hand, rotation, forearm):
    if forearm is None or not bool(torch.isfinite(forearm).all()) or float(forearm.norm()) <= 1e-9:
        return None
    with torch.no_grad():
        value = hand.wrist_bend_excess(rotation[None], forearm[None]).rad2deg().cpu().numpy()
        direction = rotation.T @ forearm
        components = hand.wrist_axes @ direction
        if float(components[:2].norm()) < 1e-6 and float(components[2]) < 0:
            value[:] = 180.
    return dict(value=value, limit=TOLERANCES['wrist_range_deg'])


def convert(key, proposal, fallback=None):
    hand, geo, s, device = key.hand, key.geo, key.s, key.device
    with torch.no_grad():
        dv = key.field(key.posed()[0])
        required = [g for g in key.touch_set() if g in key.named or
                    float(dv[key.mano.parts[g]].abs().min()) / s * 1000 <= TOLERANCES['contact_mm']]
    places = {}
    for edit in key.edits:
        if edit.get('op') == 'relate':
            for part, region in edit.get('parts', {}).items():
                for name in (DIGITS[1:] if part == 'fingers' else [part]):
                    if region != 'free':
                        places[name] = region
    plan = PartContactPlan(hand, geo, required, getattr(key, 'regions', None), places)
    active = np.ones((1, len(required)), bool)

    def check(state):
        rows, rotation, position = [key.f32(x).detach() for x in state[:3]]
        with torch.no_grad():
            v, j = hand.place(rows[None], rotation[None], position[None], s)
            cam = j[0, OPENPOSE] @ key.P[:3, :3].T + key.P[:3, 3]
            uv = cam @ key.K.T
            error = float((uv[:, :2] / uv[:, 2:] - key.uv).norm(dim=-1).median())
        image = dict(value=[error], limit=key.tol * TOLERANCES['key_error'],
                     observed=[bool(key.mask.any()) and bool(torch.isfinite(cam).all()) and bool((cam[:, 2] > 0).all())])
        result = verify(hand, geo, plan, v, j, active, s, frame_ids=[key.key['frame']],
                        wrist=wrist_measure(hand, rotation, key.forearm), image=image)
        return result['assessment']

    def recorded(label, state, assessment, **extra):
        return dict(candidate=label, state={name: key.f32(value).detach().cpu().tolist()
                                           for name, value in zip(('rows', 'rotation', 'position'), state[:3])},
                    **extra, **assessment)

    assessments = [recorded('existing', proposal, check(proposal))]
    selected = proposal
    chosen = 'existing'
    if assessments[0]['verdict'] == 'fail':
        rows = matrix_to_axis_angle(key.q[1:] @ axis_angle_to_matrix(key.delta))
        if not key.right:
            rows = rows * key.f32([1., -1., -1.])
        rotation = key.hand_turn().detach()
        position = key.posed()[1][0].detach()
        with torch.no_grad():
            _, original = hand.place(rows[None], rotation[None], position[None], s)
            target = key.posed()[1]
            source = original[0, OPENPOSE][PALM_POINTS]
            dest = target[OPENPOSE][PALM_POINTS]
            ca, cb = source.mean(0), dest.mean(0)
            u, _, vt = torch.linalg.svd((source - ca).T @ (dest - cb))
            diagonal = torch.eye(3, device=device)
            diagonal[-1, -1] = torch.det(vt.T @ u.T)
            spin = vt.T @ diagonal @ u.T
            rotation = spin @ rotation
            position = (position - ca) @ spin.T + cb
        aligned = (rows.detach(), rotation.detach(), position.detach())
        aligned_check = check(aligned)
        assessments.append(recorded('palm_alignment', aligned, aligned_check))
        def violation(assessment):
            severity = 0.
            for entry in assessment['checks'].values():
                for conflict in entry['conflicts']:
                    value = conflict.get('value', conflict.get('depth_mm', 0.))
                    threshold = conflict.get('threshold', conflict.get('limit', 1.))
                    if value is not None:
                        severity += max(0., value - threshold) / max(threshold, 1.)
            return severity
        # Contact-preserving projection starts from the less violated geometric
        # proposal, including the previous conversion; no image-specific seed.
        base = aligned if violation(aligned_check) < violation(assessments[0]) else tuple(x.detach() for x in proposal[:3])
        near = geo.surface()
        near = near[np.linalg.norm(near - position.cpu().numpy(), axis=-1) < .25 * s]
        points = key.f32(near)[None]
        initial = None
        witnesses = set()

        def add_witnesses(assessment):
            previous = len(witnesses)
            for failure in assessment['checks']['bone_path']['conflicts']:
                if 'bone_fraction' not in failure:
                    continue
                d, k = failure['part'], failure['bone']
                chain = [0] + [1 + digit_joint(d, i) for i in range(3)] + [16 + DIGITS.index(d)]
                witnesses.add((chain[k], chain[k + 1], failure['bone_fraction']))
            return len(witnesses) > previous

        add_witnesses(assessments[0])
        add_witnesses(aligned_check)
        for fingers in (False, True):
            count = 51 if fingers else 6
            cap = np.r_[np.full(3, np.deg2rad(key.o['still_deg'])), np.full(3, key.o['still_cm'] / 100 * s),
                        np.full(45, np.deg2rad(key.o['finger_deg']))][:count]
            start = np.zeros(count) if initial is None else np.r_[initial, np.zeros(count - len(initial))]
            cache = {}

            def values(x):
                if cache.get('x') is not None and np.array_equal(cache['x'], x):
                    return cache['values']
                normalized = torch.tensor(x, device=device, dtype=torch.float32, requires_grad=True)
                z = normalized * normalized.new_tensor(cap)
                delta = z[6:].reshape(15, 3) if fingers else torch.zeros_like(base[0])
                q = matrix_to_axis_angle(axis_angle_to_matrix(base[0]) @ axis_angle_to_matrix(delta))
                R = axis_angle_to_matrix(z[:3]) @ base[1]
                p = base[2] + z[3:6]
                v, j = hand.place(q[None], R[None], p[None], s)
                d = distance(geo, v[0], s) / s * 1000
                constraints = [(d.min() + TOLERANCES['penetration_mm'] - .001).reshape(1)]
                for name in required:
                    if name in plan.surfaces:
                        y, _ = plan.surfaces[name].nearest(v[:, plan.ids[name]].detach())
                        gap = (v[:, plan.ids[name]] - y).norm(dim=-1).min() / s * 1000
                    else:
                        gap = d[plan.ids[name]].abs().min()
                    constraints.append((CONTACT.gap_mm - .001 - gap).reshape(1))
                bones = bone_points(j).reshape(-1, 3)
                bd = distance(geo, bones, s).reshape(len(DIGITS), -1) / s * 1000
                constraints.append(bd.min(-1).values + SEPARATION['bone_mm'])
                if witnesses:
                    extra = torch.stack([j[0, a] + u * (j[0, b] - j[0, a]) for a, b, u in sorted(witnesses)])
                    constraints.append(distance(geo, extra, s) / s * 1000 + SEPARATION['bone_mm'])
                if len(near):
                    constraints.append((TOLERANCES['swallow_mm'] - .001 - hand.inside(points, j, s).max() / s * 1000).reshape(1))
                cam = j[0, OPENPOSE] @ key.P[:3, :3].T + key.P[:3, 3]
                uv = cam @ key.K.T
                err = (uv[:, :2] / uv[:, 2:] - key.uv).norm(dim=-1).median()
                constraints.append((key.tol * TOLERANCES['key_error'] - err).reshape(1))
                if key.forearm is not None:
                    constraints.append((TOLERANCES['wrist_range_deg'] -
                                        hand.wrist_bend_excess(R[None], key.forearm[None]).rad2deg().max()).reshape(1))
                c = torch.cat(constraints)
                # Fingers are expensive, and cannot move in the rigid first attempt.
                cost = normalized.square().sum()
                jac = torch.stack([torch.autograd.grad(v, normalized, retain_graph=True)[0] for v in c])
                gradient = torch.autograd.grad(cost, normalized)[0]
                answer = (float(cost.detach()), gradient.cpu().numpy().astype(float),
                          c.detach().cpu().numpy().astype(float), jac.cpu().numpy().astype(float))
                cache.update(x=np.array(x), values=answer)
                return answer

            for attempt in range(max(1, key.o['rounds'])):
                result = minimize(lambda x: values(x)[:2], start, method='SLSQP', jac=True,
                                  bounds=[(-1., 1.)] * count, constraints=[dict(type='ineq', fun=lambda x: values(x)[2],
                                                                                jac=lambda x: values(x)[3])],
                                  options=dict(maxiter=120, ftol=1e-7))
                initial = result.x
                with torch.no_grad():
                    z = key.f32(result.x * cap)
                    delta = z[6:].reshape(15, 3) if fingers else torch.zeros_like(base[0])
                    q = matrix_to_axis_angle(axis_angle_to_matrix(base[0]) @ axis_angle_to_matrix(delta))
                    R = axis_angle_to_matrix(z[:3]) @ base[1]
                    p = base[2] + z[3:6]
                candidate = (q.detach(), R.detach(), p.detach())
                assessment = check(candidate)
                label = ('bounded_fingers' if fingers else 'rigid') + (f':{attempt + 1}' if attempt else '')
                assessments.append(recorded(label, candidate, assessment, optimizer_success=bool(result.success),
                                            optimizer_message=str(result.message)))
                if assessment['verdict'] != 'fail' or not add_witnesses(assessment):
                    break
                start = result.x
                cache.clear()
            if assessment['verdict'] != 'fail':
                selected, chosen = candidate, label
                break
        if assessments[-1]['verdict'] != 'pass' and fallback is not None:
            assessment = check(fallback)
            assessments.append(recorded('fallback', fallback, assessment))
            if assessment['verdict'] == 'pass':
                selected, chosen = fallback, 'fallback'
    current = next(x for x in reversed(assessments) if x['candidate'] == chosen)
    rows, R, p = [key.f32(x).detach() for x in selected[:3]]
    with torch.no_grad():
        v, j = hand.place(rows[None], R[None], p[None], s)
        masks = {g: torch.as_tensor(hand.segment == 0 if g == 'palm' else
                                   np.isin(hand.segment, [1 + digit_joint(g, k) for k in range(3)]),
                                   device=device) for g in (*DIGITS, 'palm')}
        from .touchup import kept_contact
        metrics = kept_contact(key.contact(v[0], j[0], masks), required)
        source_rows = matrix_to_axis_angle(key.q[1:] @ axis_angle_to_matrix(key.delta))
        if not key.right:
            source_rows = source_rows * key.f32([1., -1., -1.])
        changes = dict(wrist_shift_mm=float((p - key.posed()[1][0]).norm()) / s * 1000,
                       wrist_turn_deg=float(torch.acos(((torch.trace(R @ key.hand_turn().T) - 1) / 2).clamp(-1, 1)).rad2deg()),
                       finger_change_deg=matrix_to_axis_angle(axis_angle_to_matrix(rows) @
                           axis_angle_to_matrix(source_rows).transpose(-1, -2)).norm(dim=-1).rad2deg().cpu().tolist())
    metrics.update(turned_deg=proposal[3]['turned_deg'], moved_mm=proposal[3]['moved_mm'],
                   feasibility=current, conversion=dict(selected=chosen, changes=changes, candidates=assessments))
    if current['verdict'] != 'pass':
        metrics['verdict'] = dict(metrics['verdict'], call='fix',
                                  why=metrics['verdict']['why'] + ['SMPL-X feasibility ' + current['verdict']])
    return rows, R, p, metrics
