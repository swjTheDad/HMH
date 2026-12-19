"""Framewise hand feasibility using the contact plan and the audit's geometry ruler.

Inputs are hand vertices and 21 joints in the object frame, in scene units. The
ContactPlan and its activity are the compiled requirements of the agent's lines
(HandTrack metadata preserves them, including attach anchors). Use the same mesh,
anatomy, scale and requirements when comparing a track with final body skin.

No temporal joining or minimum duration is applied. The original measure/classify
API reports geometry. The verify/assess API also requires explicit opposition,
wrist-range, image and bone-path evidence before accepting a hand.

The verdict has three tiers (tiers):
  fail          some frame fails a check: the frames and what failed are listed
  pass          no frame fails and every check was measured somewhere; `coverage` says on what share of the valid
                frames each check, and each part of the image evidence, was measured. A frame where the hand is hidden
                is not a failure and not a reason to solve the hand again: time carries it from the frames that show it
  insufficient  no frame fails, but a check was measured nowhere (named in `unmeasured`), or a held frame has no
                declared contact: nothing can be said, which is neither a pass nor a failure
`solved` is the middle tier. Per frame the statuses stay pass / fail / unknown.
"""
import numpy as np
import torch

from .audit import TOLERANCES, inside_one
from .body import DIGITS, FINGER_ORDER
from .handtrack import CONTACT


class PartContactPlan:
    """A reviewed workbench's whole-part point contacts, with optional regions.

    This preserves the workbench's contact meaning. HandTrack patch plans keep
    their richer pad/side/back and spread declarations instead.
    """
    def __init__(self, hand, geometry, parts, regions=None, places=None):
        from .body import digit_joint
        from .handtrack import RegionSurface
        self.geometry = geometry
        self.contacts = [dict(id=g, part=g, region=(places or {}).get(g, '*'), mode='surface') for g in parts]
        if regions is None and any(c['region'] != '*' for c in self.contacts):
            raise ValueError('named contact regions need the matching region geometry')
        self.ids = {g: np.flatnonzero(hand.segment == 0) if g == 'palm' else
                    np.flatnonzero(np.isin(hand.segment, [1 + digit_joint(g, k) for k in range(3)])) for g in parts}
        self.surfaces = {c['id']: RegionSurface(regions, c['region']) for c in self.contacts
                         if c['region'] != '*' and regions is not None}

    def evaluate(self, vertices, active, scale_s):
        details = {}
        for c in self.contacts:
            points = vertices[:, self.ids[c['id']]]
            if c['id'] in self.surfaces:
                near, _ = self.surfaces[c['id']].nearest(points.detach())
                near = points.new_tensor(near) if not torch.is_tensor(near) else near.to(points)
                distance = (points - near).norm(dim=-1)
            else:
                signed = self.geometry.distance(_numpy(points)).reshape(points.shape[:2])
                distance = points.new_tensor(signed).abs()
                normal = self.geometry.normal(_numpy(points)).reshape(points.shape)
                near = points.detach() - points.new_tensor(signed)[..., None] * points.new_tensor(normal)
            best = distance.argmin(1)
            chosen = torch.arange(len(points), device=points.device)
            details[c['id']] = dict(gap_mm=distance[chosen, best] / scale_s * 1000,
                                    points=points[chosen, best][:, None], contact=near[chosen, best])
        return vertices.sum((1, 2)) * 0, details


def _numpy(value):
    return value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)


def limits():
    return dict(gap_mm=CONTACT.gap_mm, attach_mm=CONTACT.gap_mm,
                skin_mm=TOLERANCES['penetration_mm'], flesh_mm=TOLERANCES['swallow_mm'],
                crossing=0., wrist_mm=10 * TOLERANCES['grip_cm'])


def measure(hand, geometry, plan, vertices, joints, active, scale_s, *, frame_ids=None,
            valid=None, wrist_rotation=None, target_position=None, target_rotation=None):
    """Raw residuals, applicability and locations, without acceptance decisions.

    ``vertices`` follows HandAnatomy.vertices; ``joints`` is wrist, 15 joints in
    SMPL-X finger order, then five tips in DIGITS order, just as audit.inside_one.
    ``plan`` is handtrack.ContactPlan. ``active`` has one column per plan contact.
    Arrays or tensors are accepted; tensors are detached for this read-only audit.
    Invalid states are not evaluated and remain missing, never silently passing.
    """
    V, J = _numpy(vertices), _numpy(joints)
    n, k = len(V), len(plan.contacts)
    active = _numpy(active).astype(bool, copy=False)
    valid = np.ones(n, bool) if valid is None else _numpy(valid).astype(bool, copy=False)
    ids = np.arange(n) if frame_ids is None else _numpy(frame_ids)
    if (V.shape != (n, len(hand.vertices), 3) or J.shape != (n, 21, 3)
            or active.shape != (n, k) or valid.shape != (n,) or ids.shape != (n,)):
        raise ValueError('hand state, frame ids and contact activity have incompatible shapes')
    if not np.isfinite(scale_s) or scale_s <= 0:
        raise ValueError('scale_s must be positive and finite')
    usable = valid & np.isfinite(V).all((1, 2)) & np.isfinite(J).all((1, 2))
    m = dict(frames=ids, valid=usable, contacts=plan.contacts, active=active,
             gap_mm=np.full((n, k), np.nan), attach_mm=np.full((n, k), np.nan),
             oppose=np.full((n, k), np.nan), contact_point=np.full((n, k, 3), np.nan),
             contact_target=np.full((n, k, 3), np.nan),
             skin_mm=np.full(n, np.nan), skin_vertex=np.full(n, -1, int),
             skin_point=np.full((n, 3), np.nan), skin_part=np.full(n, '', dtype='U32'),
             flesh_mm=np.full(n, np.nan), flesh_applicable=np.ones(n, bool),
             flesh_point=np.full((n, 3), np.nan), crossing=np.full(n, np.nan),
             crossing_digits=np.zeros((n, len(DIGITS)), bool), crossing_points=np.full((n, len(DIGITS), 3), np.nan),
             wrist_mm=np.full(n, np.nan), wrist_deg=np.full(n, np.nan),
             wrist_applicable=np.full(n, target_position is not None, bool))
    take = np.flatnonzero(usable)
    if len(take):
        with torch.no_grad():
            _, detail = plan.evaluate(torch.as_tensor(V[take], dtype=torch.float32, device=hand.device), active[take], scale_s)
        for cidx, c in enumerate(plan.contacts):
            if c.get('mode') == 'free':
                continue
            on = active[take, cidx]
            f = take[on]
            d = detail[c['id']]
            if 'relation' in c:
                m['oppose'][f, cidx] = d['oppose'].cpu().numpy()[on]
                continue
            m['gap_mm'][f, cidx] = d['gap_mm'].cpu().numpy()[on]
            # These are location cues, not another contact statistic.
            m['contact_point'][f, cidx] = d['points'].mean(1).cpu().numpy()[on]
            m['contact_target'][f, cidx] = d['contact'].cpu().numpy()[on]
            if c['mode'] == 'attach':
                m['attach_mm'][f, cidx] = d['slip_mm'].cpu().numpy()[on]
        distance = geometry.distance(V[take].reshape(-1, 3)).reshape(len(take), -1)
        vertex = distance.argmin(1)
        m['skin_mm'][take] = np.maximum(-distance[np.arange(len(take)), vertex], 0) / scale_s * 1000
        m['skin_vertex'][take] = vertex
        m['skin_point'][take] = V[take, vertex]
        for f, vi in zip(take, vertex):
            segment = int(hand.segment[vi])
            m['skin_part'][f] = ('palm' if segment == 0 else
                                f'{FINGER_ORDER[(segment - 1) // 3]}.{(segment - 1) % 3}')
        for f in take:
            depth, crossing, location = inside_one(hand, J[f], geometry, scale_s, details=True)
            m['flesh_mm'][f], m['crossing'][f] = depth, crossing
            for key, value in location.items():
                m[key][f] = value
    if target_position is not None:
        target = _numpy(target_position)
        if target.shape != (n, 3):
            raise ValueError('target_position must have shape [frames, 3]')
        m['wrist_mm'][take] = np.linalg.norm(J[take, 0] - target[take], axis=-1) / scale_s * 1000
    if target_rotation is not None:
        if wrist_rotation is None:
            raise ValueError('wrist and target rotations must both have shape [frames, 3, 3]')
        target_rotation, wrist_rotation = _numpy(target_rotation), _numpy(wrist_rotation)
        if target_rotation.shape != (n, 3, 3) or wrist_rotation.shape != (n, 3, 3):
            raise ValueError('wrist and target rotations must both have shape [frames, 3, 3]')
        cosine = (np.einsum('nij,nij->n', wrist_rotation[take], target_rotation[take]) - 1) / 2
        m['wrist_deg'][take] = np.rad2deg(np.arccos(np.clip(cosine, -1, 1)))
    return m


def classify(measured, *, uncertainty=None):
    """Return strict audit masks, three-way status, and located conflicts per frame.

    Optional ``uncertainty`` maps metric names to nonnegative absolute error bounds
    in their metric units (scalar or broadcastable arrays). An interval straddling
    a threshold is uncertain. No noise margin is invented: the default bound is
    zero, so equality alone is a numeric boundary. Missing required measurements
    are uncertain. A certain failure takes precedence over other uncertainty.
    Strict ``raw_fail`` always uses the unmodified audit thresholds, regardless of
    error bounds. This separates audit replication from a cautious delivery gate.
    """
    m = measured
    n, k = np.shape(m['active'])
    valid = np.asarray(m['valid'], bool)
    required = np.array([c.get('mode') in ('surface', 'attach') for c in m['contacts']], bool)
    attached = np.array([c.get('mode') == 'attach' for c in m['contacts']], bool)
    applicable = dict(gap_mm=m['active'] & required[None], attach_mm=m['active'] & attached[None],
                      skin_mm=np.ones(n, bool), flesh_mm=m['flesh_applicable'], crossing=np.ones(n, bool),
                      wrist_mm=m['wrist_applicable'])
    uncertainty = uncertainty or {}
    if set(uncertainty) - set(limits()):
        raise ValueError('unknown uncertainty metric')
    masks, uncertain, certain = {}, {}, {}
    for key, threshold in limits().items():
        x = np.asarray(m[key])
        on = np.asarray(applicable[key], bool) & valid.reshape((n,) + (1,) * (x.ndim - 1))
        error = np.broadcast_to(np.asarray(uncertainty.get(key, 0.), float), x.shape)
        if not np.isfinite(error).all() or (error < 0).any():
            raise ValueError('uncertainty bounds must be finite and nonnegative')
        finite = np.isfinite(x)
        masks[key] = on & finite & (x > threshold)
        certain[key] = on & finite & (x - error > threshold)
        # Zero crossing count is a categorical pass, not a threshold boundary.
        boundary = (x - error <= threshold) & (x + error >= threshold)
        if key == 'crossing':
            boundary &= (error > 0)
        uncertain[key] = on & (~finite | boundary)
    reduce = lambda x: x.any(1) if x.ndim == 2 else x
    raw_fail = np.logical_or.reduce([reduce(x) for x in masks.values()])
    failure = np.logical_or.reduce([reduce(x) for x in certain.values()])
    unknown = ~valid | np.logical_or.reduce([reduce(x) for x in uncertain.values()])
    status = np.where(failure, 'fail', np.where(unknown, 'uncertain', 'pass'))
    conflicts = [[] for _ in range(n)]
    for f in range(n):
        if not valid[f]:
            conflicts[f].append(dict(check='state', status='uncertain', reason='invalid or missing hand state'))
            continue
        for key, threshold in limits().items():
            flags = np.atleast_1d(masks[key][f] | uncertain[key][f])
            for cidx in np.flatnonzero(flags):
                value = np.atleast_1d(m[key][f])[cidx]
                item = dict(check=key, value=float(value) if np.isfinite(value) else None, threshold=threshold,
                            status='fail' if np.atleast_1d(certain[key][f])[cidx] else 'uncertain')
                if key in ('gap_mm', 'attach_mm'):
                    item.update(contact=m['contacts'][cidx], point=m['contact_point'][f, cidx].tolist(),
                                target=m['contact_target'][f, cidx].tolist())
                elif key == 'skin_mm':
                    item.update(part=str(m['skin_part'][f]), vertex=int(m['skin_vertex'][f]), point=m['skin_point'][f].tolist())
                elif key == 'flesh_mm':
                    item['point'] = m['flesh_point'][f].tolist()
                elif key == 'crossing':
                    item['digits'] = [d for d, on in zip(DIGITS, m['crossing_digits'][f]) if on]
                    item['points'] = m['crossing_points'][f, m['crossing_digits'][f]].tolist()
                conflicts[f].append(item)
    return dict(status=status, raw_fail=raw_fail, masks=masks, uncertain=uncertain, conflicts=conflicts)


def evaluate(*args, uncertainty=None, **kwargs):
    """Measure a hand state against compiled line requirements, then classify it."""
    measured = measure(*args, **kwargs)
    return dict(measurements=measured, **classify(measured, uncertainty=uncertainty))


def assess(measured, *, wrist=None, image=None, path=None, support=None, fallback=None):
    """One strict acceptance contract for conversions, sequence and body fits.

    ``wrist`` and ``image`` are {value, limit, observed} in degrees and pixels,
    with [frames] or [frames,parts] arrays. Missing/occluded evidence abstains;
    it never vetoes a known geometric failure or becomes a measured pass.
    ``path`` is hand_path.bone_path's report. No duration filter or implicit
    opposition is applied. A fallback is usable only after this same assessment.
    ``support`` optionally supplies the object's shared wrench residual, with an
    explicit applicability mask. It does not require each hand to hold alone.
    """
    m = measured
    frame_ids = np.asarray(m['frames'])
    n = len(frame_ids)
    raw = classify(m)
    checks = {}

    def add(name, status, conflicts=()):
        status = np.asarray(status)
        checks[name] = dict(status=status.tolist(),
                            failed_frames=frame_ids[status == 'fail'].astype(int).tolist(),
                            unknown_frames=frame_ids[status == 'unknown'].astype(int).tolist(),
                            conflicts=list(conflicts))

    def numbers(value):
        value = np.asarray(value, float)
        return np.where(np.isfinite(value), value, None).tolist()

    geometric = np.where(raw['status'] == 'uncertain', 'unknown', raw['status'])
    add('geometry', geometric, [dict(frame=int(frame_ids[i]), **c)
                              for i, row in enumerate(raw['conflicts']) for c in row])
    checks['geometry'].update(limits=limits(), contacts=m['contacts'], active=np.asarray(m['active']).tolist(),
                              values={name: numbers(m[name]) for name in limits()})
    # Only explicitly declared opposition relations are requirements.
    relation = np.array([c.get('relation') == 'oppose' for c in m['contacts']], bool)
    on = m['active'] & relation[None]
    # The plan reports squared opposition energy; kappa is the normal margin
    # inside that energy, not its acceptance threshold.
    opposition_limit = TOLERANCES['opposition_energy']
    bad = on & np.isfinite(m['oppose']) & (m['oppose'] > opposition_limit)
    unknown = on & ~np.isfinite(m['oppose'])
    add('opposition', np.where(bad.any(1), 'fail', np.where(unknown.any(1), 'unknown', 'pass')),
        [dict(frame=int(frame_ids[f]), contact=m['contacts'][c], value=float(m['oppose'][f, c]), limit=opposition_limit)
         for f, c in zip(*np.nonzero(bad))])
    by_id = {c['id']: c for c in m['contacts']}
    pairs = []
    for i in np.flatnonzero(relation):
        c = m['contacts'][i]
        pair = [dict(id=c[side], **{k: by_id.get(c[side], {}).get(k) for k in ('part', 'region')}) for side in ('a', 'b')]
        active = on[:, i] & np.asarray(m['valid'], bool)
        pairs.append(dict(id=c['id'], patches=pair, active=int(active.sum()),
                          passed=int((active & ~bad[:, i] & ~unknown[:, i]).sum()),
                          failed_frames=frame_ids[active & bad[:, i]].astype(int).tolist(),
                          unknown_frames=frame_ids[active & unknown[:, i]].astype(int).tolist()))
    checks['opposition'].update(value=numbers(m['oppose']), limit=opposition_limit, active=on.tolist(), pairs=pairs)

    def evidence(name, item):
        if item is None:
            add(name, np.full(n, 'unknown'))
            return
        values = np.asarray(item['value'], float)
        if values.shape[0] != n:
            raise ValueError(f'{name}: measurements must match frame ids')
        if values.ndim == 1:
            values = values[:, None]
        limits = np.asarray(item['limit'], float)
        if limits.shape == (n,):
            limits = limits[:, None]
        limits = np.broadcast_to(limits, values.shape)
        observed = np.asarray(item.get('observed', np.ones(n, bool)), bool)
        if observed.ndim == 1:
            observed = observed[:, None]
        observed = np.broadcast_to(observed, values.shape) & np.asarray(m['valid'])[:, None]
        applicable = np.asarray(item.get('applicable', np.ones(n, bool)), bool)
        if applicable.ndim == 1:
            applicable = applicable[:, None]
        applicable = np.broadcast_to(applicable, values.shape)
        bad = applicable & observed & np.isfinite(values) & (values > limits)
        measured = applicable & observed & np.isfinite(values) & np.isfinite(limits)
        # a frame passes on what was measured there: every part where nothing applies, else at least one part (an
        # arm seen without a hand reading says the arm is on the image; the part not read is counted in the coverage)
        known = np.where(applicable.any(1), measured.any(1), True)
        status = np.where(bad.any(1), 'fail', np.where(known, 'pass', 'unknown'))
        add(name, status, [dict(frame=int(frame_ids[f]), part=int(c), value=float(values[f, c]), limit=float(limits[f, c]))
                           for f, c in zip(*np.nonzero(bad))])
        checks[name].update(value=numbers(values), limit=numbers(limits), observed=observed.tolist())
        wanted = applicable & np.asarray(m['valid'])[:, None]
        share = lambda k: round(float(measured[:, k].sum() / wanted[:, k].sum()), 3) if wanted[:, k].any() else None
        checks[name]['coverage_parts'] = {str(p): share(k) for k, p in enumerate(item.get('parts', range(values.shape[1])))}
        if 'applicable' in item:
            checks[name]['applicable'] = applicable.tolist()
        for key in ('parts', 'units'):
            if key in item:
                checks[name][key] = item[key]

    evidence('wrist', wrist)
    evidence('image', image)
    if support is not None:
        evidence('support', support)
    if path is None:
        add('bone_path', np.full(n, 'unknown'))
    else:
        add('bone_path', path['status'], path['failures'] + path.get('unresolved', []))
        checks['bone_path'].update(interpolation=path['interpolation'], gaps=path.get('gaps', []))
    statuses = np.array([c['status'] for c in checks.values()])
    status = np.where((statuses == 'fail').any(0), 'fail',
                      np.where((statuses == 'unknown').any(0), 'unknown', 'pass'))
    graded = tiers(checks, m['valid'])
    verdict = graded['verdict']
    verified = isinstance(fallback, dict) and fallback.get('verdict') == 'pass' and fallback.get('solved') is True
    suggestions = dict(geometry='reattach_declared_contacts_or_use_verified_grip',
                       opposition='review_declared_opposition', bone_path='repair_transition_or_restore_verified_path',
                       wrist='refit_arm_with_wrist_in_range', image='review_observation_or_contact_region',
                       support='review_load_bearing_contact_geometry')
    return dict(schema='hand-feasibility/v1', verdict=verdict, solved=verdict == 'pass',
                coverage=graded['coverage'], unmeasured=graded['unmeasured'], valid_frames=graded['valid_frames'],
                frames=frame_ids.astype(int).tolist(), status=status.tolist(), checks=checks,
                failed_frames=frame_ids[status == 'fail'].astype(int).tolist(),
                unknown_frames=frame_ids[status == 'unknown'].astype(int).tolist(),
                fallback='keep_candidate' if verdict == 'pass' else 'use_verified_smplx' if verified else 'repair_or_review',
                suggestions=[dict(check=name, action=suggestions[name], frames=c['failed_frames'])
                             for name, c in checks.items() if c['failed_frames']],
                retain_diagnostic=verdict != 'pass')


def tiers(checks, valid=None):
    """The three-tier verdict of per-check frame statuses (module doc): dict(verdict 'fail' | 'pass' | 'insufficient',
    coverage {check: share of the valid frames it was measured on, 'all': the share every check was}, unmeasured [checks
    measured on no valid frame], valid_frames). Works on a saved assessment's checks too (each with 'status'). valid:
    (n,) the frames with a hand state; None: every frame."""
    names = list(checks)
    statuses = np.array([checks[k]['status'] for k in names]).reshape(len(names), -1)
    n = statuses.shape[1]
    valid = np.ones(n, bool) if valid is None else np.asarray(valid, bool)
    count = int(valid.sum())
    known = (statuses != 'unknown') & valid[None]
    share = lambda mask: round(float(mask.sum() / count), 3) if count else 0.
    coverage = {k: share(known[i]) for i, k in enumerate(names)}
    coverage['all'] = share(known.all(0)) if len(names) else 0.
    unmeasured = [k for i, k in enumerate(names) if not known[i].any()]
    failed = bool((statuses == 'fail').any())
    verdict = 'fail' if failed else 'insufficient' if unmeasured or not count else 'pass'
    return dict(verdict=verdict, coverage=coverage, unmeasured=unmeasured, valid_frames=count)


def regrade(assessment):
    """A saved assessment's three-tier verdict (tiers), for one written before the tiers: its checks' frame statuses
    are what was measured; (verdict, coverage, unmeasured). An undeclared held frame keeps it from passing."""
    checks = assessment.get('checks') or {}
    if not checks:
        return None
    status = np.asarray(assessment.get('status', []))
    geometry = np.asarray(checks.get('geometry', {}).get('conflicts', []), dtype=object)
    invalid = {c.get('frame') for c in geometry if isinstance(c, dict) and c.get('check') == 'state'}
    frames = list(assessment.get('frames', range(len(status))))
    valid = np.array([f not in invalid for f in frames], bool) if frames else None
    graded = tiers({k: v for k, v in checks.items() if k != 'declaration'}, valid)
    if graded['verdict'] == 'pass' and checks.get('declaration', {}).get('unknown_frames'):
        graded.update(verdict='insufficient', unmeasured=graded['unmeasured'] + ['declaration'])
    return graded


def verify(hand, geometry, plan, vertices, joints, active, scale_s, *, wrist=None, image=None, support=None,
           fallback=None, path=None, check_path=True, **kwargs):
    """Measure and accept with the same contract at every hand pipeline boundary."""
    from .hand_path import bone_path
    m = measure(hand, geometry, plan, vertices, joints, active, scale_s, **kwargs)
    if path is None and check_path:
        path = bone_path(_numpy(joints), geometry, scale_s, m['frames'], m['valid'])
    return dict(measurements=m, assessment=assess(m, wrist=wrist, image=image, path=path, support=support, fallback=fallback))


def regressions(before, after):
    """Locate new/worse failures on the same frames, without averaging them away."""
    reasons = []
    order = {'pass': 0, 'unknown': 1, 'fail': 2}
    for name, old in before['checks'].items():
        new = after['checks'].get(name)
        if new is None:
            reasons.append(dict(check=name, reason='missing check'))
            continue
        for frame, a, b in zip(before['frames'], old.get('status', []), new.get('status', [])):
            if order[b] > order[a]:
                reasons.append(dict(check=name, frame=frame, before=a, after=b))
        def values(check):
            result = {}
            for c in check.get('conflicts', []):
                key = (c.get('frame'), tuple(c.get('frames', [])), c.get('check'),
                       (c.get('contact') or {}).get('id'), str(c.get('part')), c.get('bone'))
                value = c.get('value', c.get('depth_mm'))
                if value is not None and np.isfinite(value):
                    result[key] = max(result.get(key, -np.inf), value)
            return result
        a, b = values(old), values(new)
        for key, value in b.items():
            if key in a and value > a[key] + 1e-6:
                reasons.append(dict(check=name, location=list(key), before=a[key], after=value))
    return reasons


class CombinedPlan:
    """Keep each source plan's residuals and attach anchors unchanged."""
    def __init__(self, plans):
        self.plans, self.contacts = plans, []
        for i, plan in enumerate(plans):
            for c in plan.contacts:
                c = dict(c, id=f'{i}/{c["id"]}')
                if 'relation' in c:
                    c.update(a=f'{i}/{c["a"]}', b=f'{i}/{c["b"]}')
                self.contacts.append(c)

    def evaluate(self, vertices, active, scale_s):
        details, offset = {}, 0
        for i, plan in enumerate(self.plans):
            _, found = plan.evaluate(vertices, active[:, offset:offset + len(plan.contacts)], scale_s)
            details.update({f'{i}/{name}': value for name, value in found.items()})
            offset += len(plan.contacts)
        return vertices.sum((1, 2)) * 0, details


def body_image_evidence(rows, side):
    """Keep the audit's arm pixels and tolerance-normalized hand image residual.

    An absent hand reading remains unknown; a visible arm alone cannot certify
    the fingers. Each column retains its existing ruler and units.
    """
    arm = [np.asarray(rows[f'{side}_{part}_px']) for part in ('elbow', 'wrist')]
    hand = np.asarray(rows.get(f'{side}_key_error', np.full(len(arm[0]), np.nan)))
    value = np.column_stack([*arm, hand])
    return dict(value=value, limit=np.array([[TOLERANCES['keypoint_px'], TOLERANCES['keypoint_px'],
                                             TOLERANCES['key_error']]]),
                observed=np.isfinite(value), parts=['elbow', 'wrist', 'hand'],
                units=['observation_px', 'observation_px', 'source_tolerance'])


def require_declarations(assessment, missing):
    """Mark missing contact requirements in the same framewise contract."""
    if not np.any(missing):
        return assessment
    r = assessment
    missing = np.asarray(missing, bool)
    frames = np.asarray(r['frames'])
    unknown = frames[missing].astype(int).tolist()
    r['checks']['declaration'] = dict(status=np.where(missing, 'unknown', 'pass').tolist(),
                                      unknown_frames=unknown, failed_frames=[],
                                      conflicts=[dict(frame=f, reason='missing contact declaration') for f in unknown])
    status = np.asarray(r['status'], dtype='U8')
    status[missing & (status != 'fail')] = 'unknown'
    r['status'] = status.tolist()
    r['unknown_frames'] = frames[status == 'unknown'].astype(int).tolist()
    r['solved'] = False
    if r['verdict'] == 'pass':                       # nothing fails, but a held frame's contact was never declared
        r['verdict'] = 'insufficient'
    r['unmeasured'] = list(r.get('unmeasured', [])) + ['declaration']
    r.setdefault('coverage', {})['declaration'] = round(float(1 - missing.mean()), 3)
    r['fallback'], r['retain_diagnostic'] = 'declare_contacts_and_review', True
    return r


def body_assessment(clip, body, geometry, motion, targets, grips, rows, scale_s):
    """Verify final SMPL-X skin and bones, including free-hand transitions.

    Legacy point contacts use the parts actually declared or preserved during
    conversion; no finger-count or opposition is invented for a support/press.
    """
    from .body import HANDS, WRISTS, ELBOWS, FINGER_BASE, TIPS
    from .handtrack import holding, plan_from_target, regions_for
    from .hand_path import articulated_path
    from .hand_playback import BodyPlayback
    n, result = clip.n, {}
    regions = None
    P = clip.object_pose
    local = lambda x: np.einsum('nji,npj->npi', P[:, :3, :3], x - P[:, None, :3, 3])
    for side in HANDS:
        hand, target = body.hands[side], targets[side]
        covered = np.asarray(target.get('coverage', np.zeros(n, bool)))
        plans, activity = [], []
        if covered.any():
            if regions is None:
                regions = regions_for(clip, scale_s)
            plan = plan_from_target(hand, regions, target)
            plans.append(plan)
            activity.append(np.asarray(target['contact_active']) & covered[:, None])
        for grip in grips:
            if grip['side'] != side or grip.get('strap'):
                continue
            met = grip.get('metrics', {}).get('touchup') or {}
            required = (met.get('own') or {}).get('required', grip.get('named', []))
            if not required:
                continue
            places = {}
            for edit in met.get('edits', []):
                if edit.get('op') == 'relate':
                    for part, region in edit.get('parts', {}).items():
                        for name in (DIGITS[1:] if part == 'fingers' else [part]):
                            if region != 'free':
                                places[name] = region
            if places and regions is None:
                regions = regions_for(clip, scale_s)
            plan = PartContactPlan(hand, geometry, required, regions, places)
            active = np.zeros((n, len(plan.contacts)), bool)
            a, b = grip.get('holding', grip['interval'])
            active[a:b + 1] = True
            active &= ~covered[:, None]
            plans.append(plan)
            activity.append(active)
        combined = CombinedPlan(plans)
        active = np.concatenate(activity, axis=1) if activity else np.zeros((n, 0), bool)
        ids = [WRISTS[side]] + list(range(FINGER_BASE[side], FINGER_BASE[side] + 15))
        joints = np.concatenate([motion['joints_camera'][:, ids],
                                 motion['vertices_camera'][:, [TIPS[side][d] for d in DIGITS]]], axis=1)
        image = body_image_evidence(rows, side)
        wrist = dict(value=rows[f'{side}_wrist_range_deg'], limit=TOLERANCES['wrist_range_deg'])
        path = articulated_path(BodyPlayback(body, motion, clip.object_pose, clip.c2w, side),
                                geometry, scale_s, frame_ids=np.arange(n), valid=clip.valid)
        support = dict(value=rows.get('support_residual', np.full(n, np.nan)), limit=TOLERANCES['support'],
                       applicable=holding(target))
        result[side] = verify(hand, geometry, combined, local(motion['vertices_camera'][:, hand.vertices]),
                              local(joints), active, scale_s, frame_ids=np.arange(n), valid=clip.valid,
                              wrist=wrist, image=image, support=support, path=path)['assessment']
        # A legacy grip without a declared part does not certify its contact.
        missing = np.asarray(target.get('holding', np.zeros(n, bool))) & ~active.any(1)
        require_declarations(result[side], missing)
    return dict(schema='hand-feasibility/v1', hands=result,
                solved=all(r['solved'] for r in result.values()),
                verdict='fail' if any(r['verdict'] == 'fail' for r in result.values()) else
                        'insufficient' if any(r['verdict'] != 'pass' for r in result.values()) else 'pass',
                coverage={side: r['coverage'] for side, r in result.items()},
                failed_frames={side: len(r['failed_frames']) for side, r in result.items()})
