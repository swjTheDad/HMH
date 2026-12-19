"""Temporal image evidence for a declared hold, without truth or solver changes.

The three states concern the adopted image observations and a static palm in
the supplied object frame. They do not certify contact or physical feasibility.
A per-joint static fit removes a candidate's constant placement/shape error;
it is a nuisance fit, not a solved free hand trajectory. Articulating fingertips
are deliberately excluded. Confidence is a diagnostic score, not a probability.
"""
from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import spearmanr


@dataclass(frozen=True)
class Config:
    rigid_joint_indices: tuple = (0, 5, 9, 13, 17)
    pixel_sigma_floor: float = 1.
    relative_sigma_floor: float = .01
    min_readings: int = 8
    min_joints: int = 3
    min_duration_s: float = .5
    min_event_coverage: float = .65
    bin_s: float = .20
    min_bins: int = 4
    min_bin_readings: int = 2
    compatible_z: float = 3.
    temporal_range_z: float = 6.
    monotonic_correlation: float = .85
    excursion_correlation: float = .65
    excursion_directional_share: float = .85
    min_excursion_bins: int = 2
    direction_explained_share: float = .80
    joint_consensus_share: float = .60
    joint_correlation: float = .70
    static_correction_palm_spans: float = 32.
    static_fit_evaluations: int = 60
    max_support_gap_s: float = .20


def _project(points, pose, K):
    camera = np.einsum('tij,tj->ti', pose[:, :3, :3], points) + pose[:, :3, 3]
    pixels = np.einsum('tij,tj->ti', K, camera)
    return pixels[:, :2] / np.maximum(pixels[:, 2:], 1e-8), camera[:, 2]


def _static_point(observed, sigma, initial, pose, K, scale, config):
    """Fit one fixed object point, with an explicit finite search domain."""
    radius = max(float(scale), 1e-6)
    def fun(delta):
        point = initial + radius * delta
        uv, _ = _project(np.broadcast_to(point, (len(pose), 3)), pose, K)
        return np.r_[((uv-observed)/sigma[:, None]).ravel(), 1e-3*delta]
    def jac(delta):
        point = initial + radius * delta
        cam = np.einsum('tij,j->ti', pose[:, :3, :3], point) + pose[:, :3, 3]
        pix = np.einsum('tij,tj->ti', K, cam)
        depth = np.maximum(pix[:, 2], 1e-8)
        J = (K[:, :2]*depth[:, None, None] - pix[:, :2, None]*K[:, 2:3]) / depth[:, None, None]**2
        J = np.einsum('tij,tjk->tik', J, pose[:, :3, :3])*radius/sigma[:, None, None]
        return np.concatenate([J.reshape(-1, 3), np.eye(3)*1e-3])
    limit = config.static_correction_palm_spans
    fit = least_squares(fun, np.zeros(3), jac=jac, bounds=(-limit, limit),
                        loss='soft_l1', f_scale=2., max_nfev=config.static_fit_evaluations)
    point = initial + radius*fit.x
    uv, depth = _project(np.broadcast_to(point, (len(pose), 3)), pose, K)
    usable = bool(fit.success and (depth > 0).all() and np.max(np.abs(fit.x)) < .99*limit)
    return uv, dict(point_object=point.tolist(), usable=usable, evaluations=int(fit.nfev),
                    at_bound=bool(np.max(np.abs(fit.x)) >= .99*limit), cost=float(fit.cost))


def _correlation(a, b):
    if len(a) < 3 or np.ptp(a) < 1e-10 or np.ptp(b) < 1e-10:
        return 0.
    return float(np.nan_to_num(spearmanr(a, b).statistic))


def _directional_share(values, direction):
    """Plateaus must not dilute a coherent excursion through arbitrary ranks."""
    steps=direction*np.diff(values)
    return float(np.maximum(steps,0).sum()/max(np.abs(steps).sum(),1e-12))


def _intervals(indices, times, gap):
    """Observed support only; a missing stretch is never silently filled."""
    ids = np.asarray(indices, int)
    if not len(ids):
        return []
    cuts = np.flatnonzero((np.diff(ids) > 1) | (np.diff(times[ids]) > gap))+1
    return [dict(span_index=[int(x[0]), int(x[-1]+1)],
                 time_samples_s=[float(times[x[0]]), float(times[x[-1]])])
            for x in np.split(ids, cuts)]


def _source_event(t, observed, sigma, valid, candidate, pose, K, start, stop, config):
    joints = list(config.rigid_joint_indices)
    selected = np.arange(start, stop)
    good = valid[selected][:, joints].sum(1) >= config.min_joints
    ids = selected[good]
    event_duration = float(t[stop-1]-t[start])
    duration = float(t[ids[-1]]-t[ids[0]]) if len(ids) > 1 else 0.
    coverage = duration/max(event_duration, 1e-12)
    report = dict(state='ambiguous', confidence=0., reasons=[], observed_frames=int(len(ids)),
                  observed_time_span_s=duration, event_span_coverage=coverage,
                  support_intervals=_intervals(ids, t, config.max_support_gap_s), evidence={})
    if len(ids) < config.min_readings or duration < config.min_duration_s or coverage < config.min_event_coverage:
        report['reasons'] = ['insufficient_temporal_support']
        return report, None
    centre = np.median(candidate[selected][:, joints], axis=0)
    scale = float(np.median(np.linalg.norm(centre[:, None]-centre[None], axis=-1)[np.triu_indices(len(joints), 1)]))
    if not np.isfinite(scale) or scale <= 0:
        report['reasons'] = ['invalid_candidate_palm_scale']
        return report, None
    residual = np.full((len(t), len(joints), 2), np.nan)
    raw = residual.copy(); fits = []
    for j, index in enumerate(joints):
        keep = ids[valid[ids, index]]
        if len(keep) < config.min_readings:
            fits.append(dict(usable=False, reason='insufficient_joint_support'))
            continue
        fit_uv, fit = _static_point(observed[keep, index], sigma[keep, index], centre[j], pose[keep], K[keep], scale, config)
        fits.append(fit)
        current, depth = _project(candidate[keep, index], pose[keep], K[keep])
        raw[keep, j] = (current-observed[keep, index])/sigma[keep, index, None]
        if fit['usable']:
            residual[keep, j] = (fit_uv-observed[keep, index])/sigma[keep, index, None]
    report['static_fits'] = fits
    use = np.isfinite(residual).all(-1).sum(1) >= config.min_joints
    ids = np.flatnonzero(use)
    if len(ids) < config.min_readings:
        report['reasons'] = ['static_nuisance_fit_not_certified']
        return report, dict(candidate_residual_z=raw, static_residual_z=residual)
    values = np.linalg.norm(residual[ids], axis=-1)
    raw_values = np.linalg.norm(raw[ids], axis=-1)
    report['evidence'].update(candidate_joint_p95_z=float(np.nanquantile(raw_values, .95)),
                              static_joint_p95_z=float(np.nanquantile(values, .95)))
    if report['evidence']['static_joint_p95_z'] <= config.compatible_z:
        if report['evidence']['candidate_joint_p95_z'] <= config.compatible_z:
            report.update(state='feasible', confidence=.8, reasons=['candidate_and_static_palm_explain_adopted_images'])
        else:
            report.update(confidence=.5, reasons=['candidate_misaligned_but_a_static_palm_explains_images'])
        return report, dict(candidate_residual_z=raw, static_residual_z=residual)
    # Median in physical-time bins suppresses isolated noisy frames. Gaps stay
    # absent, while a contradiction bracketed by two visible ends can be used.
    bins = np.floor((t[ids]-t[start])/config.bin_s).astype(int)
    bt, br, bj = [], [], []
    for b in np.unique(bins):
        ix = ids[bins == b]
        if len(ix) < config.min_bin_readings:
            continue
        with np.errstate(invalid='ignore'):
            r = np.nanmedian(residual[ix], axis=0)
        bt.append(float(np.median(t[ix]))); bj.append(r); br.append(np.nanmedian(r, axis=0))
    if len(bt) < config.min_bins:
        report['reasons'] = ['insufficient_temporal_bins']
        return report, dict(candidate_residual_z=raw, static_residual_z=residual)
    bt, br, bj = np.asarray(bt), np.asarray(br), np.asarray(bj)
    centred = br-np.median(br, axis=0)
    _, singular, vt = np.linalg.svd(centred, full_matrices=False)
    direction = vt[0]
    projected = centred@direction
    corr = _correlation(bt, projected)
    if corr < 0:
        direction = -direction; projected = -projected; corr = -corr
    spread = float(np.quantile(projected, .9)-np.quantile(projected, .1))
    explained = float(singular[0]**2/max(np.sum(singular**2), 1e-12))
    agreement = []
    for j in range(len(joints)):
        v = bj[:, j]@direction; ok = np.isfinite(v)
        agreement.append(_correlation(v[ok], projected[ok]) >= config.joint_correlation)
    consensus = float(np.mean(agreement))
    kind = None; peak = None; excursion = 0.; arm_correlations = []; arm_directional_shares = []
    if spread >= config.temporal_range_z and corr >= config.monotonic_correlation:
        kind = 'persistent_directional_drift'
    # A coherent leave-and-return is a different temporal alternative to hold.
    for sign in (1., -1.):
        v = sign*projected; k = int(np.argmax(v))
        if k < 2 or k >= len(v)-2:
            continue
        change = float(v[k]-max(np.median(v[:2]), np.median(v[-2:])))
        ca, cb = _correlation(bt[:k+1], v[:k+1]), _correlation(bt[k:], v[k:])
        da, db = _directional_share(v[:k+1],1), _directional_share(v[k:],-1)
        sustained = int(np.sum(v > v[k]-.5*change)) >= config.min_excursion_bins
        if change > excursion:
            excursion, peak, arm_correlations = change, k, [ca, cb]
            arm_directional_shares = [da, db]
        monotone_arms = ((ca >= config.excursion_correlation and cb <= -config.excursion_correlation)
                         or min(da,db) >= config.excursion_directional_share)
        if change >= config.temporal_range_z and sustained and monotone_arms:
            kind = 'coherent_departure_and_return'
            break
    report['evidence'].update(bins=len(bt), directional_range_z=spread, direction_image=direction.tolist(),
                              directional_variance_share=explained, time_rank_correlation=corr,
                              joint_consensus_share=consensus, excursion_z=excursion,
                              excursion_arm_correlations=arm_correlations,
                              excursion_arm_directional_shares=arm_directional_shares,
                              excursion_peak_time_s=float(bt[peak]) if peak is not None else None)
    if kind and explained >= config.direction_explained_share and consensus >= config.joint_consensus_share:
        strength = max(spread, excursion)/config.temporal_range_z
        report.update(state='incompatible', confidence=float(min(.99, .7+.1*min(strength, 2.)+.05*consensus)),
                      reasons=[kind], interval=dict(span_index=[int(ids[0]), int(ids[-1]+1)],
                      time_samples_s=[float(t[ids[0]]), float(t[ids[-1]])],
                      localization='observed contradiction bracket; unobserved gaps are not localized motion'),
                      hypotheses=['declared_hold_incorrect', 'adopted_image_readings_or_object_calibration_incorrect'])
    else:
        report.update(confidence=.3, reasons=['residual_without_decisive_temporal_structure'])
    return report, dict(candidate_residual_z=raw, static_residual_z=residual,
                        bin_times_s=bt, bin_common_residual_z=br)


def assess(timestamps_s, readings, candidate_joints_object, object_pose, K, events, *, config=Config()):
    """Return JSON diagnostics and numeric residual arrays using public inputs.

    Each reading has source/model and uv[J,2], optionally uv_valid[J] and
    uv_sigma_px (scalar or [J]). Events use half-open span_index and mode='hold'
    or 'still'. A missing component is missing evidence. The supplied object
    trajectory and accepted uv uncertainties are explicit conditional inputs.
    """
    t=np.asarray(timestamps_s,float); candidate=np.asarray(candidate_joints_object,float)
    pose=np.asarray(object_pose,float); K=np.asarray(K,float); n=len(t)
    if (t.ndim!=1 or n<2 or len(readings)!=n or not np.isfinite(t).all() or not (np.diff(t)>0).all()
            or candidate.ndim!=3 or candidate.shape[0]!=n or candidate.shape[2]!=3
            or pose.shape not in ((n,3,4),(n,4,4)) or K.shape not in ((3,3),(n,3,3))):
        raise ValueError('Increasing seconds, joint trajectories, poses, calibration and aligned readings are required')
    if not np.isfinite(candidate).all() or not np.isfinite(pose).all() or not np.isfinite(K).all():
        raise ValueError('Candidate and calibration must be finite')
    if max(config.rigid_joint_indices)>=candidate.shape[1]:
        raise ValueError('Rigid joint indices do not exist')
    K=np.broadcast_to(K,(n,3,3)); count=candidate.shape[1]
    names=list(dict.fromkeys(str(r.get('source',r.get('model','unknown'))) for frame in readings for r in frame))
    observed=np.full((n,len(names),count,2),np.nan);valid=np.zeros((n,len(names),count),bool)
    sigma=np.ones((n,len(names),count)); seen=set()
    for i,frame in enumerate(readings):
        for r in frame:
            s=names.index(str(r.get('source',r.get('model','unknown'))))
            if (i,s) in seen:raise ValueError('Duplicate source/frame readings')
            seen.add((i,s))
            if r.get('uv') is None:continue
            uv=np.asarray(r['uv'],float)
            if uv.shape!=(count,2):raise ValueError('Unexpected joint image shape')
            good=np.isfinite(uv).all(-1)&np.broadcast_to(r.get('uv_valid',True),(count,))
            extent=float(np.ptp(uv[good],axis=0).max()) if good.any() else 0.
            floor=max(config.pixel_sigma_floor,config.relative_sigma_floor*extent)
            sig=np.broadcast_to(np.asarray(r.get('uv_sigma_px',floor),float),(count,))
            good=good&np.isfinite(sig)&(sig>0)
            observed[i,s]=uv;valid[i,s]=good;sigma[i,s]=np.where(good,np.maximum(sig,floor),1.)
    reports=[]; arrays={}
    for event_index,event in enumerate(events):
        if event.get('mode') not in ('hold','still'):continue
        start,stop=map(int,event['span_index'])
        if not 0<=start<stop<=n:raise ValueError('Invalid half-open event interval')
        sources=[]
        for s,name in enumerate(names):
            result,values=_source_event(t,observed[:,s],sigma[:,s],valid[:,s],candidate,pose,K,start,stop,config)
            sources.append(dict(source=name,component='uv',**result))
            if values is not None:
                arrays.update({f'event_{event_index}_source_{s}_{k}':v for k,v in values.items()})
        states=[x['state'] for x in sources]
        state=states[0] if states and len(set(states))==1 else 'ambiguous'
        reason=['sources_agree'] if states and len(set(states))==1 else ['missing_or_disagreeing_sources']
        reports.append(dict(event_id=str(event.get('id',event_index)),span_index=[start,stop],state=state,
                            confidence=min((x['confidence'] for x in sources),default=0.),reasons=reason,sources=sources))
    return dict(schema_version=1,scope='hold versus adopted image evidence; not a physical feasibility certificate',
                confidence_kind='uncalibrated_diagnostic_score',config=asdict(config),sources=names,events=reports),arrays


def assess_scene(scene, candidate, segments, timestamps_s, *, config=Config()):
    """Adapter for a handseq Scene and result dict; no evidence fusion or masks.

    Segment spans follow handseq's inclusive indexing. Times must be supplied in
    seconds; frame IDs are not a substitute for time. The adapter never writes to
    a Scene, a candidate or a solver. A caller decides what to do with conflicts.
    """
    import torch
    from ..hands import openpose_of_skin
    with torch.no_grad():
        rows, R, p = [torch.as_tensor(candidate[k], dtype=torch.float32, device=scene.hand.device)
                      for k in ('rows', 'R', 'p')]
        _, joints = scene.hand.place(rows, R, p, scene.s)
        joints = joints[:, openpose_of_skin()].detach().cpu().numpy()
    events=[]
    for index,segment in enumerate(segments):
        contacts=segment.get('contacts',[])
        if segment.get('still') or (contacts and all(c.get('mode')=='attach' for c in contacts)):
            start,end=segment['span']
            events.append(dict(id=str(index),span_index=[start,end+1],mode='hold'))
    return assess(timestamps_s, scene.readings, joints, scene.pose, scene.K, events, config=config)
