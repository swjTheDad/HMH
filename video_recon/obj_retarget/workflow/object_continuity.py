"""Local, source-checked SE(3) cleanup. No object class or clip-specific frames."""
import numpy as np
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation

from .. import object_units as units
from .numerics import windows


DEFAULTS = dict(enabled=True, window_seconds=.36, translation_noise_fraction=.012,
                rotation_noise_deg=4., max_translation_fraction=.25, max_rotation_deg=25.,
                max_depth_fraction=.25, max_iou_drop=.15, mean_iou_drop=.05,
                max_depth_error_fraction=.04, max_loss_increase=.5, mean_loss_increase=.12)


def settings(options=None):
    options = options or {}
    unknown = set(options)-set(DEFAULTS)-{'break_frames'}
    if unknown:
        raise ValueError(f'Unknown object continuity options: {sorted(unknown)}')
    result = dict(DEFAULTS, **options)
    for key, value in result.items():
        if key not in ('enabled', 'break_frames') and (not np.isfinite(value) or value <= 0):
            raise ValueError(f'Object continuity {key} must be finite and positive')
    return result


def intervals(valid, breaks=()):
    """Never filter across missing object observations or declared source cuts."""
    valid = np.asarray(valid, bool)
    cuts = set(breaks)
    start = None
    for f in range(len(valid)+1):
        if start is not None and (f == len(valid) or not valid[f] or f in cuts):
            yield start, f-1
            start = None
        if f < len(valid) and valid[f] and start is None:
            start = f


def angular_steps(poses):
    r = poses[:, :3, :3]
    return Rotation.from_matrix(r[1:] @ r[:-1].transpose(0, 2, 1)).as_rotvec() if len(r)>1 else np.empty((0,3))


def metrics(poses, extent):
    t = poses[:, :3, 3]
    step = np.linalg.norm(np.diff(t, axis=0), axis=1)
    acceleration = np.linalg.norm(np.diff(t, n=2, axis=0), axis=1)
    angles = np.rad2deg(np.linalg.norm(angular_steps(poses), axis=1))
    def describe(x):
        return dict(max=float(np.max(x)) if len(x) else 0., p95=float(np.percentile(x,95)) if len(x) else 0.)
    return dict(translation_step=describe(step), translation_second_difference=describe(acceleration),
                rotation_step_deg=describe(angles), object_extent=float(extent),
                units='source reference units; frame differences, not calibrated metres or proof of jitter')


def new_anomalies(poses, parent, extent, config, fps=None):
    """Frames flagged in `poses` and not in `parent` whose own motion changed (the frame or a neighbour moved): the
    flags compare a frame with its neighbourhood, so an edit nearby can move the threshold of an untouched frame, and
    an untouched frame has no new jump."""
    new = anomaly_flags(poses, extent, config, fps) & ~anomaly_flags(parent, extent, config, fps)
    same = np.all(np.abs(np.asarray(poses) - np.asarray(parent)) <= 1e-9 * max(float(extent), 1.), axis=(1, 2))
    still = same.copy(); still[1:] &= same[:-1]; still[:-1] &= same[1:]
    return new & ~still


def anomaly_flags(poses, extent, config, fps=None):
    """Frames whose step or change of step stands out of their neighbourhood's. The floors (translation_noise_fraction
    of the extent, rotation_noise_deg) cover two things: a tracker's jitter, which is per frame at any frame rate, and
    what real motion may change between frames, which grows with the frame time (a step in proportion to it, a change
    of step with its square). They were set at 30 frames a second: below that rate (fps) they grow with the frame
    time, so a slow frame rate's real motion is not taken for jumps; above it they stay, as the jitter does."""
    flags = np.zeros(len(poses), bool)
    if len(poses)<3:
        return flags
    rate = min(1., units.fps_of(fps)/units.REFERENCE_FPS)
    acceleration = np.linalg.norm(np.diff(poses[:, :3, 3], n=2, axis=0), axis=1)
    angular_acceleration = np.rad2deg(np.linalg.norm(np.diff(angular_steps(poses), axis=0),axis=1))
    def unusual(values, floor):
        # A noisy part of a long clip must not hide a jump in a quiet part.
        # Compare with nearby steps, excluding the tested sample itself.
        out = np.zeros(len(values), bool)
        for i, value in enumerate(values):
            neighbors = values[max(0,i-5):min(len(values),i+6)]
            neighbors = np.delete(neighbors, i-max(0,i-5))
            median = np.median(neighbors)
            threshold = median + max(floor, 3.*1.4826*np.median(np.abs(neighbors-median)))
            out[i] = value > threshold + 1e-9
        return out
    for values, floor in ((acceleration, extent*config['translation_noise_fraction']/rate**2),
                          (angular_acceleration, config['rotation_noise_deg']/rate**2)):
        if len(values)>1:flags[1:-1] |= unusual(values, floor)
        else:flags[1:-1] |= values > floor
    for values, floor in ((np.linalg.norm(np.diff(poses[:,:3,3],axis=0),axis=1), extent*config['translation_noise_fraction']/rate),
                          (np.rad2deg(np.linalg.norm(angular_steps(poses),axis=1)), config['rotation_noise_deg']/rate)):
        jumps = unusual(values, floor)
        flags[:-1] |= jumps; flags[1:] |= jumps
    return flags


def blend(before, after, weight):
    weight = np.broadcast_to(np.asarray(weight), (len(before),))
    result = before.copy()
    result[:, :3, 3] += weight[:,None]*(after[:, :3, 3]-before[:, :3, 3])
    delta = Rotation.from_matrix(after[:, :3, :3] @ before[:, :3, :3].transpose(0,2,1)).as_rotvec()
    result[:, :3, :3] = Rotation.from_rotvec(delta*weight[:,None]).as_matrix() @ before[:, :3, :3]
    # Preserve untouched frames exactly, including floating point representation.
    result[weight == 0] = before[weight == 0]
    return result


def smooth(poses, width, flags=None):
    width = min(width, len(poses) if len(poses)%2 else len(poses)-1)
    if width < 5:
        return poses.copy()
    poses = poses.copy()
    # One-sided prediction for an anomalous endpoint. Exclude suspect samples
    # from the fit, so its wrong value is not spread into its valid neighbors.
    if flags is not None:
        for f, ids in ((0,np.arange(1,width)),(len(poses)-1,np.arange(len(poses)-width,len(poses)-1))):
            ids = ids[~flags[ids]]
            if not flags[f] or len(ids)<3:continue
            degree = min(2,len(ids)-2)
            poses[f,:3,3] = np.polynomial.polynomial.polyfit(ids-f,poses[ids,:3,3],degree)[0]
            ref = poses[ids[len(ids)//2],:3,:3]
            delta = Rotation.from_matrix(poses[ids,:3,:3] @ ref.T).as_rotvec()
            poses[f,:3,:3] = Rotation.from_rotvec(np.polynomial.polynomial.polyfit(ids-f,delta,degree)[0]).as_matrix() @ ref
    result = poses.copy()
    result[:, :3, 3] = savgol_filter(poses[:, :3, 3],width,2,axis=0)
    # Fit in each frame's tangent space; no quaternion sign or pi wrapping jumps.
    for f in range(len(poses)):
        lo = max(0, min(f-width//2,len(poses)-width)); ids = np.arange(lo,lo+width)
        ref = poses[f, :3, :3]
        delta = Rotation.from_matrix(poses[ids, :3, :3] @ ref.T).as_rotvec()
        coeff = np.polynomial.polynomial.polyfit(ids-f,delta,2)[0]
        result[f, :3, :3] = Rotation.from_rotvec(coeff).as_matrix() @ ref
    return result


def regularize(poses, fps, extent, *, weights=None, fixed=(), options=None):
    """Joint world-space SE(3) proposal, with explicit fixed-pose intervals.

    Unlike anomaly cleanup, every moving frame participates. Position and
    angular acceleration/jerk are regularized, not speed: constant-velocity
    motion remains possible. Each fixed entry supplies start/end/pose, based on
    separately reviewed evidence. No static interval is inferred here. This is
    a numerical proposal; callers must check source evidence and collisions.
    """
    from scipy.optimize import least_squares
    from scipy.sparse import lil_matrix
    config = dict(acceleration=16., jerk=4., max_nfev=50)
    if set(options or {}) - set(config):
        raise ValueError('Unknown sequence regularization option')
    config.update(options or {})
    p = np.asarray(poses, float)
    if (p.ndim != 3 or p.shape[1:] != (4, 4) or len(p) < 4 or not np.isfinite(p).all()
            or not np.isfinite([fps, extent]).all() or min(fps, extent) <= 0):
        raise ValueError('Need at least four finite world poses and positive fps/extent')
    if (not np.allclose(p[:, 3], [0, 0, 0, 1])
            or not np.allclose(p[:, :3, :3] @ p[:, :3, :3].transpose(0, 2, 1), np.eye(3), atol=1e-6)
            or not np.allclose(np.linalg.det(p[:, :3, :3]), 1, atol=1e-6)):
        raise ValueError('World poses must be rigid transforms')
    if (not np.isfinite(list(config.values())).all() or min(config.values()) < 0
            or type(config['max_nfev']) is not int or config['max_nfev'] < 1):
        raise ValueError('Invalid regularization strengths/evaluation budget')
    n = len(p); w = np.ones(n) if weights is None else np.asarray(weights, float)
    if w.shape != (n,) or not np.isfinite(w).all() or np.any(w < 0) or not np.any(w > 0):
        raise ValueError('Need nonnegative frame weights, with some positive evidence')
    target = p.copy(); locked = np.zeros(n, bool)
    for row in fixed:
        a, b = row['start'], row['end']; pose = np.asarray(row['pose'], float)
        if (type(a) is not int or type(b) is not int or not 0 <= a <= b < n
                or locked[a:b+1].any() or pose.shape != (4, 4) or not np.isfinite(pose).all()
                or not np.allclose(pose[3], [0, 0, 0, 1])
                or not np.allclose(pose[:3, :3] @ pose[:3, :3].T, np.eye(3), atol=1e-6)
                or not np.isclose(np.linalg.det(pose[:3, :3]), 1, atol=1e-6)):
            raise ValueError('Fixed intervals need disjoint valid ranges and a rigid world pose')
        locked[a:b+1] = True; target[a:b+1] = pose
    ids = np.flatnonzero(~locked); index = np.full(n, -1); index[ids] = np.arange(len(ids))
    if not len(ids):
        return target, dict(status='fixed_pose_proposal', fixed_frames=n, options=config)
    # Variables are local rotation increments and translations normalized by
    # object extent. No Euler angle wrap or scale-dependent smoothing strength.
    base = target[:, :3, :3].copy(); t0 = target[:, :3, 3] / extent
    x0 = np.column_stack([t0[ids], np.zeros((len(ids), 3))]).ravel()
    root_w = np.sqrt(w)[:, None]
    acceleration = np.sqrt(config['acceleration']) * (fps/30.)**2
    jerk = np.sqrt(config['jerk']) * (fps/30.)**3

    def decode(x):
        x = x.reshape(-1, 6); t = t0.copy(); r = base.copy()
        t[ids] = x[:, :3]
        r[ids] = Rotation.from_rotvec(x[:, 3:]).as_matrix() @ base[ids]
        return t, r

    def residual(x):
        t, r = decode(x)
        error = Rotation.from_matrix(r @ p[:, :3, :3].transpose(0, 2, 1)).as_rotvec()
        observation = np.column_stack([t-p[:, :3, 3]/extent, error]) * root_w
        omega = Rotation.from_matrix(r[1:] @ r[:-1].transpose(0, 2, 1)).as_rotvec()
        acc = np.column_stack([np.diff(t, n=2, axis=0), np.diff(omega, axis=0)])
        return np.concatenate([observation.ravel(), (acc*acceleration).ravel(),
                               (np.diff(acc, axis=0)*jerk).ravel()])

    sparsity = lil_matrix((6*(n+n-2+n-3), len(x0)), dtype=int)
    offset = 0
    for count, span in ((n, 1), (n-2, 3), (n-3, 4)):
        for f in range(count):
            for j in range(f, f+span):
                if index[j] >= 0:
                    k = int(index[j]); sparsity[offset+6*f:offset+6*f+6, 6*k:6*k+6] = 1
        offset += 6*count
    fit = least_squares(residual, x0, jac_sparsity=sparsity.tocsr(), max_nfev=config['max_nfev'],
                        ftol=1e-6, xtol=1e-7, gtol=1e-7)
    t, r = decode(fit.x); result = target.copy()
    result[ids, :3, 3] = t[ids]*extent; result[ids, :3, :3] = r[ids]
    return result, dict(status='proposal_requires_source_and_physical_checks', options=config,
                        success=bool(fit.success), nfev=fit.nfev, cost=float(fit.cost),
                        fixed_frames=int(locked.sum()), before=metrics(p, extent), after=metrics(result, extent))


def motion_safe(before, after, extent, *, require_improvement=False):
    """Check both joins as well as the interior; reject newly introduced jumps."""
    if len(before)<3:
        return True
    def terms(x):
        v = np.diff(x[:, :3, 3],axis=0)/extent
        r = angular_steps(x)
        energy = np.mean(np.sum(np.diff(v,axis=0)**2,axis=1)) + np.mean(np.sum(np.diff(r,axis=0)**2,axis=1))
        return np.linalg.norm(v,axis=1).max(),np.linalg.norm(r,axis=1).max(),energy
    a,b = terms(before),terms(after)
    return (b[0] <= a[0]*1.05+.005 and b[1] <= a[1]*1.05+np.deg2rad(.5)
            and b[2] <= a[2]*(.999 if require_improvement else 1.1)+1e-12)


class EvidenceGuard:
    """Share original source-fit limits across all cleanup stages; bounded renders."""
    def __init__(self, measure, baseline, reference_camera, extent, config, depth_uncertainty=None):
        self.measure = measure
        self.baseline = baseline
        self.reference = reference_camera
        self.extent = extent
        self.config = config
        self.depth_uncertainty = np.zeros(len(reference_camera)) if depth_uncertainty is None else depth_uncertainty
        self.renders = 0

    def check(self, ids, poses):
        c = self.config; reference = self.reference[ids]
        shift = np.linalg.norm(poses[:,:3,3]-reference[:,:3,3],axis=1)/self.extent
        angle = np.rad2deg(np.linalg.norm(Rotation.from_matrix(poses[:,:3,:3] @ reference[:,:3,:3].transpose(0,2,1)).as_rotvec(),axis=1))
        depth = np.abs(poses[:,2,3]/reference[:,2,3]-1)
        if (not np.isfinite(poses).all() or np.any(poses[:,2,3] <= 0) or
                np.max(shift) > c['max_translation_fraction'] or np.max(angle) > c['max_rotation_deg'] or
                np.max(depth) > c['max_depth_fraction']):
            return False, 'pose_change_bound', {}
        rows = {}; iou_drop = []; loss_increase = []
        for f,p in zip(ids,poses):
            f = int(f); old = self.baseline[f]; new = self.measure(f,p); self.renders += 1; rows[f] = new
            if new.get('physical_valid') is False:
                return False, 'environment_constraint_violation', rows
            if not np.isfinite(new['loss']):
                return False, 'nonfinite_source_fit', rows
            loss_increase.append(new.get('source_loss',new['loss'])-old.get('source_loss',old['loss']))
            if old.get('iou') is not None:
                if new.get('iou') is None:
                    return False, 'lost_visible_object', rows
                iou_drop.append(old['iou']-new['iou'])
            if old.get('valid_depth_pixels',0)>=4 and old.get('depth_error') is not None:
                if new.get('valid_depth_pixels',0)<4 or new.get('depth_error') is None:
                    return False, 'lost_depth_support', rows
                # DA3 object pixels may span a broad, noisy depth distribution.
                # Bounded measured dispersion is uncertainty, not a hard depth target.
                allowance = c['max_depth_error_fraction']*self.extent+self.depth_uncertainty[f]
                if new['depth_error']-old['depth_error'] > allowance:
                    return False, 'source_depth_regression', rows
        if iou_drop and (max(iou_drop)>c['max_iou_drop'] or np.mean(iou_drop)>c['mean_iou_drop']):
            return False, 'source_silhouette_regression', rows
        if max(loss_increase,default=0)>c['max_loss_increase'] or np.mean(loss_increase)>c['mean_loss_increase']:
            return False, 'source_fit_regression', rows
        return True, 'source_and_motion_checked', rows


def cleanup(camera, c2w, visible, fps, extent, guard, config, *, project=None):
    world = c2w @ camera; before = world.copy(); records = []
    if not config['enabled']:
        return camera.copy(), dict(status='disabled',windows=[])
    width = max(5, int(round(fps*config['window_seconds'])) | 1)
    for first,last in intervals(visible,config.get('break_frames',())):
        block = world[first:last+1]
        flags = anomaly_flags(block,extent,config,fps)
        smoothed = smooth(block,width,flags)
        for a,b in windows(flags,halo=width//2):
            ids = np.arange(first+a,first+b+1); old = world[ids].copy()
            # Fix internal seams only. Actual segment endpoints have no seam
            # outside this visible interval, and must remain repairable.
            left = np.arange(len(ids)) if a>0 else np.full(len(ids),width)
            right = np.arange(len(ids))[::-1] if b<len(block)-1 else np.full(len(ids),width)
            ramp = np.minimum(left,right)/max(1,width//2)
            ramp = np.clip(ramp,0,1); ramp = ramp*ramp*(3-2*ramp)
            target = blend(old,smoothed[a:b+1],ramp)
            lo,hi = max(first,ids[0]-2),min(last+1,ids[-1]+3)
            record = dict(start=int(ids[0]),end=int(ids[-1]),accepted=False)
            for gain in (1.,.5,.25):
                candidate = blend(old,target,gain)
                if project is not None:
                    proposed = np.linalg.inv(c2w[ids]) @ candidate
                    proposed = np.asarray([project(int(f), p) for f,p in zip(ids,proposed)])
                    candidate = c2w[ids] @ proposed
                local = world[lo:hi].copy(); local[ids-lo] = candidate
                if not motion_safe(world[lo:hi],local,extent,require_improvement=True):
                    record['reason'] = 'motion_regression'; continue
                proposed = np.linalg.inv(c2w[ids]) @ candidate
                ok,reason,_ = guard.check(ids,proposed); record['reason'] = reason
                if ok:
                    world[ids] = candidate; record.update(accepted=True,gain=gain); break
            records.append(record)
    result = camera.copy(); changed = np.any(world != before,axis=(1,2))
    result[changed] = np.linalg.inv(c2w[changed]) @ world[changed]
    return result, dict(status='candidate_needs_worker_visual_review',windows=records,
                        before=metrics(before,extent),after=metrics(world,extent))
