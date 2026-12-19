"""Person-only temporal camera translation registration in a fixed scene gauge."""
import numpy as np
from scipy import sparse
from scipy.optimize import least_squares


def acceleration_matrix(times):
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or len(times) < 3 or not np.isfinite(times).all():
        raise ValueError('Temporal registration requires at least three finite times')
    dt = np.diff(times)
    if np.any(dt <= 0):
        raise ValueError('Temporal registration times must increase strictly')
    factor = 2 / (dt[:-1] + dt[1:])
    coefficients = np.stack((factor/dt[:-1], -factor*(1/dt[:-1]+1/dt[1:]),
                             factor/dt[1:]), axis=1)
    rows = np.repeat(np.arange(len(times)-2), 3)
    columns = (np.arange(len(times)-2)[:, None]+np.arange(3)).ravel()
    return sparse.coo_matrix((coefficients.ravel(), (rows, columns)),
                             shape=(len(times)-2, len(times))).tocsr()


def bounds_and_jacobian(centered, translations, intrinsics):
    """Exact current silhouette extrema and translation derivatives, no subsampling."""
    v = centered + translations[:, None, :]
    q = np.einsum('nij,nvj->nvi', intrinsics, v)
    uv = q[..., :2] / q[..., 2:]
    ids = np.stack((uv[..., 0].argmin(1), uv[..., 1].argmin(1),
                    uv[..., 0].argmax(1), uv[..., 1].argmax(1)), axis=1)
    axes = np.array([0, 1, 0, 1])
    frame = np.arange(len(v))[:, None]
    selected = q[frame, ids]
    bounds = uv[frame, ids, axes[None]]
    numerator = selected[frame, np.arange(4)[None], axes[None]]
    derivative = (intrinsics[:, axes, :] * selected[..., 2, None]
                  - numerator[..., None] * intrinsics[:, None, 2, :]) / selected[..., 2, None]**2
    return bounds, derivative


def soft_l1_residual(residual):
    """Residual/Jacobian factor whose squared cost equals SciPy soft_l1 exactly."""
    root = np.sqrt(1 + residual**2)
    return residual*np.sqrt(2/(root+1)), np.sqrt((root+1)/2)/root


def motion_summary(points, times):
    dt = np.diff(times)
    speed = np.linalg.norm(np.diff(points, axis=0)/dt[:, None], axis=1)
    acceleration = np.linalg.norm(acceleration_matrix(times) @ points, axis=1)
    return {'speed_p50_p95_p99_max': np.percentile(speed, [50, 95, 99, 100]).tolist(),
                'acceleration_p50_p95_p99_max': np.percentile(acceleration, [50, 95, 99, 100]).tolist(),
                'peak_speed_index': int(speed.argmax())}


def register_sequence(centered, initial, intrinsics, camera_to_world, target_bounds,
                      times, scene_scale, *, acceleration_sigma=6., max_nfev=200,
                      floor_constraint=None, static_constraint=None, initial_depth_offsets=None):
    """Optimize only derived translation; all model/camera arrays stay untouched.

    Bounds use the same soft_l1((bbox-target)/5) data cost as the independent
    per-frame mode. The added prior is quadratic world head acceleration in
    SMPL-X model units/second squared. The initial person-depth scene scale is
    held fixed; it is an anthropometric assumption, not measured meters.
    """
    centered, initial, intrinsics, camera_to_world, target_bounds, times = [
        np.asarray(x, dtype=float) for x in
        (centered, initial, intrinsics, camera_to_world, target_bounds, times)]
    n = len(initial)
    if (centered.ndim != 3 or centered.shape[0] != n or centered.shape[2] != 3
            or centered.shape[1] == 0 or initial.shape != (n, 3)
            or intrinsics.shape != (n, 3, 3) or camera_to_world.shape != (n, 4, 4)
            or target_bounds.shape != (n, 4) or times.shape != (n,)
            or not all(np.isfinite(x).all() for x in
                       (centered, initial, intrinsics, camera_to_world, target_bounds, times))):
        raise ValueError('Invalid temporal person geometry, bounds, times, or cameras')
    for value in (scene_scale, acceleration_sigma):
        if isinstance(value, (bool, str)) or not np.isscalar(value) or not np.isfinite(value) or value <= 0:
            raise ValueError('Temporal scale and acceleration_sigma must be finite positive numbers')
    if isinstance(max_nfev, bool) or not isinstance(max_nfev, (int, np.integer)) or max_nfev <= 0:
        raise ValueError('Temporal max_nfev must be a positive integer')
    if (np.any(target_bounds[:, 2:] <= target_bounds[:, :2])
            or np.any(intrinsics[:, [0, 1], [0, 1]] <= 0)
            or not np.allclose(intrinsics[:, 2], [0, 0, 1], atol=1e-9, rtol=0)
            or not np.allclose(camera_to_world[:, 3], [0, 0, 0, 1], atol=1e-9, rtol=0)):
        raise ValueError('Invalid temporal bounds or calibrated pinhole cameras')
    rotation = camera_to_world[:, :3, :3]
    if (not np.allclose(rotation @ rotation.transpose(0, 2, 1), np.eye(3), atol=1e-4, rtol=0)
            or np.any(np.linalg.det(rotation) <= 0)):
        raise ValueError('Temporal camera rotations must be proper rigid rotations')
    center = camera_to_world[:, :3, 3] / scene_scale
    d2 = acceleration_matrix(times)
    world_rotation = sparse.block_diag(rotation, format='csr')
    acceleration = sparse.kron(d2, sparse.eye(3), format='csr') / acceleration_sigma
    acceleration_jac = acceleration @ world_rotation
    offset = acceleration @ center.ravel()
    row_ids = np.repeat(np.arange(4*n), 3)
    col_ids = np.broadcast_to(np.arange(n)[:, None, None]*3+np.arange(3), (n, 4, 3)).ravel()
    lower = np.full((n, 3), -np.inf)
    lower[:, 2] = np.maximum(1e-6, -centered[:, :, 2].min(axis=1)+1e-6)
    if np.any(initial[:, 2] <= lower[:, 2]):
        raise ValueError('Initial temporal human must lie in front of every camera')
    if floor_constraint is not None and (floor_constraint.n != n or floor_constraint.scale != scene_scale):
        raise ValueError('Floor constraint must share the temporal frame count and fixed scene scale')
    if static_constraint is not None and (static_constraint.n != n or static_constraint.scale != scene_scale):
        raise ValueError('Static constraint must share the temporal frame count and fixed scene scale')
    starts = [0.] if initial_depth_offsets is None else np.asarray(initial_depth_offsets, dtype=float)
    if (np.asarray(starts).ndim != 1 or not 1 <= len(starts) <= 5 or not np.isfinite(starts).all()
            or 0. not in starts or np.max(np.abs(starts)) > .5):
        raise ValueError('Use 1..5 finite depth initializations within .5 model units, including zero')

    def residual(x):
        bounds, _ = bounds_and_jacobian(centered, x.reshape(n, 3), intrinsics)
        robust, _ = soft_l1_residual((bounds-target_bounds)/5.)
        terms = [robust.ravel(), acceleration_jac@x+offset]
        if floor_constraint is not None:
            terms.append(floor_constraint.residual(x))
        if static_constraint is not None:
            terms.append(static_constraint.residual(x))
        return np.concatenate(terms)

    def jacobian(x):
        bounds, derivative = bounds_and_jacobian(centered, x.reshape(n, 3), intrinsics)
        _, factor = soft_l1_residual((bounds-target_bounds)/5.)
        data = (derivative*factor[..., None]/5.).ravel()
        projection_jac = sparse.coo_matrix((data, (row_ids, col_ids)), shape=(4*n, 3*n)).tocsr()
        terms = [projection_jac, acceleration_jac]
        if floor_constraint is not None:
            terms.append(floor_constraint.jacobian)
        if static_constraint is not None:
            terms.append(static_constraint.jacobian(x))
        return sparse.vstack(terms, format='csr')

    before, _ = bounds_and_jacobian(centered, initial, intrinsics)
    fit, trials = None, []
    for dz in starts:
        seed = initial.copy();seed[:, 2] += dz
        if np.any(seed[:, 2] <= lower[:, 2]):
            trials.append(dict(depth_offset_model_units=float(dz),success=False,message='initialization behind camera'))
            continue
        candidate = least_squares(residual, seed.ravel(), jac=jacobian,
                            bounds=(lower.ravel(), np.full(3*n, np.inf)),
                            tr_solver='lsmr', max_nfev=max_nfev,
                            ftol=1e-8, xtol=1e-8, gtol=1e-7)
        valid = bool(candidate.success and np.isfinite(candidate.x).all() and np.isfinite(candidate.cost))
        trials.append(dict(depth_offset_model_units=float(dz),success=valid,message=str(candidate.message),
                           cost=float(candidate.cost),nfev=int(candidate.nfev)))
        if valid and (fit is None or candidate.cost < fit.cost):fit = candidate
    if fit is None:
        raise ValueError(f'Temporal person registration failed: {trials}')
    refined = fit.x.reshape(n, 3)
    after, _ = bounds_and_jacobian(centered, refined, intrinsics)
    old_world = np.einsum('nij,nj->ni', rotation, initial)+center
    new_world = np.einsum('nij,nj->ni', rotation, refined)+center
    report = {'acceleration_sigma_model_units_per_second_squared': float(acceleration_sigma),
                  'fixed_initial_depth_scale': float(scene_scale), 'data_cost': 'soft_l1((bbox-target)/5)',
                  'temporal_cost': '0.5 * sum((world_head_acceleration / acceleration_sigma)**2)',
                  'optimized': 'camera translation only', 'nfev': int(fit.nfev), 'success': bool(fit.success),
                  'message': fit.message, 'cost': float(fit.cost), 'optimality': float(fit.optimality),
                  'head_motion_before': motion_summary(old_world, times),
                  'head_motion_after': motion_summary(new_world, times),
                  'bbox_rmse_before': np.sqrt(np.mean((before-target_bounds)**2, axis=1)).tolist(),
                  'bbox_rmse_after': np.sqrt(np.mean((after-target_bounds)**2, axis=1)).tolist(),
                  'translation_delta_model_units': np.linalg.norm(refined-initial, axis=1).tolist(),
                  'initial_camera_translation_model_units': initial.tolist(),
                  'limitation': 'Only a temporal prior and person bounds; no body pose, contact, floor, object, or physical feasibility is solved.'}
    if initial_depth_offsets is not None:
        report['initialization_trials'] = trials
        report['initialization_scope'] = 'Finite camera-Z starts only; same objective, raw articulation, cameras, scene scale and acceptance requirements.'
    if floor_constraint is not None:
        report['floor_contact'] = {
            'cost': '0.5 * sum((minimum_foot_signed_height_model_units / floor_sigma_model_units)**2) on explicit grounded frames only',
            'sigma_model_units': floor_constraint.sigma,
            'before': floor_constraint.summary(initial), 'after': floor_constraint.summary(refined),
            'semantics': 'At least one foot surface near the source plane; no requirement that both feet touch.',
            'jacobian': 'Exact affine derivative for fixed articulation, cameras, floor and shared scale.'}
        report['limitation'] = 'Translation-only person/floor/temporal compromise; articulation, non-foot body collisions and physical contact forces are not solved.'
    if static_constraint is not None:
        report['static_scene'] = {
            'cost': '0.5 * sum((min(0, minimum_selected_vertex_box_sdf) / static_sigma_model_units)**2), one row per frame and OBB',
            'sigma_model_units': static_constraint.sigma,
            'before': static_constraint.summary(initial), 'after': static_constraint.summary(refined),
            'camera_z_delta_model_units': (refined[:, 2]-initial[:, 2]).tolist(),
            'semantics': 'Vertex-to-inferred-OBB nonpenetration only; no positive-clearance reward or mesh/mesh certification.'}
        report['limitation'] = 'Translation-only person/floor/static-hypothesis compromise; original articulation, mesh interiors, movable arms and physical forces remain unsolved.'
    return refined, report
