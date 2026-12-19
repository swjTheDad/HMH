"""Bounded shared scalar + temporary per-sample rigid pose, on the common solver.

Object semantics live in declared feature points/groups or an external subclass.
There is no default upright axis, named part, floor, length or physical unit.
"""
import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree, ConvexHull, QhullError
from scipy.spatial.transform import Rotation

from ..corrections import Control, VisualCorrection, solve
from .geometry import contact_ray_seed, plane, project, rigid, supported_pose, support_ray_seed, unit


def robust(x, delta=3.):
    x = np.asarray(x, float)
    return x / np.sqrt((np.sqrt(1 + (x / delta)**2) + 1) / 2)


def bounds_excess(world, n, d, B, face, within, margin=0.):
    """How far the points touching a finite face (within `within` of the nearest to its plane) lie outside its
    bounds_uv shrunk by `margin` (shared units, in the tangent basis of plane(); 0 inside)."""
    gaps = world @ n + d
    uv = (world[gaps <= gaps.min() + within] - np.asarray(face['point'], float)) @ B.T
    b = np.asarray(face['bounds_uv'], float)
    return float(np.max(np.maximum(b[:2] + margin - uv, uv - b[2:] + margin).clip(min=0)))


def feature_residual(feature, scale, pose, K, camera, groups):
    kind = feature['kind']; sigma = float(feature.get('sigma', 2.))
    if sigma <= 0 or not np.isfinite(sigma):
        raise ValueError('Feature sigma must be positive')
    points = groups[feature['group']] if 'group' in feature else np.asarray(feature['points'], float)
    uv, _ = project(points, scale, pose, K, camera)
    if kind == 'point':
        target = np.asarray(feature['uv'], float).reshape(uv.shape)
        value = (uv - target).ravel()
    elif kind == 'extent':
        extent = np.r_[uv.min(0), uv.max(0)]
        value = np.array([extent[i] - x for i, x in enumerate(feature['bounds']) if x is not None])
    elif kind == 'axis':
        if uv.shape != (2, 2):
            raise ValueError('Axis requires two ordered model points')
        delta = uv[1] - uv[0]
        angle = np.degrees(np.arctan2(delta[1], delta[0]))
        period = 360 if feature.get('directed', False) else 180
        value = np.array([(angle - feature['angle_deg'] + period/2) % period - period/2])
    else:
        raise ValueError('Unknown feature kind: ' + str(kind))
    if not value.size or not np.isfinite(value).all():
        raise ValueError('Empty/nonfinite feature constraint')
    return robust(value / sigma) * np.sqrt(float(feature.get('weight', 1.)))


class ScaleContext:
    def __init__(self, vertices, samples, *, scale=1., free_scale=True, options=None, groups=None):
        self.vertices = np.asarray(vertices, float)
        if self.vertices.ndim != 2 or self.vertices.shape[1] != 3 or len(self.vertices) < 4 or not np.isfinite(self.vertices).all():
            raise ValueError('Need finite mesh vertices')
        try:
            self.support_vertices = self.vertices[ConvexHull(self.vertices).vertices]
        except QhullError:
            self.support_vertices = self.vertices
        self.scale, self.free_scale = float(scale), bool(free_scale)
        self.options = dict(options or {})
        self.log_bound = float(self.options.get('log_scale_bound', .18))
        self.rotation_deg = float(self.options.get('rotation_deg', 35.))
        self.translation = float(self.options.get('translation_shared', np.linalg.norm(np.ptp(self.vertices, axis=0))*scale*.25))
        if min(self.scale, self.log_bound, self.rotation_deg, self.translation) <= 0 or not np.isfinite(
                [self.scale, self.log_bound, self.rotation_deg, self.translation]).all():
            raise ValueError('Positive finite scale/control bounds required')
        maximum = int(self.options.get('vertex_samples', 1500))
        if maximum < 8:
            raise ValueError('Need at least eight projection samples')
        # Numerical approximation only, never a rendered/visually accepted silhouette.
        ids = np.linspace(0, len(self.vertices)-1, min(maximum, len(self.vertices)), dtype=int)
        self.v = self.vertices[ids]
        self.groups = {'mesh': self.v, **{k: np.asarray(v, float) for k, v in (groups or {}).items()}}
        # A contact holds the mesh against one more face (a wall the object leans on) within sigma_shared.
        self.contact_sigma = .005 * float(np.linalg.norm(np.ptp(self.vertices, axis=0))) * scale
        # A finite face (bounds_uv) holds what touches it inside its bounds, from one sigma inside them on: where the
        # image pulls past the face's end, the balance stays inside it and passes the gate.
        self.bounds_weight = float(self.options.get('bounds_weight', 10.))
        self.rows = []; self.count = int(free_scale)
        for original in samples:
            row = dict(original); row['K'] = np.asarray(row['K'], float); row['C'] = rigid(row['camera_shared'])
            row['pose'] = rigid(row['pose_shared']); row['start'] = self.count
            row['dof'] = 5 if row.get('support') else 6
            self.count += row['dof']
            if row.get('support'):
                row['n'], row['d'], row['B'] = plane(row['support'])
                if row['support'].get('pixel') is not None and self.options.get('initialize_support_ray', True):
                    row['pose'] = support_ray_seed(self.support_vertices, scale, row['pose'], row['support'], row['K'], row['C'], row['support']['pixel'])
            elif not row.get('depth'):
                raise ValueError('Scale/depth ambiguity: each sample needs observed support or depth in shared units')
            row['planes'] = []
            for spec in row.get('contacts') or []:
                if not row.get('support'):
                    raise ValueError('A contact needs the support the object rests on')
                sigma = float(spec.get('sigma_shared', self.contact_sigma))
                if sigma <= 0 or not np.isfinite(sigma):
                    raise ValueError('Contact sigma_shared must be positive')
                m, e, B = plane(spec)
                row['planes'].append(dict(n=m, d=e, B=B, sigma=sigma, spec=spec))
            if row.get('depth'):
                if min(row['depth']['value_shared'], row['depth']['sigma_shared']) <= 0:
                    raise ValueError('Positive shared depth and uncertainty required')
            if row.get('silhouette'):
                spec = row['silhouette']; mask = cv2.imread(row['mask'], cv2.IMREAD_GRAYSCALE)
                if mask is None or mask.shape[::-1] != tuple(row['size']) or not mask.any():
                    raise ValueError('Silhouette needs a nonempty source-resolution target mask')
                mask = mask > 0
                edge = mask & ~cv2.erode(mask.astype('uint8'), np.ones((3, 3), 'uint8')).astype(bool)
                seen = mask
                if row.get('occluder_mask'):
                    # In front of the object (a hand): the model may lie behind it, and the mask's outline
                    # along it is the occluder's, not the object's.
                    hidden = cv2.imread(row['occluder_mask'], cv2.IMREAD_GRAYSCALE)
                    if hidden is None or hidden.shape != mask.shape:
                        raise ValueError('occluder_mask must match the target mask')
                    hidden = hidden > 0; seen = mask | hidden
                    edge &= ~(cv2.dilate(hidden.astype('uint8'), np.ones((7, 7), 'uint8')) > 0)
                y, x = np.where(edge); take = np.linspace(0, len(x)-1, min(int(spec.get('edge_samples', 300)), len(x)), dtype=int)
                row['edge'] = np.c_[x[take], y[take]]
                row['outside'] = cv2.distanceTransform((~seen).astype('uint8'), cv2.DIST_L2, 5)
            if not row.get('features') and not row.get('silhouette'):
                raise ValueError('Need image measurements, not just a pose/depth prior')
            for c in row['planes']:  # the lean comes from the contact; the turn about the pole stays the seed's
                if c['spec'].get('pixel') is not None and self.options.get('initialize_contact_ray', True):
                    row['pose'] = contact_ray_seed(self.support_vertices, scale, row['pose'], row['support'], c['spec'],
                                                   row['K'], row['C'], c['spec']['pixel'])
            self.rows.append(row)
        if not self.rows:
            raise ValueError('No selected samples')

    def bind(self, controls):
        if len(controls) != self.count:
            raise ValueError('ScaleContext control dimension changed')
        self.controls = controls

    def evaluate(self, x):
        scale = self.scale * np.exp(x[0]*self.log_bound) if self.free_scale else self.scale
        frames = []
        for row in self.rows:
            p = x[row['start']:row['start']+row['dof']]
            pose = row['pose'].copy()
            pose[:3, :3] = pose[:3, :3] @ Rotation.from_rotvec(p[:3]*np.deg2rad(self.rotation_deg)).as_matrix()
            pose[:3, 3] += (p[3:] @ row['B'] if row.get('support') else p[3:]) * self.translation
            if row.get('support'):
                pose = supported_pose(self.support_vertices, scale, pose, row['support'])
            uv, cam = project(self.v, scale, pose, row['K'], row['C'])
            frames.append(dict(pose_shared=pose, uv=uv, camera_vertices=cam, parameters=p))
        return dict(scale=float(scale), frames=frames, parameters=np.asarray(x))

    def penalty(self, state):
        values = [0.]
        for row, fr in zip(self.rows, state['frames']):
            values.extend(fr['parameters'][:3] * float(self.options.get('rotation_prior', .1)))
            if row.get('depth'):
                spec = row['depth']
                values.append((np.median(fr['camera_vertices'][:, 2]) - spec['value_shared']) / spec['sigma_shared'])
            if row.get('axis_prior'):
                spec = row['axis_prior']
                axis = fr['pose_shared'][:3, :3] @ unit(spec['local'])
                angle = np.degrees(np.arccos(np.clip(axis @ unit(spec['world']), -1, 1)))
                values.append(max(0, angle - spec['soft_deg']) / spec['sigma_deg'])
            for gap, c in zip(self.contact_gaps(state['scale'], fr['pose_shared'], row), row['planes']):
                values.append(gap / c['sigma'])
            world = self.support_vertices @ fr['pose_shared'][:3, :3].T * state['scale'] + fr['pose_shared'][:3, 3]
            for face, n, d, B, within, sigma in self.finite_faces(row):
                values.append(self.bounds_weight * bounds_excess(world, n, d, B, face, within, sigma) / sigma)
            near = max(0, 1e-6 - float(fr['camera_vertices'][:, 2].min()))
            values.append(near / self.translation * 100)
        return np.asarray(values)

    def finite_faces(self, row):
        """(face, normal, offset, basis, touch tolerance, sigma) of the row's support and contacts with bounds_uv.
        What lies within sigma of a face touches it: a tilt too small to see does not lift a base off its face."""
        out = []
        if row.get('support') and row['support'].get('bounds_uv') is not None:
            out.append((row['support'], row['n'], row['d'], row['B'], self.contact_sigma, self.contact_sigma))
        out += [(c['spec'], c['n'], c['d'], c['B'], c['sigma'], c['sigma']) for c in row['planes']
                if c['spec'].get('bounds_uv') is not None]
        return out

    def contact_gaps(self, scale, pose, row):
        """Distance of the mesh to each contact face of the row (negative: through it)."""
        world = self.support_vertices @ pose[:3, :3].T * scale + pose[:3, 3]
        return [float(np.min(world @ c['n'] + c['d'])) for c in row['planes']]

    def at_bounds(self, parameters, limit=.995):
        """Controls at their bounds, named: [dict(sample, control, value)] (value in units of the bound)."""
        x = np.asarray(parameters); out = []
        if self.free_scale and abs(x[0]) >= limit:
            out.append(dict(sample=None, control='log_scale', value=round(float(x[0]), 3)))
        for row in self.rows:
            p = x[row['start']:row['start']+row['dof']]
            for i in np.flatnonzero(np.abs(p) >= limit):
                out.append(dict(sample=row['id'], control='rotation' if i < 3 else 'translation', value=round(float(p[i]), 3)))
        return out

    def audit(self, state):
        gates = dict(positive_depth=True, support=True, support_bounds=True, axis_limits=True, contacts=True,
                     contact_bounds=True, within_control_bounds=bool(np.max(abs(state['parameters'])) < .995))
        for row, fr in zip(self.rows, state['frames']):
            pose = fr['pose_shared']; vertices = self.vertices @ pose[:3, :3].T * state['scale'] + pose[:3, 3]
            cam = (vertices-row['C'][:3, 3]) @ row['C'][:3, :3]
            gates['positive_depth'] &= bool(cam[:, 2].min() > 0)
            if row.get('support'):
                gates['support'] &= bool(abs(np.min(vertices @ row['n'] + row['d'])) < 1e-7)
            for c in row['planes']:
                gates['contacts'] &= bool(abs(np.min(vertices @ c['n'] + c['d'])) <= 3 * c['sigma'])
            for face, n, d, B, within, _ in self.finite_faces(row):
                gate = 'support_bounds' if face is row.get('support') else 'contact_bounds'
                gates[gate] &= bounds_excess(vertices, n, d, B, face, within) == 0
            if row.get('axis_prior') and 'hard_deg' in row['axis_prior']:
                spec = row['axis_prior']; axis = pose[:3, :3] @ unit(spec['local'])
                gates['axis_limits'] &= bool(np.degrees(np.arccos(np.clip(axis @ unit(spec['world']), -1, 1))) <= spec['hard_deg'])
        return gates


class ScaleCorrection(VisualCorrection):
    """Extend residual() in <TASK_DIR>/extensions; retain geometry and solver."""
    def controls(self, context, observation):
        return [Control('shared_log_scale' if context.free_scale and i == 0 else f'pose_{i}',
                        lambda p, v, i=i: p.__setitem__(i, v), (i,), 1., 'normalized')
                for i in range(context.count)]

    def residual(self, state, context):
        values = []
        for row, fr in zip(context.rows, state['frames']):
            for feature in row.get('features', []):
                values.extend(feature_residual(feature, state['scale'], fr['pose_shared'], row['K'], row['C'], context.groups))
            if row.get('silhouette'):
                spec = row['silhouette']; uv = fr['uv']; sigma = float(spec.get('sigma_px', 2.))
                weight = float(spec.get('weight', 1.))
                if sigma <= 0 or weight <= 0:
                    raise ValueError('Silhouette sigma/weight must be positive')
                outside = map_coordinates(row['outside'], [uv[:, 1], uv[:, 0]], order=1, mode='constant', cval=max(row['size']))
                values.extend(robust(outside/sigma) * np.sqrt(weight/len(uv)))
                if spec.get('symmetric', True) and len(row['edge']):
                    reverse = cKDTree(uv).query(row['edge'])[0]
                    values.extend(robust(reverse/sigma) * np.sqrt(weight/len(reverse)))
        return np.asarray(values)


def fit(context, correction=None, solver=None):
    """Audit baseline too: an unchanged valid seed need not be called a failure, but is never silent.

    result['outcome']: selected ('seed' or 'candidate'), improved (objective below the seed's) and
    rejected_candidates (each improving candidate the gates refused, with the failed gate names and
    the controls at their bounds: sample, rotation/translation/log_scale and value)."""
    settings = dict(max_evaluations=2400, max_steps=28, probe=.003,
                    regularization=.0001, keep=3, linear_seed=False)
    settings.update(solver or {})
    correction = correction or ScaleCorrection()
    # The kept candidates are the best physically valid states first: where the image pulls past a physical gate (the
    # end of a finite face), the best valid state on the way is the answer, not lost behind cheaper invalid ones.
    # Controls at their bounds are no such gate: that fit did not converge and still falls back to its seed.
    physical = lambda state: all(ok for gate, ok in context.audit(state).items() if gate != 'within_control_bounds')
    result = solve(context, correction, context, candidate_priority=lambda state: (not physical(state),), **settings)
    seed = result['baseline']
    candidates = [seed, *result['candidates']]
    valid = [r for r in candidates if all(context.audit(r['state']).values())]
    best = min(valid or candidates, key=lambda r: r['cost'])
    result['outcome'] = dict(
        selected='seed' if best is seed else 'candidate', improved=bool(best['objective'] < seed['objective'] - 1e-8),
        rejected_candidates=[dict(objective=r['objective'], failed_gates=[k for k, ok in r['gates'].items() if not ok],
                                  at_bounds=context.at_bounds(r['state']['parameters']))
                             for r in result['candidates'] if not all(r['gates'].values())])
    return result, best


def blocked(outcome):
    """The fit fell back to its seed although the solver found improvements the gates refused
    (usually controls at their bounds): the seed is not a converged answer."""
    return not outcome['improved'] and bool(outcome['rejected_candidates'])
