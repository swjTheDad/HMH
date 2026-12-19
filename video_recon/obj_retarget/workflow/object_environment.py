"""Opt-in environment priors inside the existing rigid-object refinement loop.

The scene, scale, camera and semantic intervals are fixed inputs. Only object
poses change. Contact labels are authored after viewing source evidence, never
inferred from the current candidate or from a category such as 'mopping'.
"""
from pathlib import Path
import numpy as np

from ..scene import load_scene, geometry_boxes, quaternion_matrix
from ..shared_object_scale.geometry import plane, rigid
from ..corrections import sha256
from .. import object_units as units
from .io import read

MOTIONS = (None, 'pinned', 'rolling', 'sliding')
# How a declared contact moves along its surface while the object moves (relation field `motion`, the agent's call from
# the source): pinned (the touching point stays where it is: a pivot), rolling (it rolls without slipping), sliding (the
# object is dragged or pushed along the surface). Undeclared: the solve assumes nothing about it and the audit reports
# the travel for the agent to declare.


def signed_box(points, half):
    q = np.abs(points) - half
    return np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(axis=-1), 0)


def intervals(rows, n):
    active = np.zeros(n, bool)
    for a, b in rows:
        if type(a) is not int or type(b) is not int or not 0 <= a <= b < n:
            raise ValueError('Environment prior interval outside object timeline')
        active[a:b+1] = True
    if not active.any():
        raise ValueError('Environment relation needs a nonempty interval')
    return active


def reviewed_grasp_support(states, n):
    """Positive evidence of a carried object or one still bearing on the environment."""
    masks = [intervals(states[key], n) if states.get(key) else np.zeros(n, bool)
             for key in ('unsupported_holds', 'supported_holds')]
    if np.any(masks[0] & masks[1]):
        raise ValueError('Conflicting environment support labels for a grasp')
    return masks


def parallel_groups(rows, normal=lambda row: row['normal']):
    """Parallel support bands share one translational degree of freedom."""
    groups=[]
    for row in rows:
        for group in groups:
            if np.allclose(normal(row),normal(group[0]),atol=1e-10,rtol=0):
                group.append(row)
                break
        else:groups.append([row])
    return groups


class EnvironmentPriors:
    def __init__(self, spec, mesh, scale, cameras, fps=None):
        spec = read(spec) if isinstance(spec, (str, Path)) else spec
        self.spec = spec; self.fps = units.fps_of(fps)
        if spec.get('schema') != 'object-environment-priors/v1' or spec.get('units') != 'motion_world':
            raise ValueError('Expected object-environment-priors/v1 in motion_world units')
        if spec.get('actually_viewed') is not True or not str(spec.get('reviewer', '')).strip():
            raise ValueError('Source-viewed environment semantics required')
        if not spec.get('evidence'):
            raise ValueError('Bind contact semantics to actual source image hashes')
        for row in spec['evidence']:
            if sha256(row['path']) != row['sha256']:
                raise ValueError('Source contact evidence changed')
        if sha256(spec['scene']) != spec['scene_sha256']:
            raise ValueError('Fixed environment changed')
        if spec.get('mesh_sha256') and sha256(spec['mesh']) != spec['mesh_sha256']:
            raise ValueError('Contact groups refer to another mesh')
        self.cameras = np.asarray(cameras); self.vertices = np.asarray(mesh.vertices) * float(scale)
        # Linear extrema on a convex hull equal extrema on the full vertex set.
        # Use them only to prove box separation; potentially intersecting boxes
        # still receive the original complete vertex-distance calculation.
        from scipy.spatial import ConvexHull, QhullError
        try:self.boundary_ids=ConvexHull(self.vertices).vertices
        except QhullError:self.boundary_ids=np.arange(len(self.vertices))
        self.scale = float(scale); self.n = len(cameras)
        if not np.isfinite(self.scale) or self.scale <= 0:
            raise ValueError('Positive fixed object scale required')
        # Lengths of the spec (bands, sigmas, the tolerance) are shares of the object's length when it says so
        # (lengths: object_length), else scene units as written before the field existed (object_units).
        self.length = units.length(self.vertices)
        factor, defaults = units.scales(spec, self.length)
        self.tolerance = (float(spec['penetration_tolerance']) * factor if spec.get('penetration_tolerance') is not None
                          else defaults['penetration'])
        self.collision_sigma, self.collision_step = defaults['contact_sigma'], defaults['collision_step']
        if not np.isfinite(self.tolerance) or self.tolerance < 0:
            raise ValueError('Nonnegative penetration tolerance required')
        scene = load_scene(spec['scene']); self.boxes = []
        excluded = set(spec.get('exclude_boxes', []))
        for item in scene['objects']:
            R = np.asarray(quaternion_matrix(item['quaternion_wxyz']))
            for box in geometry_boxes(item):
                name = item['name']+'/'+box['name']
                if name in excluded or item['name'] in excluded: continue
                self.boxes.append(dict(name=name, center=np.asarray(item['position'])+R@box['position'],
                                       R=R, half=np.asarray(box['half_size'])))
        self.groups = {'all': np.arange(len(self.vertices))}
        for name, ids in spec.get('groups', {}).items():
            values = np.asarray(ids)
            if values.ndim != 1 or values.dtype.kind not in 'iu' or not len(values) or min(values) < 0 or max(values) >= len(self.vertices):
                raise ValueError('Contact groups need explicit valid mesh vertex indices')
            self.groups[name] = values
        self.relations = []
        for original in spec.get('relations', []):
            row = dict(original)
            if row['kind'] not in ('barrier', 'gap', 'patch') or not row.get('basis') or row.get('group', 'all') not in self.groups:
                raise ValueError('Relation requires kind, mesh group and observed basis')
            row['active'] = intervals(row['intervals'], self.n)
            row['normal'], row['offset'], row['B'] = plane(row['surface'])
            row['ids'] = self.groups[row.get('group', 'all')]
            row['hard'] = bool(row.get('hard', True))
            row['projection'] = row.get('projection', 'normal')
            if row['projection'] not in ('normal', 'contact_ray'):
                raise ValueError('Unknown environment projection direction')
            row['minimum'] = (float(row['minimum']) * factor if 'minimum' in row else
                              -self.tolerance if row['kind'] == 'barrier' else 0.)
            row['maximum'] = row.get('maximum')
            if row['maximum'] is not None: row['maximum'] = float(row['maximum']) * factor
            row['motion'] = row.get('motion')
            if row['motion'] not in MOTIONS:
                raise ValueError('A contact\'s motion is pinned, rolling or sliding (or left out: undeclared)')
            if row['kind']=='patch':
                points=self.vertices[row['ids']]
                if (row.get('group','all')=='all' or row['maximum'] is None or len(points)<3
                        or np.linalg.matrix_rank(points-points.mean(0),tol=1e-9)<2):
                    raise ValueError('Patch contact needs an explicit noncollinear contact group and a finite maximum')
            row['sigma'] = float(row['sigma']) * factor if 'sigma' in row else defaults['contact_sigma']
            row['weight'] = float(row.get('weight', 1.))
            if (not np.isfinite([row['minimum'], row['sigma'], row['weight']]).all() or min(row['sigma'], row['weight']) <= 0
                    or row['maximum'] is not None and (not np.isfinite(row['maximum']) or row['maximum'] < row['minimum'])):
                raise ValueError('Invalid environment gap band')
            self.relations.append(row)
        self.projection_groups=parallel_groups(self.relations)
        maximum = int(spec.get('collision_samples', 1200))
        if maximum < 8: raise ValueError('Need at least eight collision samples')
        sampled = np.linspace(0, len(self.vertices)-1, min(maximum, len(self.vertices)), dtype=int)
        # Contact extremities are evaluated with all group vertices, collision
        # search is sampled; final audit always uses every original mesh vertex.
        self.sampled = np.unique(sampled)

    def world(self, frame, pose):
        return self.cameras[frame] @ pose

    def relation(self, vertices, row):
        points = vertices[row['ids']]
        if row['surface'].get('bounds_uv') is not None:
            uv = (points-row['surface']['point']) @ row['B'].T
            lo, hi = np.asarray(row['surface']['bounds_uv']).reshape(2, 2)
            inside = ((uv >= lo) & (uv <= hi)).all(1)
            if not inside.any() or (row['kind']=='patch' and not inside.all()):
                return None
            points = points[inside]
        return float(np.min(points @ row['normal'] + row['offset']))

    def measure(self, frame, pose, full=False):
        world = self.world(frame, pose)
        vertices = self.vertices @ world[:3, :3].T + world[:3, 3]
        pts = vertices if full else vertices[self.sampled]
        collisions = {}
        boundary=vertices[self.boundary_ids]
        for b in self.boxes:
            bounds=(boundary-b['center'])@b['R']
            separate=np.any(bounds.min(0)>=b['half']) or np.any(bounds.max(0)<=-b['half'])
            collisions[b['name']]=(0. if separate else
                float(max(0.,-signed_box((pts-b['center'])@b['R'],b['half']).min())))
        worst = max(collisions.values(), default=0.)
        loss = float(self.spec.get('collision_weight', 2.)) * (max(0, worst-self.tolerance)/self.collision_sigma)**2
        valid = worst <= self.tolerance+1e-7; rows = []
        for row in self.relations:
            if not row['active'][frame]: continue
            gap = self.relation(vertices, row)
            # Out of a finite support face: contact is invalid, a barrier is inactive.
            if gap is None:
                violation = 0. if row['kind'] == 'barrier' else row['sigma']*10
            else:
                violation = max(0., row['minimum']-gap, gap-row['maximum'] if row['maximum'] is not None else 0.)
            maximum_gap=None
            if row['kind']=='patch' and gap is not None:
                maximum_gap=float(np.max(vertices[row['ids']]@row['normal']+row['offset']))
                violation=max(violation,maximum_gap-row['maximum'])
            loss += row['weight']*(violation/row['sigma'])**2
            if row['hard'] and violation > 1e-7: valid = False
            rows.append(dict(name=row['name'], kind=row['kind'], gap=gap, violation=violation, hard=row['hard'],
                             **({'maximum_gap':maximum_gap,'contact_vertex_count':len(row['ids'])} if row['kind']=='patch' else {})))
        return dict(environment_loss=loss, physical_valid=bool(valid), max_environment_penetration=worst,
                    environment_contacts=rows, box_penetrations=collisions)

    def project_pose(self, frame, pose, *, projection=None):
        """Minimal translational seating/clearance; image search still selects rotation.

        Projection has a finite iteration count; conflicts remain failed in the
        audit. It never resizes the mesh or rotates the scene to make it feasible.
        """
        pose = rigid(pose)
        world = self.world(frame, pose).copy()
        original_translation = world[:3, 3].copy()
        for _ in range(int(self.spec.get('projection_iterations', 6))):
            changed = False
            for group in self.projection_groups:
                vertices = self.vertices @ world[:3, :3].T + world[:3, 3]
                lower=-np.inf;upper=np.inf;lower_row=upper_row=None
                for row in group:
                    if not row['hard'] or not row['active'][frame]:continue
                    gap=self.relation(vertices,row)
                    if gap is None:continue
                    lo=row['minimum']-gap
                    maximum=(float(np.max(vertices[row['ids']]@row['normal']+row['offset']))
                             if row['kind']=='patch' else gap)
                    hi=np.inf if row['maximum'] is None else row['maximum']-maximum
                    if lo>=lower:lower,lower_row=lo,row
                    if hi<=upper:upper,upper_row=hi,row
                if lower_row is None:continue
                # Incompatible bands require rotation, not repeated ray moves.
                # Seat the nearest allowed support without chasing an upper
                # bound that would push another region through the surface.
                delta=float(np.clip(0.,lower,upper) if lower<=upper else lower)
                if abs(delta) > 1e-9:
                    row=lower_row if lower>upper or delta>0 else upper_row
                    direction = row['normal']
                    if (projection or row['projection']) == 'contact_ray':
                        points = vertices[row['ids']]
                        if row['surface'].get('bounds_uv') is not None:
                            uv = (points-row['surface']['point']) @ row['B'].T
                            lo, hi = np.asarray(row['surface']['bounds_uv']).reshape(2, 2)
                            points = points[((uv >= lo) & (uv <= hi)).all(1)]
                        point = points[np.argmin(points @ row['normal'])]
                        ray = point-self.cameras[frame,:3,3]
                        denominator = float(ray @ row['normal'])
                        if abs(denominator) > 1e-4*np.linalg.norm(ray):
                            # Retain the support extremity's image location. The
                            # original search still enforces depth/image bounds.
                            direction = ray/denominator
                    world[:3, 3] += direction*delta; changed = True
            # OBB collision terms remain in the score; explicit side barriers
            # prevent jumping through a thin wall to its other exterior side.
            if not changed: break
        output = pose.copy()
        if not np.array_equal(world[:3, 3], original_translation):
            output[:3, 3] = (np.linalg.inv(self.cameras[frame]) @ world)[:3, 3]
        return output

    def audit(self, poses):
        rows = [dict(frame=f, **self.measure(f, p, full=True)) for f, p in enumerate(poses)]
        return dict(rows=rows, failed_frames=[r['frame'] for r in rows if not r['physical_valid']],
                    max_penetration=max(r['max_environment_penetration'] for r in rows),
                    scope='All original mesh vertices vs finite boxes and authored contact/side planes; not continuous triangle-time collision or a force simulation')


class EnvironmentObjective:
    """Wrap the original image/depth objective; preserve its measurements."""
    def __init__(self, source, priors):
        self.source, self.priors = source, priors
        self._frame = None; self._measurements = {}

    def __getattr__(self, key):
        return getattr(self.source, key)

    def project_pose(self, frame, pose):
        return self.priors.project_pose(frame, pose)

    def project_candidates(self, frame, pose):
        projected = self.project_pose(frame, pose)
        if any(r['active'][frame] and r['projection'] == 'contact_ray' for r in self.priors.relations):
            normal = self.priors.project_pose(frame, pose, projection='normal')
            if not np.allclose(projected, normal, atol=1e-10, rtol=0):
                return [projected, normal]
        return [projected]

    def measure(self, renderer, frame, pose):
        if self._frame != frame:
            self._frame = frame; self._measurements = {}
        key = np.asarray(pose, dtype=np.float64).tobytes()
        if key in self._measurements:
            return dict(self._measurements[key])
        result = self.source.measure(renderer, frame, pose)
        physical = self.priors.measure(frame, pose)
        measured = dict(result, source_loss=result['loss'], **physical,
                        loss=result['loss']+physical['environment_loss'])
        self._measurements[key] = measured
        return dict(measured)
