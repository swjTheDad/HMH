"""Sparse joint SE(3) solve with source reprojections and contact-aware decoding.

One variable per static interval, one per moving frame. Outer iterations refresh
visible silhouette correspondences and finite support sets; every inner residual
uses contact-projected poses. Exact geometry and newly rendered source evidence
gate each outer proposal, variable by variable (session.refine): a frame the
step would make unphysical keeps its pose and the others take the step. No
smoothing is performed after that gate.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation
from ..workflow.object_environment import signed_box, parallel_groups
from ..object_units import LEGACY


DEFAULTS = dict(outer_iterations=12, inner_evaluations=10, acceleration=16., jerk=3.,
                prior=.04, pixel_sigma=3., rotation_step_deg=5., translation_step=.05,
                max_mean_iou_drop=.003, max_frame_iou_drop=.06, max_outline_drop=.025, min_improvement=1e-5, converged=.003,
                halo_seconds=.36, samples=48, depth_weight=.1,
                surface_depth=.25, depth_sigma=.03, depth_score=.005, depth_mode='relative',
                held=1., held_score=.01, marks=1., marks_sigma=.25, marks_facing=.2, marks_score=.02,
                flow=1., flow_score=.02, support=1., support_rest=10., support_score=.01)
CONTACT_INTERIOR_FRACTION = .2
# surface_depth: weight of the observed depth on the visible object interior (log ratio over
# depth_sigma, robust, samples spread along the object's image axis); contours alone leave a
# thin part's tilt toward the camera open. It breaks such ties; a larger weight lets depth
# override contours where the mesh cannot match both. depth_mode 'relative' compares only the
# profile along the object in each frame (about its weighted mean): monocular depth can shift a
# small object as a whole, by an amount that changes from frame to frame; 'absolute' also
# compares the distance. depth_score: the same error's share of the outer acceptance score.
# surface_depth 0 disables both.
# max_outline_drop: the most outline an outer pass may give up for every other term together: the mean cost (1 - IoU)
# of the clip, and of each static interval's own frames, may rise at most this much above what it was after
# initialization. A term that asks for more (a support the pose does not meet, held points, a smooth join) is not
# followed there: a static interval that would lose more keeps its pose, and a step that loses more over the clip is
# refused. Healthy solves stay well inside it; a rest pulled onto the wrong face does not.
# converged: stop the outer passes once one lowers the total score by less than this fraction
# of it; outer_iterations is only a cap. Each pass re-associates the silhouette after at most
# inner_evaluations steps, and the fit keeps improving for several passes (a fast reversal near the camera
# needs about ten before it stops gaining). 0 runs every improving pass.
# halo_seconds: a local revision (request intervals) also frees the frames this long on either side of each interval, at
# least 4 (option halo: a number of frames instead). The correction then eases into the fixed neighbours over the time
# the continuity check looks at (object_continuity window_seconds): a halo of a few frames leaves a step at its edges
# that the continuity check then refuses, and a wider window only moves that step.
# held: weight of the held points (a request's held_points: where an independent estimate, such as the body-only
# pass of humanfit, puts a hand that holds the object). The object's surface should pass within each point's gap;
# beyond it the excess over the point's sigma costs (robust). They pin what the object's own evidence leaves open
# (a thin part's lean toward the camera, its distance); held_score: their share of the outer acceptance score.
# Without held points both do nothing.
# marks: weight of the surface marks (observations.marks: where the object's registered print shows in the video, found
# in the image alone). Each present observation pulls its feature's centre to where it shows (robust, in marks_sigma of
# its observed size) and turns its face toward the camera (a cosine of at least marks_facing): the alike poses of a
# near-symmetric object draw one outline, its print tells them apart (a box can sit turned the wrong way with every
# outline check passing). marks_score: their share of the outer acceptance score. Without marks both do nothing.
# flow: weight of the surface flow (flow.py: corners of the object's texture followed to the next frame) per frame pair,
# as the outline's per frame; flow_score: its robust misfit's share of the outer acceptance score. Without it both do
# nothing.
# support: weight of how the object stands (support.py: a rest on an edge or a face of what holds it, not a corner; a
# pivot declared not to slip that does not skate); support_rest: a rest's rows weigh this many times more. Every row
# saturates (support.py cap) and a rest's weight does not grow with the frames it lasts, so a support far from met
# cannot outweigh the outline. support_score: their share of the outer acceptance score, each rest by the share of the
# clip it lasts. Without a support plan they do nothing.


def timeline(n, static=(), intervals=None, halo=4, cuts=()):
    cuts = sorted(set(cuts))
    if any(type(f) is not int or not 0 < f < n for f in cuts): raise ValueError('Invalid cuts')
    active = np.ones(n, bool) if intervals is None else np.zeros(n, bool)
    for a, b in intervals or []:
        if not 0 <= a <= b < n: raise ValueError('Update interval outside timeline')
        lo = max([0]+[c for c in cuts if c <= a]); hi = min([n]+[c for c in cuts if c > b])
        active[max(lo, a-halo):min(hi, b+halo+1)] = True
    occupied = np.zeros(n, bool)
    for a, b in static:
        if not 0 <= a <= b < n or occupied[a:b+1].any() or any(a < c <= b for c in cuts):
            raise ValueError('Static intervals overlap, cross a cut, or leave timeline')
        occupied[a:b+1] = True
        if active[a:b+1].any(): active[a:b+1] = True  # A shared static variable is indivisible.
    mapping = np.full(n, -1, int); serial = 0
    for a, b in static:
        if active[a]: mapping[a:b+1] = serial; serial += 1
    for f in np.flatnonzero(active & (mapping < 0)):
        mapping[f] = serial; serial += 1
    second = np.array([np.arange(f, f+3) for f in range(n-2)
                       if not any(f < c <= f+2 for c in cuts)], int).reshape(-1, 3)
    third = np.array([np.arange(f, f+4) for f in range(n-3)
                      if not any(f < c <= f+3 for c in cuts)], int).reshape(-1, 4)
    return mapping, second, third


def share_static(poses, static, confidence):
    result = poses.copy()
    for a, b in static:
        weights = np.asarray(confidence[a:b+1], float)
        if not weights.any(): raise ValueError('Static interval has no trusted source support')
        pose = np.eye(4)
        pose[:3, 3] = np.average(poses[a:b+1, :3, 3], axis=0, weights=weights)
        pose[:3, :3] = Rotation.from_matrix(poses[a:b+1, :3, :3]).mean(weights).as_matrix()
        result[a:b+1] = pose
    return result


def protect_frames(mapping, frames):
    """Hold source-limited variables, preserving the static sharing contract."""
    result=mapping.copy()
    groups=set(mapping[list(frames)].tolist()) if frames else set()
    result[np.isin(mapping,list(groups))]=-1
    for new,old in enumerate(sorted(set(result[result>=0].tolist()))):result[mapping==old]=new
    return result


def hull(points):
    if len(points) < 5: return points
    try: return points[ConvexHull(points).vertices]
    except QhullError: return points  # Planar/linear groups are legal.


class Constraints:
    """Exact plane support on a frozen finite-face membership set per outer step.

Convex hull vertices preserve minimum linear plane distance. Membership of a
finite face is recomputed outside the inner solve; exact full-mesh audits gate
acceptance. Boxes contribute simultaneous collision residuals, never a label.
"""
    def __init__(self, priors, world, *, interior_fraction=0., frames=None):
        self.priors = priors; self.rows = []
        self.collision_step = getattr(priors, 'collision_step', LEGACY['collision_step'])
        if not 0 <= interior_fraction < .5:raise ValueError('Contact interior fraction must be in [0, .5)')
        selected=np.ones(len(world),bool)
        if frames is not None:
            selected[:]=False
            ids=np.asarray(frames)
            if ids.ndim!=1 or ids.dtype.kind not in 'iu' or np.any(ids<0) or np.any(ids>=len(world)):
                raise ValueError('Constraint frames must be timeline indices')
            selected[ids]=True
        selected_frames=np.flatnonzero(selected)
        cache = {}
        for original in priors.relations:
            row=dict(original)
            if row.get('kind','gap') in ('gap','patch') and row['hard'] and row['maximum'] is not None:
                margin=(row['maximum']-row['minimum'])*interior_fraction
                row['minimum']+=margin;row['maximum']-=margin
            elif row['hard'] and row['maximum'] is None and interior_fraction:
                # A one-sided bound (a barrier, a lift) has no band to shrink: seat it the penetration
                # tolerance inside, so poses interpolated between seated frames stay feasible.
                row['minimum']+=priors.tolerance
            indices = []; supports = []
            for f in np.flatnonzero(row['active'] & selected):
                ids = row['ids']
                if row['surface'].get('bounds_uv') is not None:
                    pts = priors.vertices[ids] @ world[f, :3, :3].T + world[f, :3, 3]
                    uv = (pts-row['surface']['point']) @ row['B'].T
                    lo, hi = np.asarray(row['surface']['bounds_uv']).reshape(2, 2)
                    ids = ids[((uv >= lo) & (uv <= hi)).all(1)]
                if not len(ids): continue  # Exact audit flags missing required contact.
                key = ids.tobytes()
                if key not in cache: cache[key] = hull(priors.vertices[ids])
                indices.append(f); supports.append(cache[key])
            if not indices: continue
            points = np.zeros((len(indices), max(map(len, supports)), 3)); invalid = np.ones(points.shape[:2], bool)
            for i, p in enumerate(supports): points[i, :len(p)] = p; invalid[i, :len(p)] = False
            self.rows.append((np.asarray(indices), points, invalid, row))
        self.projection_groups=parallel_groups(self.rows,normal=lambda entry:entry[3]['normal'])
        self.collision_sets = []
        # Sequential active set: only nearest potential contacts enter the
        # Jacobian. Rebuild after every outer step, and audit ALL vertices before
        # accepting. Empty distant boxes contribute no work or residual rows.
        points = priors.vertices[priors.sampled]
        transformed = np.einsum('mj,nij->nmi',points,world[selected_frames,:3,:3])+world[selected_frames,None,:3,3]
        margin = np.ptp(priors.vertices, axis=0).max()*.2
        for box in priors.boxes:
            d = signed_box((transformed-box['center'])@box['R'],box['half'])
            local_frames = np.flatnonzero(d.min(1)<margin)
            if not len(local_frames): continue
            ids = np.argsort(d[local_frames],axis=1)[:, :min(12,len(points))]
            self.collision_sets.append((selected_frames[local_frames],points[ids],box))

    def project(self, poses, *, shared=()):
        out = poses.copy()
        for _ in range(3):
            for group in self.projection_groups:
                lower=np.full(len(out),-np.inf);upper=np.full(len(out),np.inf)
                lower_direction=np.zeros((len(out),3));upper_direction=np.zeros((len(out),3))
                for frames, points, invalid, row in group:
                    if not row['hard']:continue
                    local_normal = np.einsum('nij,i->nj', out[frames, :3, :3], row['normal'])
                    distance = np.einsum('nmi,ni->nm', points, local_normal)
                    distance[invalid] = np.inf
                    offset=out[frames,:3,3]@row['normal']+row['offset']
                    gap=distance.min(1)+offset
                    maximum=(np.where(invalid,-np.inf,distance).max(1)+offset
                             if row.get('kind')=='patch' else gap)
                    lo=row['minimum']-gap
                    hi=np.full(len(frames),np.inf) if row['maximum'] is None else row['maximum']-maximum
                    direction=np.broadcast_to(row['normal'],(len(frames),3)).copy()
                    if row.get('projection')=='contact_ray':
                        support=points[np.arange(len(frames)),np.argmin(distance,axis=1)]
                        point=(np.einsum('nij,nj->ni',out[frames,:3,:3],support)
                               +out[frames,:3,3])
                        ray=point-self.priors.cameras[frames,:3,3]
                        denominator=ray@row['normal']
                        valid=np.abs(denominator)>1e-4*np.linalg.norm(ray,axis=1)
                        direction[valid]=ray[valid]/denominator[valid,None]
                    take_lower=lo>=lower[frames];take_upper=hi<=upper[frames]
                    lower[frames]=np.maximum(lower[frames],lo)
                    upper[frames]=np.minimum(upper[frames],hi)
                    lower_direction[frames[take_lower]]=direction[take_lower]
                    upper_direction[frames[take_upper]]=direction[take_upper]
                # A frozen static pose has to satisfy every active support in
                # its interval, even when labels or contact-ray directions vary.
                for ids in shared:
                    lo=ids[np.argmax(lower[ids])];hi=ids[np.argmin(upper[ids])]
                    lower[ids]=lower[lo];upper[ids]=upper[hi]
                    lower_direction[ids]=lower_direction[lo];upper_direction[ids]=upper_direction[hi]
                active=np.isfinite(lower)
                delta=np.where(lower<=upper,np.clip(np.zeros(len(out)),lower,upper),lower)
                delta[~active]=0.
                direction=np.where(((lower>upper)|(delta>0))[:,None],lower_direction,upper_direction)
                out[:,:3,3]+=delta[:,None]*direction
        return out

    def residual(self, poses):
        # Multiple hard support bands can conflict under translation alone.
        # Retain their residuals after projection so rotation can seat them
        # together; a satisfied hard band contributes exactly zero.
        soft=[entry for entry in self.rows if not entry[3]['hard'] or entry[3].get('kind')=='patch'
              or entry[3]['maximum'] is not None]
        result = np.zeros((len(poses),len(self.collision_sets)+len(soft)))
        for i,(frames,points,box) in enumerate(self.collision_sets):
            world = np.einsum('nmj,nij->nmi',points,poses[frames,:3,:3])+poses[frames,None,:3,3]
            result[frames,i] = np.maximum(0.,-signed_box((world-box['center'])@box['R'],box['half']).min(1)-self.priors.tolerance)/self.collision_step
        for i,(frames,points,invalid,row) in enumerate(soft,start=len(self.collision_sets)):
            normal=np.einsum('nij,i->nj',poses[frames,:3,:3],row['normal'])
            d=np.einsum('nmi,ni->nm',points,normal);d[invalid]=np.inf
            gap=d.min(1)+poses[frames,:3,3]@row['normal']+row['offset']
            violation=np.maximum(0.,row['minimum']-gap)
            if row['maximum'] is not None:violation=np.maximum(violation,gap-row['maximum'])
            if row.get('kind')=='patch':
                # Sum point errors instead of differentiating a max/min tie
                # (e.g. two corners at equal height). Fit inside the allowed
                # band, leaving room for the bounded solver's stopping error.
                count=(~invalid).sum(1)
                center=np.where(invalid,0.,d).sum(1)/count
                margin=(row['maximum']-row['minimum'])*.25
                spread=np.where(invalid,0.,np.maximum(0.,abs(d-center[:,None])-margin))
                mean_gap=center+poses[frames,:3,3]@row['normal']+row['offset']
                center_error=np.maximum(0.,np.maximum(row['minimum']+margin-mean_gap,
                                                       mean_gap-(row['maximum']-margin)))
                violation=np.sqrt((spread**2).sum(1)/count+center_error**2)
            result[frames,i]=violation/row['sigma']*np.sqrt(row['weight'])
        return result


def project_fixed(priors, world, frames, static=()):
    """Seat authored poses in the window's feasible domain before freezing them.

    Immutable exterior samples are not new anchors. Callers retain their parent
    values and the ordinary temporal audit at those window boundaries.
    """
    original=world;selected=set(frames);world=world.copy()
    shared=[]
    for a,b in static:
        if any(a<=f<=b for f in selected):
            world[a:b+1]=world[min(f for f in selected if a<=f<=b)]
            selected.update(range(a,b+1));shared.append(np.arange(a,b+1))
    if not selected:return world.copy()
    frames=sorted(selected)
    # With no active hard plane there is nothing to project. Box collisions
    # still belong to the independent full-geometry audit, never seating.
    if any(row['hard'] and row['active'][frames].any() for row in priors.relations):
        result=Constraints(priors,world,frames=frames,
                           interior_fraction=CONTACT_INTERIOR_FRACTION).project(world,shared=shared)
    else:result=world
    # Sharing an already constant pose must not turn camera-roundtrip noise
    # into an edit of otherwise untouched samples.
    unchanged=np.max(abs(result-original),axis=(1,2))<1e-12
    result[unchanged]=original[unchanged]
    return result


def motion_terms(poses, extent, fps, second, third):
    t = poses[:, :3, 3]/extent
    # Relative rotations avoid absolute rotvec wrap at pi.
    def angular(indices):
        return Rotation.from_matrix(np.einsum('nij,njk->nik', poses[indices[:, 1], :3, :3],
                                              poses[indices[:, 0], :3, :3].transpose(0, 2, 1))).as_rotvec()
    freq = fps/30.
    a = np.c_[t[second[:, 2]]-2*t[second[:, 1]]+t[second[:, 0]],
              angular(second[:, 1:])-angular(second[:, :2])]*freq**2 if len(second) else np.empty((0, 6))
    j = np.c_[t[third[:, 3]]-3*t[third[:, 2]]+3*t[third[:, 1]]-t[third[:, 0]],
              angular(third[:, 2:])-2*angular(third[:, 1:3])+angular(third[:, :2])]*freq**3 if len(third) else np.empty((0, 6))
    return a, j


def image_residual(xy, pixels, segments=None, lines=None, boxes=None):
    """Points, bounded segments, or supporting lines with unknown visibility."""
    if segments is None:
        residual=xy-pixels
    else:
        residual=_edge_residual(xy,segments,lines)
    if boxes is not None:
        boxes=np.asarray(boxes,float)
        if boxes.shape!=(len(xy),4):raise ValueError('One admissible box per correspondence')
        valid=np.all(boxes[:,2:]>boxes[:,:2],axis=1)
        residual[valid]=xy[valid]-np.clip(xy[valid],boxes[valid,:2],boxes[valid,2:])
    return residual


def _edge_residual(xy, segments, lines):
    edge=np.asarray(segments,float)
    if edge.shape!=(len(xy),2,2) or not np.isfinite(edge).all():
        raise ValueError('One finite image segment per correspondence is required')
    start=edge[:,0];direction=edge[:,1]-start
    u=np.sum((xy-start)*direction,axis=1)/np.maximum(np.sum(direction**2,axis=1),1e-12)
    unbounded=np.zeros(len(xy),bool) if lines is None else np.asarray(lines,bool)
    if unbounded.shape!=(len(xy),):raise ValueError('One line flag per correspondence is required')
    u=np.where(unbounded,u,np.clip(u,0.,1.))
    return xy-(start+u[:,None]*direction)


def surface_residual(r):
    """Signed residual whose square is 2(sqrt(1+r^2)-1): quadratic near zero, linear far out."""
    return np.sign(r)*np.sqrt(2*(np.sqrt(1+r*r)-1))


def held_residual(poses, held):
    """Robust excess of each held point's distance to the surface over its gap, in its sigmas (signed residual)."""
    frame = held['frame']
    local = np.einsum('nji,nj->ni', poses[frame, :3, :3], held['point'] - poses[frame, :3, 3])
    excess = np.maximum(held['distance'](local) - held['gap'], 0.)/held['sigma']
    return surface_residual(excess)*np.sqrt(held['weight'])


def mark_residual(camera, marks, sigma, facing):
    """Per present mark observation (camera: camera-from-object poses): its feature centre's image error in `sigma` of
    the observed size (x, y) and its face's turn from the camera below the cosine `facing` in tenths, robust, weighted."""
    f = marks['frame']; R = camera[f, :3, :3]
    point = np.einsum('nij,nj->ni', R, marks['local'])+camera[f, :3, 3]
    uv = np.einsum('nij,nj->ni', marks['K'][f], point)
    image = (uv[:, :2]/np.maximum(uv[:, 2:], 1e-6)-marks['pixels'])/(sigma*marks['size'][:, None])
    cosine = -np.einsum('ni,ni->n', np.einsum('nij,nj->ni', R, marks['normal']), point)/np.linalg.norm(point, axis=1)
    return np.c_[surface_residual(image), surface_residual(np.maximum(facing-cosine, 0.)/.1)]*marks['weight'][:, None]


def support_rows(poses, support, rest=DEFAULTS['support_rest']):
    """Support residuals (each saturating, support.py) with a rest's rows weighted by `rest` (under a square root), and
    their frames. A rest weighs the same however long it lasts."""
    from .support import residual
    values, frames = residual(poses, support)
    weight = np.ones(len(values))
    k = 0
    for row in support['rest']:
        count = len(row['local']) + 1                  # its corners and its lowest point
        weight[k:k+count] = np.sqrt(rest); k += count
    return values*weight, frames


def support_cost(poses, support, rest=DEFAULTS['support_rest']):
    """The support's cost per frame of the clip, bounded: each rest's mean squared row times `rest`, by the share of the
    clip it lasts (as its frames weigh in the outline's mean), and each pivot's squared travel residual."""
    from .support import residual
    values, _ = residual(poses, support)
    n = max(1, len(poses)); total = 0.; k = 0
    for row in support['rest']:
        count = len(row['local']) + 1
        a, b = row['interval']
        total += rest*float(np.mean(values[k:k+count]**2))*(b-a+1)/n; k += count
    return total+float(np.sum(values[k:]**2))/n


def sparsity(layout, mapping, count, dof=6):
    """Which pose variables each residual reads, as a CSR matrix of ones (rows: every block's values in order, a
    block's row i taking `width` of them; columns: `dof` per variable group): row i of a block depends on the groups of
    the frames it names (`dependencies[i]`), frames outside the solve (mapping < 0) on none. Made of whole arrays:
    set cell by cell in a list-of-lists matrix, the same pattern took 7 s of each solve step (two million writes)."""
    rows, columns, offset = [], [], 0
    for values, dependencies in layout:
        width = values.shape[1]
        try:
            groups = mapping[np.asarray(dependencies, int)]
            if groups.ndim != 2: raise ValueError
            i, j = np.nonzero(groups >= 0)
            pairs = np.stack([i, groups[i, j]], 1)
        except (ValueError, TypeError):                     # rows naming different numbers of frames
            pairs = np.array([(i, g) for i, frames in enumerate(dependencies) for g in mapping[frames] if g >= 0], int).reshape(-1, 2)
        pairs = np.unique(pairs, axis=0)                     # a row naming two frames of one group names it once
        r = offset + pairs[:, 0, None, None]*width + np.arange(width)[None, :, None]
        c = pairs[:, 1, None, None]*dof + np.arange(dof)[None, None, :]
        shape = (len(pairs), width, dof)
        rows.append(np.broadcast_to(r, shape).ravel()); columns.append(np.broadcast_to(c, shape).ravel())
        offset += values.size
    rows, columns = np.concatenate(rows), np.concatenate(columns)
    return coo_matrix((np.ones(len(rows), int), (rows, columns)), shape=(offset, count*dof)).tocsr()


def solve_step(world, cameras, correspondences, extent, fps, mapping, second, third,
               constraints=None, options=None, *, pose_reference=None, pose_weights=None, held=None, marks=None,
               support=None, kinematics=None):
    o = {**DEFAULTS, **(options or {})}; n = len(world); count = int(mapping.max()+1)
    if not count: return world.copy(), dict(nfev=0, variables=0, cost=0.)
    active = mapping >= 0; ids = np.maximum(mapping, 0); inv = np.linalg.inv(cameras)
    frame = correspondences['frame']; point = correspondences['local']; pixel = correspondences['pixels']
    wt = correspondences['weight']; K = correspondences['K']
    target_depth = correspondences.get('depth',np.zeros(len(frame)))
    surface_frame = correspondences.get('surface_frame', np.zeros(0, int))
    surface_local = correspondences.get('surface_local', np.zeros((0, 3)))
    surface_target = correspondences.get('surface_target', np.zeros(0))
    surface_weight = correspondences.get('surface_weight', np.zeros(0))
    constrained = kinematics is not None and kinematics.is_constrained
    if constrained:
        q0 = kinematics.q_from_poses(world, unwrap=True, clamp=False)
        q_group = np.zeros(count, dtype=np.float64)
        for g in range(count):
            g_ids = np.flatnonzero(mapping == g)
            q_group[g] = float(np.median(q0[g_ids])) if len(g_ids) else 0.0
        step_limit = (np.deg2rad(o['rotation_step_deg']) if kinematics.dof_type == 'hinge'
                      else max(float(o['translation_step']) * extent, 1e-4))
        lo = np.full(count, -step_limit, dtype=np.float64)
        hi = np.full(count, step_limit, dtype=np.float64)
        if kinematics.q_range is not None:
            q_lo, q_hi = kinematics.q_range
            for g in range(count):
                qg = q_group[g]
                if q_lo <= qg <= q_hi:
                    lo[g] = max(lo[g], q_lo - qg)
                    hi[g] = min(hi[g], q_hi - qg)
                elif qg < q_lo:
                    hi[g] = max(step_limit, q_hi - qg)
                    lo[g] = -1e-5
                else:
                    lo[g] = min(-step_limit, q_lo - qg)
                    hi[g] = 1e-5
                if hi[g] - lo[g] < 1e-6:
                    lo[g] -= 1e-5; hi[g] += 1e-5

        def decode(x):
            poses = world.copy()
            q = q0.copy()
            q[active] = q_group[ids[active]] + np.asarray(x, dtype=np.float64)[ids[active]]
            poses[active] = kinematics.poses_from_q(q[active])
            return poses
    else:
        parameter_mask=np.asarray(o.get('parameter_mask',[True]*6))
        if parameter_mask.shape!=(6,) or parameter_mask.dtype.kind!='b' or not parameter_mask.any():
            raise ValueError('parameter_mask needs six booleans and at least one enabled coordinate')
        free=np.flatnonzero(np.tile(parameter_mask,count))
        shared=[np.flatnonzero(mapping==group) for group in range(count)
                if np.count_nonzero(mapping==group)>1]

        def decode(x):
            full=np.zeros(count*6);full[free]=x
            delta = full.reshape(-1, 6)[ids].copy(); delta[~active] = 0.
            poses = world.copy()
            poses[:, :3, 3] += delta[:, :3]*extent
            poses[:, :3, :3] = Rotation.from_rotvec(delta[:, 3:]).as_matrix() @ world[:, :3, :3]
            if constraints is not None:
                projected = constraints.project(poses); poses[active] = projected[active]
                # A shared world pose remains one variable even if moving cameras
                # give each frame a different contact-ray projection direction.
                for group in shared:poses[group]=projected[group[0]]
            return poses

    def blocks(x):
        poses = decode(x); camera = inv@poses
        points = np.einsum('nij,nj->ni', camera[frame, :3, :3], point)+camera[frame, :3, 3]
        projected = np.einsum('nij,nj->ni', K[frame], points)
        xy = projected[:, :2]/np.maximum(projected[:, 2:], 1e-6)
        image = image_residual(xy,pixel,correspondences.get('segments'),correspondences.get('lines'),
                               correspondences.get('boxes'))/o['pixel_sigma']*wt[:, None]
        depth = ((points[:,2]-target_depth)/(extent*.04)*wt*o['depth_weight']*(target_depth>0))[:,None]
        depth = np.clip(depth,-.5,.5)  # Uncertain monocular depth cannot dominate source contours.
        prior = np.c_[(poses[:, :3, 3]-world[:, :3, 3])/extent,
                      Rotation.from_matrix(poses[:, :3, :3]@world[:, :3, :3].transpose(0, 2, 1)).as_rotvec()]*o['prior']
        accel, jerk = motion_terms(poses, extent, fps, second, third)
        result = [(image, frame[:, None]), (depth,frame[:,None]), (prior, np.arange(n)[:, None]),
                  (accel*o['acceleration'], second), (jerk*o['jerk'], third)]
        if o['surface_depth'] > 0 and len(surface_frame):
            z = np.einsum('nj,nj->n', camera[surface_frame, 2, :3], surface_local)+camera[surface_frame, 2, 3]
            r, weight = np.log(np.maximum(z, 1e-9)/surface_target), surface_weight
            if o['depth_mode'] == 'relative':   # profile only: remove each frame's weighted mean
                w2 = surface_weight**2
                total = np.bincount(surface_frame, w2, minlength=n)
                r = r-(np.bincount(surface_frame, w2*r, minlength=n)/np.maximum(total, 1e-12))[surface_frame]
                weight = surface_weight*(np.bincount(surface_frame, minlength=n) >= 8)[surface_frame]
            r = r/o['depth_sigma']
            result.append(((surface_residual(r)*weight*np.sqrt(o['surface_depth']))[:, None], surface_frame[:, None]))
        if pose_reference is not None:
            tether=np.c_[(poses[:,:3,3]-pose_reference[:,:3,3])/extent,
                         Rotation.from_matrix(poses[:,:3,:3]@pose_reference[:,:3,:3].transpose(0,2,1)).as_rotvec()]
            result.append((tether*np.asarray(pose_weights),np.arange(n)[:,None]))
        if held is not None and o['held'] > 0:
            result.append(((held_residual(poses, held)*np.sqrt(o['held']))[:, None], held['frame'][:, None]))
        if marks is not None and o['marks'] > 0:
            result.append((mark_residual(camera, marks, o['marks_sigma'], o['marks_facing'])*np.sqrt(o['marks']),
                           marks['frame'][:, None]))
        if not constrained and support is not None and o['support'] > 0 and (support['rest'] or support['pivot']):
            values, frames = support_rows(poses, support, o['support_rest'])   # hinges that saturate (support.py)
            result.append(((values*np.sqrt(o['support']))[:, None], frames))
        if constraints is not None: result.append((constraints.residual(poses), np.arange(n)[:, None]))
        return result

    def fun(x): return np.concatenate([values.ravel() for values, _ in blocks(x)])
    if constrained:
        initial = np.zeros(count, dtype=np.float64); layout = blocks(initial)
        pattern = sparsity(layout, mapping, count, dof=1)
        result = least_squares(fun, initial, jac_sparsity=pattern, bounds=(lo, hi),
                               max_nfev=o['inner_evaluations'], ftol=2e-4, xtol=2e-4, gtol=2e-4,
                               tr_options={'regularize': True, 'maxiter': 100, 'atol': 1e-4, 'btol': 1e-4})
        denom = np.maximum(np.maximum(np.abs(lo), np.abs(hi)), 1e-9)
        return decode(result.x), dict(nfev=result.nfev, variables=count, dof_type=kinematics.dof_type,
                                     cost=float(result.cost), optimality=float(result.optimality),
                                     success=bool(result.success), status=int(result.status),
                                     message=str(result.message), active_bounds=int(np.count_nonzero(result.active_mask)),
                                     max_bound_fraction=float(np.max(np.abs(result.x)/denom)))
    initial = np.zeros(len(free)); layout = blocks(initial)
    pattern = sparsity(layout, mapping, count, dof=6)
    bound = np.tile([o['translation_step']]*3+[np.deg2rad(o['rotation_step_deg'])]*3, count)
    bound=bound[free]
    result = least_squares(fun, initial, jac_sparsity=pattern[:,free], bounds=(-bound, bound),
                           max_nfev=o['inner_evaluations'], ftol=2e-4, xtol=2e-4, gtol=2e-4,
                           tr_options={'regularize': True, 'maxiter': 100, 'atol': 1e-4, 'btol': 1e-4})
    return decode(result.x), dict(nfev=result.nfev, variables=len(free), cost=float(result.cost),
                                 optimality=float(result.optimality), success=bool(result.success),
                                 status=int(result.status), message=str(result.message),
                                 active_bounds=int(np.count_nonzero(result.active_mask)),
                                 max_bound_fraction=float(np.max(abs(result.x)/bound)))


def score(world, rows, confidence, extent, fps, second, third, options, held=None, marks=None, flow=None, support=None):
    from .source import depth_cost
    valid = np.array([float(r['iou']) >= 0 for r in rows]); weights = confidence*valid
    source = np.array([max(0., 1-float(r['iou'])) for r in rows])
    a, j = motion_terms(world, extent, fps, second, third)
    # Average costs make convergence independent of clip length and point count.
    temporal = (options['acceleration']**2*np.sum(a*a)+options['jerk']**2*np.sum(j*j))/max(1, len(world))
    image = float(np.sum(source*weights)/max(weights.sum(), 1e-9))
    depth = 0.
    if options.get('depth_score', 0) > 0 and options.get('surface_depth', 0) > 0:
        relative = options.get('depth_mode', 'relative') == 'relative'
        cost = np.array([depth_cost(r.get('surface_model', np.zeros(0)), r.get('surface_target', np.zeros(0)),
                                    r.get('surface_weight', np.zeros(0)), options['depth_sigma'], relative) for r in rows])
        depth = options['depth_score']*float(np.sum(cost*confidence)/max(confidence.sum(), 1e-9))
    hold = 0.
    if held is not None and options.get('held_score', 0) > 0 and options.get('held', 0) > 0:
        hold = options['held_score']*float(np.sum(held_residual(world, held)**2)/max(held['weight'].sum(), 1e-9))
    mark = 0.
    if marks is not None and options.get('marks_score', 0) > 0 and options.get('marks', 0) > 0:
        r = mark_residual(marks['world_to_camera']@world, marks, options['marks_sigma'], options['marks_facing'])
        mark = options['marks_score']*float(np.sum(r**2)/max(marks['weight'].sum(), 1e-9))
    moved = 0.
    if flow is not None and options.get('flow_score', 0) > 0 and options.get('flow', 0) > 0:
        from .flow import residuals
        e = residuals(rows, flow, flow['world_to_camera']@world, flow['K'])/flow['sigma']
        moved = options['flow_score']*float(np.mean(2*(np.sqrt(1+e*e)-1))) if len(e) else 0.
    stand = 0.
    if support is not None and options.get('support_score', 0) > 0 and options.get('support', 0) > 0:
        stand = options['support_score']*support_cost(world, support, options.get('support_rest', DEFAULTS['support_rest']))
    return dict(total=image+temporal+depth+hold+mark+moved+stand, source=image, temporal=float(temporal), depth=depth,
                held=hold, marks=mark, flow=moved, support=stand,
                mean_iou=float(np.mean([float(r['iou']) for r in rows if float(r['iou']) >= 0])) if valid.any() else None)
