"""Reconstruct a visually diagnosed rotation window, then fit contact jointly.

References and axes are explicit, image-bound choices from the current run.
The module has no object categories, task frames, or implicit front directions.
"""
import numpy as np
from scipy.spatial.transform import Rotation, RotationSpline
from .solver import (timeline, Constraints, solve_step, DEFAULTS, protect_frames,
                     CONTACT_INTERIOR_FRACTION, project_fixed)


def rotation_bridge(z, interval, anchors, static=(), axis=None, reference=None, *,
                    absolute_translation=False, image_translation=False):
    """Absolute orientation interpolation with unchanged exterior pose samples.

    An explicitly trusted object axis can retain its measured motion while
    replacing the erroneous twist. Two exterior-adjacent samples protect seams.
    Static intervals are indivisible and use one selected world pose.
    """
    from .visual import relative_bridge, reference_orientation
    a,b=interval;n=len(z['poses_camera']);world=z['camera_to_world']@z['poses_camera']
    controls={int(f):z['camera_to_world'][f]@p for f,p in anchors.items()}
    shared=[]
    for lo,hi in static:
        selected=[f for f in controls if lo<=f<=hi]
        if not selected:continue
        if not a<=lo<=hi<=b:raise ValueError('Reconstruction must include the whole static interval')
        pose=controls[selected[0]]
        if any(not np.allclose(controls[f],pose,atol=1e-6,rtol=0) for f in selected):
            raise ValueError('Conflicting static reference poses')
        # Constant samples constrain the spline's boundary velocity as well as
        # its value. Overwriting a long static span after fitting only its two
        # endpoints creates an angular-velocity discontinuity at pickup.
        for f in range(lo,hi+1):controls[f]=pose
        shared.append((lo,hi,pose))
    for f in ([a,a+1] if a else [])+([b-1,b] if b<n-1 else []):
        if f in controls and not np.allclose(controls[f],world[f],atol=1e-8,rtol=0):
            raise ValueError('Expand window to put seams on trusted original poses')
        controls[f]=world[f]
    controls.setdefault(a,world[a]);controls.setdefault(b,world[b])
    ids=sorted(controls)
    if len(ids)<2:raise ValueError('Need at least two rotation controls')
    rotations=RotationSpline(ids,Rotation.from_matrix([controls[f][:3,:3] for f in ids]))(np.arange(a,b+1)).as_matrix()
    camera_anchors={f:np.linalg.inv(z['camera_to_world'][f])@p for f,p in controls.items()
                    if a<f<b or (f==0) or (f==n-1)}
    pc=relative_bridge(z,interval,camera_anchors)
    result=z['camera_to_world']@pc
    result[a:b+1,:3,:3]=rotations
    if absolute_translation:
        # Reinitialized depth keys must not inherit erroneous parent depth
        # excursions between them. PCHIP retains the displayed world positions
        # and avoids component overshoot, with the same exact seam controls.
        from scipy.interpolate import PchipInterpolator
        result[a:b+1,:3,3]=PchipInterpolator(ids,np.array([controls[f][:3,3] for f in ids]),
                                           axis=0)(np.arange(a,b+1))
        if image_translation:
            # Keep observed screen-space motion between sparse corrections;
            # absolute Cartesian interpolation erases reversals and extrema.
            # Depth is rebuilt from the displayed keys, so erroneous parent
            # depth cannot re-enter through a relative 3D correction.
            camera_controls=np.array([np.linalg.inv(z['camera_to_world'][f])@controls[f] for f in ids])
            original=z['poses_camera'][:,:3,3]
            target=camera_controls[:,:3,3]
            if np.any(original[a:b+1,2]<=0) or np.any(target[:,2]<=0):
                raise ValueError('Image/depth reconstruction requires positive camera depth')
            ray=original[:,:2]/original[:,2:]
            offsets=target[:,:2]/target[:,2:]-ray[ids]
            times=np.arange(a,b+1)
            xy=ray[a:b+1]+PchipInterpolator(ids,offsets,axis=0)(times)
            depth=np.exp(PchipInterpolator(ids,np.log(target[:,2]))(times))
            camera_translation=np.c_[xy,np.ones(len(xy))]*depth[:,None]
            cameras=z['camera_to_world'][a:b+1]
            result[a:b+1,:3,3]=(np.einsum('nij,nj->ni',cameras[:,:3,:3],camera_translation)
                                +cameras[:,:3,3])
    if axis is not None:
        if axis not in (0,1,2):raise ValueError('Invalid preserved object axis')
        # Interpolating SO(3), then projecting onto a varying trusted axis can
        # introduce a twist that none of the displayed controls requested.
        # Transport one common reference first, and interpolate only its SO(2)
        # twist. Identical reference choices therefore remain identical between
        # anchors even along a nonplanar axis path.
        from scipy.interpolate import PchipInterpolator
        bases={}
        for f in range(a,b+1):
            if reference is None:
                pair=np.stack([controls[ids[0]],world[f]])
                bases[f]=reference_orientation(pair,1,0,axis)
            else:bases[f]=reference_orientation(world,f,reference,axis)
        j,k=(axis+1)%3,(axis+2)%3
        twists=[]
        for f in ids:
            relative=bases[f].T@controls[f][:3,:3]
            twists.append(np.arctan2(relative[k,j]-relative[j,k],relative[j,j]+relative[k,k]))
        angles=PchipInterpolator(ids,np.unwrap(twists))(np.arange(a,b+1))
        unit=np.eye(3)[axis]
        for f,angle in zip(range(a,b+1),angles):
            result[f,:3,:3]=bases[f]@Rotation.from_rotvec(unit*angle).as_matrix()
    for f,p in controls.items():result[f]=p
    for lo,hi,p in shared:result[lo:hi+1]=p
    pc[a:b+1]=np.linalg.inv(z['camera_to_world'][a:b+1])@result[a:b+1]
    # Exact preservation rather than numerical camera roundtrip.
    for f in ([a,a+1] if a else [])+([b-1,b] if b<n-1 else []):pc[f]=z['poses_camera'][f]
    return pc


def tether_weights(mapping, anchors):
    """One pose prior per independent variable, with stronger viewed anchors."""
    weights=np.tile([30.,30.,30.,4.,4.,4.],(len(mapping),1))
    anchored=set(mapping[list(anchors)])
    for group in set(mapping[mapping>=0]):
        ids=np.flatnonzero(mapping==group)
        if group in anchored:weights[ids,3:]=12.
        weights[ids]/=np.sqrt(len(ids))
    return weights


def condition_path(z, target, windows, states, physics, active, fixed):
    """Seat observed support and connect its correction across unlabelled gaps.

    Hard support poses and selected airborne keys determine the correction.
    A relation starting or ending must not switch a translation offset on/off
    abruptly. No contact is invented in the intervening unlabelled interval;
    the ordinary full constraints and visual review still validate it.
    """
    from .session import exact_project
    from scipy.interpolate import PchipInterpolator
    cameras=z['camera_to_world'];world=cameras@target
    static=[(a,b) for a,b in states.get('static_intervals',[]) if active[a]]
    projected=exact_project(world,physics,active,static)
    support=set()
    for row in physics.relations:
        if row['hard'] and row.get('kind','gap') in ('gap','patch') and row['maximum'] is not None:
            support.update(np.flatnonzero(row['active']&active).tolist())
    result=world.copy()
    for a,b in windows:
        ids=sorted({a,b}|{f for f in support|set(fixed) if a<=f<=b})
        if len(ids)<2:continue
        delta=projected[ids,:3,3]-world[ids,:3,3]
        for i,f in enumerate(ids):
            if f in fixed or not active[f]:delta[i]=0.
        result[a:b+1,:3,3]+=PchipInterpolator(ids,delta,axis=0)(np.arange(a,b+1))
    result=exact_project(result,physics,active,static)
    interior=Constraints(physics,result,interior_fraction=CONTACT_INTERIOR_FRACTION).project(result)
    result[active]=interior[active]
    result[~active]=world[~active]
    return result


def condition_support(world,cameras,mapping,second,third,physics,extent,fps,guidance,*,auditor=None,progress=None,
                      initialization=False):
    """Make coupled support feasible while retaining reviewed image regions.

    Approximate image landmarks do not uniquely measure a six-DOF pose. Allow
    bounded joint adjustments before source-contour polishing, using the same
    solver, contact bands and original full-geometry audit.
    """
    from .session import exact_project
    from .polish import bound_change
    active=mapping>=0;frames=np.flatnonzero(active);inv=np.linalg.inv(cameras)
    reference=world.copy();history=[]
    # An unaccepted raw initialization has no previously reviewed pose to
    # protect. Its source associations and the unchanged physical audit remain
    # authoritative. Local visual edits retain their original tight bounds.
    weights=np.tile([2.,2.,2.,1.,1.,1.] if initialization else [20.,20.,20.,1.,1.,1.],(len(world),1))
    shared=[]
    for group in set(mapping[active]):
        ids=np.flatnonzero(mapping==group);weights[ids]/=np.sqrt(len(ids))
        if len(ids)>1:shared.append((int(ids[0]),int(ids[-1])))
    audit=auditor.audit if auditor is not None else physics.audit
    for iteration in range(3):
        if progress:progress(dict(stage='support_conditioning',iteration=iteration))
        constraints=Constraints(physics,world,frames=frames,interior_fraction=CONTACT_INTERIOR_FRACTION)
        before=float(np.linalg.norm(constraints.residual(constraints.project(world))))
        if before<1e-6:break
        # Hard bands must become feasible even when approximate image features
        # disagree slightly. Escalate only the initialization penalty; preserve
        # the authored bands and the independent original-vertex audit.
        penalty=16.**iteration if initialization else 1.
        for entry in constraints.rows:
            if entry[3]['hard']:entry[3]['weight']*=penalty
        candidate,solver=solve_step(world,cameras,guidance,extent,fps,mapping,second,third,constraints,
            dict(inner_evaluations=30,acceleration=32.,jerk=8.,translation_step=.2 if initialization else .02,
                 rotation_step_deg=15. if initialization else 5.,prior=.04),pose_reference=reference,pose_weights=weights)
        candidate[~active]=world[~active]
        candidate=exact_project(candidate,physics,active,shared)
        for entry in constraints.rows:
            if entry[3]['hard']:entry[3]['weight']/=penalty
        after=float(np.linalg.norm(constraints.residual(candidate)))
        row=dict(iteration=iteration,solver=solver,residual_before=before,residual_after=after,
                 hard_band_penalty=penalty)
        history.append(row)
        if not initialization:
            try:bound_change(inv@reference,inv@candidate,extent)
            except ValueError:
                row.update(accepted=False,reason='edit_bounds');break
        if after>before+1e-6:
            row.update(accepted=False,reason='support_residual');break
        measured=audit(inv@candidate)
        row.update(accepted=True,failed_frames=measured['failed_frames'])
        world=candidate
        if not measured['failed_frames']:break
    return world,history


def fit(z, target, windows, states, physics, source, obs, extent, anchors, *, auditor=None, guidance=None,
        fixed_anchors=(),progress=None,initialization=False,marks=None,flow=None):
    """Use the existing sparse contact-aware solver on the selected windows.

    Contact-projected poses enter BOTH image and temporal residuals. Tethers
    protect the selected rotation branch and reliable translation, not the old
    erroneous branch. Static groups remain one variable.
    """
    from .source import pack
    from .session import exact_project
    from .polish import environment_regressions, bound_change, newly_unphysical
    from ..workflow.object_continuity import anomaly_flags, new_anomalies, DEFAULTS as CONTINUITY
    static=states.get('static_intervals',[])
    target=target.copy()
    mapping,second,third=timeline(len(target),static,windows,halo=0,cuts=states.get('cuts',[]))
    seams=set()
    for a,b in windows:
        if a:seams.update([a,a+1])
        if b<len(target)-1:seams.update([b-1,b])
    fixed=set(fixed_anchors)
    for a,b in static:
        if any(a<=f<=b for f in fixed):fixed.update(range(a,b+1))
    # A seam can touch one frame of an expanded shared static variable.
    # Freeze its whole group; deleting only the seam would split that variable
    # and leave exterior static frames free to move.
    mapping=protect_frames(mapping,sorted(fixed|seams))
    active=mapping>=0;cameras=z['camera_to_world'];inv=np.linalg.inv(cameras)
    parent=cameras@z['poses_camera'];world=cameras@target
    # Seat every newly frozen variable, including seams and static groups, in
    # the same domain as the active samples. Exterior samples remain immutable.
    frozen=z['poses_camera'].copy()
    if fixed:frozen[sorted(fixed)]=target[sorted(fixed)]
    fixed_world=cameras@frozen
    seated=project_fixed(physics,fixed_world,fixed|seams,static)
    bound_change(fixed_world,seated,extent)
    shift=seated[:,:3,3]-fixed_world[:,:3,3]
    inside=np.zeros(len(target),bool)
    for a,b in windows:inside[a:b+1]=True
    if np.any(np.linalg.norm(shift[~inside],axis=1)>1e-9):
        raise ValueError('Expand window to seat the whole frozen static boundary in the contact interior')
    frozen[:,:3,3]+=np.einsum('nji,nj->ni',cameras[:,:3,:3],shift)
    fixed_world=cameras@frozen
    target[~active]=frozen[~active]
    world=condition_path(z,target,windows,states,physics,active,fixed|seams)
    support_initialization=[]
    if guidance is not None and not fixed_anchors:
        world,support_initialization=condition_support(world,cameras,mapping,second,third,physics,
            extent,float(z['fps']),guidance,auditor=auditor,progress=progress,initialization=initialization)
    # A changed orientation changes the image trajectory of every surface point
    # relative to the model origin. Re-seat translation against actual visible
    # source contours before imposing a tight cleanup tether on that origin.
    # This is initialization, not acceptance; keys, rotations and static spans
    # stay fixed and the final full-trajectory audits still apply.
    placement=[]
    if fixed_anchors:
        position_mapping=mapping.copy()
        for a,b in static:position_mapping[a:b+1]=-1
        for new,old in enumerate(sorted(set(position_mapping[position_mapping>=0]))):
            position_mapping[position_mapping==old]=new
        moving=np.flatnonzero(position_mapping>=0).tolist()
        for iteration in range(3):
            if progress:progress(dict(stage='source_position_initialization',iteration=iteration))
            rows=source.evaluate(inv@world,moving)
            corr=pack(rows,obs['K'],source.confidence,moving)
            candidate,report=solve_step(world,cameras,corr,extent,float(z['fps']),
                position_mapping,second,third,Constraints(physics,world,interior_fraction=CONTACT_INTERIOR_FRACTION),
                dict(inner_evaluations=24,translation_step=.2,rotation_step_deg=1e-5,
                     acceleration=8.,jerk=3.,pixel_sigma=1.5,depth_weight=0.,prior=.04),
                pose_reference=world,
                pose_weights=np.tile([2.,2.,2.,100.,100.,100.],(len(world),1)))
            candidate[position_mapping<0]=world[position_mapping<0]
            candidate[:,:3,:3]=world[:,:3,:3]
            measured=source.evaluate(inv@candidate,moving)
            before=np.mean([float(r.get('iou',-1.)) for r in rows]) if rows else -1.
            after=np.mean([float(r.get('iou',-1.)) for r in measured]) if measured else -1.
            new_flags=new_anomalies(candidate,world,extent,CONTINUITY,float(z['fps']))
            for f in states.get('cuts',[]):new_flags[max(0,f-2):min(len(world),f+2)]=False
            placement.append(dict(iteration=iteration,solver=report,
                                  mean_iou_before=float(before),mean_iou_after=float(after),
                                  new_temporal_jump_frames=np.flatnonzero(new_flags).tolist()))
            # Independent contour placement must not puncture the continuous
            # curve beside its fixed visual keys and leave a later expensive
            # seam pass to undo it. Joint source/temporal fitting follows.
            if after<before-1e-6 or new_flags.any():break
            shift=np.max(abs(candidate-world));world=candidate
            if shift<extent*1e-5:break
    reference=world.copy()
    # One static variable gets one prior, regardless of how long it is held.
    # Source visibility may supply only a few clear frames in that interval.
    weights=tether_weights(mapping,anchors)
    options={**DEFAULTS,'inner_evaluations':18,'translation_step':.02}
    confidence=source.confidence.copy();confidence[~active]=0.
    support=states.get('static_pose_support')
    if support is not None:
        for a,b in static:
            for f in range(a,b+1):
                if f not in support:confidence[f]=0.
    audit_poses=auditor.audit if auditor is not None else physics.audit
    parent_audit=audit_poses(z['poses_camera']);baseline=parent_audit['rows'];history=[]
    frames=np.flatnonzero(active).tolist()
    def new_jumps(poses):
        flags=new_anomalies(poses,parent,extent,CONTINUITY,float(z['fps']))
        for f in states.get('cuts',[]):flags[max(0,f-2):min(len(flags),f+2)]=False
        return int(flags.sum())
    for iteration in range(3):
        if progress:progress(dict(stage='source_joint_window_fit',iteration=iteration))
        rows=source.evaluate(inv@world,frames)
        constraints=Constraints(physics,world,interior_fraction=CONTACT_INTERIOR_FRACTION)
        correspondences=pack(rows,obs['K'],confidence,frames)
        if guidance is not None:
            if 'boxes' in guidance:
                correspondences['boxes']=np.concatenate([np.zeros((len(correspondences['frame']),4)),guidance['boxes']])
            if 'lines' in guidance:
                correspondences['lines']=np.r_[np.zeros(len(correspondences['frame']),bool),guidance['lines']]
            if 'segments' in guidance:
                correspondences['segments']=np.concatenate([
                    np.repeat(correspondences['pixels'][:,None,:],2,axis=1),guidance['segments']])
            for key in ('frame','local','pixels','weight','depth'):
                correspondences[key]=np.concatenate([correspondences[key],guidance[key]])
        if flow is not None:
            from .source import join
            from .flow import correspondences as flow_pairs
            correspondences=join(correspondences,flow_pairs(rows,flow,inv@world,obs['K'],frames,weight=options['flow']))
        from .support import plan
        candidate,report=solve_step(world,cameras,correspondences,extent,float(z['fps']),
            mapping,second,third,constraints,options,pose_reference=reference,pose_weights=weights,marks=marks,
            support=plan(physics,world,static,active))
        proposed=candidate;trials=[];accepted=False
        for fraction in (1.,.5,.25):
            candidate=world.copy()
            candidate[:,:3,3]+=fraction*(proposed[:,:3,3]-world[:,:3,3])
            turn=Rotation.from_matrix(proposed[:,:3,:3]@world[:,:3,:3].transpose(0,2,1)).as_rotvec()
            candidate[:,:3,:3]=Rotation.from_rotvec(fraction*turn).as_matrix()@world[:,:3,:3]
            candidate[~active]=fixed_world[~active]
            candidate=exact_project(candidate,physics,active,[(a,b) for a,b in static if active[a]])
            try:bound_change(inv@reference,inv@candidate,extent)
            except ValueError:
                trials.append(dict(fraction=fraction,reason='edit_bounds'));continue
            jumps=new_jumps(candidate)
            if jumps>new_jumps(world):
                trials.append(dict(fraction=fraction,reason='new_temporal_jump',count=jumps));continue
            audit=audit_poses(inv@candidate)
            failures=environment_regressions(baseline,audit['rows'],physics.tolerance)
            broken=newly_unphysical(parent_audit['failed_frames'],audit['failed_frames'])   # not what the parent had wrong
            if failures or broken:
                trials.append(dict(fraction=fraction,reason='physical',
                                   frames=broken or sorted({r['frame'] for r in failures if 'frame' in r})));continue
            accepted=True;trials.append(dict(fraction=fraction,accepted=True,new_jumps=jumps));break
        history.append(dict(iteration=iteration,solver=report,trials=trials))
        if not accepted:break
        delta=np.max(abs(candidate-world));world=candidate
        if delta<1e-6:break
    pc=inv@world;pc[~active]=frozen[~active]
    if fixed:pc[sorted(fixed)]=target[sorted(fixed)]
    conditioned=inv@reference
    conditioned[~active]=frozen[~active]
    if fixed:conditioned[sorted(fixed)]=target[sorted(fixed)]
    return pc,dict(history=history,source_position_initialization=placement,
                  support_initialization=support_initialization,
                  active_frames=np.flatnonzero(active).tolist(),
                  _conditioned_poses_camera=conditioned,
                  seams=sorted(seams),tether_weights=weights[0].tolist(),anchor_rotation_weight=12.,
                  contact_interior_fraction=CONTACT_INTERIOR_FRACTION,fixed_anchors=sorted(fixed))


def sweep(physics, poses, windows, extent, parent=None):
    """Adaptive subframe audit of linear/Slerp playback, retaining raw gaps.

    Samples use the existing geometric penetration tolerance. Contact bands are
    assessed only where their declaration is continuous across both endpoints.
    This is sampled geometry checking, not continuous collision certification.
    parent: the poses the candidate edits; a pair of frames both of which it
    keeps plays back as the parent does and is not the candidate's to answer
    for (kept frames 1e-7 over the tolerance refused a lean).
    """
    from scipy.spatial.transform import Slerp
    world=physics.cameras@poses;rows=[]
    pairs=sorted({f for a,b in windows for f in range(max(0,a-1),min(len(poses)-1,b+1))})
    if parent is not None:
        pairs=[f for f in pairs if np.abs(poses[f:f+2]-parent[f:f+2]).max()>1e-12]
    for f in pairs:
        angle=Rotation.from_matrix(world[f,:3,:3].T@world[f+1,:3,:3]).magnitude()
        travel=np.linalg.norm(world[f+1,:3,3]-world[f,:3,3])+extent*angle
        count=min(32,max(2,int(np.ceil(travel/max(physics.tolerance,extent*.002)))))
        curve=Slerp([0.,1.],Rotation.from_matrix(world[[f,f+1],:3,:3]))
        continuous={r['name'] for r in physics.relations if r['active'][f] and r['active'][f+1]}
        for u in np.arange(1,count)/count:
            p=world[f].copy();p[:3,:3]=curve(u).as_matrix()
            p[:3,3]=(1-u)*world[f,:3,3]+u*world[f+1,:3,3]
            m=physics.measure(f,np.linalg.inv(physics.cameras[f])@p,full=True)
            contacts=[r for r in m['environment_contacts'] if r['name'] in continuous and r['hard']]
            violation=max([r['violation'] for r in contacts]+[0.])
            rows.append(dict(frame=f,fraction=float(u),max_penetration=m['max_environment_penetration'],
                             maximum_relation_violation=violation,
                             passed=bool(max(violation,m['max_environment_penetration'])<=physics.tolerance+1e-7)))
    return dict(samples=len(rows),maximum_penetration=max([r['max_penetration'] for r in rows]+[0.]),
                maximum_relation_violation=max([r['maximum_relation_violation'] for r in rows]+[0.]),
                failures=[r for r in rows if not r['passed']],tolerance=physics.tolerance,
                interpolation='linear translation / Slerp rotation',scope='Adaptive subframe samples, all original mesh vertices')


SEAM_REACH = (2/15, 4/15, 6/15)   # seconds: how far from a jump a seam repair may move frames, tried in turn (4, 8 and
                                  # 12 frames at 30 frames a second)


def repair_seams(z, poses, affected, states, physics, auditor, extent, *, protected=(), rotation_locked=False, marks=None):
    """Repair diagnosed acceleration around the current, visually chosen path.

    A corrected pose must not be pulled back toward an erroneous parent branch
    merely because the parent was smooth. The existing constrained SE(3) solver
    connects nearby samples while holding viewed keys and static spans fixed.
    """
    from ..workflow.object_continuity import anomaly_flags, new_anomalies, DEFAULTS as CONTINUITY
    from .polish import environment_regressions, newly_unphysical
    from .session import exact_project
    from .support import plan
    cameras=z['camera_to_world'];world=cameras@poses
    n=len(world);active=np.zeros(n,bool);active[affected]=True
    boundaries=(np.flatnonzero(active & ~np.r_[False,active[:-1]]).tolist()
                +np.flatnonzero(active & ~np.r_[active[1:],False]).tolist())
    fixed=set(protected)|set(boundaries)
    affected_set=set(affected)
    static=states.get('static_intervals',[])
    for a,b in static:
        if affected_set.intersection(range(a,b+1)):fixed.update(range(a,b+1))
    seated=project_fixed(physics,world,fixed,static)
    from .polish import bound_change
    bound_change(world,seated,extent)
    if np.any(np.linalg.norm(seated[~active,:3,3]-world[~active,:3,3],axis=1)>1e-9):
        raise ValueError('Expand affected interval to seat the whole frozen static boundary in the contact interior')
    poses=poses.copy()
    poses[:,:3,3]+=np.einsum('nji,nj->ni',cameras[:,:3,:3],seated[:,:3,3]-world[:,:3,3])
    parent=cameras@z['poses_camera'];world=cameras@poses
    inv=np.linalg.inv(z['camera_to_world']);n=len(world)
    def flags(w):
        bad=new_anomalies(w,parent,extent,CONTINUITY,float(z.get('fps',30.)))
        for f in states.get('cuts',[]):bad[max(0,f-2):min(n,f+2)]=False
        return np.flatnonzero(bad)
    bad=flags(world);history=[]
    if not len(bad):return poses,dict(attempts=history,remaining_frames=[])
    active[boundaries]=False
    for a,b in states.get('static_intervals',[]):active[a:b+1]=False
    if protected:active[list(protected)]=False
    parent_audit=auditor.audit(z['poses_camera']);original=parent_audit['rows'];initial=world.copy()
    empty=dict(frame=np.empty(0,int),local=np.empty((0,3)),pixels=np.empty((0,2)),
               weight=np.empty(0),K=np.tile(np.eye(3),(n,1,1)))
    _,second,third=timeline(n,cuts=states.get('cuts',[]))
    from .. import object_units as units
    for radius in (units.frames(seconds,float(z.get('fps',30.))) for seconds in SEAM_REACH):
        distance=np.min(abs(np.arange(n)[:,None]-bad[None,:]),axis=1)
        movable=active&(distance<radius)
        mapping=np.full(n,-1,int);mapping[movable]=np.arange(movable.sum())
        candidate=world.copy()
        for iteration in range(3):
            # Re-solving a converged fixed-weight problem cannot remove a
            # remaining jump at a protected key. Increase the temporal penalty,
            # while retaining the same pose bounds, exact keys and physical
            # checks. The audit threshold itself is never relaxed.
            temporal_scale=4.**iteration
            candidate,solver=solve_step(candidate,z['camera_to_world'],empty,extent,float(z.get('fps',30.)),
                mapping,second,third,Constraints(physics,candidate,interior_fraction=CONTACT_INTERIOR_FRACTION),
                dict(inner_evaluations=30,acceleration=64.*temporal_scale,jerk=16.*temporal_scale,
                     translation_step=.04,rotation_step_deg=5.,prior=.04,
                     parameter_mask=[True]*3+[not rotation_locked]*3),
                pose_reference=world,pose_weights=np.tile([20.,20.,20.,8.,8.,8.],(n,1)),marks=marks,
                support=plan(physics,candidate,states.get('static_intervals',[]),movable))
            candidate[~movable]=world[~movable]
            candidate=exact_project(candidate,physics,movable,[])
            remaining=flags(candidate)
            row=dict(radius=radius,iteration=iteration,temporal_scale=temporal_scale,solver=solver,
                     remaining_frames=remaining.tolist(),accepted=False)
            history.append(row)
            if len(remaining)>=len(bad):continue
            measured=auditor.audit(inv@candidate)
            if (newly_unphysical(parent_audit['failed_frames'],measured['failed_frames'])
                    or environment_regressions(original,measured['rows'],physics.tolerance)):continue
            row['accepted']=True;world=candidate;bad=remaining
            if not len(bad):break
        if not len(bad):break
    output=inv@world
    if rotation_locked:output[:,:3,:3]=poses[:,:3,:3]
    unchanged=np.max(abs(world-initial),axis=(1,2))<1e-12;output[unchanged]=poses[unchanged]
    return output,dict(attempts=history,remaining_frames=bad.tolist(),
                       changed_frames=np.flatnonzero(~unchanged).tolist())
