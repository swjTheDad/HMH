"""Viewed image targets drive the existing rigid-pose solver, then local cleanup."""
from pathlib import Path
import numpy as np
from ..workflow.io import read, write
from .solver import solve_step, timeline, Constraints, CONTACT_INTERIOR_FRACTION, project_fixed
from .storage import digest


def pose_reference_weights(mapping):
    """One pose tether per independent variable, including shared static poses."""
    weights=np.tile([8.,8.,8.,6.,6.,6.],(len(mapping),1))
    for group in np.unique(mapping[mapping>=0]):
        ids=np.flatnonzero(mapping==group)
        weights[ids]/=np.sqrt(len(ids))
    return weights


def image_guidance(vertices, faces, z, moves, K, size):
    """Bind viewed targets to surface hits or explicit local model landmarks."""
    from ..geometry import ray_pick
    rows=[]
    for index,move in enumerate(moves):
        f=move['frame']
        if type(f) is not int or not 0<=f<len(z['poses_camera']):
            raise ValueError('Invalid target frame')
        if sum(k in move for k in ('to_xy','to_segment','to_line','to_box'))!=1:
            raise ValueError('Choose a measured point, segment, supporting line or admissible box')
        box=np.asarray(move.get('to_box',[0,0,0,0]),float)
        if box.shape!=(4,) or ('to_box' in move and (np.any(box[2:]<=box[:2]) or
                np.any(box[:2]<0) or np.any(box[2:]>=size))):
            raise ValueError('Admissible box must be nonempty and inside the source image')
        point=(box[:2]+box[2:])/2 if 'to_box' in move else move.get('to_xy')
        segment=np.asarray(move.get('to_line',move.get('to_segment',[point]*2)),float)
        if segment.shape!=(2,2) or not np.isfinite(segment).all() or np.any(segment<0) or np.any(segment>=size):
            raise ValueError('Target must be inside the original source image')
        target=segment.mean(0)
        unbounded='to_line' in move
        if unbounded and np.linalg.norm(segment[1]-segment[0])<1.:
            raise ValueError('A supporting line needs two distinct observed pixels')
        weight=float(move.get('confidence',1.))
        if not 0<weight<=1:raise ValueError('Target confidence must be in (0,1]')
        reference=move.get('reference_frame',f)
        if type(reference) is not int or not 0<=reference<len(z['poses_camera']):
            raise ValueError('Invalid marker reference frame')
        if ('from_xy' in move)==('local_point' in move):
            raise ValueError('Choose one surface pixel or explicit local model landmark')
        if 'local_point' in move:
            # Interior geometric landmarks (for example the centre of a face)
            # are different from a view-dependent visible surface intersection.
            # Coordinates use the already scaled object's local/source units.
            local=np.asarray(move['local_point'],float)
            if (local.shape!=(3,) or not np.isfinite(local).all()
                    or np.any(local<vertices.min(0)-1e-8) or np.any(local>vertices.max(0)+1e-8)):
                raise ValueError('Local model landmark must lie within the scaled mesh bounds')
            marker=dict(kind='local_landmark',local_point=local.tolist())
        else:
            try:marker=ray_pick(vertices,faces,K[reference],z['poses_camera'][reference],move['from_xy'])
            except ValueError as error:
                raise ValueError(f'Move {index}, frame {f}, from_xy={move["from_xy"]}: {error}') from error
            local=(vertices[faces[marker['face']]]*np.asarray(marker['barycentric'])[:,None]).sum(0)
        rows.append(dict(frame=f,reference_frame=reference,local=local.tolist(),pixel=target.tolist(),segment=segment.tolist(),
                         confidence=weight,marker=marker,line=unbounded,box=box.tolist()))
    if not rows:raise ValueError('Supply viewed image moves, including points to preserve')
    return dict(frame=np.array([r['frame'] for r in rows],int),
                local=np.array([r['local'] for r in rows]),pixels=np.array([r['pixel'] for r in rows]),
                weight=4*np.sqrt([r['confidence'] for r in rows]),depth=np.zeros(len(rows)),K=K,
                segments=np.array([r['segment'] for r in rows]),
                lines=np.array([r['line'] for r in rows],bool),
                boxes=np.array([r['box'] for r in rows])),rows


def target_errors(poses, guidance):
    f=guidance['frame'];v=np.einsum('nij,nj->ni',poses[f,:3,:3],guidance['local'])+poses[f,:3,3]
    uv=np.einsum('nij,nj->ni',guidance['K'][f],v)
    from .solver import image_residual
    return np.linalg.norm(image_residual(uv[:,:2]/np.maximum(uv[:,2:],1e-8),
                          guidance['pixels'],guidance.get('segments'),guidance.get('lines'),
                          guidance.get('boxes')),axis=1).tolist()


def fit_target_keys(z, guidance, physics, extent, *, iterations=3, source=None, local=False):
    """Initialize displayed hypotheses from persistent, viewed mesh markers.

    Image fitting resolves position/orientation before contact projection; the
    existing constrained solver then refines the same targets. No result is
    selected here. Alternatives must be displayed and the continuous edit
    separately reconstructed, audited and reviewed.
    """
    if type(iterations) is not int or not 1<=iterations<=8:
        raise ValueError('Use 1-8 target initialization passes per stage')
    guidance=dict(guidance,lines=guidance.get('lines',np.zeros(len(guidance['frame']),bool)))
    guidance.setdefault('boxes',np.zeros((len(guidance['frame']),4)))
    frames=sorted(set(guidance['frame'].tolist()))
    mapping,second,third=timeline(len(z['poses_camera']),(),[[f,f] for f in frames],halo=0)
    cameras=z['camera_to_world'];inv=np.linalg.inv(cameras);world=cameras@z['poses_camera']
    history=[];reference=world.copy()
    for stage in ('image','contact')+(('source',) if source is not None else ()):
        if stage=='contact':
            for f in frames:world[f]=cameras[f]@physics.project_pose(f,inv[f]@world[f],projection='contact_ray')
        for iteration in range(iterations):
            correspondences=guidance
            if stage=='source':
                from .source import pack
                rows=source.evaluate(inv@world,frames)
                contour=pack(rows,source.obs['K'],source.confidence,frames)
                # Source contours use observation resolution; authored points
                # use original pixels. Convert before sharing one camera model.
                ratio=(guidance['K'][:,[0,1],[0,1]]/
                       source.obs['K'][:,[0,1],[0,1]])
                pixels=contour['pixels']*ratio[contour['frame']]
                contour.update(K=guidance['K'],pixels=pixels,
                               segments=np.repeat(pixels[:,None,:],2,axis=1),
                               lines=np.zeros(len(pixels),bool),boxes=np.zeros((len(pixels),4)))
                correspondences=dict(guidance)
                for key in ('frame','local','pixels','weight','depth','segments','lines','boxes'):
                    correspondences[key]=np.concatenate([guidance[key],contour[key]])
            constraints=(Constraints(physics,world,frames=frames,interior_fraction=CONTACT_INTERIOR_FRACTION)
                         if stage!='image' else None)
            # Reinitializing an unaccepted orientation must not lose its hard
            # support again during source contour fitting. Ordinary bounded
            # local key edits retain their existing objective.
            penalty=(256. if stage=='source' else 16.**iteration) if not local and constraints is not None else 1.
            if constraints is not None:
                for entry in constraints.rows:
                    if entry[3]['hard']:entry[3]['weight']*=penalty
            world,report=solve_step(world,cameras,correspondences,extent,float(z['fps']),mapping,second,third,
                # Fit inside the declared band. At an exact boundary a later
                # support projection can leave another region a few numerical
                # steps outside contact, even though the orientation is right.
                # The original physical bounds remain unchanged for the audit.
                constraints,
                dict(inner_evaluations=50,rotation_step_deg=30.,translation_step=.2,
                     acceleration=0.,jerk=0.,prior=.04),
                pose_reference=reference if local else None,
                pose_weights=np.tile([8.,8.,8.,6.,6.,6.],(len(world),1)) if local else None)
            errors=target_errors(inv@world,guidance)
            history.append(dict(stage=stage,iteration=iteration,solver=report,errors_pixels=errors,
                                hard_band_penalty=penalty))
            if stage!='source' and max(errors)<1e-3:
                if stage=='image' or all(physics.measure(f,(inv@world)[f],full=True)['physical_valid'] for f in frames):break
    output=z['poses_camera'].copy();output[frames]=(inv@world)[frames]
    # The final source fit can leave a small translation-only contact error.
    # Reuse bounded seating before rendering the hypothesis, so the reviewer
    # sees the same feasible pose that will become the protected anchor.
    from .polish import seat
    physical=[]
    for f in frames:
        measured=physics.measure(f,output[f],full=True)
        if not measured['physical_valid']:
            output[f]=seat(physics,f,output[f],extent)
            measured=physics.measure(f,output[f],full=True)
        physical.append(dict(frame=f,**measured))
    world=cameras@output
    seated=project_fixed(physics,world,frames)
    from .polish import bound_change
    bound_change(world,seated,extent)
    output[:,:3,3]+=np.einsum('nji,nj->ni',cameras[:,:3,:3],seated[:,:3,3]-world[:,:3,3])
    physical=[dict(frame=f,**physics.measure(f,output[f],full=True)) for f in frames]
    return output,dict(history=history,frames=frames,continuous=False,accepted=False,local=local,
                       errors_pixels=target_errors(output,guidance),
                       physical=physical)


def adjust(root,request):
    import cv2
    import trimesh
    from .work import viewed, load, packet_frames
    from .visual import parent, relative_bridge
    from .polish import publish, bound_change
    from ..workflow.object_environment import EnvironmentPriors
    from ..workflow.object_visual import span
    root=Path(root).resolve()
    r=read(request) if isinstance(request,(str,Path)) else dict(request)
    mode=r.get('mode','position');cleanup=r.get('cleanup','audit')
    if mode not in ('position','pose') or cleanup not in ('audit','joint'):
        raise ValueError('Choose mode position/pose and cleanup audit/joint')
    if mode=='position' and cleanup=='joint':
        raise ValueError('Position-only edits use audit cleanup to keep rotations fixed')
    anchor_policy=r.get('anchor_policy','fixed_pose')
    if anchor_policy not in ('fixed_pose','image_regions'):
        raise ValueError('Choose fixed_pose or image_regions anchor policy')
    if anchor_policy=='image_regions' and cleanup!='joint':
        raise ValueError('Image-region anchors require joint cleanup')
    fit_options=dict(r.get('fit_options',{}))
    if set(fit_options)-{'inner_evaluations','iterations'}:
        raise ValueError('Unknown key fit option')
    fit_options={**dict(inner_evaluations=16,iterations=2),**fit_options}
    for key,maximum in [('inner_evaluations',128),('iterations',8)]:
        if type(fit_options[key]) is not int or not 1<=fit_options[key]<=maximum:
            raise ValueError('Bounded positive integer key fit option required: '+key)
    packet=viewed(root,r);w=load(root)
    if r.get('run'):        # a candidate run (a mirrored branch, say) instead of the selected best: the packet shows it
        from .review import resolve_run
        run=resolve_run(root,r['run'])
        if Path(packet['run']).resolve()!=run:raise ValueError('The decision packet shows another run than the one to adjust')
        source=run/'object_motion.npz'
    elif not w['best'] or w['best']['motion']['sha256'] not in (
            packet['motion_sha256'],packet.get('best_motion',{}).get('sha256')):
        raise ValueError('Direct adjustments need viewed evidence of the selected best (or name the viewed run)')
    else:source=w['best']['motion']['path']
    if not str(r.get('goal','')).strip() or not str(r.get('preserve','')).strip():
        raise ValueError('Describe the visible goal and what to preserve')
    _,p,motion,z=parent(root,source)
    states=read(p['states']);n=len(z['poses_camera'])
    if 'windows' in r and 'range' in r:raise ValueError('Choose disjoint windows or one range')
    windows=[span(dict(range=w),n,states.get('cuts',[])) for w in r['windows']] if 'windows' in r else [span(r,n,states.get('cuts',[]))]
    if not windows or any(a1<=b0 for (a0,b0),(a1,b1) in zip(sorted(windows),sorted(windows)[1:])):
        raise ValueError('Edit windows must be nonempty and disjoint')
    frames=sorted({m['frame'] for m in r['moves']})
    displayed=set(frames)|{m.get('reference_frame',m['frame']) for m in r['moves']}
    if not displayed<=packet_frames(packet):raise ValueError('View every authored target and marker reference frame')
    if any(not any(a<=f<=b and not (f==a and a>0) and not (f==b and b<n-1)
                   for a,b in windows) for f in frames):
        raise ValueError('Targets must be inside fixed window boundaries')
    cap=cv2.VideoCapture(p['video']);W,H=int(cap.get(3)),int(cap.get(4));cap.release()
    with np.load(p['observations']) as obs:oh,ow=obs['masks'].shape[1:]
    K=z['intrinsics'].copy();K[:,0]*=W/ow;K[:,1]*=H/oh
    mesh=trimesh.load(p['mesh'],process=False,force='mesh')
    vertices=np.asarray(mesh.vertices)*float(z['scale']);extent=float(np.ptp(vertices,axis=0).max())
    guidance,markers=image_guidance(vertices,np.asarray(mesh.faces),z,r['moves'],K,np.array([W,H]))
    physics=EnvironmentPriors(p['environment_priors'],mesh,float(z['scale']),z['camera_to_world'])
    mapping,second,third=timeline(n,states.get('static_intervals',[]),[[f,f] for f in frames],halo=0,cuts=states.get('cuts',[]))
    from ..kinematics import load_episode_kinematics
    kin = load_episode_kinematics(read(p['handoff']))
    constrained = kin is not None and kin.is_constrained
    world=z['camera_to_world']@z['poses_camera'];inv=np.linalg.inv(z['camera_to_world'])
    history=[]
    reference=world.copy()
    weights=pose_reference_weights(mapping)
    for _ in range(fit_options['iterations']):
        candidate,report=solve_step(world,z['camera_to_world'],guidance,extent,float(z['fps']),
            mapping,second,third,Constraints(physics,world,frames=np.flatnonzero(mapping>=0)),
            dict(inner_evaluations=fit_options['inner_evaluations'],rotation_step_deg=15.,translation_step=.04,
                 acceleration=0.,jerk=0.,prior=.2,
                 parameter_mask=[True]*3+[mode=='pose']*3),
            pose_reference=reference,pose_weights=weights,kinematics=kin)
        before_errors=target_errors(inv@world,guidance)
        after_errors=target_errors(inv@candidate,guidance)
        before=np.mean(before_errors)
        after=np.mean(after_errors)
        history.append(dict(**report,before_pixels=before,after_pixels=after,
                            before_max_pixels=max(before_errors),after_max_pixels=max(after_errors)))
        if after>=before-1e-3:break
        world=candidate
        if max(after_errors)<1.:break
    anchors={f:(inv@world)[f] for f in frames}
    proposed=z['poses_camera'].copy()
    for a,b in windows:
        keys={f:p for f,p in anchors.items() if a<=f<=b}
        if not keys:raise ValueError('Every edit window needs an observed target')
        if constrained:
            q_base = kin.q_from_poses(z['camera_to_world'][a:b+1] @ z['poses_camera'][a:b+1], unwrap=True, clamp=False)
            ctrl_f = sorted({a, b, *keys.keys()})
            ctrl_q = []
            for cf in ctrl_f:
                if cf in keys:
                    ctrl_q.append(kin.q_from_pose(z['camera_to_world'][cf] @ keys[cf], clamp=True))
                else:
                    ctrl_q.append(float(q_base[cf - a]))
            q_interp = np.interp(np.arange(a, b + 1, dtype=float), np.asarray(ctrl_f, dtype=float), np.asarray(ctrl_q, dtype=float))
            proposed[a:b+1] = inv[a:b+1] @ kin.poses_from_q(q_interp)
        else:
            proposed[a:b+1]=relative_bridge(z,(a,b),keys)[a:b+1]
    if mode=='position' and not constrained:proposed[:,:3,:3]=z['poses_camera'][:,:3,:3]
    affected={f for a,b in windows for f in range(a,b+1)}
    for lo,hi in states.get('static_intervals',[]):
        picked=[f for f in frames if lo<=f<=hi]
        if picked:
            if not any(a<=lo<=hi<=b for a,b in windows):raise ValueError('Include the complete authored static phase')
            proposed[lo:hi+1]=inv[lo:hi+1]@world[picked[0]]
            affected.update(range(lo,hi+1))
    try:bound_change(z['poses_camera'],proposed,extent)
    except ValueError as error:  # keep the rejected fit, so the turn or shift that broke the bound can be seen
        from .polish import change
        angle,translation=change(z['poses_camera'],proposed)
        rejected=dict(request=r,error=str(error),anchor_fit=history,key_poses={str(f):pose.tolist() for f,pose in anchors.items()},
                      target_pixels=dict(before=target_errors(z['poses_camera'],guidance),fitted=target_errors(proposed,guidance)),
                      frames=[dict(frame=f,turn_deg=float(angle[f]),shift_extent=float(translation[f]/extent))
                              for f in sorted(affected)])
        path=root/'adjust_rejected'/(digest(rejected)[:16]+'.json');write(path,rejected)
        raise ValueError(f'{error}; the rejected fit: {path}') from None
    # Convert only target coordinates to the numerical observation resolution.
    ratio=np.array([ow/W,oh/H])
    numeric=dict(guidance,K=z['intrinsics'],pixels=guidance['pixels']*ratio,
                 segments=guidance['segments']*ratio,boxes=guidance['boxes']*np.tile(ratio,2))
    authored=dict(r,operation='image_adjust',markers=markers,anchor_fit=history)
    result=publish(root,z,proposed,motion,[authored],sorted(affected),
        reconstruction=([dict(interval=[a,b],anchors=[f for f in frames if a<=f<=b],
                              kind='image_adjust',preserve_anchors=anchor_policy=='fixed_pose',
                              anchor_policy=anchor_policy) for a,b in windows]
                        if cleanup=='joint' else None),
        guidance=numeric,rotation_locked=mode=='position',
        protected_frames=frames if anchor_policy=='fixed_pose' else ())
    run=Path(result['run'])
    with np.load(run/'proposal.npz') as output:
        feedback=dict(goal=r['goal'],preserve=r['preserve'],markers=markers,
            before_pixels=target_errors(z['poses_camera'],guidance),
            authored_pixels=target_errors(proposed,guidance),
            result_pixels=target_errors(output['poses_camera'],guidance),anchor_fit=history)
    path=run/'image_targets.json'
    if path.exists():
        if read(path)!=feedback:raise ValueError('Immutable image-target record differs')
    else:write(path,feedback)
    return dict(result,image_targets=str(path),
                next='compare the parent and proposal; explicitly select only after viewing')
