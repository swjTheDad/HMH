"""Bounded post-polish checks using the original source and environment models."""
from pathlib import Path
import time
import json
import numpy as np
from scipy.spatial.transform import Rotation
from ..workflow.io import read, write, locked
from .storage import sha, digest, code_identity, complete, verified_manifest, source_identity, physics_identity
from .session import inputs
from .solver import DEFAULTS, timeline, score, project_fixed
from .source import Source
from .physics import Audit


def change(before, after):
    """Per-frame turn (degrees) and shift between two pose sequences."""
    return (np.rad2deg(Rotation.from_matrix(before[:,:3,:3].transpose(0,2,1)@after[:,:3,:3]).magnitude()),
            np.linalg.norm(after[:,:3,3]-before[:,:3,3],axis=1))


def bound_change(before, after, extent):
    angle,translation=change(before,after)
    turned,shifted=np.flatnonzero(angle>45.+1e-6),np.flatnonzero(translation>extent*.1+1e-9)
    if len(turned) or len(shifted):
        parts=[f'turn up to {angle[turned].max():.1f} deg at {turned.tolist()}' if len(turned) else '',
               f'shift up to {translation[shifted].max()/extent:.3f} extent at {shifted.tolist()}' if len(shifted) else '']
        raise ValueError('Correction exceeds local polish bounds (45 degrees / 0.1 object extent): '
                         +'; '.join(p for p in parts if p)+' (indices into the given poses); inspect upstream')


def seat(physics, frame, pose, extent):
    """Small translation to retain declared support/clearance after a visual turn."""
    proposed=physics.project_pose(frame,pose,projection='normal')
    distance=float(np.linalg.norm(proposed[:3,3]-pose[:3,3]))
    if distance>extent*.03:
        proposed[:3,3]=pose[:3,3]+(proposed[:3,3]-pose[:3,3])*(extent*.03/distance)
    before=physics.measure(frame,pose,full=True);after=physics.measure(frame,proposed,full=True)
    if after['environment_loss']<before['environment_loss'] and not environment_regressions([before],[after],physics.tolerance):
        return proposed
    return pose.copy()


def newly_unphysical(before, after):
    """The frames that are physical in `before` and not in `after` (the failed frames of the parent's audit and of an
    edit's). An edit answers for what it breaks, not for frames its parent already had wrong elsewhere: a solve can hand
    on a run with a stretch it could not make physical (reported), and the edits that mend it one stretch at a time must
    not be refused for the stretches still to do."""
    return sorted(set(after) - set(before))


def environment_regressions(before, after, tolerance):
    """Protect collision barriers and valid contacts; improve existing contact errors."""
    issues=[];contact_before=[];contact_after=[]
    for f,(a,b) in enumerate(zip(before,after)):
        for name,depth in b['box_penetrations'].items():
            if depth>max(tolerance,a['box_penetrations'].get(name,0.))+1e-6:
                issues.append(dict(frame=b.get('frame',f),kind='collision',name=name))
        original={r['name']:r for r in a['environment_contacts']}
        for row in b['environment_contacts']:
            if not row['hard']:continue
            old=original[row['name']]['violation'];new=row['violation']
            if row['kind']=='barrier':
                if new>old+1e-6:issues.append(dict(frame=b.get('frame',f),kind='barrier',name=row['name']))
            else:
                contact_before.append(old);contact_after.append(new)
                if old<=1e-7 and new>1e-7:
                    issues.append(dict(frame=b.get('frame',f),kind='lost_contact_or_clearance',name=row['name']))
    if contact_after and (max(contact_after)>max(contact_before)+1e-6 or
                         np.sum(np.square(contact_after))>np.sum(np.square(contact_before))+1e-10):
        issues.append(dict(kind='contact_error_increased'))
    return issues


def publish(root,z,proposed,motion,answers,affected,*,reconstruction=None,guidance=None,rotation_locked=False,
            protected_frames=(), lock_outside=False):
    """Audit every frame, then publish either the bounded edit or unchanged parent."""
    import trimesh
    from ..render import Renderer
    from ..workflow.object_environment import EnvironmentPriors
    from ..workflow.object_continuity import metrics, anomaly_flags, new_anomalies, DEFAULTS as CONTINUITY
    from .diagnostics import review_windows, silhouette_warnings
    root=Path(root);started=time.monotonic();s,p=inputs(root);n=len(proposed)
    from .work import references, binding, cumulative as cumulative_checks
    from .observations import evidence, marks as surface_marks, consistency
    from . import flow as surface_flow, support as standing
    _,surface=evidence(root)
    moving=sha(surface_flow.path(root)) if surface_flow.path(root).is_file() else None
    identity=digest([s['identity'],sha(motion),answers,reconstruction,rotation_locked,list(protected_frames),lock_outside,
                     code_identity('obj_retarget.object_refinement.polish:publish','obj_retarget.object_refinement.visual'),
                     {k:binding(v) for k,v in references(root,p).items()}]+([surface] if surface else [])+([moving] if moving else []))
    out=root/'runs'/identity[:20]
    with locked(root/'solve.lock'):
        if (out/'result.json').exists():
            result=verified_manifest(out/'result.json')
            return dict(run=str(out),motion=str(out/'object_motion.npz'),selection=str(out/'selection.json'),
                        status=result['status'],applied=result['applied'],cache_hit=True)
        out.mkdir(parents=True,exist_ok=False)
        write(out/'request.json',dict(operation='visual_post_polish',motion=motion,answers=answers,affected_frames=affected))
        mesh=trimesh.load(p['mesh'],force='mesh',process=False);extent=float(max(mesh.extents)*z['scale'])
        physics=EnvironmentPriors(p['environment_priors'],mesh,float(z['scale']),z['camera_to_world'])
        marks=surface_marks(root,float(z['scale']),z['intrinsics'],z['camera_to_world']) if surface else None
        flow=surface_flow.load(root)
        if flow is not None:flow.update(world_to_camera=np.linalg.inv(z['camera_to_world']),K=z['intrinsics'])
        pc=proposed.copy();changed=np.flatnonzero(np.max(abs(pc-z['poses_camera']),axis=(1,2))>1e-12)
        for f in changed:
            if not reconstruction:pc[f]=seat(physics,int(f),pc[f],extent)
        issues=[]
        try:
            if not reconstruction:bound_change(z['poses_camera'],pc,extent)
        except ValueError as error:issues.append(dict(kind='local_bounds',reason=str(error)))
        states=read(p['states']);_,second,third=timeline(n,states.get('static_intervals',[]),cuts=states.get('cuts',[]))
        audit=Audit(physics,root/'cache'/'physics',physics_identity(s,z['scale']))
        before_audit=audit.audit(z['poses_camera'])
        with np.load(p['observations'],allow_pickle=False) as raw:obs=dict(raw)
        size=list(obs['masks'].shape[2:0:-1]);sid=source_identity(s,z['scale'],size)
        with Renderer(p['mesh'],float(z['scale']),[384,384]) as renderer:
            source=Source(obs,renderer,root/'cache'/'source',sid,DEFAULTS['samples'],mesh.vertices*float(z['scale']),
                          scene=p['scene'],**({'flow':flow['points']} if flow is not None else {}))
            reconstruction_report=None
            fixed_anchors=sorted(set(protected_frames)|{f for r in (reconstruction or []) if r.get('preserve_anchors') for f in r['anchors']})
            for a,b in states.get('static_intervals',[]):
                if any(a<=f<=b for f in fixed_anchors):
                    fixed_anchors=sorted(set(fixed_anchors)|set(range(a,b+1)))
            world=z['camera_to_world']@pc
            seated=project_fixed(physics,world,fixed_anchors,states.get('static_intervals',[]))
            shift=seated[:,:3,3]-world[:,:3,3]
            pc[:,:3,3]+=np.einsum('nji,nj->ni',z['camera_to_world'][:,:3,:3],shift)
            # This adjustment belongs to authoring, before exact key protection;
            # it retains the original edit bounds and independent physical audit.
            try:bound_change(proposed,pc,extent)
            except ValueError as error:issues.append(dict(kind='anchor_seating_bounds',reason=str(error)))
            seed=pc.copy()
            if reconstruction:
                from .window import fit
                write(out/'progress.json',dict(stage='joint_window_fit'))
                seed=pc.copy()
                pc,reconstruction_report=fit(z,seed,[r['interval'] for r in reconstruction],states,
                    physics,source,obs,extent,sorted({f for r in reconstruction for f in r['anchors']}),
                    auditor=audit,guidance=guidance,fixed_anchors=fixed_anchors,
                    initialization=any(r.get('translation')=='image_depth' for r in reconstruction),
                    progress=lambda payload:write(out/'progress.json',payload),marks=marks,flow=flow)
                conditioned=reconstruction_report.pop('_conditioned_poses_camera')
                reconstruction_report['conditioning_maximum_translation']=float(
                    np.linalg.norm(conditioned[:,:3,3]-seed[:,:3,3],axis=1).max())
                np.savez_compressed(out/'conditioned_seed.npz',**dict(
                    z,poses_camera=conditioned,poses_world=z['camera_to_world']@conditioned))
                # Numerical refinement stays local to the visually selected
                # orientation branch. Only displayed hypotheses may change it.
                try:bound_change(conditioned,pc,extent)
                except ValueError as error:issues.append(dict(kind='selected_branch_bounds',reason=str(error)))
                np.savez_compressed(out/'visual_seed.npz',**dict(z,poses_camera=seed,poses_world=z['camera_to_world']@seed))
            from .window import repair_seams
            write(out/'progress.json',dict(stage='seam_repair'))
            pc,seam_repair=repair_seams(z,pc,affected,states,physics,audit,extent,protected=fixed_anchors,
                                      rotation_locked=rotation_locked,marks=marks)
            # machine precision is not a turn: a camera/world round trip changes rotations by ~1e-16
            if lock_outside:
                unchanged = np.ones(n, bool)
                unchanged[affected] = False
                pc[unchanged] = z['poses_camera'][unchanged]
            if rotation_locked and not np.allclose(pc[:,:3,:3],z['poses_camera'][:,:3,:3],atol=1e-9,rtol=0):
                issues.append(dict(kind='locked_rotation_changed'))
            if fixed_anchors and not np.allclose(pc[fixed_anchors],seed[fixed_anchors],atol=1e-10,rtol=0):
                issues.append(dict(kind='viewed_anchor_changed',frames=fixed_anchors))
            # Backoff must not escape the reviewed branch or the original edit
            # bounds, even when the parent used a different axial orientation.
            try:bound_change(conditioned if reconstruction else z['poses_camera'],pc,extent)
            except ValueError as error:issues.append(dict(kind='seam_repair_bounds',reason=str(error)))
            world=z['camera_to_world']@pc;parent_world=z['camera_to_world']@z['poses_camera']
            new_flags=new_anomalies(world,parent_world,extent,CONTINUITY,float(z['fps']))
            for f in states.get('cuts',[]):new_flags[max(0,f-2):min(n,f+2)]=False
            if new_flags.any():issues.append(dict(kind='new_temporal_jump',frames=np.flatnonzero(new_flags).tolist()))
            for a,b in states.get('static_intervals',[]):
                if np.max(abs(world[a:b+1]-world[a]))>max(1e-8,np.max(abs(parent_world[a:b+1]-parent_world[a]))+1e-10):
                    issues.append(dict(kind='static_motion',interval=[a,b]))
            candidate_audit=audit.audit(pc)
            issues.extend(environment_regressions(before_audit['rows'],candidate_audit['rows'],physics.tolerance))
            broken=newly_unphysical(before_audit['failed_frames'],candidate_audit['failed_frames'])
            if broken:issues.append(dict(kind='physical',frames=broken))
            if reconstruction:
                from .window import sweep
                write(out/'progress.json',dict(stage='subframe_audit'))
                swept=(dict(status='skipped_rejected_candidate',failures=[],samples=0)
                       if issues else sweep(physics,pc,[r['interval'] for r in reconstruction],extent,parent=z['poses_camera']))
                write(out/'subframe_audit.json',swept)
                if swept['failures']:issues.append(dict(kind='subframe_physical',samples=swept['failures']))
            checked=None
            if surface:             # an edit must not put the object's print where the video does not show it
                checked=[consistency(root,q,float(z['scale']),z['intrinsics'],obs['masks'],obs['people']) for q in (z['poses_camera'],pc)]
                seen=[{name:set(c['away'])|set(c['elsewhere']) for name,c in check.items()} for check in checked]
                worse={name:sorted(seen[1][name]-seen[0][name]) for name in seen[1] if seen[1][name]-seen[0][name]}
                if worse:issues.append(dict(kind='surface_contradiction',frames=sorted({f for v in worse.values() for f in v}),features=sorted(worse)))
            source_evaluated=not issues
            original=source.evaluate(z['poses_camera']);rows=source.evaluate(pc) if source_evaluated else original
            confidence=source.confidence
            static=states.get('static_intervals',[]);everywhere=np.ones(n,bool)
            before=score(parent_world,original,confidence,extent,float(z['fps']),second,third,DEFAULTS,marks=marks,flow=flow,
                         support=standing.plan(physics,parent_world,static,everywhere))
            after=score(world,rows,confidence,extent,float(z['fps']),second,third,DEFAULTS,marks=marks,flow=flow,
                        support=standing.plan(physics,world,static,everywhere))
            warning=silhouette_warnings(original,rows,confidence,DEFAULTS,states.get('cuts',[]))
            source_ok=not warning['required'] if source_evaluated else None
            applied=not issues
            np.savez_compressed(out/'proposal.npz',**dict(z,poses_camera=pc,poses_world=world))
            proposed_metrics=dict(source=after if source_evaluated else None,source_evaluated=source_evaluated,
                                  physics=candidate_audit,temporal=metrics(world,extent),
                                  silhouette_warning=warning if source_evaluated else None,reconstruction=reconstruction_report,
                                  seam_repair=seam_repair)
            if not applied:pc=z['poses_camera'].copy();world=parent_world;rows=original;after=before;candidate_audit=before_audit
            checks,warnings=cumulative_checks(source,root,p,rows,confidence,DEFAULTS,states.get('cuts',[]))
            cumulative=checks['raw_seed']
            cumulative_bad=sorted({f for c in checks.values() for f in c['regression_frames']})
            cumulative_passed=not any(c['required'] for c in checks.values())
            warnings=warnings+(warning['windows'] if applied else [])
            warnings=list({tuple(w['interval']):w for w in warnings}.values())
            np.savez_compressed(out/'object_motion.npz',**dict(z,poses_camera=pc,poses_world=world,version=np.array('local_visual_polish_v1')))
            def measurements(items):
                return [dict(frame=f,iou=float(row['iou']),depth_error=float(row['depth_error']),
                    local_regions=json.loads(str(row.get('local_regions','[]')))) for f,row in enumerate(items)]
            measured=measurements(rows)
            write(out/'measurements.json',dict(confidence=confidence.tolist(),before=measurements(original),after=measured))
            write(out/'environment_audit.json',candidate_audit)
            write(out/'proposal_checks.json',dict(applied=applied,rejections=issues,**proposed_metrics))
            status='candidate_needs_visual_review' if applied else 'polish_rejected_parent_retained'
            outside=np.ones(n,bool);outside[affected]=False
            report=dict(schema='joint-object-report/v1',status=status,accepted=False,applied=applied,algorithm='bounded visual post-polish',
                before=before,after=after,source_passed=bool(cumulative_passed),source_regression_frames=cumulative_bad,
                local_source_nonregression=source_ok,reference_motion=p['motion'],
                source_review_required=bool(warnings),silhouette_review_windows=warnings,
                silhouette_warning=warning,cumulative_silhouette_warning=cumulative,cumulative_source_checks=checks,
                physical_failed_frames=candidate_audit['failed_frames'],active_frames=affected,
                outside_exact=bool(np.array_equal(pc[outside],z['poses_camera'][outside])),
                static=[dict(interval=[a,b],maximum_pose_difference=float(np.max(abs(world[a:b+1]-world[a])))) for a,b in states.get('static_intervals',[])],
                temporal_before=metrics(parent_world,extent),temporal_after=metrics(world,extent),
                review_windows=review_windows(world,measured,float(z['fps']),states.get('cuts',[]))+warnings,
                rejections=issues,seconds=time.monotonic()-started,source_seconds=source.seconds,
                surface=dict(binding=surface,before=checked[0],proposal=checked[1]) if surface else None,
                support=dict(before=standing.report(physics,parent_world,static),after=standing.report(physics,world,static)),
                reconstruction=reconstruction_report,seam_repair=seam_repair,
                full_geometry_evaluations=audit.misses,numerical_renders=source.renders)
            if guidance is not None:
                from .adjust import target_errors
                report['image_guidance']=dict(units='observation_pixels',
                    frames=guidance['frame'].tolist(),
                    before=target_errors(z['poses_camera'],guidance),
                    authored=target_errors(seed,guidance),
                    result=target_errors(pc,guidance))
            write(out/'report.json',report)
            write(out/'selection.json',dict(schema='object-visual-selection/v1',parent=motion,parent_sha256=sha(motion),
                motion=str(out/'object_motion.npz'),motion_sha256=sha(out/'object_motion.npz'),answers=answers,affected_frames=affected,status=status,applied=applied))
        complete(out,dict(status=status,applied=applied,seconds=report['seconds']),
            ['object_motion.npz','proposal.npz','selection.json','request.json','report.json','measurements.json','environment_audit.json','proposal_checks.json']
            +(['visual_seed.npz','conditioned_seed.npz','subframe_audit.json'] if reconstruction else []))
        compact=[]
        for issue in issues:
            item={k:v for k,v in issue.items() if k not in ('frames','samples')}
            for key in ('frames','samples'):
                if key in issue:
                    item[key+'_count']=len(issue[key]);item[key]=issue[key][:6]
            compact.append(item)
        return dict(run=str(out),motion=str(out/'object_motion.npz'),selection=str(out/'selection.json'),status=status,applied=applied,
                    rejections=compact,report=str(out/'proposal_checks.json'),cache_hit=False,
                    next='compare the result and explicitly select after viewing')
