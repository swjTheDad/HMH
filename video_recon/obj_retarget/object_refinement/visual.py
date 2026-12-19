"""Local visual polish after the original numerical object refinement.

Uses the legacy signed camera/object controls and world-space anchor bridge.
Blender produces evidence; the caller supplies every diagnosis and selection.
Signed corrections preserve the parent trajectory. Explicit same-run orientation
references reconstruct a viewed wrong branch, followed by joint window fitting.
Environment and source checks cover the edited window before selection.
"""
from pathlib import Path
import cv2
import numpy as np
from ..geometry import delta_pose, project
from ..review import candidate_deltas, candidate_label, coordinate_convention
from ..workflow.object_visual import span
from ..workflow.io import read, write, locked
from .session import inputs
from .storage import sha, digest, complete, verified_manifest, evidence
from .review import render_frames, resolve_run
from ..video_frames import SourceVideo


def relative_bridge(z, interval, anchors):
    """Interpolate local rotation/translation corrections, keeping base motion."""
    from scipy.spatial.transform import Rotation, Slerp
    from scipy.interpolate import PchipInterpolator
    a,b=interval;world=z['camera_to_world']@z['poses_camera']
    controls={a:np.eye(4),b:np.eye(4)}
    for f in ([a+1] if a>0 or a not in anchors else [])+([b-1] if b<len(world)-1 or b not in anchors else []):
        if a<f<b and f not in anchors:controls[f]=np.eye(4)
    for f,pose in anchors.items():
        if not a<=f<=b or (f==a and a>0) or (f==b and b<len(world)-1):
            raise ValueError('Selected anchors must be inside fixed boundaries')
        target=z['camera_to_world'][f]@pose;delta=np.eye(4)
        delta[:3,:3]=world[f,:3,:3].T@target[:3,:3]
        delta[:3,3]=target[:3,3]-world[f,:3,3];controls[f]=delta
    ids=sorted(controls);values=np.array([controls[f] for f in ids])
    # Smoothstep time warping gives zero correction velocity at visual anchors.
    times=np.arange(a,b+1,dtype=float);index=np.clip(np.searchsorted(ids,times,side='right')-1,0,len(ids)-2)
    lo=np.array(ids)[index];hi=np.array(ids)[index+1];u=(times-lo)/(hi-lo)
    smooth_times=lo+(hi-lo)*(u*u*(3-2*u))
    rotations=Slerp(ids,Rotation.from_matrix(values[:,:3,:3]))(smooth_times).as_matrix()
    translations=PchipInterpolator(ids,values[:,:3,3],axis=0)(smooth_times)
    result=z['poses_camera'].copy();new=world[a:b+1].copy()
    new[:,:3,:3]=new[:,:3,:3]@rotations;new[:,:3,3]+=translations
    result[a:b+1]=np.linalg.inv(z['camera_to_world'][a:b+1])@new
    for f in controls:result[f]=anchors.get(f,z['poses_camera'][f])
    if all(np.allclose(v,np.eye(4),rtol=0,atol=1e-12) for v in values):return z['poses_camera'].copy()
    return result


def parent(root, path=None):
    session, paths = inputs(root)
    path = str(Path(path or paths['motion']).resolve())
    with np.load(path, allow_pickle=False) as raw: z = dict(raw)
    with np.load(paths['motion'], allow_pickle=False) as raw:
        for key in ('scale','intrinsics','camera_to_world','frame_ids','fps'):
            if not np.array_equal(z[key], raw[key]):
                raise ValueError('Visual parent changed frozen field: '+key)
    if not np.isfinite(z['poses_camera']).all(): raise ValueError('Nonfinite parent')
    if 'poses_world' in z and not np.allclose(z['poses_world'],z['camera_to_world']@z['poses_camera'],atol=1e-8,rtol=0):
        raise ValueError('Inconsistent parent camera/world poses')
    return session, paths, path, z


def variants(request):
    """Explicit composed controls or the established signed direction family."""
    rows = request.get('variants')
    if rows is None and 'control' in request:
        c=request['control'];name=c['name'];amount=c['amount']
        if name not in ('dx','dy','depth_fraction','rotation') or not np.isfinite(amount) or amount<=0:
            raise ValueError('Choose one positive signed control magnitude')
        step=({name:amount} if name!='rotation' else
              dict(axis=c['axis'],degrees=amount,rotation_frame=c.get('rotation_frame','camera')))
        rows=[dict(id=label,steps=[dict(step,**{('degrees' if name=='rotation' else name):sign*amount})],
                   label=label.upper()+' '+name+' '+str(amount)) for label,sign in [('minus',-1),('plus',1)]]
    if rows is None and request.get('compact'):
        raise ValueError('Compact trials need an observed control or explicit variants')
    if rows is None:
        steps = candidate_deltas(request.get('degrees',15.),request.get('pixels',4.),
            request.get('depth_fraction',.025) if request.get('family')=='depth' else None,
            rotation_frame=request.get('rotation_frame','camera'))
        rows = [dict(id=k,steps=[v],label=candidate_label(k,v)) for k,v in steps.items()]
    rows = [dict(id='current',steps=[],label='CURRENT')]+[r for r in rows if r['id']!='current']
    if not 1 <= len(rows) <= 13 or len({r['id'] for r in rows})!=len(rows):
        raise ValueError('Use 1-13 unique candidates including current')
    for r in rows:
        if set(r)-{'id','steps','label','orientation_reference','orientation_seed','support_seed'}:raise ValueError('Unknown pose hypothesis')
        if sum(k in r for k in ('orientation_reference','orientation_seed','support_seed'))>1:
            raise ValueError('Choose one explicit orientation initialization')
        if 'orientation_seed' in r:
            seed=r['orientation_seed']
            if (set(seed)!={'axis','degrees'} or seed['axis'] not in (0,1,2)
                    or not np.isfinite(seed['degrees']) or abs(seed['degrees'])>180):
                raise ValueError('Orientation initialization needs an explicit axis and angle up to 180 degrees')
        if 'orientation_reference' in r:
            ref=r['orientation_reference']
            if (set(ref)!={'frame','axis'} or type(ref['frame']) is not int
                    or type(ref['axis']) is not int or ref['axis'] not in (0,1,2)):
                raise ValueError('Orientation reference needs a frame and object axis')
        if not isinstance(r['id'],str) or not r['id'].replace('_','').isalnum(): raise ValueError('Invalid candidate id')
        for step in r['steps']:
            if set(step)-{'dx','dy','axis','degrees','depth_fraction','rotation_frame'}: raise ValueError('Unknown pose control')
            if step.get('axis') not in (None,0,1,2): raise ValueError('Invalid rotation axis')
            values=[step.get(k,0.) for k in ('dx','dy','degrees','depth_fraction')]
            if not np.isfinite(values).all() or abs(values[2])>45 or abs(values[3])>.05:
                raise ValueError('Finite bounded pose controls required')
    return rows


def reference_orientation(world, frame, reference, axis):
    """Transport a displayed reference orientation, preserving the target axis.

    This is a hypothesis, never an automatic symmetry correction or selection.
    All transforms are in world coordinates, including for moving cameras.
    """
    from scipy.spatial.transform import Rotation
    if not 0 <= reference < len(world):raise ValueError('Reference frame outside timeline')
    before=world[reference,:3,:3];a=before[:,axis];b=world[frame,:3,axis]
    cross=np.cross(a,b);length=np.linalg.norm(cross);dot=np.clip(a@b,-1.,1.)
    if length>1e-10:
        swing=Rotation.from_rotvec(cross/length*np.arctan2(length,dot)).as_matrix()
    elif dot>0:swing=np.eye(3)
    else:
        swing=Rotation.from_rotvec(before[:,(axis+1)%3]*np.pi).as_matrix()
    return swing@before


def tile(image, crop, label, size=(400,420), coordinate_grid=False):
    x0,y0,x1,y1=map(int,crop);im=image[y0:y1,x0:x1]
    w,h=size;out=np.full((h,w,3),28,np.uint8)
    s=min(w/im.shape[1],(h-30)/im.shape[0]);nw,nh=max(1,round(s*im.shape[1])),max(1,round(s*im.shape[0]))
    x=(w-nw)//2;y=30+(h-30-nh)//2
    out[y:y+nh,x:x+nw]=cv2.resize(im,(nw,nh),interpolation=cv2.INTER_AREA)
    if coordinate_grid:
        # Labels remain in original source pixels, regardless of crop/resize.
        # Draw after resizing so dense source images retain readable numbers.
        step=next((v for v in (10,20,50,100,200,500) if v*s>=45),500)
        for u in range((x0//step+1)*step,x1,step):
            px=x+round((u-x0)*s)
            cv2.line(out,(px,y),(px,y+nh-1),(110,110,110),1)
            cv2.putText(out,str(u),(px+2,y+12),0,.35,(255,255,255),1,cv2.LINE_AA)
        for v in range((y0//step+1)*step,y1,step):
            py=y+round((v-y0)*s)
            cv2.line(out,(x,py),(x+nw-1,py),(110,110,110),1)
            cv2.putText(out,str(v),(x+2,py-2),0,.35,(255,255,255),1,cv2.LINE_AA)
    cv2.putText(out,label,(8,22),0,.53,(255,255,255),1,cv2.LINE_AA)
    return out


def compose(src, path, people=None):
    im=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
    if im is None: raise ValueError('Missing Blender render')
    if im.shape[:2]!=src.shape[:2]:im=cv2.resize(im,src.shape[1::-1])
    alpha=im[:,:,3:]/255
    pure=np.uint8(im[:,:,:3]*alpha+np.array([38,42,48])*(1-alpha))
    alpha=alpha*.70
    if people is not None:alpha[people]=0
    return np.uint8(src*(1-alpha)+im[:,:,:3]*alpha),pure


def board(images, path, columns=4):
    while len(images)%columns:images.append(np.full_like(images[0],28))
    im=np.vstack([np.hstack(images[i:i+columns]) for i in range(0,len(images),columns)])
    if not cv2.imwrite(str(path),im,[cv2.IMWRITE_JPEG_QUALITY,94]):raise IOError(str(path))
    return dict(path=str(path),sha256=sha(path))


def candidates(root, request):
    """Render bounded alternatives on a completed numerical or polish run."""
    root=Path(root).resolve();r=read(request) if isinstance(request,(str,Path)) else dict(request)
    if 'compact' not in r and (root/'session.json').exists():
        r['compact']=read(root/'session.json').get('workflow')=='guided_v2'
    if r.get('compact'):
        from .boards import candidates as compact_candidates
        with locked(root/'preview.lock'):
            return compact_candidates(root,r)
    if not r.get('run'):raise ValueError('Run original solve first; local polish requires its completed run')
    run=resolve_run(root,r['run'])
    s,p,motion,z=parent(root,run/'object_motion.npz');n=len(z['frame_ids']);states=read(p['states'])
    interval=span(r,n,states.get('cuts',[]));frames=r.get('frames',[])
    if not frames or len(set(frames))!=len(frames) or any(type(f) is not int or not interval[0]<=f<=interval[1] for f in frames):
        raise ValueError('Unique frames inside range required')
    vs=variants(r)
    from .storage import code_identity
    identity=digest([s['identity'],sha(motion),r,code_identity('obj_retarget.object_refinement.visual','obj_retarget.object_refinement.polish')])
    out=root/'visual'/identity[:20]
    with locked(root/'preview.lock'):
        if (out/'result.json').exists():
            verified_manifest(out/'result.json');return dict(bundle=str(out/'bundle.json'),answer=str(out/'answer.json'),cache_hit=True)
        out.mkdir(parents=True,exist_ok=False)
        cap=SourceVideo(p['video']);W,H=int(cap.get(3)),int(cap.get(4))
        with np.load(p['observations']) as raw:obs=dict(raw)
        import trimesh
        mesh=trimesh.load(p['mesh'],force='mesh',process=False)
        from ..workflow.object_environment import EnvironmentPriors
        from .polish import seat, bound_change
        physics=EnvironmentPriors(p['environment_priors'],mesh,float(z['scale']),z['camera_to_world'])
        extent=float(max(mesh.extents)*z['scale'])
        oh,ow=obs['masks'].shape[1:];entries={};members=[]
        contexts=sorted(set([interval[0],interval[1],*[max(0,f-2) for f in frames],*[min(n-1,f+2) for f in frames]]))
        context_paths,_=render_frames(root,p,z,contexts)
        context_panels=[]
        for f in contexts:
            cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,src=cap.read()
            if not ok:raise ValueError('Source decode failed')
            overlay,_=compose(src,context_paths[f])
            context_panels.extend([tile(src,[0,0,W,H],f'SOURCE {f}',(640,360)),tile(overlay,[0,0,W,H],f'CURRENT {f}',(640,360))])
        for start in range(0,len(context_panels),8):members.append(board(context_panels[start:start+8],out/f'context_{start//8:03d}.jpg',2))
        for f in frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,src=cap.read()
            if not ok:raise ValueError('Source decode failed')
            k=z['intrinsics'][f].copy();k[0]*=W/ow;k[1]*=H/oh
            poses=[];items={}
            for v in vs:
                pose=z['poses_camera'][f].copy()
                if 'orientation_reference' in v:
                    ref=v['orientation_reference'];world=z['camera_to_world']@z['poses_camera']
                    rot=reference_orientation(world,f,ref['frame'],ref['axis'])
                    pose[:3,:3]=z['camera_to_world'][f,:3,:3].T@rot
                reference_pose=pose.copy()
                for step in v['steps']:pose=delta_pose(pose,k,**step)
                if v['id']!='current':pose=seat(physics,f,pose,extent)
                bound_change(reference_pose[None],pose[None],extent)
                poses.append(pose);items[v['id']]=dict(pose_camera=pose.tolist(),steps=v['steps'],
                    orientation_reference=v.get('orientation_reference'),
                    environment=physics.measure(f,pose,full=True))
            zz=dict(z,poses_camera=np.asarray(poses),intrinsics=np.repeat(z['intrinsics'][f:f+1],len(vs),axis=0),
                    camera_to_world=np.repeat(z['camera_to_world'][f:f+1],len(vs),axis=0))
            paths,_=render_frames(root,p,zz,list(range(len(vs))))
            environment_paths,_=render_frames(root,p,zz,list(range(len(vs))),True)
            uv=np.concatenate([project(mesh.vertices,pose,float(z['scale']),k)[0] for pose in poses])
            yy,xx=np.nonzero(obs['masks'][f]);uv=np.vstack([uv,np.c_[xx*W/ow,yy*H/oh]])
            lo=np.maximum(0,np.floor(uv.min(0)-25));hi=np.minimum([W,H],np.ceil(uv.max(0)+25))
            crop=r.get('crop_xyxy',np.r_[lo,hi].astype(int).tolist())
            if len(crop)!=4 or not 0<=crop[0]<crop[2]<=W or not 0<=crop[1]<crop[3]<=H:raise ValueError('Invalid source crop')
            occluded=cv2.resize(((obs['people'][f]>0)&(obs['masks'][f]==0)).astype(np.uint8),(W,H),interpolation=cv2.INTER_NEAREST)>0
            overlays=[tile(src,crop,f'SOURCE {f}')];geometries=[tile(src,crop,f'SOURCE {f}')]
            environment_images=[tile(src,crop,f'SOURCE {f}')]
            for i,v in enumerate(vs):
                overlay,pure=compose(src,paths[i],occluded)
                overlays.append(tile(overlay,crop,v.get('label',v['id'])))
                geometries.append(tile(pure,crop,v.get('label',v['id'])))
                _,environment=compose(src,environment_paths[i])
                environment_images.append(tile(environment,crop,v.get('label',v['id'])))
            images=[board(overlays,out/f'f{f:06d}_overlay.jpg'),board(geometries,out/f'f{f:06d}_geometry.jpg'),
                    board(environment_images,out/f'f{f:06d}_environment.jpg')]
            entries[str(f)]=dict(candidates=items,crop=crop,images=images)
            members.extend(images)
        cap.release()
        bundle=dict(schema='object-visual-candidates/v1',session_identity=s['identity'],parent=motion,parent_sha256=sha(motion),
            run=str(run),range=list(interval),frames=entries,members=members,request=r,convention=coordinate_convention(r.get('rotation_frame','camera')))
        write(out/'bundle.json',bundle)
        write(out/'answer.json',dict(bundle=str(out/'bundle.json'),bundle_sha256=sha(out/'bundle.json'),actually_viewed=False,
            reviewer='',viewed_images=[],decisions=[],bridge=True,note='Select displayed candidates after viewing; no selection is prefilled.'))
        complete(out,dict(status='needs_visual_choice'),['bundle.json','answer.json']+[Path(m['path']).name for m in members])
        return dict(bundle=str(out/'bundle.json'),answer=str(out/'answer.json'),images=[m['path'] for m in members],cache_hit=False)


def selection(root, answer):
    from ..look.packet import answer_with_look
    r=answer_with_look(read(answer) if isinstance(answer,(str,Path)) else dict(answer),'bundle')
    bp=Path(r['bundle']).resolve()
    if not bp.is_relative_to(Path(root).resolve()/'visual'):raise ValueError('Foreign visual bundle')
    if sha(bp)!=r['bundle_sha256']:raise ValueError('Candidate bundle changed')
    b=read(bp);s,_,path,z=parent(root,b['parent'])
    if b['session_identity']!=s['identity'] or b['parent_sha256']!=sha(path):raise ValueError('Stale visual parent')
    evidence(dict(r,evidence=b['members']))
    if set(r.get('viewed_images',[]))!={m['path'] for m in b['members']}:raise ValueError('View all source/context/candidate images')
    anchors={};seen=set();a,c=b['range'];n=len(z['poses_camera'])
    for choice in r.get('decisions',[]):
        f=choice['frame'];key=choice['choice']
        if type(f) is not int or f in seen or str(f) not in b['frames']:raise ValueError('Unique displayed frames required')
        if key not in b['frames'][str(f)]['candidates'] or not choice.get('reason','').strip():raise ValueError('Displayed choice and visual reason required')
        seen.add(f);pose=np.asarray(b['frames'][str(f)]['candidates'][key]['pose_camera'])
        if (f==a and a>0) or (f==c and c<n-1):
            # An inner window boundary stays on the parent so the edit joins the untouched motion:
            # choosing its parent pose confirms it, any other pose would tear the seam.
            if not np.allclose(pose,z['poses_camera'][f],atol=1e-8,rtol=0):
                raise ValueError(f'Frame {f} is a fixed window boundary and keeps its parent pose: '
                                 'choose current there or widen the range')
            continue
        anchors[f]=pose
    if not anchors:raise ValueError('Actual choices required')
    if r.get('propagation','auto') not in ('auto','relative','reconstruct'):
        raise ValueError('Propagation must be auto, relative or reconstruct')
    if r.get('anchor_policy','fixed_pose') not in ('fixed_pose','image_regions'):
        raise ValueError('Choose fixed_pose or image_regions anchor policy')
    if r.get('anchor_policy')=='image_regions':
        targets=b.get('request',{}).get('fit_targets',{})
        covered={m['frame'] for m in targets.get('moves',[])}
        if not b.get('target_fit') or not set(anchors)<=covered:
            raise ValueError('Image-region anchors require viewed fitted targets for every selected key')
        if any(d['choice']=='current' and d['frame'] in anchors for d in r['decisions']):  # boundaries keep current
            raise ValueError('Use a fitted hypothesis for image-region anchors')
    return r,b,z,anchors


def selected_image_guidance(p,z,b,frames):
    """Retain the reviewed image regions when the selected 3D pose is uncertain."""
    import trimesh
    from .adjust import image_guidance
    cap=cv2.VideoCapture(p['video']);W,H=int(cap.get(3)),int(cap.get(4));cap.release()
    with np.load(p['observations']) as obs:oh,ow=obs['masks'].shape[1:]
    mesh=trimesh.load(p['mesh'],force='mesh',process=False)
    K=z['intrinsics'].copy();K[:,0]*=W/ow;K[:,1]*=H/oh
    moves=[m for m in b['request']['fit_targets']['moves'] if m['frame'] in frames]
    guidance,_=image_guidance(mesh.vertices*float(z['scale']),mesh.faces,z,moves,K,np.array([W,H]))
    ratio=np.array([ow/W,oh/H])
    return dict(guidance,K=z['intrinsics'],pixels=guidance['pixels']*ratio,
                segments=guidance['segments']*ratio,boxes=guidance['boxes']*np.tile(ratio,2))


def apply(root, request):
    root=Path(root).resolve();r=read(request) if isinstance(request,(str,Path)) else dict(request)
    answers=r.get('answers',[r] if 'bundle' in r else [])
    if not answers:raise ValueError('Visual selection answers required')
    rows=[selection(root,a) for a in answers];parents={b['parent_sha256'] for _,b,_,_ in rows}
    if len(parents)!=1:raise ValueError('Selections must share one parent')
    _,p,motion,z=parent(root,rows[0][1]['parent']);states=read(p['states'])
    pc=z['poses_camera'].copy();occupied=set();reconstruction=[];guidance=None
    for answer,b,_,anchors in rows:
        image_regions=answer.get('anchor_policy')=='image_regions'
        preserve_anchors=not image_regions
        if image_regions:
            item=selected_image_guidance(p,z,b,set(anchors))
            if guidance is None:guidance=item
            else:
                for key in ('frame','local','pixels','weight','depth','segments','lines','boxes'):
                    guidance[key]=np.concatenate([guidance[key],item[key]])
        a,c=b['range'];span(dict(range=[a,c]),len(pc),states.get('cuts',[]))
        touched=set(range(a,c+1))
        if occupied&touched:raise ValueError('Overlapping visual windows; apply sequentially')
        occupied.update(touched)
        current=dict(z,poses_camera=pc)
        shared=[]
        for lo,hi in states.get('static_intervals',[]):
            selected=[f for f in anchors if lo<=f<=hi]
            if selected:
                worlds=[z['camera_to_world'][f]@anchors[f] for f in selected]
                if any(not np.allclose(v,worlds[0],atol=1e-6,rtol=0) for v in worlds[1:]):
                    raise ValueError('Choose one consistent world pose for a static interval')
                shared.append((lo,hi,worlds[0]))
                # The moving curve must depart from the selected static pose,
                # not the old tracker pose at the phase boundary.
                for f in (lo,hi):
                    if a<f<c or f==0 or f==len(pc)-1:
                        anchors[f]=np.linalg.inv(z['camera_to_world'][f])@worlds[0]
        rebuild=any(b['frames'][str(f)]['candidates'][d['choice']].get('orientation_reference')
                    for d in answer['decisions'] for f in [d['frame']])
        fitted=bool(b.get('source_fit') or b.get('target_fit'))
        # Fitting a few local keys does not authorize replacing all intervening
        # measured rotations. Reconstruct only a deliberately changed branch;
        # ordinary fitted adjustments propagate corrections over the parent.
        seeded=any(v.get('orientation_seed') or v.get('support_seed') for d in answer['decisions']
                   for v in b.get('request',{}).get('variants',[])
                   if v['id']==d['choice'])
        mode=answer.get('propagation','auto')
        rebuild=(rebuild or seeded) if mode=='auto' else mode=='reconstruct'
        if rebuild:
            from .window import rotation_bridge
            axes={v['orientation_reference']['axis'] for v in b.get('request',{}).get('variants',[]) if v.get('orientation_reference')}
            if not fitted and len(axes)!=1:raise ValueError('Use one trusted object axis per reconstruction window')
            references={v['orientation_reference']['frame'] for d in answer['decisions']
                        for v in [b['frames'][str(d['frame'])]['candidates'][d['choice']]]
                        if v.get('orientation_reference')}
            reference=next(iter(references)) if len(references)==1 else None
            # A source-fitted hypothesis may correct all six pose coordinates.
            # Reapplying the old trusted axis would undo those displayed edits.
            axis=None if fitted else next(iter(axes))
            pc=rotation_bridge(current,(a,c),anchors,states.get('static_intervals',[]),axis,reference,
                               absolute_translation=fitted,image_translation=fitted)
            reconstruction.append(dict(interval=[a,c],anchors=sorted(anchors),axis=axis,
                                       reference=reference,preserve_anchors=fitted and preserve_anchors,
                                       anchor_policy=answer.get('anchor_policy','fixed_pose'),
                                       translation='image_depth' if fitted else 'relative'))
        elif answer.get('bridge',True):
            pc=relative_bridge(current,(a,c),anchors)
            if fitted:
                reconstruction.append(dict(interval=[a,c],anchors=sorted(anchors),axis=None,
                    reference=None,preserve_anchors=preserve_anchors,translation='relative',
                    anchor_policy=answer.get('anchor_policy','fixed_pose'),
                    propagation='relative'))
        else:
            if image_regions:
                raise ValueError('Image-region anchors require bridge fitting or reconstruction')
            for f,pose in anchors.items():pc[f]=pose
        for lo,hi,world in shared:
            pc[lo:hi+1]=np.linalg.inv(z['camera_to_world'][lo:hi+1])@world
            occupied.update(range(lo,hi+1))
    from .polish import publish
    if reconstruction:
        return publish(root,z,pc,motion,[a for a,_,_,_ in rows],sorted(occupied),
                       reconstruction=reconstruction,guidance=guidance)
    return publish(root,z,pc,motion,[a for a,_,_,_ in rows],sorted(occupied))


def validate_applied(root, path, motion):
    r=read(path)
    if r.get('schema')!='object-visual-selection/v1' or r['motion_sha256']!=sha(motion) or Path(r['motion']).resolve()!=Path(motion).resolve():
        raise ValueError('Visual selection does not bind the solve input')
    for a in r['answers']:
        if a.get('operation')=='image_adjust':
            from .work import viewed
            viewed(root,a)
        else:selection(root,a)
    if sha(r['parent'])!=r['parent_sha256']:raise ValueError('Selected parent changed')
    return r
