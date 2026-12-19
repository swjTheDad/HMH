"""Worker-chosen pose boards and bounded, world-space anchor repairs.

Rendering and validation are numerical; only the worker decides what it saw.
This module never edits the parent motion or the prepared cameras/human/asset.
"""
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation, Slerp

from .io import read, write, stamps, unchanged
from .validation import motion
from . import object_continuity as temporal
from ..geometry import delta_pose
from ..review import candidate_deltas, candidate_label, coordinate_convention


def inputs(h, object_path):
    obj=motion(object_path,h['frames']['frame_count'])
    with np.load(h['observations']['path'],allow_pickle=False) as z:
        obs={k:z[k] for k in ('rgb','masks','people','depth','reliable','K','c2w','frame_ids')}
    if (not np.array_equal(obs['frame_ids'],obj['frame_ids']) or
            not np.allclose(obs['K'],obj['intrinsics']) or not np.allclose(obs['c2w'],obj['camera_to_world'])):
        raise ValueError('Visual repair requires registered source cameras and timeline')
    import trimesh
    mesh=trimesh.load(h['asset']['mesh'],force='mesh',process=False)
    return obj,obs,mesh


def binding(h, object_path, diagnostics):
    return stamps([object_path,h['observations']['path'],h['asset']['mesh'],
                   *h.get('worker_context_files',[]),*([diagnostics] if diagnostics else [])])


def span(request,n,breaks=()):
    interval=request.get('range',[])
    if (len(interval)!=2 or any(type(f) is not int for f in interval)
            or not 0<=interval[0]<interval[1]<n):
        raise ValueError('range must be [start,end] in zero-based source frames, including normal boundaries')
    a,b=interval
    if any(a<f<=b for f in breaks):raise ValueError('Split visual repair at source cuts')
    return a,b


def bridge(obj,interval,anchors):
    """Absolute selected poses; preserve outside and endpoint neighbor poses exactly."""
    a,b=span(dict(range=list(interval)),len(obj['frame_ids']))
    camera=obj['poses_camera'];world=obj['camera_to_world']@camera
    controls={a:world[a],b:world[b]}
    # Preserve seam velocity when there is room, unless explicitly selected.
    neighbors=([a+1] if a>0 or a not in anchors else [])+([b-1] if b<len(camera)-1 or b not in anchors else [])
    for f in neighbors:
        if a<f<b and f not in anchors:controls[f]=world[f]
    for f,p in anchors.items():
        if type(f) is not int or not a<=f<=b or (f==a and a>0) or (f==b and b<len(camera)-1):
            raise ValueError('Selected anchors must be inside fixed boundaries (actual clip endpoints may change)')
        p=np.asarray(p,float)
        if p.shape!=(4,4) or not np.isfinite(p).all():raise ValueError('Invalid anchor pose')
        controls[f]=obj['camera_to_world'][f]@p
    ids=sorted(controls);values=np.array([controls[f] for f in ids]);times=np.arange(a,b+1)
    candidate=world[a:b+1].copy()
    candidate[:,:3,3]=PchipInterpolator(ids,values[:,:3,3],axis=0)(times)
    candidate[:,:3,:3]=Slerp(ids,Rotation.from_matrix(values[:,:3,:3]))(times).as_matrix()
    result=camera.copy();result[a:b+1]=np.linalg.inv(obj['camera_to_world'][a:b+1])@candidate
    for f in controls:result[f]=anchors.get(f,camera[f])
    return result


def _grid(panels,columns=4):
    while len(panels)%columns:panels.append(np.zeros_like(panels[0]))
    return np.vstack([np.hstack(panels[i:i+columns]) for i in range(0,len(panels),columns)])


def object_crop(obs,obj,mesh,frames,poses=None):
    """Fixed source-pixel ROI for a range; include observed AND projected mesh.

    No per-frame recentering that could conceal a translation jump.
    """
    height,width=obs['rgb'].shape[1:3];points=[]
    poses=obj['poses_camera'] if poses is None else poses
    for f in frames:
        y,x=np.nonzero(obs['masks'][f])
        if len(x):points.extend([[x.min(),y.min()],[x.max(),y.max()]])
        p=poses[f];v=mesh.vertices*float(obj['scale']) @ p[:3,:3].T+p[:3,3]
        v=v[v[:,2]>1e-5];uv=v @ obs['K'][f].T
        if len(uv):
            uv=uv[:,:2]/uv[:,2:];points.extend([uv.min(0),uv.max(0)])
    if not points:return [0,0,width,height]
    points=np.asarray(points);lo=points.min(0);hi=points.max(0)
    padding=np.maximum((hi-lo)*.12,12)
    lo=np.maximum([0,0],np.floor(lo-padding)).astype(int)
    hi=np.minimum([width,height],np.ceil(hi+padding+1)).astype(int)
    if np.any(hi<=lo):return [0,0,width,height]
    return [int(lo[0]),int(lo[1]),int(hi[0]-lo[0]),int(hi[1]-lo[1])]


def review_preview(h,object_path,output,request=None,diagnostics=None):
    """Object-only full timeline, source/overlay/mesh, no SMPL-X or inference."""
    import cv2
    from ..render import Renderer,overlay,save_image,video_writer
    obj,obs,mesh=inputs(h,object_path);n=len(obj['frame_ids'])
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    bound=binding(h,object_path,diagnostics);report=read(diagnostics) if diagnostics else {}
    config=temporal.settings(report.get('cleanup_settings',{}).get('continuity',{}))
    extent=float(max(mesh.extents)*float(obj['scale']));world=obj['camera_to_world']@obj['poses_camera']
    remaining=[]
    for a,b in temporal.intervals(obs['masks'].any(axis=(1,2)),config.get('break_frames',())):
        flags=temporal.anomaly_flags(world[a:b+1],extent,config)
        remaining.extend([[a+int(x),a+int(y)] for x,y in temporal.windows(flags,halo=2)])
    crop=object_crop(obs,obj,mesh,range(n));x,y,w,hgt=crop
    cell_w,cell_h=384,512
    def panel(im,label):
        im=im[y:y+hgt,x:x+w];ratio=min(cell_w/w,cell_h/hgt)
        im=cv2.resize(im,(max(1,round(w*ratio)),max(1,round(hgt*ratio))))
        canvas=np.full((cell_h+32,cell_w,3),24,np.uint8)
        dx=(cell_w-im.shape[1])//2;dy=32+(cell_h-im.shape[0])//2
        canvas[dy:dy+im.shape[0],dx:dx+im.shape[1]]=im
        cv2.putText(canvas,label,(8,22),cv2.FONT_HERSHEY_SIMPLEX,.5,(245,245,245),1,cv2.LINE_AA)
        return canvas
    video=out/'object_closeup.mp4';pages=[];rows=[];writer=None
    try:
        height,width=obs['rgb'].shape[1:3]
        with Renderer(h['asset']['mesh'],float(obj['scale']),(width,height)) as renderer:
            for f in range(n):
                alpha,_,rgb=renderer.render(obj['poses_camera'][f],obs['K'][f],color=True)
                im=overlay(obs['rgb'][f],rgb,alpha,obs['masks'][f],obs['people'][f])
                row=np.hstack([panel(obs['rgb'][f],f'SOURCE f{f}'),panel(im,'CURRENT OVERLAY'),panel(rgb,'ACTUAL MESH')])
                if writer is None:writer=video_writer(video,(row.shape[1],row.shape[0]),float(obj['fps']))
                writer.stdin.write(np.ascontiguousarray(row).tobytes());rows.append(row)
                if len(rows)==4 or f==n-1:
                    lo=f-len(rows)+1;path=out/f'frames_{lo:06d}_{f:06d}.jpg'
                    save_image(path,np.vstack(rows));pages.append(dict(path=str(path),range=[lo,f]));rows=[]
        writer.stdin.close()
        if writer.wait()!=0:raise RuntimeError('Object preview encoding failed')
    finally:
        if writer is not None and writer.poll() is None:writer.terminate();writer.wait()
    if not unchanged(bound):raise ValueError('Object/source changed during preview')
    edge=min(n-1,max(2,round(float(obj['fps'])*.5)))
    manifest=out/'evidence.json'
    write(manifest,dict(schema='workflow-object-review-evidence/v1',object_path=str(Path(object_path).resolve()),
        files=bound,frame_count=n,fps=float(obj['fps']),crop_xywh=crop,video=str(video),pages=pages,
        remaining_motion_windows=remaining,required_detail_ranges=[[0,edge],[max(0,n-1-edge),n-1],*remaining],
        status='needs_worker_visual_review',acceptance=False))
    return dict(path=str(manifest),comparison=str(video),review_pages=[p['path'] for p in pages],acceptance=False)


def preview(h,object_path,output,request,diagnostics=None):
    from ..render import Renderer,overlay,save_image,tile
    obj,obs,mesh=inputs(h,object_path);n=len(obj['frame_ids'])
    report=read(diagnostics) if diagnostics else {}
    breaks=report.get('cleanup_settings',{}).get('continuity',{}).get('break_frames',[])
    a,b=span(request,n,breaks);frames=request.get('frames',[])
    if (not frames or any(type(f) is not int or not a<=f<=b or (f==a and a>0) or (f==b and b<n-1) for f in frames)
            or len(set(frames))!=len(frames)):
        raise ValueError('frames must be unique inside fixed boundaries; actual clip endpoints may change')
    family=request.get('family','pose');degrees=request.get('degrees',5.);pixels=request.get('pixels',3.)
    depth=request.get('depth_fraction',.015);axes=request.get('rotation_frame','camera')
    if family not in ('pose','depth','all'):raise ValueError('family must be pose, depth or all')
    if not np.isfinite([degrees,pixels,depth]).all():raise ValueError('Finite candidate steps required')
    deltas=candidate_deltas(degrees,pixels,depth if family=='depth' else None,rotation_frame=axes)
    if family=='all':deltas.update(candidate_deltas(degrees,pixels,depth,rotation_frame=axes))
    out=Path(output);out.mkdir(parents=True,exist_ok=False);bound=binding(h,object_path,diagnostics)
    height,width=obs['rgb'].shape[1:3];entries={};grids=[];context_panels=[]
    with Renderer(h['asset']['mesh'],float(obj['scale']),(width,height)) as renderer:
        def render(f,p):
            alpha,_,rgb=renderer.render(p,obs['K'][f],color=True)
            return overlay(obs['rgb'][f],rgb,alpha,obs['masks'][f],obs['people'][f]),rgb
        for f in sorted(frames):
            crop=object_crop(obs,obj,mesh,range(max(a,f-1),min(b,f+1)+1))
            panels=[tile(obs['rgb'][f],f'SOURCE f{f}',crop,width=320)];geometry=list(panels);candidates={}
            for name,delta in deltas.items():
                pose=delta_pose(obj['poses_camera'][f],obs['K'][f],**delta)
                im,rgb=render(f,pose);label=candidate_label(name,delta)
                panels.append(tile(im,label,crop,width=320));geometry.append(tile(rgb,label,crop,width=320))
                candidates[name]=dict(delta=delta,pose_camera=pose.tolist(),label=label)
            paths=[str(out/f'f{f:06d}_{kind}.jpg') for kind in ('grid','geometry')]
            save_image(paths[0],_grid(panels));save_image(paths[1],_grid(geometry));grids.extend(paths)
            entries[str(f)]=dict(candidates=candidates,images=paths,crop=crop)
        contexts=sorted(set([max(0,a-1),a,b,min(n-1,b+1),
                             *[j for f in frames for j in range(max(a,f-1),min(b,f+1)+1)]]))
        for f in contexts:
            im,_=render(f,obj['poses_camera'][f])
            context_panels.append(np.hstack([tile(obs['rgb'][f],f'SOURCE f{f}',width=400),tile(im,'CURRENT',width=400)]))
    context=[]
    for start in range(0,len(context_panels),5):
        path=out/f'context_{start//5:02d}.jpg';save_image(path,np.vstack(context_panels[start:start+5]));context.append(str(path))
    if not unchanged(bound):raise ValueError('Object or source inputs changed during preview')
    path=out/'candidates.json'
    write(path,dict(schema='workflow-object-candidates/v1',parent_object=str(Path(object_path).resolve()),
        files=bound,range=[a,b],frames=entries,context=context,break_frames=breaks,
        convention=coordinate_convention(axes),status='needs_worker_visual_choice',acceptance=False))
    return dict(path=str(path),grids=grids,context=context,acceptance=False)


def selected(h,object_path,request,diagnostics):
    """Reject stale or unviewed choices before any output motion is written."""
    path=Path(request['bundle']).resolve();bundle=read(path)
    if (bundle.get('schema')!='workflow-object-candidates/v1' or
            bundle['parent_object']!=str(Path(object_path).resolve()) or
            bundle['files']!=binding(h,object_path,diagnostics) or not unchanged(bundle['files'])):
        raise ValueError('Stale/cross-context candidates; regenerate from current object')
    if request.get('reviewer') not in ('worker','assistant_visual','user_visual'):
        raise ValueError('Actual visual reviewer required')
    inspected={str(Path(p).resolve()) for p in request.get('inspected',[])}
    if not inspected or any(not Path(p).is_file() for p in inspected):raise ValueError('Cite images actually inspected')
    allowed={str(Path(p).resolve()) for p in bundle['context']}
    for row in bundle['frames'].values():allowed.update(str(Path(p).resolve()) for p in row['images'])
    if not inspected.issubset(allowed) or not set(bundle['context']).issubset(inspected):
        raise ValueError('Inspect this bundle and its boundary/neighbor context pages')
    anchors={};changed=False
    for choice in request.get('decisions',[]):
        f=choice['frame'];name=choice['choice']
        if type(f) is not int or f in anchors or str(f) not in bundle['frames']:raise ValueError('Unique displayed frames required')
        row=bundle['frames'][str(f)]
        if name not in row['candidates'] or not str(choice.get('reason','')).strip():raise ValueError('Displayed candidate and visual reason required')
        if not set(row['images']).issubset(inspected):raise ValueError('Inspect both overlay and geometry boards before selecting')
        anchors[f]=np.asarray(row['candidates'][name]['pose_camera'],float);changed|=name!='current'
    if not anchors:raise ValueError('No visual choices')
    return bundle,anchors,changed


def comparison(h,obj,obs,after,out,interval):
    """Every affected frame plus two boundary neighbors, source/before/after."""
    import cv2
    from ..render import Renderer,overlay,tile,save_image,video_writer
    a,b=interval;lo=max(0,a-2);hi=min(len(after)-1,b+2);height,width=obs['rgb'].shape[1:3]
    import trimesh
    mesh=trimesh.load(h['asset']['mesh'],force='mesh',process=False)
    crops=[object_crop(obs,obj,mesh,range(lo,hi+1),p) for p in (obj['poses_camera'],after)]
    x=min(c[0] for c in crops);y=min(c[1] for c in crops)
    crop=[x,y,max(c[0]+c[2] for c in crops)-x,max(c[1]+c[3] for c in crops)-y]
    video=out/'comparison.mp4';writer=None;pages=[];rows=[]
    try:
        with Renderer(h['asset']['mesh'],float(obj['scale']),(width,height)) as renderer:
            for f in range(lo,hi+1):
                panels=[tile(obs['rgb'][f],f'SOURCE f{f}',crop,width=480)]
                for label,p in [('BEFORE',obj['poses_camera'][f]),('AFTER',after[f])]:
                    alpha,_,rgb=renderer.render(p,obs['K'][f],color=True)
                    im=overlay(obs['rgb'][f],rgb,alpha,obs['masks'][f],obs['people'][f])
                    panels.append(tile(im,label,crop,width=480))
                row=np.hstack(panels)
                if row.shape[0]%2:row=np.pad(row,((0,1),(0,0),(0,0)),constant_values=24)
                if writer is None:writer=video_writer(video,(row.shape[1],row.shape[0]),float(obj['fps']))
                writer.stdin.write(np.ascontiguousarray(row).tobytes())
                rows.append(cv2.resize(row,(960,round(row.shape[0]*2/3))))
                if len(rows)==4 or f==hi:
                    page=out/f'frames_{f-len(rows)+1:06d}_{f:06d}.jpg';save_image(page,np.vstack(rows));pages.append(str(page));rows=[]
        writer.stdin.close()
        if writer.wait()!=0:raise RuntimeError('Local comparison encoding failed')
    finally:
        if writer is not None and writer.poll() is None:writer.terminate();writer.wait()
    return dict(comparison=str(video),review_pages=pages,review_range=[lo,hi])


def apply(h,object_path,output,request,diagnostics=None):
    bundle,anchors,changed=selected(h,object_path,request,diagnostics)
    obj,obs,mesh=inputs(h,object_path);a,b=span(dict(range=bundle['range']),len(obj['frame_ids']),bundle['break_frames'])
    after=bridge(obj,(a,b),anchors) if changed or request.get('bridge',False) else obj['poses_camera'].copy()
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    evidence=comparison(h,obj,obs,after,out,(a,b))
    previous=read(diagnostics) if diagnostics else {};extent=float(max(mesh.extents)*float(obj['scale']))
    config=temporal.settings(dict(previous.get('cleanup_settings',{}).get('continuity',{}),**request.get('guard',{})))
    # Numerical safeguards never select an image candidate on behalf of the worker.
    from ..refine import Objective
    from ..render import Renderer
    objective=Objective(obs,(320,180));ids=np.flatnonzero(np.any(after!=obj['poses_camera'],axis=(1,2)))
    physics=None
    if previous.get('environment_priors'):
        from .object_environment import EnvironmentPriors,EnvironmentObjective
        physics=EnvironmentPriors(previous['environment_priors'],mesh,float(obj['scale']),obj['camera_to_world'])
        objective=EnvironmentObjective(objective,physics)
    records={};baseline={};reason='unchanged';ok=True
    with Renderer(h['asset']['mesh'],float(obj['scale']),(320,180)) as renderer:
        for f in ids:baseline[int(f)]=objective.measure(renderer,int(f),obj['poses_camera'][f])
        uncertainty=np.asarray(previous.get('source_depth_uncertainty',np.zeros(len(after))))
        guard=temporal.EvidenceGuard(lambda f,p:objective.measure(renderer,f,p),baseline,obj['poses_camera'],extent,config,uncertainty)
        if len(ids):ok,reason,records=guard.check(ids,after[ids])
    physical_report=physics.audit(after) if physics else None
    if physical_report:
        write(out/'environment_audit.json',physical_report)
        if set(physical_report['failed_frames']).intersection(ids.tolist()):
            ok=False;reason='environment_constraint_violation'
    before_world=obj['camera_to_world']@obj['poses_camera'];world=obj['camera_to_world']@after
    lo,hi=max(0,a-2),min(len(after),b+3)
    before_metrics=temporal.metrics(before_world[lo:hi],extent);after_metrics=temporal.metrics(world[lo:hi],extent)
    if (after_metrics['translation_step']['max']>before_metrics['translation_step']['max']*1.25+.03*extent or
            after_metrics['rotation_step_deg']['max']>before_metrics['rotation_step_deg']['max']*1.25+2.):
        ok=False;reason='new_large_motion_jump'
    remaining=[]
    for start,end in temporal.intervals(obs['masks'].any(axis=(1,2)),config.get('break_frames',[])):
        flags=temporal.anomaly_flags(world[start:end+1],extent,config)
        remaining.extend([[start+int(x),start+int(y)] for x,y in temporal.windows(flags,halo=2)])
    report=dict(action='worker_visual_object_repair',reviewer=request['reviewer'],parent_object=str(object_path),bundle=request['bundle'],
        decisions=request['decisions'],inspected=request['inspected'],bridge=bool(changed or request.get('bridge',False)),
        range=[a,b],changed_frames=ids.tolist(),before=before_metrics,after=after_metrics,
        source_checks={str(f):dict(before=baseline[f],after=records.get(f)) for f in baseline},
        guard=dict(passed=bool(ok),reason=reason),remaining_motion_windows=remaining,
        cleanup_settings=dict(previous.get('cleanup_settings',{}),continuity=config),
        environment_priors=previous.get('environment_priors'),
        environment_audit=str(out/'environment_audit.json') if physics else None,
        physical_passed=not physical_report['failed_frames'] if physics else None,
        source_depth_uncertainty=uncertainty.tolist(),**evidence,
        status='needs_worker_local_video_review' if ok else 'rejected_parent_retained',acceptance=False)
    write(out/'diagnostics.json',report)
    if not unchanged(bundle['files']):raise ValueError('Inputs changed during visual repair')
    if not ok:raise ValueError(f'Visual trial rejected ({reason}); parent retained. Inspect {out / "diagnostics.json"}')
    result=dict(obj,poses_camera=after,poses_world=world,version=np.asarray('worker_visual_object_candidate'))
    # Keep exact stored representations outside the edited interval and at fixed controls.
    untouched=np.all(after==obj['poses_camera'],axis=(1,2));result['poses_world'][untouched]=obj['poses_world'][untouched]
    np.savez_compressed(out/'object_motion.npz',**result)
    motion(out/'object_motion.npz',len(after))
    return dict(path=str(out/'object_motion.npz'),diagnostics=str(out/'diagnostics.json'),**evidence,acceptance=False)
