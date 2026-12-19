"""Small Blender packets before full encoding, with content-bound human review."""
from pathlib import Path
import time
import uuid
import cv2
import numpy as np
from ..workflow.io import read, write, locked
from .storage import sha, digest, arrays_key, verified_manifest, complete, evidence
from .session import inputs
from .diagnostics import silhouette_windows, validate_silhouette_review
from ..video_frames import SourceVideo


CHECKS = ('extent', 'endpoints', 'orientation', 'contact', 'temporal')


ROW_THREADS=8      # threads that draw an export's comparison rows


def inspect_source(handoff,output,frames=None):
    """Source evidence before init; templates NEVER infer static/contact states."""
    h=read(handoff);cap=SourceVideo(h['video']['path']);n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames=sorted(set(frames if frames is not None else np.linspace(0,n-1,min(12,n),dtype=int).tolist()))
    if not frames or min(frames)<0 or max(frames)>=n:
        cap.release();raise ValueError('Source inspection frame outside video')
    out=Path(output);out.mkdir(parents=True,exist_ok=False);members=[]
    for f in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,im=cap.read()
        if not ok:cap.release();raise ValueError('Source decode failed')
        path=out/f'source_{f:06d}.jpg'
        cv2.putText(im,f'SOURCE f{f}',(20,36),0,1.,(0,0,255),2,cv2.LINE_AA)
        if not cv2.imwrite(str(path),im,[cv2.IMWRITE_JPEG_QUALITY,95]):raise IOError(str(path))
        members.append(dict(frame=int(f),path=str(path.resolve()),sha256=sha(path)))
    cap.release()
    write(out/'source_packet.json',dict(video=h['video']['path'],video_sha256=sha(h['video']['path']),members=members,actually_viewed=False))
    write(out/'states_template.json',dict(actually_viewed=False,reviewer='',evidence=members,
           static_intervals=[],static_pose_support=[],unsupported_holds=[],supported_holds=[],cuts=[],note='Fill from viewed evidence. Use supported_holds when the held object bears on the environment and unsupported_holds when it is carried clear. Leave uncertain support unlabelled.'))
    return dict(packet=str(out/'source_packet.json'),states_template=str(out/'states_template.json'),images=len(members))


def resolve_run(root, run):
    path = Path(run).resolve()
    if not path.is_relative_to((Path(root)/'runs').resolve()): raise ValueError('Run is outside session')
    verified_manifest(path/'result.json')
    return path


def selected_frames(report, measurements, physics, n, limit=16):
    priority = [0,n-1]
    risks={f for row in report.get('review_windows',[]) for f in [row['frame'],*row['interval']]}
    priority.extend(sorted(risks))
    priority.extend(report.get('source_limited_frames',[]))
    # Static boundaries and contact/lift endpoints are events to see, never trimmed by the budget.
    events={f for s in report['static'] for f in (s['interval'][0],s['interval'][1],min(n-1,s['interval'][1]+1))}
    events|={f for row in physics['relations'] if row['kind'] in ('gap','patch') for a,b in row['intervals'] for f in (a,b)}
    priority.extend(sorted(events))
    worst = sorted(measurements['after'],key=lambda x:x['iou'])
    priority.extend(x['frame'] for x in worst[:3])
    priority.extend(np.linspace(0,n-1,6,dtype=int).tolist())
    unique = list(dict.fromkeys(priority))
    if len(unique)>limit:
        mandatory={0,n-1,*report.get('source_limited_frames',[]),*risks,*events}
        remaining=[f for f in unique if f not in mandatory]
        count=max(0,limit-len(mandatory))
        unique=sorted(mandatory | {remaining[i] for i in np.linspace(0,len(remaining)-1,min(count,len(remaining)),dtype=int)})
    return sorted(unique)


def render_frames(root, p, z, frames, environment=False):
    if p.get('mesh_colors') and not environment:
        from .regions import render_frames as render_colours
        return render_colours(root,p,z,frames,appearance=p['mesh_colors'])
    from ..workflow.blender_mcp_render import BlenderMCPRenderer
    root=Path(root); started=time.monotonic(); paths={}; jobs={}; hits=0
    module=Path(__file__).resolve().parents[1]/'workflow'
    identity=digest([sha(p['mesh']),float(z['scale']),sha(p['scene']) if environment else None,
                     sha(module/'blender_mcp_render.py'),sha(module/'blender_render_runtime.py')])
    cache=root/'cache'/'blender'/identity;cache.mkdir(parents=True,exist_ok=True)
    cap=cv2.VideoCapture(p['video']);W,H=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT));cap.release()
    with np.load(p['observations'],allow_pickle=False) as obs: oh,ow=obs['masks'].shape[1:]
    empty=np.empty((0,3),np.float32)
    for f in frames:
        K=z['intrinsics'][f].copy();K[0]*=W/ow;K[1]*=H/oh
        key=arrays_key(z['poses_camera'][f],K,z['camera_to_world'][f] if environment else np.zeros(0))
        path=cache/(key+'.png');meta=cache/(key+'.json');paths[f]=path
        if meta.exists():
            info=read(meta)
            if sha(path)!=info['sha256']:raise ValueError('Cached Blender image changed')
            hits+=1;continue
        jobs[key]=dict(frame=int(f),view='object_environment' if environment else 'object',path=str(path),
                       pose=z['poses_camera'][f],K=K,vertices=empty,camera_to_world=z['camera_to_world'][f])
    batch_count=0
    if jobs:
        raw=root/'renders'/uuid.uuid4().hex[:16]
        with BlenderMCPRenderer(p['mesh'],float(z['scale']),(W,H),empty,np.empty((0,3),int),output=raw,
                               environment_scene=p['scene'] if environment else None,shared_geometry=True) as renderer:
            items=list(jobs.values())
            for start in range(0,len(items),32):
                rows=renderer.batch(items[start:start+32],save_blend=start==0);batch_count+=1
                for row in rows:write(Path(row['path']).with_suffix('.json'),dict(row,sha256=sha(row['path'])))
    return paths,dict(images=len(jobs),cache_hits=hits,batches=batch_count,seconds=time.monotonic()-started)


def crop_for(obs,W,H):
    yy,xx=np.nonzero(np.any(obs['masks']>0,axis=0));oh,ow=obs['masks'].shape[1:]
    if not len(xx):return [0,0,W,H]
    return [max(0,int(xx.min()*W/ow)-40),max(0,int(yy.min()*H/oh)-40),
            min(W,int((xx.max()+1)*W/ow)+40),min(H,int((yy.max()+1)*H/oh)+40)]


def comparison(src,f,before,after,env,obs,crop,width=480,height=720,diagnostic_colors=False):
    H,W=src.shape[:2]
    def overlay(path):
        im=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
        if im is None:raise ValueError('Missing render')
        if im.shape[1::-1]!=(W,H):im=cv2.resize(im,(W,H),interpolation=cv2.INTER_AREA)
        alpha=im[:,:,3].astype(float)/255*.72
        occluded=cv2.resize(((obs['people'][f]>0)&(obs['masks'][f]==0)).astype(np.uint8),(W,H),interpolation=cv2.INTER_NEAREST)>0
        if not diagnostic_colors:alpha[occluded]=0
        return np.uint8(np.clip(src*(1-alpha[:,:,None])+im[:,:,:3]*alpha[:,:,None],0,255))
    def tile(im,label):
        x0,y0,x1,y1=crop;im=im[y0:y1,x0:x1];factor=min(width/im.shape[1],(height-32)/im.shape[0])
        w,h=round(im.shape[1]*factor),round(im.shape[0]*factor);out=np.full((height,width,3),24,np.uint8)
        x=(width-w)//2;y=32+(height-32-h)//2;out[y:y+h,x:x+w]=cv2.resize(im,(w,h),interpolation=cv2.INTER_AREA)
        cv2.putText(out,label,(8,23),0,.6,(255,255,255),1,cv2.LINE_AA);return out
    rgba=cv2.imread(str(env),cv2.IMREAD_UNCHANGED)
    if rgba.shape[1::-1]!=(W,H):rgba=cv2.resize(rgba,(W,H),interpolation=cv2.INTER_AREA)
    a=rgba[:,:,3:]/255;pure=np.uint8(rgba[:,:,:3]*a+np.array([38,42,48])*(1-a))
    if diagnostic_colors:
        im=cv2.imread(str(after),cv2.IMREAD_UNCHANGED)
        if im.shape[1::-1]!=(W,H):im=cv2.resize(im,(W,H),interpolation=cv2.INTER_AREA)
        alpha=im[:,:,3:]/255
        geometry=np.uint8(im[:,:,:3]*alpha+np.array([38,42,48])*(1-alpha))
        second=tile(geometry,'CURRENT GEOMETRY')
    else:
        second=tile(overlay(before),'PREVIOUS')
    return np.hstack([tile(src,f'SOURCE f{f}'),second,
        tile(overlay(after),'CURRENT UNMASKED' if diagnostic_colors else 'CURRENT'),tile(pure,'OBJECT + ENVIRONMENT')])


def comparison_crop(p, arrays, frames, obs, W, H):
    if p.get('mesh_colors'):
        from .boards import common_crop
        return common_crop(p,arrays,frames,W,H,obs['masks'])
    return crop_for(obs,W,H)


def preview(root,run,frames=None):
    root=Path(root);_,p=inputs(root);run=resolve_run(root,run);started=time.monotonic()
    z=dict(np.load(run/'object_motion.npz'));req=read(run/'request.json');parent=dict(np.load(req.get('motion',p['motion'])))
    report=read(run/'report.json');measurements=read(run/'measurements.json')
    silhouette=silhouette_windows(report,list(range(len(z['poses_camera']))))
    if frames is None and (run/'candidate_delivery/result.json').exists():
        from .video_boards import preview as saved_preview
        with locked(root/'preview.lock'):
            return saved_preview(root,run,p,report,CHECKS,silhouette)
    frames=frames or selected_frames(report,measurements,read(p['environment_priors']),len(z['poses_camera']))
    # An explicit preview list may add frames, but cannot hide diagnosed
    # windows. Full-timeline review remains separate from these detail images.
    risks={f for row in report.get('review_windows',[])+silhouette for f in [row['frame'],*row['interval']]}
    frames=sorted(set(frames)|risks)
    if not frames or min(frames)<0 or max(frames)>=len(z['poses_camera']):raise ValueError('Preview frame outside timeline')
    out=run/'previews'/digest([frames,sha(__file__)])[:16]
    with locked(root/'preview.lock'):
        if (out/'result.json').exists():
            verified_manifest(out/'result.json');return dict(packet=str(out/'packet.json'),cache_hit=True)
        out.mkdir(parents=True,exist_ok=False)
        after,at=render_frames(root,p,z,frames)
        if p.get('mesh_colors'):
            before,bt=after,dict(images=0,seconds=0.,reason='Previous column replaced by current geometry')
        else:
            before,bt=render_frames(root,p,parent,frames)
        env,et=render_frames(root,p,z,frames,True)
        with np.load(p['observations']) as raw:obs=dict(raw)
        cap=SourceVideo(p['video']);W,H=int(cap.get(3)),int(cap.get(4))
        crop=comparison_crop(p,[z],frames,obs,W,H)
        members=[];rows=[]
        compact=(root/'work.json').exists()
        for f in frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,src=cap.read()
            if not ok:raise ValueError('Could not decode source frame')
            path=out/f'frame_{f:06d}.jpg';im=comparison(src,f,before[f],after[f],env[f],obs,crop,
                                                     diagnostic_colors=bool(p.get('mesh_colors')))
            if compact:
                rows.append(im);continue
            if not cv2.imwrite(str(path),im,[cv2.IMWRITE_JPEG_QUALITY,94]):raise IOError(str(path))
            members.append(dict(frame=int(f),path=str(path),sha256=sha(path)))
        cap.release()
        if compact:
            from .boards import grouped
            members=grouped(rows,frames,out,3)
        packet=dict(schema='object-review-packet/v1',run=str(run),motion_sha256=sha(run/'object_motion.npz'),
                    frames=frames,crop=crop,checks=list(CHECKS),members=members,actually_viewed=False,
                    review_windows=report.get('review_windows',[]),
                    silhouette_review_windows=silhouette,
                    timings=dict(before=bt,after=at,environment=et,seconds=time.monotonic()-started))
        write(out/'packet.json',packet)
        write(out/'answer.json',dict(packet=str(out/'packet.json'),packet_sha256=sha(out/'packet.json'),
              actually_viewed=False,reviewer='',viewed_images=[],decision='uncertain',
              checks={k:dict(status='uncertain',note='') for k in CHECKS},limitations=[],
              silhouette_reviews=[dict(interval=w['interval'],cause='uncertain',decision='uncertain',note='')
                                  for w in silhouette]))
        complete(out,dict(status='needs_actual_view'),['packet.json','answer.json']+[Path(m['path']).name for m in members])
        return dict(packet=str(out/'packet.json'),answer=str(out/'answer.json'),images=len(members),frames=len(frames),cache_hit=False,timing=packet['timings'])


def record(root,answer):
    from ..look.packet import answer_with_look
    root=Path(root);inputs(root);r=answer_with_look(read(answer));packet_path=Path(r['packet'])
    if not packet_path.resolve().is_relative_to(root.resolve()):raise ValueError('Foreign review packet')
    if sha(packet_path)!=r['packet_sha256']:raise ValueError('Packet changed')
    p=read(packet_path);run=resolve_run(root,p['run'])
    if sha(run/'object_motion.npz')!=p['motion_sha256']:raise ValueError('Candidate changed')
    evidence(dict(r,evidence=p['members']))
    if set(r['viewed_images'])!={m['path'] for m in p['members']}:raise ValueError('Open and review every packet member')
    if r['decision'] not in ('pass','needs_work','uncertain'):raise ValueError('Invalid decision')
    if set(r['checks'])!=set(CHECKS):raise ValueError('Missing checks')
    for row in r['checks'].values():
        if row['status'] not in ('pass','needs_work','uncertain') or not row.get('note','').strip():raise ValueError('Explain each actual check')
    if r['decision']=='pass':
        from .work import assert_ready
        assert_ready(root,run)
        if any(v['status']!='pass' for v in r['checks'].values()):raise ValueError('Unresolved visual checks')
        if read(run/'environment_audit.json')['failed_frames']:raise ValueError('Physical failures cannot pass review')
        report=read(run/'report.json') if (run/'report.json').exists() else {}
        if any(row['kind']!='source' for row in report.get('rejections',[])):
            raise ValueError('Physical, temporal or edit-bound failures require revision')
        validate_silhouette_review(report,p,r)
    out=run/'reviews'/(digest(r)[:16]+'.json')
    if not out.exists():write(out,r)
    return dict(review=str(out),decision=r['decision'])


def export_result(out,cache_hit):
    """Resume the same review workflow for freshly encoded and cached exports."""
    out=Path(out);definition=read(out/'definition.json')
    template_path=out/'timeline_review.template.json'
    return dict(delivery=str(out),video=definition.get('comparison_video',str(out/'source_parent_joint_environment.mp4')),
                timeline_review_template=str(template_path) if template_path.exists() else None,
                next=('Inspect candidate video, resolve issues, then final preview/review and normal export'
                      if definition.get('candidate_only') else
                      'timeline-review DEFINITION.json emits a blank answer; view the video then submit the filled answer'),
                status='candidate_only_needs_review' if definition.get('candidate_only') else 'awaiting_timeline_review',
                cache_hit=cache_hit)


def export(root,run,*,candidate_only=False):
    from ..render import video_writer
    from ..video_task.delivery import timeline, pts_filter, check_video
    import subprocess
    root=Path(root);_,p=inputs(root);run=resolve_run(root,run);started=time.monotonic()
    detail=None;selection=None;limitations=[]
    if candidate_only:
        from .work import load,viewed
        w=load(root)
        if not w['best'] or Path(w['best']['run']).resolve()!=run:
            raise ValueError('Candidate video requires an explicitly viewed and selected best')
        event=next(e for e in reversed(w['events']) if e['kind']=='select' and e['request']['decision']=='adopt')
        viewed(root,event['request'])
        selection=w['best']['decision']
        limitations=[dict(v,id=k) for k,v in w['issues'].items() if v['status']!='resolved']
    else:
        reviews=sorted((run/'reviews').glob('*.json'),key=lambda x:x.stat().st_mtime_ns)
        if not reviews:
            raise ValueError('Record actual detail findings before exporting the candidate video')
        detail=reviews[-1]
        record(root,detail)
        limitations=read(detail).get('limitations',[])
    # A candidate movie enables temporal inspection. Acceptance remains gated
    # by detail and timeline reviews, even when this movie contains known issues.
    out=run/('candidate_delivery' if candidate_only else 'delivery')
    with locked(root/'preview.lock'):
        if (out/'result.json').exists():
            verified_manifest(out/'result.json');return export_result(out,True)
        out.mkdir(exist_ok=False)
        z=dict(np.load(run/'object_motion.npz'));req=read(run/'request.json')
        source_timeline=timeline(p['video'])
        if len(source_timeline['pts'])!=len(z['poses_camera']):
            raise ValueError('Source timestamps differ from object timeline')
        z.update(source_pts=source_timeline['pts'],
                 source_time_base=np.array(source_timeline['time_base']),
                 source_video=np.array(p['video']))
        comparison_parent=p['motion'] if req.get('visual_selection') else req.get('motion',p['motion'])
        if (root/'work.json').exists():
            from .work import load
            selected=load(root)['baseline']
            if selected:comparison_parent=selected['motion']['path']
        parent=dict(np.load(comparison_parent))
        frames=list(range(len(z['poses_camera'])))
        after,at=render_frames(root,p,z,frames)
        if p.get('mesh_colors'):
            before,bt=after,dict(images=0,seconds=0.,reason='Previous column replaced by current geometry')
        else:
            before,bt=render_frames(root,p,parent,frames)
        env,et=render_frames(root,p,z,frames,True)
        with np.load(p['observations']) as raw:obs=dict(raw)
        cap=cv2.VideoCapture(p['video']);W,H=int(cap.get(3)),int(cap.get(4))
        crop=comparison_crop(p,[z],frames,obs,W,H)
        video=out/'source_parent_joint_environment.mp4';writer=video_writer(video,(1920,720),float(z['fps']))
        # A row is two full-size images read, blended and resized: half a second of one core, five minutes of 600
        # frames drawn in turn. A few threads draw them (OpenCV and numpy leave the interpreter free meanwhile); the
        # encoder gets the same rows in the same order.
        from collections import deque
        from concurrent.futures import ThreadPoolExecutor
        def drawn(src,f):
            row=comparison(src,f,before[f],after[f],env[f],obs,crop,diagnostic_colors=bool(p.get('mesh_colors')))
            return np.ascontiguousarray(cv2.cvtColor(row,cv2.COLOR_BGR2RGB)).tobytes()
        try:
            with ThreadPoolExecutor(ROW_THREADS) as pool:
                waiting=deque()
                for f in frames:
                    ok,src=cap.read()
                    if not ok:raise ValueError('Source video ended early')
                    waiting.append(pool.submit(drawn,src,f))
                    while len(waiting)>=2*ROW_THREADS:writer.stdin.write(waiting.popleft().result())
                while waiting:writer.stdin.write(waiting.popleft().result())
        finally:
            cap.release();writer.stdin.close()
        if writer.wait():raise RuntimeError('Video encoding failed')
        # Preserve actual source timing, including dropped-frame gaps. The
        # prepared average FPS alone cannot reproduce those presentation times.
        timed=out/'source_timed.mp4';num,den=source_timeline['time_base']
        subprocess.run(['ffmpeg','-v','error','-i',str(video),'-vf',
            pts_filter(source_timeline['pts'],source_timeline['time_base']),
            '-an','-vsync','0','-enc_time_base',f'{num}:{den}',
            '-video_track_timescale',str(den),'-c:v','libx264','-threads','4',
            '-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(timed)],
            check=True,capture_output=True)
        timed.replace(video)
        timestamp_check=check_video(video,source_timeline)
        np.savez_compressed(out/'object_motion_source.npz',**z)
        names=['object_motion_source.npz',video.name]
        if p.get('registration'):
            reg=read(p['registration']);scale=float(reg['source_to_task_scale']);rigid=np.asarray(reg['source_to_task_rigid'])
            camera=z['camera_to_world'].copy();camera[:,:3,:3]=rigid[:3,:3]@camera[:,:3,:3]
            camera[:,:3,3]=scale*(camera[:,:3,3]@rigid[:3,:3].T)+rigid[:3,3]
            pc=z['poses_camera'].copy();pc[:,:3,3]*=scale
            np.savez_compressed(out/'object_motion_shared.npz',**dict(z,scale=z['scale']*scale,camera_to_world=camera,poses_camera=pc,poses_world=camera@pc))
            names.append('object_motion_shared.npz')
        definition=dict(run=str(run),review=str(detail) if detail else None,mesh=p['mesh'],scene=p['scene'],frames=len(frames),
                        detail_decision=read(detail)['decision'] if detail else 'not_reviewed',
                        candidate_only=candidate_only,selected_comparison=selection,
                        accepted=False,comparison_parent=comparison_parent,
                        crop=crop,mesh_colors=p.get('mesh_colors'),
                        comparison_columns=(['source','geometry','unmasked','environment'] if p.get('mesh_colors')
                                            else ['source','previous','current','environment']),
                        comparison_video=str(video),timeline_review_required=True,
                        scene_frame='source_world',registration=p.get('registration'),source_scale=float(z['scale']),
                        shared_motion_frame='registered_shared_world' if p.get('registration') else None,
                        source_motion=str(out/'object_motion_source.npz'),
                        shared_motion=str(out/'object_motion_shared.npz') if p.get('registration') else None,
                        timings=dict(before=bt,after=at,environment=et,seconds=time.monotonic()-started),
                        limitations=limitations,video_decoded=False,
                        source_time_base=source_timeline['time_base'],timestamp_check=timestamp_check,
                        scope=('Focused selection only; final detail and full timeline review remain required' if candidate_only
                               else 'Reviewed detail frames; all-frame numerical audit; complete video viewing remains required'))
        check=cv2.VideoCapture(str(video));decoded=0
        while check.read()[0]:decoded+=1
        check.release()
        if decoded!=len(frames):raise ValueError('Encoded timeline is incomplete')
        definition['video_decoded']=True;write(out/'definition.json',definition);names.append('definition.json')
        from .timeline_review import template
        template_path=out/'timeline_review.template.json'
        write(template_path,template(out/'definition.json'));names.append(template_path.name)
        complete(out,dict(status='awaiting_timeline_review',frames=decoded),names)
        return dict(export_result(out,False),seconds=definition['timings']['seconds'])
