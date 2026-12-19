"""The result video and motions at source timestamps, and the child's self-review."""
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import numpy as np
from ..workflow.io import read,write
from .contract import bound,verify

VIEWS=('result',)


def timeline(path):
    r=subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-show_frames',
        '-show_entries','frame=best_effort_timestamp:stream=time_base,avg_frame_rate','-of','json',str(path)],
        check=True,capture_output=True,text=True)
    v=json.loads(r.stdout);tb=Fraction(v['streams'][0]['time_base'])
    pts=np.array([int(f['best_effort_timestamp']) for f in v['frames']],np.int64)
    if len(pts)<2 or np.any(np.diff(pts)<=0):raise ValueError('Video needs a strictly increasing decoded timeline')
    return dict(pts=pts,time_base=[tb.numerator,tb.denominator],fps=float(Fraction(v['streams'][0]['avg_frame_rate'])))


def pts_filter(pts, time_base):
    p=np.asarray(pts,np.int64);step=int(np.median(np.diff(p)))
    if len(p)<2 or step<=0 or np.any(np.diff(p)<=0):raise ValueError('Invalid source PTS')
    # Normalize presentation origin, preserve every actual inter-frame interval.
    expression=f'N*{step}'
    for i,delta in enumerate(np.diff(p)-step):
        if delta:expression+=f'+{int(delta)}*gte(N\\,{i+1})'
    return f'settb={time_base[0]}/{time_base[1]},setpts={expression}'


def check_video(path, source):
    actual=timeline(path);a=actual['pts']*float(Fraction(*actual['time_base']))
    expected=(source['pts']-source['pts'][0])*float(Fraction(*source['time_base']))
    if len(a)!=len(expected) or not np.allclose(a-a[0],expected,rtol=0,atol=max(1e-6,float(Fraction(*actual['time_base'])))):
        raise ValueError('MP4 frame timestamps differ from source: '+str(path))
    # ffprobe enumerates timestamps; ffmpeg separately decodes every packet.
    subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(path),'-map','0:v:0','-f','null','-'],
                   check=True,capture_output=True)
    return dict(frames=len(a),time_base=actual['time_base'],decoded=True)


def retime(raw, dest, source):
    """Re-encode raw (one frame per source frame) at the source's own presentation timestamps."""
    num,den=source['time_base']
    subprocess.run(['ffmpeg','-v','error','-i',str(raw),'-vf',pts_filter(source['pts'],source['time_base']),'-an','-vsync','0',
        '-enc_time_base',f'{num}:{den}','-video_track_timescale',str(den),'-c:v','libx264','-threads','4',
        '-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(dest)],check=True,capture_output=True)
    return check_video(dest,source)


def draw_video(run, output, source, **options):
    from ..humanfit.video import render
    raw = output.with_suffix('.raw.mp4')
    render(run,raw,**options)
    checked = retime(raw,output,source)
    raw.unlink()
    return checked


def render(root, h, fit, output, options=None, *, working_object=None, working_video=None):
    """humanfit's result video (source overlay, two side views, both hands) and the motions, at source timing."""
    from .session import result
    options=dict(options or {})
    if set(options)-{'title','fast_dynamics_mode','dynamics','layout'}:raise ValueError('Unknown render option')
    fast=options.get('fast_dynamics_mode',False)
    if type(fast) is not bool:raise ValueError('fast_dynamics_mode must be boolean')
    working=working_object is not None
    if working and fast:raise ValueError('A working preview needs a video')
    source=timeline(h['video']['path']);n=h['frames']['frame_count']
    if len(source['pts'])!=n:raise ValueError('Decoded source differs from prepared timeline')
    obj=working_object if working else result(root,'object')
    timing=dict(source_pts=source['pts'],source_time_base=np.array(source['time_base']),source_video=np.array(h['video']['path']))
    with np.load(fit['motion'],allow_pickle=False) as z:human=dict(z)
    with np.load(obj['motion'],allow_pickle=False) as z:rigid=dict(z)
    camera_to_world,object_pose=rigid['camera_to_world'],rigid['poses_camera']
    if not np.array_equal(human['frame_ids'],np.arange(n)) or not np.array_equal(human['frame_ids'],rigid['frame_ids']):
        raise ValueError('Human, object and source frame identities disagree')
    summary_path=Path(fit['run'])/'summary.json'
    summary=read(summary_path) if summary_path.is_file() else {}
    from .preview import same_object_motion
    for name in ('object_binding','handseq_object'):
        if binding := summary.get(name):
            verify(binding)
            if not same_object_motion(binding['path'],obj['motion']):
                raise ValueError('Register and fit the same handseq object trajectory before delivery')
    for item in summary.get('hand_tracks',[]):
        for name in ('motion_binding','metadata_binding'):
            if item.get(name):verify(item[name])
    fitted_object=summary.get('clip',{}).get('sources',{}).get('object_motion')
    if fitted_object and not same_object_motion(fitted_object,obj['motion']):
        raise ValueError('Register and fit the same object trajectory before delivery')
    if 'source_pts' in rigid and (not np.array_equal(rigid['source_pts'],source['pts']) or
                                  not np.array_equal(rigid['source_time_base'],source['time_base'])):
        raise ValueError('Object timestamps disagree with the source video')
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    checks,videos={},{}
    if not fast:
        if working_video:
            from shutil import copyfile
            verify(working_video)
            copyfile(working_video['path'],out/'result.mp4')
            checks['result']=check_video(out/'result.mp4',source)
        else:
            draw_options=dict(title=options.get('title'))
            if 'layout' in options:draw_options['layout']=options['layout']
            checks['result']=draw_video(fit['run'],out/'result.mp4',source,**draw_options)
        videos['result']=bound(out/'result.mp4')
    # the person in the object's source world too (the object export carries poses_world in the same frame)
    joints_world=np.einsum('nij,nkj->nki',camera_to_world[:,:3,:3],human['joints_camera'])+camera_to_world[:,None,:3,3]
    np.savez_compressed(out/'human_smplx.npz',**human,camera_to_world=camera_to_world,joints_world=joints_world,**timing)
    if working:
        np.savez_compressed(out/'object_motion.npz',**dict(rigid,**timing))
    exports=dict(human=bound(out/'human_smplx.npz'),object=bound(out/'object_motion.npz' if working else obj['motion']))
    anchors=Path(fit['run'])/'anchors.npz'
    if anchors.is_file():       # the grips' contact as human2robot takes it: fingertip anchors on the object, and the hands
        from ..humanfit.anchors import export
        for name,path in zip(('contact_targets','human_hands'),export(out,anchors,human,camera_to_world,object_pose,source_timing=timing)):
            exports[name]=bound(path)
    from .dynamics import replay, semantics
    contact_source=h.get('source_review',{})
    evidence={}
    if anchors.is_file():
        with np.load(anchors,allow_pickle=False) as z:
            evidence={k:z[k] for k in z.files if '_patch_' in k and not k.endswith(('_points','_targets'))}
    exports['contact_semantics']=bound(semantics(out,contact_source,human,evidence,source))
    if working:
        physical=dict(schema='rigid-replay/v1',status='unassessed',reason='Working animation awaits final evaluation',findings=[],unknown=[[0,n-1]])
        write(out/'dynamics.json',physical)
    elif 'scale' in rigid and 'global_scale' in human:
        physical=replay(out,h,contact_source,human,rigid,fit,source,options.get('dynamics'))
    else:
        physical=dict(schema='rigid-replay/v1',status='unassessed',reason='Missing metric scale',findings=[],unknown=[[0,n-1]])
        write(out/'dynamics.json',physical)
    exports['dynamics']=bound(out/'dynamics.json')
    if fast and (not contact_source or 'scale' not in rigid or 'global_scale' not in human):
        raise ValueError('Dynamics training export needs reviewed semantics and metric scale')
    definition=read(obj['definition']) if obj.get('definition') else {}
    if definition.get('shared_motion'):exports['object_shared']=bound(definition['shared_motion'])
    parts=Path(fit['run'])/'parts_motion.npz'
    if parts.is_file():exports['object_parts']=bound(parts)     # the straps bent as the hands held them, per frame
    manifest=dict(schema='video-task-media/v3',motion=bound(fit['motion']),object_motion=bound(obj['motion']),
        scene=bound(h['scene']['path']),mesh=bound(h['asset']['mesh']),source=bound(h['video']['path']),
        registration=h['registration'],videos=videos,exports=exports,fast_dynamics_mode=fast,
        numerical_media_checks=checks,renderer=None if fast else 'humanfit boards (PyTorch3D)',visual_acceptance=False,
        humanfit_run=fit['run'])
    if working:
        manifest.update(status='working_preview',fit_summary=bound(summary_path),
                        object_registered=bool(obj.get('definition')),finding_count=len(fit.get('findings',[])))
    write(out/'manifest.json',manifest)
    write(out/'self_review.template.json',dict(actually_viewed=False,reviewer='',notes='',images=[],
        viewed_ranges={k:[] for k in videos},dynamics_findings=[],limitations=[],upstream_issues=[]))
    return dict(manifest=str(out/'manifest.json'),video=None if fast else str(out/'result.mp4'),dynamics=str(out/'dynamics.json'),
                findings=physical['findings'],review_template=str(out/'self_review.template.json'),
                next=('Watch the whole fitted action against the source; keep this revision and fix the largest visible conflict.'
                      if working else 'Review flagged replay intervals against the source and the fitted contact boards, then finalize'
                      if fast else 'Watch the result video and review any flagged replay intervals, then finalize'))


def validate_review(root, value):
    from .session import result,visual
    from ..workflow.schema import coverage
    review=value['review'];visual(review)
    if review.get('upstream_issues'):
        raise ValueError('Upstream geometry/trajectory issues require revision of their stage and affected descendants before finalization')
    media=result(root,'render');manifest=read(media['manifest']);n=read(Path(root)/'input.json')['frames']['frame_count']
    if value.get('render')!=bound(media['manifest']):raise ValueError('Review must bind the current render manifest')
    inspected={i['sha256'] for i in review['images']}
    if manifest.get('fast_dynamics_mode'):
        fit_review=result(root,'humanfit').get('review',{})
        if not inspected.intersection({i['sha256'] for i in fit_review.get('images',[])}):
            raise ValueError('Bind inspected final humanfit boards in the dynamics review')
    if manifest.get('exports',{}).get('dynamics'):
        from .validation import dispositions
        report=manifest['exports']['dynamics']
        verify(report)
        dispositions(read(report['path'])['findings'],review.get('dynamics_findings',[]),'dynamics')
    for view in (() if manifest.get('fast_dynamics_mode') else VIEWS):
        coverage(review['viewed_ranges'][view],n)
        verify(manifest['videos'][view])
        if manifest['videos'][view]['sha256'] not in inspected:raise ValueError('Review must bind each actually inspected final video')
    fit=result(root,'humanfit')
    from ..contact_audit.hooks import delivery_check
    independent_files=delivery_check(root,fit,review)
    if fit.get('findings') and not review.get('limitations'):
        raise ValueError('Carry the humanfit findings kept as limitations into the delivery limitations')
    return [media['manifest'],*[v['path'] for v in manifest['videos'].values()],
            *[v['path'] for v in manifest['exports'].values()],*[v['path'] for v in review['images']],*independent_files]


BODY_JOINTS=dict(pelvis=0,left_ankle=7,right_ankle=8,left_shoulder=16,right_shoulder=17,left_elbow=18,right_elbow=19,
                 left_wrist=20,right_wrist=21)


def human_cost(run):
    """How far the delivered body moved from the body-only pass, per joint, in cm of the person as the fit scales it
    (the delivered motion's global_scale, which size_search sets): what holding the object cost the body. A cost to
    explain against the source, not an error against the truth (the body-only pass is no truth). Both passes' scales
    are given: when they differ, part of every joint's move is the body's size. None without a body-only pass."""
    run=Path(run);summary=read(run/'summary.json')
    body_only=(summary.get('options') or {}).get('body_only')
    if not body_only or not Path(body_only).is_file():return None
    with np.load(run/'motion.npz',allow_pickle=False) as a,np.load(body_only,allow_pickle=False) as b:
        ja,jb=a['joints_camera'][:,:22],b['joints_camera'][:,:22]
        scale,scale_b=float(a['global_scale']),float(b['global_scale'])
        valid=a['human_valid'].astype(bool)&b['human_valid'].astype(bool) if 'human_valid' in a.files and 'human_valid' in b.files else None
        same=('frame_ids' not in a.files or 'frame_ids' not in b.files or np.array_equal(a['frame_ids'],b['frame_ids']))
    if ja.shape!=jb.shape or not same:return dict(unavailable='the body-only pass covers other frames than the delivered one')
    moved=np.linalg.norm(ja-jb,axis=-1)/scale*100
    frames=np.flatnonzero(valid) if valid is not None else np.arange(len(moved))
    if not len(frames):return None
    joints={name:dict(median=round(float(np.median(moved[frames,i])),1),p90=round(float(np.percentile(moved[frames,i],90)),1),
                      max=round(float(moved[frames,i].max()),1),worst_frame=int(frames[np.argmax(moved[frames,i])]))
            for name,i in BODY_JOINTS.items()}
    stats=read(run/'audit.json').get('stats',{})
    pulled={k[:-len('_pulled_px')]:v.get('p95') for k,v in stats.items() if k.endswith('_pulled_px') and isinstance(v,dict)}
    return dict(units='cm of the person at the delivered motion\'s global_scale',body_only=str(body_only),frames=int(len(frames)),
                global_scale=scale,body_only_global_scale=scale_b,size_ratio=round(scale/scale_b,4),joints=joints,
                image_pulled_px_p95=pulled,
                note='the delivered body against the body-only pass: what holding the object cost it; explain it against '
                     'the source, it is no error against a truth')


def session_ledger(session):
    """One object session's runs (how each was made: a solve with or without the body-only held points, an interval
    solve, an operation on a parent run) and its selections in the order they happened (work.json events)."""
    runs=[]
    for request in sorted((session/'runs').glob('*/request.json')):
        r=read(request);parent=r.get('motion')
        how=('operation '+str(r['operation'])) if r.get('operation') else 'interval solve' if r.get('intervals') else 'solve'
        runs.append(dict(run=request.parent.name,how=how,held_points=bool(r.get('held_points')),
                         parent=Path(parent).parent.name if parent else None,finished=(request.parent/'result.json').is_file()))
    work=read(session/'work.json') if (session/'work.json').is_file() else {}
    selections=[dict(run=Path(e.get('run','')).name,time=e.get('time'),decision=(e.get('request') or {}).get('decision'),
                     reason=(e.get('request') or {}).get('reason'),issues=(e.get('request') or {}).get('issues'),
                     resolved=(e.get('request') or {}).get('resolved'))
                for e in sorted(work.get('events',[]),key=lambda e:e.get('time',0)) if e.get('kind')=='select']
    return runs,selections


def started(session):
    """When an object session began, from records that keep it when files are copied: its object_init operation's
    completion record (the times it wrote down), else its first selection; 0 without either."""
    completion=Path(session).parent/'completion.json'
    if completion.is_file():
        times=[f['mtime_ns'] for f in read(completion).get('files',[]) if f.get('mtime_ns')]
        if times:return min(times)/1e9
    work=Path(session)/'work.json'
    return min([e.get('time',0.) for e in (read(work).get('events',[]) if work.is_file() else [])],default=0.)


def object_choices(root, motion):
    """Every object session the video's task made (an object_init started again leaves the earlier one), from each
    session's own ledger: its runs and how they were made, its selections by time with adopt/reject and the reason;
    and which session and run were delivered."""
    from ..humanfit.clip import object_session
    delivered=object_session(motion)
    sessions=sorted({p.parent.resolve() for p in (Path(root)/'operations').glob('*/object_session/session.json')}|{delivered.resolve()},
                    key=started)
    out=[]
    for session in sessions:
        runs,selections=session_ledger(session)
        out.append(dict(session=str(session),delivered=session==delivered.resolve(),runs=runs,selections=selections))
    run=next((p.name for p in Path(motion).resolve().parents if p.parent.name=='runs'),None)
    return dict(sessions=out,delivered_session=str(delivered.resolve()),delivered_run=run)


def summary(make, *args):
    """A delivery summary that cannot stop the delivery: what failed instead of it."""
    try:
        return make(*args)
    except Exception as error:                                                     # noqa: BLE001
        return dict(unavailable=f'{type(error).__name__}: {error}')


def finalize(root, request):
    from .session import result,record
    from ..workflow.schema import identifier
    identifier(request['id'])
    value=dict(render=bound(result(root,'render')['manifest']),review=request['review'])
    validate_review(root,value)
    out=Path(root)/'deliveries'/request['id'];out.mkdir(parents=True,exist_ok=False)
    media=read(result(root,'render')['manifest']);fit=result(root,'humanfit');obj=result(root,'object')
    # the render left visual_acceptance false (a tool sees nothing); the validated self-review is that acceptance, except
    # for findings the conversation escalated: a person reviews those
    escalated=[r['id'] for r in fit.get('findings',[]) if r.get('decision')=='escalated']
    # an independent contact audit that could measure nothing is no audit: delivered, and a person looks at it
    from ..contact_audit.hooks import unassessed
    unchecked=unassessed(request['review'])
    escalated.extend(row['id'] for row in request['review'].get('dynamics_findings',[]) if row['decision']!='accepted_limitation')
    fast=media.get('fast_dynamics_mode',False)
    delivery=dict(media,visual_acceptance=not fast,self_review=request['review'],escalated=escalated,
                  independent_contact=request['review'].get('contact_source_audit'),
                  **({'independent_contact_unassessed':request['review']['contact_source_unassessed']} if unchecked else {}),
                  status='needs_review' if escalated or unchecked else ('dynamics_reviewed' if fast else 'completed_self_reviewed'),
                  parent_review_required=bool(escalated or unchecked),
                  object=dict(definition=obj['definition'],motion=obj['motion'],timeline_review=obj.get('timeline_review'),
                              choices=summary(object_choices,root,obj['motion'])),
                  humanfit=dict(run=fit['run'],audit=read(Path(fit['run'])/'audit.json')['status'],findings=fit.get('findings',[]),
                                human_cost=summary(human_cost,fit['run'])))
    write(out/'delivery.json',delivery)
    value['manifest']=str(out/'delivery.json')
    status=record(root,dict(stage='delivery',result=value))
    return dict(delivery=str(out/'delivery.json'),status=status['status'],videos={k:v['path'] for k,v in media['videos'].items()},
                exports={k:v['path'] for k,v in media['exports'].items()},limitations=request['review']['limitations'])
