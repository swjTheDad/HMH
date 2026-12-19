"""Thin executable adapters to the current native modules; no visual answers."""
from contextlib import contextmanager, nullcontext
from pathlib import Path
import shutil
import time
import numpy as np
from ..workflow.io import read,write,locked,stamps,unchanged
from ..workflow.schema import identifier
from .session import result,child_handoff,record,load

OBJECT_OPS=('object_init','object_candidates','object_apply','object_adjust','object_solve','object_preview',
            'object_point_track','object_export','object_compare','object_next','object_observe','object_select','object_compose')
OPDEPS={**{op:['semantics'] for op in OBJECT_OPS},
        'source_package':[], 'handseq_plan':[], 'handseq_solve':['object','semantics','baseline'],
        'handseq_review':['object'], 'handseq_occlusion_repair':['object'],
        'static_poses':[],'active_init':['semantics'],'references_export':['active'],'anyhand':['references'],
        'reference_compare':['semantics'],
        'baseline':['semantics'],
        'humanfit':['object','anyhand','baseline'],'humanfit_review':['object','anyhand','baseline'],
        'humanfit_local':['object','anyhand','baseline'],
        'humanfit_repair':['object','anyhand','baseline'],
        'humanfit_keys':['object','anyhand','baseline'],
        'handseq':['object','semantics','baseline'],
        'humanfit_body':['semantics','baseline'],
        'joint_preview':['semantics','baseline'],
        'joint_compare':['semantics','baseline'],
        'render':['humanfit']}


# Operations that compute nothing on the conversation's card (resources.card): an object solve renders its silhouettes
# through MuJoCo's own context and solves with numpy and scipy (measured: no CUDA process, 0% of the card); the others
# only write records or cut the source video into sheets. An operation not listed takes the card: listing one is a
# claim to check by measuring, not by reading.
CARD_FREE=('object_solve','object_next','object_observe','object_select','source_package','handseq_plan','handseq_review')
_computing=set()


def group_lock(op):
    """The session lock an operation computes under: the object operations (they write the object session) one, all
    the others (the person, the hands) another, so a solve of the object and a fit of the person run side by side:
    neither reads what the other writes (the person's fit reads the registered object, a solve the finished fit's
    held points)."""
    return '.object.lock' if op in OBJECT_OPS or op=='static_poses' else '.compute.lock'


@contextmanager
def computing(root, name):
    """One computation of an operation id at a time, across processes: a second caller of the same id waits here and
    then finds the first one's result, instead of a folder without a result yet."""
    key=(str(Path(root).resolve()),name)
    if key in _computing:
        yield
        return
    with locked(Path(root)/'locks'/(name+'.lock')):
        _computing.add(key)
        try:yield
        finally:_computing.discard(key)


def code_identity(op):
    """One digest of the source the operation depends on: what run() does for this op and everything that reaches
    (code_closure, by what the code references). A result is this code's result: after the tools change (the batch
    pointed at another checkout, a fix), the same request is computed again instead of answered from before."""
    from ..code_closure import identity
    return identity('obj_retarget.video_task.operations:run',select=('op',op))


def operation_inputs(root, request):
    op=request['op']
    if op not in OPDEPS:raise ValueError('Unknown operation: '+op)
    m=load(root);deps={}
    options=request.get('options') or {}
    needed=OPDEPS[op]
    if op=='handseq' and options.get('object_motion'):
        needed=['semantics','baseline']
    for stage in needed:
        result(root,stage);deps[stage]=m['stages'][stage]['id']
    paths=[]
    def visit(value):
        if isinstance(value,dict):
            for v in value.values():visit(v)
        elif isinstance(value,list):
            for v in value:visit(v)
        elif isinstance(value,str) and value.startswith('/') and Path(value).is_file():paths.append(value)
    visit(request.get('options',{}))
    if op=='joint_preview':
        from .preview import inputs
        paths.extend(inputs(root,options))
        deps.update({s:m['stages'][s]['id'] for s in ('references','anyhand')
                     if m['stages'].get(s,{}).get('status')=='complete'})
    if op=='joint_compare':
        from .preview import compare_inputs
        paths.extend(compare_inputs(root,options))
    if options.get('perception'):
        from ..adapters.perception import evidence_files
        paths.extend(p for entry in options['perception'] for p in evidence_files(entry))
    if op=='humanfit_repair':
        from ..humanfit.pipeline import repair_input_files
        paths.extend(str(p) for p in repair_input_files(options['run']))
    if op=='handseq_review':
        from ..humanfit.handseq.frame_review import input_paths
        paths.extend(input_paths(options['comparison'], read(Path(root)/'input.json')['video']['path'],
                                 result(root,'object')['motion'], options.get('review')))
    if op=='handseq_occlusion_repair':
        from ..humanfit.handseq.occlusion_repair import inputs
        from ..humanfit.handseq.reuse import problem_files
        evidence, review, _, track = inputs(options['evidence'])
        bench = Path(options['bench'])
        keys = bench/'keys.json'
        paths.extend([keys, evidence['review']['path'], review['comparison']['path'], review['source']['path'],
                      result(root,'object')['motion'], *problem_files(bench,read(keys)['sources'],starts=[track])])
    for name in ('hand_tracks','key_hands'):
        folder=options.get(name)
        if isinstance(folder,str) and Path(folder).is_dir():
            paths.extend(str(p) for p in Path(folder).rglob('*') if p.suffix in ('.json','.npz') and p.is_file())
        elif name=='hand_tracks' and folder:
            for item in folder if isinstance(folder,list) else [folder]:
                track=Path(item)
                paths.extend(p for p in (track.with_suffix('.json'), track.parent/'handseq_plan.json') if p.is_file())
    handseq_inputs={}
    if op=='handseq_solve' and options.get('bench'):
        from ..humanfit.handseq.reuse import named_files, problem_files, sha
        bench = Path(options['bench'])
        keys = bench / 'keys.json'
        sources = read(keys)['sources']
        readings=options.get('readings') or Path(sources['body_only']).parent/'dense/prediction/anyhand_result.json'
        paths.extend([keys, *problem_files(bench, sources, readings, (options.get('starts') or {}).values())])
        handseq_inputs['object']=[sha(p) for p in (sources['object'], result(root,'object')['motion'])]
        for name in ('source_annotation','source_region_map'):
            if options.get(name):
                paths.extend(named_files(read(options[name])))
        if isinstance(options.get('lines'),str):
            handseq_inputs['lines']=sha(options['lines'])
    value=dict(dependencies=deps,files=stamps(paths),code=code_identity(op))
    if handseq_inputs:
        value['handseq_inputs']=handseq_inputs
    if op=='humanfit_body':
        from .body_cache import identity
        value['body_fit_key']=identity(root,options)
        value['hand_evidence']={s:m['stages'][s]['id'] for s in ('active','references','anyhand')
                                if s in m['stages']} if options.get('keys',True) else {}
    if op in ('handseq','humanfit','humanfit_keys') and not options.get('body_only'):
        body=body_only_motion(root)
        if body:
            from .contract import bound
            value['body_only']=bound(body)
    if op in ('object_solve','object_compose','object_apply','object_adjust') and options.get('session'):
        from ..object_refinement.observations import evidence
        value['surface_evidence'] = evidence(options['session'])[1]
    if op=='object_point_track':
        from ..adapters.cotracker import provenance, settings
        value['tracker'] = provenance(settings(options.get('model')))
    if op=='object_compare' and options.get('session'):
        value['comparison_best']=read(Path(options['session'])/'work.json').get('best')
    if op in ('object_solve','object_compose') and 'held_points' not in options and options.get('session'):
        # the held points the solve takes without naming any (adopted_held) are an input like a named file: a
        # repeated request must not return a solve made with other ones
        held,source=adopted_held(options['session'])
        value['adopted_held']=dict(path=held,run=source)
        if held and Path(held).is_file():value['files']=stamps(paths+[held])
    return value


def execute(root, request):
    from .resources import pinned_environment
    root=Path(root).resolve();op=request['op'];identifier(request['id'])
    if op=='object_next':
        operation_inputs(root,request)
        from ..object_refinement.work import next_step
        return next_step(request['options']['session'])
    pinned_environment()
    out=root/'operations'/request['id']
    from .hands import OPS as HANDS_OPS
    from .resources import card
    # Hands operations also write the active session, which the hands reference commands lock on their own. The card
    # last, and only by what computes on it: nothing waits for a lock while it holds the card.
    with computing(root,request['id']),locked(root/group_lock(op)),(locked(root/'.hands.lock') if op in HANDS_OPS else nullcontext()),\
            (nullcontext() if op in CARD_FREE else card()):
        inputs=operation_inputs(root,request)
        if out.exists():
            if read(out/'request.json')!=request:raise ValueError('Operation id already used for another request')
            if not (out/'result.json').exists():raise ValueError('Interrupted output retained; use a new id')
            old=read(out/'inputs.json')
            if old.get('code')!=inputs.get('code'):
                # never a silent hit across code versions (a result recorded before the code was part of its inputs
                # says nothing about which code made it)
                raise ValueError('The code of operation '+op+' changed since this result was made'+
                                 ('' if old.get('code') else ' (or it was made before results recorded their code)')+
                                 '; run it again under a new operation id')
            implicit=('adopted_held','hand_evidence','handseq_inputs','body_fit_key','body_only','comparison_best','tracker','surface_evidence')
            if old['dependencies']!=inputs['dependencies'] or any(old.get(k)!=inputs.get(k) for k in implicit) or old['files']!=inputs['files']:
                raise ValueError('Upstream changed; use a new operation id')
            outputs=read(out/'completion.json')['files']
            if op=='object_init':
                outputs=[r for r in outputs if Path(r['path'])!=out/'object_session'/'work.json']
            if not unchanged(outputs):raise ValueError('Operation output changed; use a new id')
            saved = read(out/'result.json')
            if op == 'object_point_track':
                from ..object_refinement.point_tracks import binding
                current = binding(request['options']['session'])
                if not current or current['key'] != saved['key']:
                    raise ValueError('Another point track set is active; select again with a new operation id')
            return dict(saved,cache_hit=True)
        out.mkdir(parents=True);write(out/'request.json',request);write(out/'inputs.json',inputs)
        h=child_handoff(root,out/'handoff.json');started=time.monotonic()
        value=run(root,op,dict(request.get('options',{})),out,h)
        value=dict(value,seconds=time.monotonic()-started,visual_answers_supplied_by_tool=False)
        write(out/'result.json',value)
        write(out/'completion.json',dict(files=stamps(p for p in out.rglob('*') if p.is_file()
            and not (op=='object_init' and p==out/'object_session'/'work.json'))))
        return value


def humanfit_summary(report, run):
    """What an agent reads first after a humanfit run or re-audit."""
    audit=read(Path(run)/'audit.json')
    mesh_review=report.get('final_mesh_review')
    return dict(run=str(run),summary=str(Path(run)/'summary.json'),motion=str(Path(run)/'motion.npz'),
                feasibility=report.get('feasibility'), final_mesh_review=mesh_review,
                solved=(report.get('feasibility') or {}).get('solved',False) and
                (mesh_review is None or mesh_review['verdict']=='pass'),
                audit=audit['status'],findings=[dict(id=f['id'],tier=f.get('tier'),route=f['route']) for f in audit['findings']],
                boards=report.get('boards',[]),size=(report.get('fit') or {}).get('size'),
                keypoint_px=audit['stats'].get('keypoint_px'),iou=audit['stats'].get('iou'),spill=audit['stats'].get('spill'),
                tiers={t:sum(f.get('tier')==t for f in audit['findings']) for t in dict.fromkeys(f.get('tier') for f in audit['findings'])},
                next='Open boards/overview.jpg, boards/hands.jpg and boards/timeline.jpg, then the finding boards in their order: '
                     'contact, soft, hand and body first (how the result looks: fix what is wrong there); the evidence and depth '
                     'ones (the fixed object against the image and the depth map) after, each with its board. Fix causes '
                     '(options, keys, contacts, or the responsible upstream stage) with a new run, or keep a finding as a '
                     'limitation with its reason; then record stage humanfit with run, review and findings')


def current_body_only(root):
    """Finished humanfit_body passes on the current semantics and baseline, newest first."""
    m=load(root);now={s:m['stages'].get(s,{}).get('id') for s in OPDEPS['humanfit_body']}
    evidence={s:m['stages'][s]['id'] for s in ('active','references','anyhand') if s in m['stages']}
    found=[]
    for p in (Path(root)/'operations').glob('*/result.json'):
        request=read(p.parent/'request.json')
        if request['op']!='humanfit_body':continue
        inputs=read(p.parent/'inputs.json')
        expected=evidence if request.get('options',{}).get('keys',True) else {}
        if inputs.get('body_fit_key'):
            from .body_cache import identity
            if inputs['body_fit_key']!=identity(root,request.get('options',{})):continue
        if (inputs['dependencies']==now and inputs.get('hand_evidence',{})==expected
                and (p.parent/'body'/'motion.npz').is_file()):found.append(p.parent)
    return sorted(found,key=lambda p:(p/'result.json').stat().st_mtime,reverse=True)


def adopted_held(session):
    """(held points, run) the agent's adoptions in this session settle on. Only a whole-clip solve the agent adopted
    sets them (its held points, or none when it had none: the agent chose the solve without them), from the seed or
    from a parent motion alike. An adopted operation run, interval solve or compose leaves them as they were, with or
    without held points of its own: a choice made for some frames is not a choice for the clip. (None, None) before
    any whole-clip adoption."""
    session=Path(session);work=session/'work.json'
    events=read(work).get('events',[]) if work.is_file() else []
    held=source=None
    for e in sorted(events,key=lambda e:e.get('time',0)):
        if e.get('kind')!='select' or (e.get('request') or {}).get('decision')!='adopt':continue
        run=Path(e.get('run',''));request=run/'request.json'
        r=read(request) if request.is_file() else {}
        if not r.get('operation') and not r.get('intervals'):
            held,source=r.get('held_points'),run.name
    return (held,source) if held else (None,None)


def held_option(options, session):
    """The held points an object solve or compose takes (VIDEO_TASK step 3: the agent solves with and without the
    body-only pass's held points, compares, adopts one). Named in the request: those ("held_points": null = none).
    Not named: the ones the agent's adoptions settled on in this session (adopted_held), so a later solve does not
    silently drop the choice; returns the run that chose them (recorded with the result), or None."""
    if 'held_points' in options:
        if options['held_points'] is None:
            options.pop('held_points')
        return None
    held,source=adopted_held(session)
    if held:
        options['held_points']=held
    return source


def body_only_motion(root):
    """The newest current humanfit_body motion, or None: humanfit's audit measures how far holding the object pulls
    the person off the image against it."""
    found=current_body_only(root)
    return str(found[0]/'body'/'motion.npz') if found else None


def run(root, op, options, out, h):
    hp=str(out/'handoff.json');runtime=h['runtime']
    if op=='source_package':
        from ..video_frames import sheets, export, stamped
        n=h['frames']['frame_count']
        timeline=sheets(h['video']['path'],out/'timeline',every=max(1,round(h['frames']['fps']/5)),columns=3,width=640)
        originals=export(h['video']['path'],out/'originals',sorted({0,n//2,n-1}))
        stamped_vid=stamped(h['video']['path'],out/'source_stamped.mp4')
        return dict(stamped_video=stamped_vid['video'],stamped_pts_verified=stamped_vid['pts_verified'],
                    timeline=timeline,originals=originals,video=h['video']['path'],
                    next='Open stamped_video directly (native MP4 with exact 0-based f<id> and true source PTS burned in) '
                         'and timeline sheets, then export original pixels around fast actions, face changes, and releases; record semantics')
    if op=='handseq_plan':
        from ..humanfit.handseq.plans import describe, expand
        value=options['lines']
        if isinstance(value,str):
            value=read(value)
        compiled=[describe(p) for p in expand(value,h['frames']['frame_count'])]
        write(out/'compiled.json',compiled)
        return dict(compiled=compiled, plan=str(out/'compiled.json'),
                    next='Check hand, interval, contact patches and motion in the compiled plans before solving.')
    if op=='joint_preview':
        from .preview import run as preview
        return preview(root,h,out,options)
    if op=='joint_compare':
        from .preview import compare_candidates
        return compare_candidates(root,h,out,options)
    if op=='handseq_review':
        from ..humanfit.handseq.frame_review import review_comparison
        return review_comparison(options['comparison'],h['video']['path'],result(root,'object')['motion'],
                                 h['frames']['frame_count'],out,options.get('review'))
    if op=='handseq_occlusion_repair':
        from ..humanfit.handseq.occlusion_repair import run as repair
        return repair(options['bench'],options['evidence'],out,source=h['video']['path'],
                      object_motion=result(root,'object')['motion'])
    if op=='handseq_solve':
        from ..humanfit.handseq.run import solve
        from ..humanfit.handseq.checks import check
        from ..humanfit.handseq.boards import review_flags, strip
        from ..humanfit.keys import open_bench
        bench=options.pop('bench')
        lines=options.pop('lines')
        value=read(lines) if isinstance(lines,str) else lines
        if isinstance(value,dict):
            from ..humanfit.handseq.portfolio import solve as solve_plans
            from ..humanfit.handseq.reuse import sha
            if sha(read(Path(bench)/'keys.json')['sources']['object']) != sha(result(root,'object')['motion']):
                raise ValueError('Rebuild the handseq bench on the current object trajectory')
            answer=solve_plans(bench,value,out/'plans',**options)
            if answer['boards']:
                answer['frame_review_request']=dict(op='handseq_review',options=dict(comparison=answer['candidate_comparison']))
                answer['next'] += ' Use frame_review_request to record the source-camera findings from this review.'
            return answer
        if isinstance(lines,list):
            write(out/'lines.json',lines);lines=str(out/'lines.json')
        track=out/'track'
        entries=solve(bench,lines,track,**options)
        from ..humanfit.handseq.portfolio import hand_result,status
        from ..humanfit.handseq.mesh_review import PENDING
        disposition=status({side:hand_result(entry) for side,entry in entries.items()})
        timeline=check(bench,lines,track,log=lambda *args:None)
        _,b=open_bench(bench)
        boards=review_flags(b,track,who=None)
        review_count=len(boards)
        for side in ('left','right'):
            path=track/f'{side}_timeline.jpg'
            strip(b,side,path,0,len(b.K)-1,track/f'{side}.npz',28,read(lines))
            boards.append(str(path))
        flags=[dict(side=side,span=seg['span'],**f) for side,segs in timeline['hands'].items()
               for seg in segs for f in seg['flags'] if not f.get('confirmed')]
        return dict(hand_tracks=str(track),status=disposition,lines=lines,timeline=str(track/'timeline.json'),flags=flags,boards=boards,
                    review_index=str(track/'review'/'index.json'),review_windows=review_count,
                    next='Review the source and boards. Fit this plan once and read its final mesh review.' if disposition==PENDING else
                         'Open the two timelines and each indexed image once. On a wrist conflict, locate the yellow '
                         'source wrist in the full frame and compare the matching raw and fitted crops. Check identity, contact timing, region and '
                         'object pose before solving again. Record each flag separately before fitting the person.')
    if op=='object_init':
        from ..object_refinement.session import initialize
        from ..workflow.object_appearance import reference as appearance_reference
        semantics=result(root,'semantics')
        value=initialize(dict(handoff=hp,motion=h['object_seed']['path'],
            states=semantics['object_states']['path'],environment_priors=semantics['environment_priors']['path'],
            registration=h['registration']['path'],workflow=options.get('workflow','guided_v2'),
            tracking_diagnostics=h['object_seed'].get('tracking_diagnostics'),
            mesh_colors=appearance_reference(h, options),
            **({'static_poses': options['static_poses']} if options.get('static_poses') else {})),out/'object_session')
        write(Path(root)/'object_session.json',dict(session=value['session'],
              semantics=load(root)['stages']['semantics']['id']))
        return value
    if op in OBJECT_OPS:
        session=options.pop('session')
        if op=='object_point_track':
            from ..object_refinement.point_tracks import make
            return make(session,options)
        if op in ('object_next','object_observe','object_select'):
            from ..object_refinement import work
            return work.next_step(session) if op=='object_next' else getattr(work,op.removeprefix('object_'))(session,options)
        if op=='object_compare':
            from ..object_refinement.boards import compare
            return compare(session,options)
        if op=='object_adjust':
            from ..object_refinement.adjust import adjust
            return adjust(session,options)
        inherited=held_option(options,session) if op in ('object_solve','object_compose') else None
        if op=='object_compose':
            from ..object_refinement.compose import compose
            return dict(compose(session,options),held_points=options.get('held_points'),held_points_adopted_in=inherited)
        if op in ('object_candidates','object_apply'):
            from ..object_refinement import visual
            if op=='object_candidates':
                from ..object_refinement.session import inputs
                if inputs(session)[0].get('workflow')=='guided_v2':options.setdefault('compact',True)
            return getattr(visual,op.removeprefix('object_'))(session,options)
        if op=='object_solve':
            from ..object_refinement.session import solve
            return dict(solve(session,options),held_points=options.get('held_points'),held_points_adopted_in=inherited)
        from ..object_refinement import review
        if op=='object_preview':return review.preview(session,options['run'],options.get('frames'))
        r=review.export(session,options['run'],candidate_only=options.get('candidate_only',False));definition=Path(r['delivery'])/'definition.json'
        return dict(r,definition=str(definition),
                    next=r['next'] if options.get('candidate_only') else
                    'Inspect the complete object comparison video and diagnosed windows; object_refinement timeline-review returns the object record_request after acceptance.')
    if op=='static_poses':
        # the shared-size stage's pose of this video and the scene faces it touches, for object_init
        from ..asset_fit.static_poses import static_poses
        from ..common import sha256
        asset=Path(options['asset']).resolve();info=read(asset/'object'/'asset.json')
        if sha256(h['asset']['mesh'])!=info['mesh_sha256']:raise ValueError('The asset is not the handoff\'s mesh')
        if info.get('shared'):   # sized by shared_object_scale and share
            if Path(info['shared']['export']['path']).resolve()!=Path(h['shared_scale']['path']).resolve():
                raise ValueError('The asset carries another shared-size export than the handoff')
        elif Path(read(h['shared_scale']['path']).get('calibration',{}).get('path','')).resolve()!=(asset/'fit'/'calibration.json').resolve():
            raise ValueError('The handoff\'s shared size was not exported from this asset\'s scene fit')   # asset_fit export-scale
        video=sha256(h['video']['path'])
        sources=[s['id'] for s in read(read(asset/'fit'/'calibration.json')['task'])['sources'] if sha256(s['video'])==video]
        if len(sources)==0 and read(h['shared_scale']['path']).get('frozen_parent_asset'):
            return dict(static_poses=None,source=None,
                        next='new video attached to frozen parent asset (registration_only): object_init without static_poses')
        if len(sources)!=1:raise ValueError('The asset has no unique source for this video')
        path=static_poses(asset,sources[0],h['object_seed']['path'],h['scene']['path'],out/'static_poses.json',
                          cameras=h['observations']['path'])
        return dict(static_poses=path,source=sources[0],
                    next='object_init with options {"static_poses": THIS PATH}' if path else
                         'no shared-size sample of this video lies on its timeline: object_init without static_poses')
    if op=='active_init':
        from ..active_vision import init
        return init(dict(options,video=h['video']['path']),out/'active')
    if op=='references_export':
        from ..active_vision import export
        r=export(result(root,'active')['session'],out/'references')
        record(root,dict(stage='references',result=dict(generated_hands=r['generated_hands'])))
        return r
    if op=='reference_compare':
        from .hands import compare_references
        return compare_references(root,options,out,runtime)
    if op=='anyhand':
        from ..frontend.runtime import load_runtime
        from ..workflow.backend import model_command
        from .inference import cached_batch
        if set(options)-{'bbox_rescale'}:raise ValueError('AnyHand options support bbox_rescale only')
        cfg=load_runtime(runtime);model=cfg['anyhand'];rows=read(result(root,'references')['generated_hands'])['items']
        def predict(items):
            dest=out/'prediction';dest.mkdir()
            spec=dict(options,config=dict(runtime=runtime),output=str(dest),export_projection=True,
                      dependencies=dict(generated_hands=dict(items=items)))
            write(dest/'request.json',spec)
            model_command(cfg,'anyhand',['-m','obj_retarget.workflow.anyhand_worker','--request',str(dest/'request.json')],dest)
            return read(dest/'anyhand_result.json')['items']
        settings=dict(model=model,options=options,projection=True,
            files=stamps([model['checkpoint'],model['model_config'],Path(model['mano_dir'])/'MANO_RIGHT.pkl']))
        cached=cached_batch(root,'anyhand',rows,settings,['prediction','model_input'],predict)
        write(out/'anyhand_result.json',cached)
        from .hands import reading_board, reading_name
        boards=[reading_board(item,out/'readings'/f'{reading_name(item)}.jpg') for item in cached['items']]
        return dict(path=str(out/'anyhand_result.json'),reused=cached['reused'],inferred=cached['inferred'],boards=boards,
                    next='Open every reading board: does each finger of the hand AnyHand reads lie on the same finger of the '
                         'reference, and the wrist and knuckles on the hand? Record stage anyhand with the review and a decision per '
                         'key: pass, or reject (a misread hand is no evidence; humanfit then leaves that key out)')
    if op=='baseline':
        from .baseline import scaled, board
        multiplier=float(options.get('scale_multiplier',1.))
        if not np.isfinite(multiplier) or multiplier<=0:raise ValueError('Positive whole-clip body scale multiplier required')
        scaled(h,multiplier,out/'human_motion.npz')
        return dict(motion=str(out/'human_motion.npz'),scale_multiplier=multiplier,board=board(h,out/'human_motion.npz',out/'board.jpg'),
                    next='Open the board (source and the person over it): body proportions and identity; record stage baseline '
                         'with the board in its review, or run again with another scale_multiplier')
    if op=='humanfit':
        # the whole SMPL-X person on the accepted object: hand keys, scale, grips, track, fit, audit, boards
        from ..humanfit import pipeline
        options.setdefault('body_only',body_only_motion(root))
        report=pipeline.run(out/'run',root,result(root,'object')['motion'],options)
        if 'object_proposal' in report:
            return report
        return humanfit_summary(report,out/'run')
    if op=='humanfit_keys':
        # the keys workbench (humanfit/keys.py): every holding key's hand placed and settled on the object, with a board,
        # for the agent to look at, edit (python -m obj_retarget.humanfit key) and accept or mark a conflict
        from ..humanfit import keys
        body=options.get('body_only') or body_only_motion(root)
        if not body:raise ValueError('Run humanfit_body first: the workbench places the hands against the person alone')
        rows=keys.prepare(out/'keys',root,result(root,'object')['motion'],body,options.get('contacts'),options.get('skip_keys',()))
        from ..humanfit import holds, tools
        found=holds.prepare(out/'keys',options=options.get('holds'))   # each hold's candidates, judged over all its frames
        times=tools.timelines(out/'keys')                               # each hold in time, approach to release
        places=tools.regions(out/'keys')                                # the object's named faces, edges, bands
        return dict(bench=str(out/'keys'),keys=[dict(key=r['key'],board=str(r['board']),verdict=r['measure']['verdict']) for r in rows],
                    holds=[dict(id=h['id'],board=h['board'],default=h['choice'],evidence=h.get('evidence')) for h in found],
                    timelines=[t['board'] for t in times],regions=places,
                    next='Per hold (docs/VIDEO_TASK.md humanfit 1): read BENCH/timeline/HOLD.jpg (which hand, where it is clearest, '
                         'what turns and hides it later) and BENCH/regions.jpg; write the relation with run.sh python -B -m '
                         'obj_retarget.humanfit relate BENCH HOLD --relation JSON; solve a hand to it (humanfit keyframe BENCH FROM FRAME, '
                         'humanfit key BENCH NAME --ops [{"op":"relate",...}]); check it over the hold (humanfit carry BENCH NAME); '
                         'decide with humanfit hold BENCH HOLD --choose NAME [--phases ...] --why TEXT. Then humanfit with options '
                         '{"key_hands": BENCH}')
    if op=='handseq':
        # sequence hands (humanfit/handseq, docs/HANDSEQ.md): the clip as a bare keys bench, the object's named regions and
        # each hand's time strip over the whole clip, for the agent to write one line per span and hand from
        from ..humanfit import tools
        from ..humanfit.handseq import boards
        from ..humanfit.handseq.scene import dense_items,readings_file
        from ..humanfit.keys import Bench
        from .preview import working_object
        body=options.get('body_only') or body_only_motion(root)
        if not body:raise ValueError('Run humanfit_body first (options {"dense":{"model":"hamer"}}): the hands are read on its boxes')
        obj=working_object(root,options.get('object_motion'))
        bench=Bench(root,obj['motion'],body,out/'bench')
        items,reader=dense_items(bench)
        if not items:raise ValueError('The humanfit_body pass has no dense hand readings ('+str(readings_file(bench))+'): run it with dense on')
        from ..contact_audit.hooks import entry as source_contact_entry
        independent=source_contact_entry(root,body,out/'independent_contact')
        write(out/'bench'/'keys.json',dict(sources=bench.sources,settings={},keys=[],not_holding=[],note='a bare bench: no key placed'))
        places=tools.regions(out/'bench')
        strips=[]
        for side in ('left','right'):
            path=out/'strips'/f'{side}_0-{len(bench.K)-1}.jpg';path.parent.mkdir(parents=True,exist_ok=True)
            boards.strip(bench,side,path,0,len(bench.K)-1,n=28);strips.append(str(path))
        return dict(bench=str(out/'bench'),body_only=str(body),object_motion=obj['motion'],object_registered=bool(obj.get('definition')),
                    readings=dict(file=str(readings_file(bench)),reader=reader,count=len(items)),
                    strips=strips,regions=places,independent_contact=independent,
                    preview_request=dict(op='joint_preview',options=dict(bench=str(out/'bench'),lines='PATH_TO_LINES')),
                    next='Open the source, strips and BENCH/regions.jpg. Write hand lines and start joint_preview with the '
                         'request above so fitted hands and body can be watched with the object. Independent source '
                         'annotation can start now. Keep the first video and work on the largest visible conflict.')
    if op=='humanfit_review':
        # audit and boards again for an earlier run (after a code or tolerance change), in a copy of it
        source=Path(options['run']).resolve()
        if not (source/'summary.json').is_file():raise ValueError('Not a humanfit run: '+str(source))
        shutil.copytree(source,out/'run',ignore=shutil.ignore_patterns('boards','audit.json','rows.npz'))
        from ..humanfit import pipeline
        report=pipeline.reaudit(out/'run')
        return humanfit_summary(report,out/'run')
    if op=='humanfit_local':
        # refit the body on frame windows of an earlier run (humanfit/local.py): only the named parts on those frames
        # move, the rest of the motion stays; a new run, audited again and compared (run/local.json, boards/local_NN.jpg)
        source=Path(options['run']).resolve()
        if not (source/'summary.json').is_file():raise ValueError('Not a humanfit run: '+str(source))
        from ..humanfit.local import repair
        repaired=repair(source,out/'run',options['edits'],options.get('settings'))   # not `record`: that name registers stages
        value=humanfit_summary(read(out/'run'/'summary.json'),out/'run')
        value.update(local=str(out/'run'/'local.json'),findings_before=repaired['findings_before'],findings_after=repaired['findings_after'],
                     edits=[dict(frames=e['edit']['frames'],verdict=e['verdict'],because=e['because'],board=e['board']) for e in repaired['edits']],
                     next='Open every board in edits (before and after on the source, the side view), then the audit boards of '
                          'the frames it moved; record this run (stage humanfit) only where the moved parts sit on the image and '
                          'the contact is unchanged. The verdict is a hint: improved, unchanged or regressed by the numbers')
        return value
    if op=='humanfit_repair':
        from ..humanfit.pipeline import repair_run
        report=repair_run(options['run'],out/'run',options.get('settings'))
        value=humanfit_summary(report,out/'run')
        value.update(repair=report['repair'],separation=str(out/'run'/'separation.json'),
                     next='Open the overview, hand and finding boards from this new run; inspect separation.json for '
                          'accepted and rejected proposals. Timing and grip targets are fixed. Record stage humanfit '
                          'with this run, actual visual review and a disposition for every remaining finding only '
                          'after checking the source and side views. Rejected repairs keep the original motion; '
                          'incompatible grips need handseq/key edits and unresolved geometry needs upstream review.')
        return value
    if op=='humanfit_body':
        # the person alone (no object): independent evidence of where the hands hold the object, for the object audit
        from ..humanfit import pipeline
        from . import body_cache
        key=body_cache.identity(root,options)
        report=body_cache.reuse(root,key,out/'body',options)
        if report is None:
            report=pipeline.body_only(out/'body',root,options.get('depth'),{k:v for k,v in options.items() if k!='depth'})
            body_cache.publish(root,key,out/'body')
        return dict(body=str(out/'body'),held_points=report['held_points'],hands=report['hands'],boards=report['boards'],
                    reused_fit=report.get('reused_fit'),
                    next='object_refinement audit SESSION RUN --held HELD_POINTS compares the object with these hands')
    if op=='render':
        from .delivery import render
        value=render(root,h,result(root,'humanfit'),out/'media',options)
        record(root,dict(stage='render',result=dict(manifest=value['manifest'])));return value
    raise ValueError('Unknown operation: '+op)
