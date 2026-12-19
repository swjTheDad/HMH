"""Durable video progress; small next-step packets, immutable stage revisions."""
import copy
import hashlib
import json
from pathlib import Path
import time
from ..workflow.io import read, write, locked, stamps, unchanged
from ..workflow.schema import coverage, intervals, HAND_STATES
from .contract import bound, scene_depth, verify, validate_handoff

DEPS={
    'semantics':(), 'object':('semantics',), 'active':('semantics',),
    'references':('active',), 'anyhand':('references',), 'baseline':('semantics',),
    'humanfit':('object','anyhand','baseline'), 'render':('humanfit',), 'delivery':('render',),
}
GUIDES={
    'semantics':'docs/VIDEO_TASK.md#semantics: watch the whole source once; record hands, feet, body support, object states and environment priors.',
    'object':'docs/OBJECT_REFINEMENT_COLDSTART.txt: object_init, solve once, compare/select, audit loop, preview/review/export, timeline-review, record.',
    'active':'docs/ACTIVE_HAND_VISION.txt: both-hand overview, side-specific boundaries and anchors (contact/free digits when visible).',
    'references':'docs/VIDEO_TASK.md#references: one clear reference per anchor (generated restoration or enlarged source crop), reference-review, references_export.',
    'anyhand':'run op:anyhand once on the accepted references.',
    'baseline':'run op:baseline; inspect identity and motion (humanfit_body searches the body size), record motion + review.',
    'humanfit':'docs/VIDEO_TASK.md#humanfit: op:humanfit_body with dense HaMeR -> op:handseq -> read the strips over time and write hand lines (docs/HANDSEQ.md) -> handseq solve, check, review -> op:humanfit with the feasible or pending final mesh hand_tracks -> read the final mesh review and boards -> fix causes or keep limitations -> record run + review + finding dispositions.',
    'render':'run op:render: the result video at source timing and the exported motions.',
    'delivery':'Watch the whole result video, then video_task finalize with the self-review. No parent approval.',
}


# What to read for a stage, instead of the whole document up front: (document, its heading). next_step gives each
# with its lines, so a reader takes that part alone; the section itself names the module documents it needs.
READING={
    'semantics':[('docs/VIDEO_TASK.md','## semantics')],
    'object':[('docs/VIDEO_TASK.md','## object')],
    'active':[('docs/VIDEO_TASK.md','## active, references, anyhand')],
    'references':[('docs/VIDEO_TASK.md','## active, references, anyhand')],
    'anyhand':[('docs/VIDEO_TASK.md','## active, references, anyhand')],
    'baseline':[('docs/VIDEO_TASK.md','## baseline')],
    'humanfit':[('docs/VIDEO_TASK.md','## humanfit'),('docs/HANDSEQ.md','## Steps'),('docs/CONTACT_AUDIT.md','## Source-only task')],
    'render':[('docs/VIDEO_TASK.md','## render and delivery')],
    'delivery':[('docs/VIDEO_TASK.md','## render and delivery'),('docs/CONTACT_AUDIT.md','## Compare and repair')],
}


def reading(stages):
    """[{file, section, lines [first, last], chars}] of the document sections the given stages need, in the checkout
    this code runs from: each section from its heading to the next heading of the same or a higher level."""
    code=Path(__file__).resolve().parents[2];out=[];seen=set()
    for stage in stages:
        for name,heading in READING.get(stage,()):
            if (name,heading) in seen or not (code/name).is_file():continue
            seen.add((name,heading))
            lines=(code/name).read_text().splitlines()
            level=len(heading)-len(heading.lstrip('#'))
            first=next((i for i,line in enumerate(lines) if line.strip()==heading),None)
            if first is None:continue
            last=next((i for i in range(first+1,len(lines))
                       if lines[i].startswith('#') and len(lines[i])-len(lines[i].lstrip('#'))<=level),len(lines))
            out.append(dict(file=str(code/name),section=heading.lstrip('# '),lines=[first+1,last],
                            chars=sum(len(line)+1 for line in lines[first:last])))
    return out


def absolute(value, root):
    """A request as written from a receipt: strings that start with $S (the session) or $V (the video's folder, the
    session's parent) become absolute paths, anywhere in the request. Receipts write paths that way (decision.
    short_paths): a path costs its reader a tenth of what the absolute one does, every time it is printed."""
    session=str(Path(root).resolve());folder=str(Path(root).resolve().parent)
    def walk(v):
        if isinstance(v,dict):return {k:walk(x) for k,x in v.items()}
        if isinstance(v,list):return [walk(x) for x in v]
        if isinstance(v,str):
            for name,path in (('$S',session),('$V',folder)):
                if v==name or v.startswith(name+'/'):return path+v[len(name):]
        return v
    return walk(value)


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def init(handoff, output):
    h=validate_handoff(read(handoff));root=Path(output).resolve()
    if (root/'session.json').is_file():
        m=read(root/'session.json')
        if m['input']!=bound(handoff):raise ValueError('Existing session has another handoff')
        return next_step(root)
    if scene_depth(h)!='moge3':
        # Every stage reads the observations' depth (FP seed, object, humanfit); DA3 pulls thin objects to the camera.
        raise ValueError('The handoff still carries DA3 depth: the main preparation runs `batch depth` '
                         '(docs/MAIN_PREP.md) to swap in MoGe scaled onto the scene before a video starts')
    root.mkdir(parents=True,exist_ok=True);(root/'extensions').mkdir(exist_ok=True);(root/'requests').mkdir(exist_ok=True)
    write(root/'input.json',h)
    write(root/'session.json',dict(schema='independent-video-session/v2',input=bound(handoff),
          input_copy=bound(root/'input.json'),created_at=time.time(),
          frozen_stats=stamps([v['path'] for v in h['frozen'].values()]),stages={},contact_source_audit_required=True))
    return next_step(root)


def load(root):
    root=Path(root);m=read(root/'session.json')
    if m.get('input_copy'):verify(m['input_copy'])
    if not unchanged(m['frozen_stats']):
        validate_handoff(read(root/'input.json'))
    for stage,needed in DEPS.items():
        row=m['stages'].get(stage)
        if row and row['status']=='complete':
            current={d:m['stages'].get(d,{}).get('id') for d in needed}
            if (row['dependencies']!=current or not unchanged(row['files']) or
                any(m['stages'].get(d,{}).get('status')!='complete' for d in needed)):
                row['status']='stale'
    return m


def result(root, stage):
    row=load(root)['stages'].get(stage,{})
    if row.get('status')!='complete':raise ValueError('Stage not current: '+stage)
    return read(row['record'])['result']


def invalidate(root, stage, reason):
    """Invalidate a stage after append-only native ledger changes."""
    with locked(Path(root)/'.lock'):
        m=load(root); row=m['stages'].get(stage)
        if row and row['status']=='complete':
            row.update(status='stale',stale_reason=reason);write(Path(root)/'session.json',m)


def humanfit_runs(root, limit=5):
    """The latest humanfit operations of this session: where they are and what their audit found."""
    rows=[]
    for out in Path(root).glob('operations/*/request.json'):
        request=read(out)
        if request.get('op') not in ('humanfit','humanfit_local','humanfit_repair'):continue
        summary=out.parent/'run'/'summary.json'
        row=dict(id=request['id'],run=str(summary.parent),created=out.stat().st_mtime)
        if summary.is_file():
            saved=read(summary);audit=saved.get('audit',{})
            row.update(audit=audit.get('status'),findings=len(audit.get('findings',[])))
            row['review_paths']={name:str(summary.parent/name) for name in ('summary.json','audit.json','rows.npz')
                                 if (summary.parent/name).is_file()}
            boards=saved.get('boards',[])       # their paths are in summary.json: every `next` printed them all again
            row['boards']=dict(count=len(boards),folders=sorted({str(Path(b).parent) for b in boards}),
                               listed_in=str(summary)+': boards')
        else:
            row.update(audit='not finished')
        rows.append(row)
    rows.sort(key=lambda r:r.pop('created'))
    return rows[-limit:]


def next_step(root):
    m=load(root);complete={s for s,r in m['stages'].items() if r['status']=='complete'}
    ready=[s for s in DEPS if s not in complete and set(DEPS[s])<=complete]
    packet=dict(session=str(Path(root).resolve()),complete=sorted(complete),
                status='complete' if 'delivery' in complete else 'in_progress',
                next=[dict(stage=s,guide=GUIDES[s]) for s in ready],
                read=reading(ready),
                stale=[s for s,r in m['stages'].items() if r['status']=='stale'])
    pointer=Path(root)/'object_session.json'
    if 'semantics' in complete and 'object' not in complete and pointer.exists():
        current=read(pointer)
        if current['semantics']==m['stages']['semantics']['id']:
            from ..object_refinement.work import next_step as object_next
            packet['object']=object_next(current['session'])
    if 'humanfit' in ready:
        packet['humanfit_runs']=humanfit_runs(root)
    if 'delivery' not in complete and {'semantics','baseline'} <= complete:
        from .operations import body_only_motion
        from .preview import recent
        previews=recent(root)
        if previews:
            packet['joint_previews']=previews
        else:
            packet['working_preview'] = dict(guide='docs/VIDEO_TASK.md#working-preview')
            body=body_only_motion(root)
            obj=(result(root,'object').get('motion') if 'object' in complete else
                 ((packet.get('object',{}).get('best') or {}).get('motion') or {}).get('path'))
            if not body:
                packet['working_preview']['body_request']=dict(op='humanfit_body',options=dict(dense=dict(model='hamer'),keys=False))
            if obj:
                packet['working_preview']['draft_request']=dict(op='joint_preview',options=dict(draft=True,object_motion=obj,**({'body_only':body} if body else {})))
                packet['working_preview']['bench_request']=dict(op='handseq',options=dict(object_motion=obj,**({'body_only':body} if body else {})))
    if 'delivery' in complete:packet['delivery']=result(root,'delivery')['manifest']
    from .candidate_review import review_status
    review=review_status(root,m)
    if review:
        packet['frame_review']=review
    return packet


def visual(record):
    if record.get('actually_viewed') is not True or not str(record.get('reviewer','')).strip() or not record.get('notes'):
        raise ValueError('Actual viewing, reviewer and specific notes are required')
    if not record.get('images'):raise ValueError('Bind the images/video actually inspected')
    for item in record['images']:verify(item)


def validate_semantics(value, h):
    visual(value);n=h['frames']['frame_count'];coverage(value['viewed_ranges'],n)
    for side in ('left','right'):intervals(value['hands'][side],n,HAND_STATES)
    for name in ('object_states','environment_priors'):
        verify(value[name]);visual_row=read(value[name]['path'])
        from ..object_refinement.storage import evidence
        evidence(visual_row)
    physics=read(value['environment_priors']['path'])
    if Path(physics['scene']).resolve()!=Path(h['scene']['path']).resolve():raise ValueError('Semantics use another scene')
    # The body fit consumes these records directly; uncertainty remains explicit.
    from ..workflow.schema import FOOT_STATES
    for side in ('left','right'):intervals(value['feet'][side],n,FOOT_STATES)


def child_handoff(root, output):
    h=copy.deepcopy(read(Path(root)/'input.json'));m=load(root)
    if m['stages'].get('semantics',{}).get('status')=='complete':
        v=result(root,'semantics');h['hand_contacts']=dict(hands=v['hands']);h['source_review']=v
    if m['stages'].get('object',{}).get('status')=='complete':
        selected = result(root,'object')
        h['object_seed']=dict(path=selected['motion'])
        definition = read(selected['definition'])
        if definition.get('mesh_colors'):
            h['asset']['mesh_colors'] = definition['mesh_colors']
    if m['stages'].get('references',{}).get('status')=='complete':h['generated_hands']=read(result(root,'references')['generated_hands'])
    if m['stages'].get('anyhand',{}).get('status')=='complete':h['anyhand']=read(result(root,'anyhand')['path'])
    h['geometry_cache']=str(Path(root).resolve()/'geometry_cache')
    out_path = Path(output)
    if not out_path.is_file() or read(out_path) != h:
        write(out_path, h)
    return h


def record(root, request):
    from .validation import validate_stage
    root=Path(root);stage=request['stage']
    if stage not in DEPS:raise ValueError('Unknown video stage')
    with locked(root/'.lock'):
        m=load(root)
        needed=DEPS[stage]
        if any(m['stages'].get(d,{}).get('status')!='complete' for d in needed):raise ValueError('Complete current stage dependencies first')
        from ..look.packet import expand
        value=expand(copy.deepcopy(request['result']));files=validate_stage(root,stage,value)   # a review may name a look
        deps={d:m['stages'][d]['id'] for d in needed}
        identity=digest(dict(result=value,dependencies=deps,files=[bound(p) for p in files]))
        folder=root/'stages'/stage/identity[:20];path=folder/'record.json'
        if not path.exists():
            write(path,dict(stage=stage,result=value,dependencies=deps,created_at=time.time(),id=identity))
        m['stages'][stage]=dict(status='complete',id=identity,record=str(path),dependencies=deps,files=stamps([path,*files]))
        write(root/'session.json',m)
    return next_step(root)


# Stages that read nothing of a semantics revision but the object states and priors (object) or nothing at all (they
# follow semantics for the order of work); humanfit, render and delivery read the hand and foot states.
CARRY=('object','active','references','anyhand','baseline')
OBJECT_INPUTS=('object_states','environment_priors')


def carry(root, stages):
    """Record stale stages again with their previous result after an upstream revision they do not read, e.g. new hand
    states in semantics. The object carries only while semantics keep its object states and priors."""
    root=Path(root)
    for stage in sorted(stages,key=list(DEPS).index):
        if stage not in CARRY:raise ValueError(f'{stage} reads the hand and foot states or the fit: run it again')
        m=load(root);row=m['stages'].get(stage)
        if not row or row['status']!='stale':raise ValueError(f'{stage} is not stale')
        if row.get('stale_reason') or not unchanged(row['files']):raise ValueError(f'{stage} changed itself: run it again')
        old=read(row['record'])
        if stage=='object':
            before=read(root/'stages'/'semantics'/old['dependencies']['semantics'][:20]/'record.json')['result']
            now=result(root,'semantics')
            if any(before[k]!=now[k] for k in OBJECT_INPUTS):raise ValueError('semantics changed the object states or priors: solve again')
        record(root,dict(stage=stage,result=old['result']))
    return next_step(root)
