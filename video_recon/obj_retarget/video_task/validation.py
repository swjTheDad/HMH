"""Stage boundaries validate real native artifacts and the current upstream data."""
from pathlib import Path
import numpy as np
from ..workflow.io import read
from ..workflow.validation import motion
from .contract import bound, verify

DISPOSITIONS=('accepted_limitation','unassessed','escalated')


def same_pairs(rows, expected):
    pairs=[(r['side'],r['frame']) for r in rows]
    if len(pairs)!=len(set(pairs)) or set(pairs)!=set(expected):
        raise ValueError('Key coverage differs from selected side-specific anchors')


def same(a, b):
    return Path(a).resolve()==Path(b).resolve()


def dispositions(findings, rows, what):
    """Every remaining finding needs a reviewed decision with its reason; problems the agent can fix are fixed, not
    recorded. The agent decides by the boards, the numbers being hints (AGENTS.md): a real contact or hand error (the
    audit's tiers) is fixed, or escalated to a person when it cannot be; one the boards show to be a measurement
    artifact or of no consequence is kept with the reason."""
    given={r.get('id'):r for r in rows}
    for finding in findings:
        row=given.get(finding['id'])
        if not row or row.get('decision') not in DISPOSITIONS or not str(row.get('notes','')).strip():
            raise ValueError(f'{what} finding {finding["id"]} needs a decision (accepted_limitation, unassessed or escalated) and notes')
    extra=set(given)-{f['id'] for f in findings}
    if extra:raise ValueError(f'{what} dispositions name findings the audit does not have: {sorted(extra)}')


def held_audit(root, run):
    """A trajectory the hands hold or touch is audited against the person fitted alone: the newest audit of the
    selected run names the held points of a humanfit_body pass on the current semantics and baseline."""
    from .session import result
    from .operations import current_body_only
    from ..humanfit.clip import HOLD
    from ..object_refinement.audit import latest
    from ..object_refinement.storage import sha
    if not any(r['state'] in HOLD for rows in result(root,'semantics')['hands'].values() for r in rows):return
    held=(latest(run.parents[1],run) or {}).get('held')
    # The audit is of the held points' content (its cache key): a rerun of humanfit_body that gives the same points under a
    # new path reuses it, still naming the old path, so a current pass matches by path or by content.
    current=[p/'body'/'held_points.npz' for p in current_body_only(root)]
    alike=[q for q in current if held and q.is_file() and sha(q)==held['sha256']]
    if not held or not (alike or any(same(held['path'],q) for q in current)):
        raise ValueError('The hands hold the object: audit the selected run with --held, the held points of a humanfit_body '
                         'pass on the current semantics and baseline, and fix or record its findings before recording it')
    if not alike:raise ValueError('The held points changed after the audit')


def validate_stage(root, stage, v):
    from .session import result, visual, validate_semantics
    h=read(Path(root)/'input.json');n=h['frames']['frame_count'];files=[]
    def file(path):
        p=Path(path).resolve()
        if not p.is_file():raise ValueError('Missing stage artifact: '+str(p))
        files.append(str(p));return p
    def viewed():
        visual(v['review']);files.extend(x['path'] for x in v['review']['images'])
    if stage=='semantics':
        validate_semantics(v,h)
        files.extend(x['path'] for x in v['images'])
        for k in ('object_states','environment_priors'):file(v[k]['path'])
    elif stage=='object':
        definition=read(file(v['definition']));z=motion(file(v['motion']),n)
        if not same(definition['source_motion'],v['motion']):raise ValueError('Object export differs from selected motion')
        native=read(file(definition['review']))
        if native.get('decision')!='pass' or native.get('actually_viewed') is not True:raise ValueError('Object needs its native visual review')
        from ..object_refinement.timeline_review import validate as validate_timeline
        if not v.get('timeline_review'):raise ValueError('Object stage needs full timeline review; sampled preview is preparation')
        timeline=validate_timeline(v['definition'],file(v['timeline_review']))
        for item in timeline['evidence']:file(item['path'])
        packet=read(file(timeline['details']['packet']['path']))
        for item in packet['members']:file(item['path'])
        with np.load(h['object_seed']['path']) as old:
            for key in ('scale','intrinsics','camera_to_world','frame_ids','fps'):
                if not np.array_equal(old[key],z[key]):raise ValueError('Object changed frozen '+key)
        if not same(definition['mesh'],h['asset']['mesh']):raise ValueError('Object used another mesh')
        held_audit(root,Path(definition['source_motion']).resolve().parents[1])
        if definition.get('mesh_colors'):
            from ..workflow.object_appearance import material_data, material_files
            material_data(h['asset']['mesh'], definition['mesh_colors'])
            for path in material_files(definition['mesh_colors']): file(path)
    elif stage=='active':
        from ..active_vision import next_step, manifest
        m=manifest(v['session'])
        source=m['video']['path'] if isinstance(m['video'],dict) else m['video']
        if not same(source,h['video']['path']):raise ValueError('Active vision used another video')
        status=next_step(v['session'])
        if status['status']=='overview_required':raise ValueError('Complete both-hand source overview first')
        uncertain={r['event']:r for r in v.get('uncertainties',[])}
        for event in status.get('events',[]):
            if event['status']=='localized':continue
            row=uncertain.get(event['id'])
            if not row or row.get('interval')!=event['interval'] or not row.get('notes'):
                raise ValueError(f"Event {event['id']} is not localized: resolve it, or retain its viewed interval as "
                                 f'result.uncertainties [{{"event":"{event["id"]}","interval":{event["interval"]},'
                                 '"notes":"what you looked at and why it stays open"}] with the review of the boards '
                                 '(docs/VIDEO_TASK.md, active)')
            viewed()
        files.extend(str(p) for p in Path(v['session']).glob('readings/*.json'))
        file(Path(v['session'])/'active.json')
    elif stage=='references':
        rows=read(file(v['generated_hands']))['items']
        from ..active_vision import knowledge, validate_reference
        active=result(root,'active')['session'];anchors=knowledge(active)['anchors']
        same_pairs(rows,[(r['side'],r['frame']) for r in anchors])
        for r in rows:
            verify(r['review']);file(r['review']['path']);file(r['image'])
            validate_reference(active,read(r['review']['path']))
    elif stage=='anyhand':
        rows=read(file(v['path']))['items'];refs=read(result(root,'references')['generated_hands'])['items']
        same_pairs(rows,[(r['side'],r['frame']) for r in refs])
        sources={(r['side'],r['frame']):Path(r['image']).resolve() for r in refs}
        for row in rows:
            if Path(row['image']).resolve()!=sources[row['side'],row['frame']]:raise ValueError('AnyHand used another reference')
            with np.load(file(row['prediction'])) as z:
                R=z['mano_rotation_matrices_canonical']
                if R.shape!=(16,3,3) or not np.isfinite(R).all() or not np.allclose(R.transpose(0,2,1)@R,np.eye(3),atol=1e-4):raise ValueError('Invalid AnyHand rotations')
                if str(z['side'])!=row['side'] or int(z['source_frame'])!=row['frame']:raise ValueError('AnyHand identity mismatch')
        from .hands import reading_name
        viewed();inspected={x['sha256'] for x in v['review']['images']}
        names={reading_name(row) for row in rows};given={r.get('name'):r for r in v.get('readings',[])}
        unseen=[n for n in sorted(names) if bound(file(Path(v['path']).parent/'readings'/f'{n}.jpg'))['sha256'] not in inspected]
        if unseen:raise ValueError('Open and bind every AnyHand reading board: '+', '.join(unseen))
        for name in sorted(names):
            row=given.get(name)
            if not row or row.get('decision') not in ('pass','reject') or not str(row.get('notes','')).strip():
                raise ValueError(f'AnyHand reading {name} needs a decision (pass or reject) and notes')
        if set(given)-names:raise ValueError('Readings name keys AnyHand does not have: '+str(sorted(set(given)-names)))
    elif stage=='baseline':
        z=motion(file(v['motion']),n,True);viewed()
        with np.load(h['human']['path']) as old:
            if not np.array_equal(z['shape'],old['shape']):raise ValueError('Coherent baseline changed identity')
    elif stage=='humanfit':
        run=Path(v['run']).resolve();summary=read(file(run/'summary.json'));sources=summary['clip']['sources']
        if not same(sources['session'],root):raise ValueError('The humanfit run belongs to another session')
        from .preview import same_object_motion
        if summary.get('object_binding'):verify(summary['object_binding'])
        if not same_object_motion(sources['object_motion'],result(root,'object')['motion']):raise ValueError('humanfit used another object trajectory')
        if not same(sources['baseline'],result(root,'baseline')['motion']):raise ValueError('humanfit started from another baseline')
        if not same(v['motion'],run/'motion.npz'):raise ValueError('Record the run\'s own motion.npz')
        motion(file(run/'motion.npz'),n,True)
        audit=read(file(run/'audit.json'));file(run/'grips.json');file(run/'keys.json')
        if (run/'final_mesh_review.json').is_file():
            file(run/'final_mesh_review.json')
        viewed()
        inspected={x['sha256'] for x in v['review']['images']}
        boards=[run/'boards'/name for name in ('overview.jpg','hands.jpg')]
        boards+=sorted((run/'boards').glob('finding_*.jpg'))+sorted((run/'boards').glob('local_*.jpg'))
        missing=[p.name for p in boards if bound(file(p))['sha256'] not in inspected]
        if missing:raise ValueError('Open and bind every humanfit board before recording: '+', '.join(missing))
        dispositions(audit['findings'],v.get('findings',[]),'humanfit')
    elif stage=='render':
        manifest=read(file(v['manifest']))
        fit=result(root,'humanfit')
        if manifest['motion']['sha256']!=bound(fit['motion'])['sha256']:raise ValueError('Render is stale')
        for item in manifest['videos'].values():verify(item);file(item['path'])
        for item in manifest['exports'].values():verify(item);file(item['path'])
    elif stage=='delivery':
        from .delivery import validate_review
        files.extend(validate_review(root,v))
        file(v['manifest'])
    return list(dict.fromkeys(files))
