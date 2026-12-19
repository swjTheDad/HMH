"""Bind full-clip object viewing to the selected motion before downstream use."""
from pathlib import Path
from ..workflow.io import read, write
from ..workflow.schema import coverage
from .storage import sha, digest, evidence
from .diagnostics import validate_silhouette_review

CHECKS=('extent','endpoints','orientation','contact','temporal')


def bound(path):
    return dict(path=str(Path(path).resolve()),sha256=sha(path))


def detail_evidence(definition,require_pass=True):
    """Recheck the existing detail review, including diagnosed temporal windows."""
    if not definition.get('review'):
        if require_pass:raise ValueError('Candidate-only movie needs final detail review and normal export before acceptance')
        return dict(review=None,packet=None,review_windows=[],status='final_detail_review_required')
    native=read(definition['review']);packet=read(native['packet'])
    if sha(native['packet'])!=native['packet_sha256']:raise ValueError('Object detail packet changed')
    if require_pass and (native.get('decision')!='pass' or any(v.get('status')!='pass' for v in native['checks'].values())):
        raise ValueError('Object detail review must pass before timeline acceptance')
    evidence(dict(native,evidence=packet['members']))
    if set(native['viewed_images'])!={m['path'] for m in packet['members']}:
        raise ValueError('Inspect every object detail image')
    run=Path(packet['run'])
    if run.resolve()!=Path(definition['run']).resolve() or sha(run/'object_motion.npz')!=packet['motion_sha256']:
        raise ValueError('Object detail review belongs to another motion')
    report=read(run/'report.json')
    if require_pass:
        from .work import assert_ready
        assert_ready(run.parents[1],run)
        validate_silhouette_review(report,packet,native)
        if report.get('physical_failed_frames') or any(r['kind']!='source' for r in report.get('rejections',[])):
            raise ValueError('Physical, temporal or edit-bound failures require revision')
        if (run/'environment_audit.json').exists() and read(run/'environment_audit.json')['failed_frames']:
            raise ValueError('Physical failures cannot pass review')
    windows=report.get('review_windows',[])
    required={f for row in windows for f in [row['frame'],*row['interval']]}
    from .work import packet_frames
    if not required<=packet_frames(packet):
        raise ValueError('Object detail review must cover diagnosed windows')
    return dict(review=bound(definition['review']),packet=bound(native['packet']),review_windows=windows)


def template(definition):
    d=read(definition);video=d.get('comparison_video',str(Path(definition).parent/'source_parent_joint_environment.mp4'))
    return dict(schema='object-timeline-review/v1',definition=bound(definition),
                motion=bound(d['source_motion']),video=bound(video),actually_viewed=False,reviewer='',
                details=detail_evidence(d,require_pass=False),
                evidence=[],viewed_ranges=[],decision='uncertain',
                checks={k:dict(status='uncertain',note='') for k in CHECKS},
                issues=[],limitations=[],notes='')


def validate(definition, answer, require_pass=True):
    from ..look.packet import named
    r=read(answer) if isinstance(answer,(str,Path)) else answer
    looks=named(r)                               # sheets of the comparison video a look bound are evidence it was watched
    if looks is not None:
        have={e['path'] for e in r.get('evidence',[])}
        r=dict(r,look=[x['review'] for x in looks],actually_viewed=True,
               reviewer=r.get('reviewer') or '; '.join(x['reviewer'] for x in looks),
               evidence=list(r.get('evidence',[]))+[dict(i) for x in looks for i in x['images'] if i['path'] not in have])
    expected=template(definition);d=read(definition)
    if r.get('schema')!=expected['schema']:raise ValueError('Expected object-timeline-review/v1')
    for key in ('definition','motion','video','details'):
        if r.get(key)!=expected[key]:raise ValueError('Timeline review must bind current '+key)
    evidence(r)
    if expected['video'] not in r['evidence']:raise ValueError('Actually inspect the complete object comparison video')
    if r.get('decision') not in ('pass','needs_work','uncertain'):raise ValueError('Invalid timeline decision')
    if not str(r.get('notes','')).strip() or not isinstance(r.get('issues'),list):raise ValueError('Explain timeline findings and explicit issues')
    if set(r.get('checks',{}))!=set(CHECKS):raise ValueError('Review every object check')
    for row in r['checks'].values():
        if row.get('status') not in ('pass','needs_work','uncertain') or not str(row.get('note','')).strip():
            raise ValueError('Explain each timeline check')
    if r['decision']=='pass':
        detail_evidence(d,require_pass=True)
        coverage(r['viewed_ranges'],d['frames'])
        if r['issues'] or any(v['status']!='pass' for v in r['checks'].values()):
            raise ValueError('Unresolved object issues require object revision before hand fitting')
    if require_pass and r['decision']!='pass':raise ValueError('Object timeline needs revision/review before downstream use')
    return r


def record(definition, answer):
    r=validate(definition,answer,require_pass=False)
    out=Path(definition).resolve().parent.parent/'timeline_reviews';out.mkdir(exist_ok=True)
    path=out/(digest(r)[:16]+'.json')
    if not path.exists():write(path,r)
    d=read(definition)
    result=dict(review=str(path),decision=r['decision'],
                next='record object stage' if r['decision']=='pass' else 'revise object poses, inspect, export and review the new timeline')
    if r['decision']=='pass':
        result['record_request']=dict(stage='object',result=dict(definition=str(Path(definition).resolve()),
                                      motion=d['source_motion'],timeline_review=str(path)))
    return result
