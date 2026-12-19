"""Source-led active observation and independently timed hand references.

Tools choose the next source frames, never the visual answers. Generation is an
explicit image_gen edit packet; only a separately viewed reference can be exported.
"""
from pathlib import Path
import argparse
import hashlib
import json
import re
import time

import cv2
import numpy as np

from ..workflow.io import read, write
from ..workflow.media import pages

SIDES = ('left', 'right')
STATES = ('free', 'approach', 'contact', 'hold', 'slide', 'release', 'regrasp', 'transition', 'unknown')
CONTACT_PARTS = ('thumb', 'index', 'middle', 'ring', 'pinky', 'palm')
REFERENCE_CHECKS = ('same_pose', 'side_identity', 'finger_anatomy', 'object_and_occlusion')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()


def bound(path):
    return dict(path=str(Path(path).resolve()), sha256=sha(path))


def verify(item):
    if sha(item['path']) != item['sha256']: raise ValueError('Evidence file changed: '+item['path'])


def folder(root, group, name):
    if not re.fullmatch(r'[A-Za-z0-9_-]+', name): raise ValueError('Use a simple versioned id')
    p = Path(root)/group/name
    p.mkdir(parents=True, exist_ok=False)
    return p


def manifest(root):
    m = read(Path(root)/'active.json'); verify(m['video'])
    return m


def valid_frame(frame, n):
    if type(frame) is not int or not 0 <= frame < n: raise ValueError('Frame outside source timeline')


def init(config, output):
    cap = cv2.VideoCapture(str(config['video']))
    n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), float(cap.get(cv2.CAP_PROP_FPS))
    size = [int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))]
    ok = cap.isOpened(); cap.release()
    if not ok or n < 2 or not np.isfinite(fps) or fps <= 0: raise ValueError('Invalid source video')
    count = config.get('overview_count', 16)
    if type(count) is not int or count < 2: raise ValueError('overview_count must be >= 2')
    frames = sorted(set(np.linspace(0, n-1, min(count, n)).round().astype(int).tolist()))
    out = Path(output).resolve(); out.mkdir(parents=True, exist_ok=False)
    m = dict(schema='active-hand-vision/v1', video=bound(config['video']), frame_count=n, fps=fps,
             size=size, overview_frames=frames, frame_convention='zero-based',
             warning='Sparse observations cannot guarantee absence of brief unseen events.')
    write(out/'active.json', m)
    boards = [board(out, dict(id=f'overview_{i//9:02d}', kind='overview', frames=frames[i:i+9]))
              for i in range(0, len(frames), 9)]
    return dict(root=str(out), boards=boards, next='View every overview page and record both hands plus their process summaries')


def source_frames(root, frames):
    """Sequential decode to retain exact source indices; reuse saved original pixels."""
    m = manifest(root); frames = sorted(set(frames))
    for f in frames: valid_frame(f, m['frame_count'])
    dest = Path(root)/'source'; dest.mkdir(exist_ok=True)
    paths = {f: dest/f'f{f:06d}.png' for f in frames}
    missing = {f for f, p in paths.items() if not p.exists()}
    if missing:
        cap = cv2.VideoCapture(m['video']['path'])
        try:
            for f in range(max(missing)+1):
                ok, im = cap.read()
                if not ok: raise ValueError('Source decode stopped before requested frame')
                if f in missing and not cv2.imwrite(str(paths[f]), im): raise IOError('Source write failed')
        finally: cap.release()
    return paths


def crop_box(value, size):
    box = np.asarray(value, float)
    if box.shape != (4,) or not np.isfinite(box).all() or not np.equal(box, np.round(box)).all():
        raise ValueError('bbox_xyxy requires four integer source pixels')
    x0,y0,x1,y1 = box.astype(int).tolist()
    if not 0 <= x0 < x1 <= size[0] or not 0 <= y0 < y1 <= size[1]: raise ValueError('Crop outside image')
    return x0,y0,x1,y1


def board(root, request):
    m = manifest(root); frames = request['frames']
    if not frames or len(frames) > 9 or frames != sorted(set(frames)): raise ValueError('Use 1..9 sorted frames')
    side = request.get('side', 'both')
    if side not in (*SIDES, 'both'): raise ValueError('Invalid anatomical side')
    paths = source_frames(root, frames)
    box = crop_box(request['bbox_xyxy'], m['size']) if request.get('bbox_xyxy') else None
    out = folder(root, 'boards', request['id'])
    images = []
    for f,p in paths.items():
        im = cv2.imread(str(p))
        if box:
            x0,y0,x1,y1=box; im=im[y0:y1,x0:x1]
        images.append((f,im))
    sheets = pages(images,out,'source',width=512,columns=min(3,len(frames)),per_page=9)
    b = dict(schema='active-source-board/v1',kind=request.get('kind','detail'),side=side,
             frames=frames,video=m['video'],images=[bound(p) for p in sheets],
             members=[dict(frame=f,**bound(p)) for f,p in paths.items()],crop_xyxy=box,
             choices=dict(state=STATES,visibility=['clear','partial','occluded'],confidence=['high','medium','low']))
    write(out/'board.json',b)
    template=dict(schema='active-reading/v1',board=bound(out/'board.json'),actually_viewed=False,
                  reviewer='',summary={},rows=[],events=[],anchors=[],notes='')
    write(out/'answer.json',template)
    return dict(board=str(out/'board.json'),images=sheets,answer=str(out/'answer.json'))


def validate_answer(root, answer):
    if answer.get('actually_viewed') is not True or not str(answer.get('reviewer','')).strip():
        raise ValueError('Actual viewing and reviewer required')
    verify(answer['board']); b=read(answer['board']['path']); m=manifest(root)
    if b['video'] != m['video']: raise ValueError('Board belongs to another source')
    if not Path(answer['board']['path']).resolve().is_relative_to(Path(root).resolve()/'boards'):
        raise ValueError('Board must belong to this active session')
    for image in b['images']+b['members']: verify(image)
    seen=set()
    for row in answer.get('rows',[]):
        if type(row['frame']) is not int: raise ValueError('Frame must be an integer source index')
        key=(row['side'],row['frame'])
        if key in seen or row['side'] not in SIDES or row['frame'] not in b['frames']:
            raise ValueError('Duplicate or out-of-board hand observation')
        if b['side']!='both' and row['side']!=b['side']: raise ValueError('Wrong side for board')
        seen.add(key)
        if row.get('state') not in STATES or row.get('visibility') not in b['choices']['visibility']:
            raise ValueError('Invalid observed state or visibility')
        if row.get('confidence') not in b['choices']['confidence'] or not row.get('phase') or not row.get('notes'):
            raise ValueError('Need phase, confidence and observed basis')
    if not seen: raise ValueError('Reading needs actual hand observations')
    for side,summary in answer.get('summary',{}).items():
        if side not in SIDES or not str(summary).strip(): raise ValueError('Invalid process summary')
    for e in answer.get('events',[]):
        if e['side'] not in SIDES or not e.get('id') or not e.get('meaning'): raise ValueError('Invalid event')
        a,z=e['interval']; valid_frame(a,m['frame_count']);valid_frame(z,m['frame_count'])
        if a>=z or type(e.get('single_transition')) is not bool: raise ValueError('Event needs ordered bracket and single_transition judgment')
    for a in answer.get('anchors',[]):
        if a['side'] not in SIDES or not a.get('reason'): raise ValueError('Invalid reference anchor')
        if type(a.get('withdrawn',False)) is not bool: raise ValueError('Anchor withdrawn is true or false')
        valid_frame(a['frame'],m['frame_count'])
        # optional contact estimate: digits (or palm) seen on the object, and seen clear of it
        for key in ('contact','free'):
            if key in a and (not isinstance(a[key],list) or set(a[key])-set(CONTACT_PARTS)):
                raise ValueError(f'Anchor {key} lists digits among {CONTACT_PARTS}')
        if set(a.get('contact',[]))&set(a.get('free',[])):raise ValueError('A digit cannot both touch and stay clear')
    return b


def record(root, answer):
    validate_answer(root,answer)
    digest=hashlib.sha256(json.dumps(answer,sort_keys=True,ensure_ascii=False).encode()).hexdigest()[:16]
    out=Path(root)/'readings';out.mkdir(exist_ok=True)
    old=list(out.glob(f'*_{digest}.json'))
    if old:return dict(reading=str(old[0]),id=digest)
    p=out/f'{time.time_ns()}_{digest}.json';write(p,dict(answer,id=digest))
    return dict(reading=str(p),id=digest)


def knowledge(root):
    rows={};events={};anchors={};summary={}
    for p in sorted((Path(root)/'readings').glob('*.json')):
        a=read(p);validate_answer(root,a)
        for row in a['rows']: rows[row['side'],row['frame']]=dict(row,reading=a['id'])
        for e in a.get('events',[]):events[e['id']]=dict(e,reading=a['id'])
        for r in a.get('anchors',[]):                  # a later reading may withdraw an anchor (seen occluded when enlarged)
            if r.get('withdrawn'):anchors.pop((r['side'],r['frame']),None)
            else:anchors[r['side'],r['frame']]=dict(r,reading=a['id'])
        summary.update(a.get('summary',{}))
    return dict(rows=rows,events=list(events.values()),anchors=list(anchors.values()),summary=summary)


def observed(row):
    return bool(row and row['state']!='unknown' and row['visibility']!='occluded' and row['confidence']!='low')


def locate(event, rows, n):
    """Bisect one visually bracketed transition; abstain on hidden or third states."""
    side=event['side'];a,b=event['interval'];get=lambda f:rows.get((side,f))
    base=dict(id=event['id'],side=side,meaning=event['meaning'],source_interval=[a,b])
    if not event['single_transition']:
        fs=sorted(set(np.linspace(a,b,min(9,b-a+1)).round().astype(int).tolist()))
        return dict(base,status='rescan_multiple_or_gradual',frames=[f for f in fs if get(f) is None],interval=[a,b])
    if not observed(get(a)) or not observed(get(b)):
        return dict(base,status='need_visible_endpoints',frames=[f for f in (a,b) if not observed(get(f))],interval=[a,b])
    before,after=get(a)['phase'],get(b)['phase']
    if before==after:return dict(base,status='invalid_equal_endpoints',frames=[],interval=[a,b])
    known=[(f,get(f)['phase']) for f in range(a,b+1) if observed(get(f))]
    phases=[v for _,v in known]
    if any(v not in (before,after) for v in phases) or any(x==after and y==before for x,y in zip(phases,phases[1:])):
        return dict(base,status='rescan_nonmonotone',frames=[],interval=[a,b])
    lo=max(f for f,v in known if v==before);hi=min(f for f,v in known if v==after)
    result=dict(base,interval=[lo,hi],before_phase=before,after_phase=after)
    if hi-lo>1:
        mid=(lo+hi)//2
        if get(mid) is None:return dict(result,status='bisect',frames=[mid])
        nearby=[f for f in (mid-1,mid+1) if lo<f<hi and get(f) is None]
        if not nearby:
            # Once the closest neighbors are also unreadable, probe the largest
            # remaining unseen runs. Do not loop forever on the same blurred frame.
            runs=[];run=[]
            for f in range(lo+1,hi):
                if get(f) is None:run.append(f)
                elif run:runs.append(run);run=[]
            if run:runs.append(run)
            nearby=sorted(r[len(r)//2] for r in sorted(runs,key=len,reverse=True)[:2])
        return dict(result,status='uncertain_interval',frames=nearby,
                    note='Unclear is not either endpoint state; retain the interval if no source evidence resolves it')
    neighbors=sorted({max(0,lo-1),lo,hi,min(n-1,hi+1)})
    pending=[f for f in neighbors if get(f) is None]
    if pending:return dict(result,status='verify_neighbors',frames=pending)
    if any(not observed(get(f)) for f in neighbors):
        return dict(result,status='uncertain_boundary',frames=[],note='Neighbor visibility does not justify exact transition timing')
    if get(neighbors[0])['phase']!=before or get(neighbors[-1])['phase']!=after:
        return dict(result,status='rescan_nonmonotone',frames=[])
    return dict(result,status='localized',frames=[],first_after_frame=hi,verification_frames=neighbors)


def next_step(root):
    m=manifest(root);k=knowledge(root)
    missing={s:[f for f in m['overview_frames'] if (s,f) not in k['rows']] for s in SIDES}
    if any(missing.values()) or any(s not in k['summary'] for s in SIDES):
        return dict(status='overview_required',missing=missing,need_summaries=[s for s in SIDES if s not in k['summary']])
    events=[locate(e,k['rows'],m['frame_count']) for e in k['events']]
    return dict(status='active_observation',summary=k['summary'],events=events,anchors=k['anchors'],
                note='No events means none declared, not proof of constant contact. Sliding requires observations within the phase.')


def enhancement(root, request):
    m=manifest(root);k=knowledge(root);side=request['side'];frame=request['frame']
    if next_step(root)['status']=='overview_required':raise ValueError('Understand both-hand overview before generating references')
    row=k['rows'].get((side,frame))
    if not observed(row):raise ValueError('Reference frame needs a usable actual source observation')
    if (side,frame) not in {(a['side'],a['frame']) for a in k['anchors']}:
        raise ValueError('Select this side/frame as an anchor with a visual reason first')
    box=crop_box(request['bbox_xyxy'],m['size']);out=folder(root,'enhancements',request['id'])
    src=source_frames(root,[frame])[frame];im=cv2.imread(str(src));x0,y0,x1,y1=box
    crop=out/'source_crop.png';cv2.imwrite(str(crop),im[y0:y1,x0:x1])
    prompt=("Use case: conservative photographic restoration. Image 1 is the ORIGINAL FULL VIDEO FRAME for spatial context only. "
            "Image 2 is the EXACT ORIGINAL HAND CROP to edit. Return an enlarged, deblurred version of IMAGE 2 only, "
            "preserving its aspect ratio and exact composition, with about 1024 pixels on the long edge. "
            "Preserve the same anatomical hand, wrist direction, visible silhouettes, finger bends, thumb position, "
            "object geometry/location, occlusion order, background and lighting. Do not rotate, mirror, re-pose, "
            "move or replace the hand or object. Do not reveal hidden fingers or complete cropped-out parts. "
            "Keep uncertain details subtle instead of inventing crisp geometry. No panels or labels. "
            "The result must be the same photograph restored, not an interpretation of the action.")
    job=dict(schema='active-hand-enhancement/v1',side=side,frame=frame,phase=row['phase'],
             source=bound(src),crop=bound(crop),crop_xyxy=list(box),source_size=m['size'],reading=row['reading'],
             source_to_crop=[[1,0,-x0],[0,1,-y0],[0,0,1]],
             imagegen_arguments=dict(prompt=prompt,referenced_image_paths=[str(src),str(crop)],transparent_background=False),
             semantic_policy='Generated detail is a hypothesis; event timing is bound to original video observations.')
    if request.get('review_comparison_required'):
        job['review_comparison_required'] = True
    profile=request.get('profile','temporal_source_v1')
    if profile=='temporal_source_v1':
        from .temporal_reference import packet
        job.update(packet(root,request,m,row,src,crop,out))
    elif profile!='source_crop_v1':raise ValueError('Unknown enhancement profile')
    write(out/'request.json',job)
    write(out/'review.template.json',dict(job=bound(out/'request.json'),image={'path':'','sha256':''},
        actually_viewed=False,reviewer='',decision='uncertain',
        checks={k:'uncertain' for k in (*REFERENCE_CHECKS,*job.get('required_reference_checks',[]))},bbox_xyxy=[],confidence=0.,notes=''))
    return dict(request=str(out/'request.json'),review_template=str(out/'review.template.json'),
                next='Actually view the edit canvas, full source, crop and any temporal context; call image_gen with imagegen_arguments in the supplied image order; compare the result at the original crop scale, then register the review')


def validate_reference(root, answer):
    verify(answer['job']);job=read(answer['job']['path']);verify(job['source']);verify(job['crop']);verify(answer['image'])
    if job.get('edit_canvas'):verify(job['edit_canvas'])
    if job.get('context'):
        verify(job['context']['image'])
        for source in job['context']['sources']:verify(source)
    if not Path(answer['job']['path']).resolve().is_relative_to(Path(root).resolve()/'enhancements'):
        raise ValueError('Reference belongs to another session')
    if job.get('review_comparison_required'):
        evidence = answer.get('comparison')
        if not evidence:
            raise ValueError('Prepare and inspect reference-image comparison before reviewing')
        verify(evidence); comparison = read(evidence['path'])
        if not Path(evidence['path']).resolve().is_relative_to(Path(root).resolve()/'reference_images'):
            raise ValueError('Reference comparison belongs to another session')
        if comparison['job'] != answer['job'] or comparison['image'] != answer['image']:
            raise ValueError('Reference comparison belongs to another image/job')
        verify(comparison['board'])
        if comparison['board']['path'] not in answer.get('viewed_images',[]):
            raise ValueError('Actually inspect the source/HD comparison')
    if answer.get('actually_viewed') is not True or not answer.get('reviewer') or not answer.get('notes'):
        raise ValueError('Actually view source and generated reference before review')
    if answer.get('decision') not in ('pass','reject','uncertain'):raise ValueError('Invalid reference decision')
    if answer['decision']=='pass':
        checks=(*REFERENCE_CHECKS,*job.get('required_reference_checks',[]))
        if any(answer.get('checks',{}).get(k)!='pass' for k in checks):
            raise ValueError('Reference pass needs all visual checks')
        im=cv2.imread(answer['image']['path'])
        if im is None:raise ValueError('Unreadable generated reference')
        crop_box(answer['bbox_xyxy'],[im.shape[1],im.shape[0]])
        if not 0<float(answer['confidence'])<=1:raise ValueError('Confidence must be in (0,1]')
    return job


def reference_review(root, answer):
    validate_reference(root,answer)
    out=Path(root)/'reference_reviews';out.mkdir(exist_ok=True)
    p=out/f'{time.time_ns()}.json';write(p,answer)
    return dict(review=str(p),decision=answer['decision'])


def selected_references(root, k=None):
    k = knowledge(root) if k is None else k
    anchors={(a['side'],a['frame']) for a in k['anchors']}
    selected={}
    for p in sorted((Path(root)/'reference_reviews').glob('*.json')):
        a=read(p);job=validate_reference(root,a)
        key=(job['side'],job['frame']);row=k['rows'].get(key)
        selected.pop(key,None)
        if a['decision']!='pass' or not row or row['reading']!=job['reading'] or key not in anchors:continue
        source_only=enlarged(a['job']['path'],a['image']['path'])
        selected[key]=dict(frame=job['frame'],side=job['side'],image=a['image']['path'],bbox_xyxy=a['bbox_xyxy'],
            confidence=a['confidence'],basis='enlarged_source_crop' if source_only else 'active_visual_source_restoration',
            source_visible=True,generated_detail_is_estimate=not source_only,review=bound(p),source_frame=job['source'])
    return selected


def reference_image(root, request):
    """Attach an actual generator output; create evidence without approving it."""
    verify(request['job']); verify(request['image']); job=read(request['job']['path'])
    if not Path(request['job']['path']).resolve().is_relative_to(Path(root).resolve()/'enhancements'):
        raise ValueError('Reference job belongs to another session')
    verify(job['crop']); verify(job['source'])
    source=cv2.imread(job['crop']['path']); generated=cv2.imread(request['image']['path'])
    if source is None or generated is None: raise ValueError('Readable source and generated image required')
    row=knowledge(root)['rows'].get((job['side'],job['frame']))
    if not row or row['reading']!=job['reading']:raise ValueError('Source reading changed; prepare a new enhancement')
    out=folder(root,'reference_images',request['id'])
    # Fit without distorting aspect ratio; letterboxing makes reframing visible.
    from .temporal_reference import comparison
    board, geometry=comparison(source,generated)
    path=out/'source_hd_comparison.jpg';cv2.imwrite(str(path),board,[cv2.IMWRITE_JPEG_QUALITY,96])
    evidence=dict(job=request['job'],image=request['image'],board=bound(path),geometry=geometry,
                  actually_viewed=False,scope='Same source-crop canvas; generated details remain uncertain')
    write(out/'comparison.json',evidence)
    template=read(Path(request['job']['path']).parent/'review.template.json')
    template.update(image=request['image'],comparison=bound(out/'comparison.json'),viewed_images=[])
    write(out/'review.template.json',template)
    return dict(comparison=str(out/'comparison.json'),image=str(path),review_template=str(out/'review.template.json'),
                actually_viewed=False,next='Inspect source/HD/overlay and full source; fill reference-review, never infer pass from generation')


ENLARGED = 'enlarged_source.png'


def upscale(root, request):
    """A reference without image generation: the job's exact source crop enlarged (cubic, about 1024 px on the long
    edge), attached like a generated image (comparison board and review template). Nothing is invented and nothing
    blurred is restored, so AnyHand sees the source's own detail. request: {id, job: {path, sha256}}."""
    verify(request['job']); job=read(request['job']['path'])
    if not Path(request['job']['path']).resolve().is_relative_to(Path(root).resolve()/'enhancements'):
        raise ValueError('Reference job belongs to another session')
    verify(job['crop'])
    crop=cv2.imread(job['crop']['path'])
    if crop is None:raise ValueError('Unreadable source crop')
    h,w=crop.shape[:2];factor=max(1.,1024/max(w,h))
    path=Path(request['job']['path']).parent/ENLARGED
    if not path.exists():
        cv2.imwrite(str(path),cv2.resize(crop,(max(1,round(w*factor)),max(1,round(h*factor))),interpolation=cv2.INTER_CUBIC))
    return dict(reference_image(root,dict(id=request['id'],job=request['job'],image=bound(path))),
                image_path=str(path),kind='enlarged_source_crop')


def enlarged(job_path, image_path):
    """Whether a reviewed reference image is the job's own enlarged source crop (upscale), not a generated one."""
    image=Path(image_path).resolve()
    return image.name==ENLARGED and image.parent==Path(job_path).resolve().parent


def export(root, output):
    m=manifest(root);k=knowledge(root);n=next_step(root)
    if n['status']=='overview_required':raise ValueError('Overview incomplete')
    out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False)
    selected=selected_references(root,k)
    payload=dict(schema='active-hand-semantics/v1',video=m['video'],frame_count=m['frame_count'],
                 summary=k['summary'],observations=list(k['rows'].values()),events=n['events'],anchors=k['anchors'],
                 complete_timeline_claim=False,scope='Observed states and boundary intervals, not force measurements or automatic 3D grip regions')
    write(out/'semantics.json',payload);write(out/'generated_hands.json',dict(items=list(selected.values())))
    return dict(semantics=str(out/'semantics.json'),generated_hands=str(out/'generated_hands.json'),
                items=len(selected),next='Use generated_hands.items with existing AnyHand worker; retain side-specific timestamps')


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('init');q.add_argument('config');q.add_argument('output')
    q=sub.add_parser('next');q.add_argument('root')
    for name in ('board','read','enhance','reference-image','reference-upscale','reference-review'):
        q=sub.add_parser(name);q.add_argument('root');q.add_argument('request')
    q=sub.add_parser('export');q.add_argument('root');q.add_argument('output')
    a=p.parse_args()
    if a.command=='init':r=init(read(a.config),a.output)
    elif a.command=='next':r=next_step(a.root)
    elif a.command=='export':r=export(a.root,a.output)
    else:r={'board':board,'read':record,'enhance':enhancement,'reference-image':reference_image,'reference-upscale':upscale,
            'reference-review':reference_review}[a.command](a.root,read(a.request))
    print(json.dumps(r,ensure_ascii=False,separators=(',',':')))


if __name__=='__main__':main()
