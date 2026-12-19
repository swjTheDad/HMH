"""Build a source-only task for a fresh visual annotator."""
import json
from pathlib import Path

import cv2
import numpy as np

from ..video_frames import SourceVideo, read_frames
from ..video_task.contract import bound, verify
from ..workflow.io import read, write

SIDES = ('left', 'right')
DIGITS = ('thumb', 'index', 'middle', 'ring', 'pinky')
STATES = {'free', 'approach', 'contact', 'hold', 'slide', 'release', 'regrasp', 'transition', 'unknown'}
# What an event's hand touches. Only `object` (the packet's target object) is evidence about the delivery's
# hand-object contact; a hand on the person's own body or clothing, on the scene or on another thing is not on it.
TARGETS = ('object', 'self', 'scene', 'other', 'unknown')


def select_windows(n, fps, signals=None, uniform=5, per_signal=2, radius_seconds=.13):
    """Uniform coverage plus separated maxima of changes, independently per signal.

    Signals: frame_ids, relative_motion (N,2), finger_open (N,2[,5]),
    visibility (N,2). Missing readings stay NaN, never zero/contact-free.
    No absolute motion or visibility threshold decides a contact.
    """
    radius = max(1, round(fps * radius_seconds))
    centres = {int(f): ['uniform'] for f in np.linspace(0, n - 1, max(2, uniform)).round().astype(int)}
    if signals:
        ids = np.asarray(signals['frame_ids'], int)
        if len(ids) < 2 or np.any(np.diff(ids) <= 0) or ids[0] < 0 or ids[-1] >= n:
            raise ValueError('Screening signals need increasing source frame IDs')
        for name in ('relative_motion', 'finger_open', 'visibility'):
            if name not in signals:
                continue
            x = np.asarray(signals[name], float)
            if x.shape[0] != len(ids):
                raise ValueError('Screening signal length mismatch')
            change = np.abs(np.diff(x, axis=0)).reshape(len(ids) - 1, -1)
            finite = np.isfinite(change)
            score = np.max(np.where(finite, change, -np.inf), axis=1)
            # Entering/leaving a reader is a visibility cue, not a contact label.
            if name == 'visibility':
                missing_change = np.any(np.isfinite(x[1:]) != np.isfinite(x[:-1]), axis=1)
                score[missing_change] = np.inf
            chosen = []
            for i in np.argsort(-score, kind='stable'):
                f = int(ids[i + 1])
                if score[i] <= 0 or score[i] == -np.inf:
                    continue
                if all(abs(f - g) > 2 * radius for g in chosen):
                    centres.setdefault(f, []).append(name)
                    chosen.append(f)
                if len(chosen) >= per_signal:
                    break
    return [dict(center=f, span=[max(0, f - radius), min(n - 1, f + radius)], reasons=why)
            for f, why in sorted(centres.items())]


def sheet(frames, ids, path, box=None, width=400, columns=4):
    """One fixed crop and scale across a temporal sheet; no pose overlays."""
    tiles = []
    for f in ids:
        im = frames[f]
        if box is not None:
            x0, y0, x1, y1 = box
            im = im[y0:y1, x0:x1]
        h = max(1, round(im.shape[0] * width / im.shape[1]))
        im = cv2.resize(im, (width, h), interpolation=cv2.INTER_CUBIC)
        head = np.full((25, width, 3), 25, np.uint8)
        cv2.putText(head, f'source frame {f}', (6, 18), cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 255, 255), 1)
        tiles.append(np.concatenate([head, im]))
    rows = []
    for i in range(0, len(tiles), columns):
        row = tiles[i:i + columns]
        row += [np.zeros_like(row[0])] * (columns - len(row))
        rows.append(np.concatenate(row, axis=1))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.concatenate(rows), [cv2.IMWRITE_JPEG_QUALITY, 94])
    return dict(**bound(path), frames=list(map(int, ids)), bbox_xyxy=box)


TASK = """Observe only the source media in this packet. You must be a fresh model
instance with no delivery, plan, existing labels, fitted hands, generated reference,
or earlier case diagnosis in context. Do not open outside inputs or search for answers.
Do not read or write personal memory, supervisor handovers, other session histories,
other tasks' results or evaluation ground truth. Ignore any generic instruction that
routes supervisors to those records. Keep your annotation inside this task's directory.
First open target.jpg when present (which outlines the target object at one frame). Then,
if your viewer supports native .mp4 video (e.g. Gemini / Antigravity read_file), open
clip_crop.mp4 directly (it shows the cropped hand-object region across all frames 0..N-1
with exact 0-based f<frame> and true source PTS burned in the top-left corner), and inspect
context_*.jpg and local_*.jpg sheets for frame-by-frame freezes around fast actions, face
changes, and releases; otherwise open context_*.jpg before local_*.jpg one sheet at a time.
Anatomical left/right, not image left/right. Watch both time directions. Describe the observed contact
body parts, source-described object region, interaction type, uncertain start/end
intervals, each visible finger's opening/curl, unknowns and supporting source frames.
Use free only for visible separation. Occlusion/blur is unknown, not no contact.
Hidden continuation may be described as an inference in unknowns, never as observed
finger/face evidence. Sliding, regrips and gradual boundaries are separate phases;
do not force them into a single binary instant. Full clip sparse context cannot
exclude a short missed event. Request additional source-only crops when necessary.
Return annotation.template.json filled under a NEW filename. Include only actually
opened images in review.images. Copy each one's path and sha256 from manifest.json
into an object with both fields. Each event has source_frames from those images;
span may describe temporal context, but comparisons measure the observed samples.
Regions are your own short descriptive IDs (define them in regions), not mesh face
IDs. For a transition, set state=transition and leave unresolved fields unknown.
An occluded event must have state=unknown. Unknown finger entries remain unknown.
Optional facing records palm or back only when directly visible. Optional
occlusion_order records hand_in_front or object_in_front only where an observed
overlap with the target object establishes the order. Leave either unknown when
another occluder hides the relationship.
No review or comparison is passed merely because no contradiction was measured.
Read annotation.schema.json before writing events. The field is side (left/right),
not hand. fingers is a flat mapping of all five digit names to open/curled/unknown.
Each anatomical hand and source frame has one observation: merge overlapping
descriptions, retaining uncertain or multiple contacts in notes and unknowns.
Every event says WHAT the hand touches in its target field. The target object of
this clip is named in manifest.json (target.name) and outlined in the packet's
target image at one frame; open that image first. target is object when the hand
touches that object at all (also while it touches something else: note the rest);
self for the person's own body or clothing; scene for the floor, walls, furniture
and other fixed surroundings; other for any other thing or person; unknown when
you cannot tell what is touched, or whether the target object is touched too. A
contact with target self, scene or other therefore says the hand is NOT on the
target object in those frames. For free or approach, target names what the hand
is clear of or moving to (normally object). The outline only shows which thing is
meant: it says nothing about where or when it is touched.
"""


def annotation_schema():
    """The source-only annotator gets the same field names and enums the validator reads."""
    text={'type':'string'}
    reference=dict(type='object',required=['path','sha256'],properties={
        'path':dict(type='string',minLength=1),'sha256':dict(type='string',pattern='^[0-9a-f]{64}$')})
    review=dict(type='object',required=['actually_viewed','reviewer','notes','images'],properties={
        'actually_viewed':{'const':True},'reviewer':dict(type='string',minLength=1),
        'notes':dict(type='string',minLength=1),'images':dict(type='array',items=reference,minItems=1)})
    span=dict(type='array',items=dict(type='integer',minimum=0),minItems=2,maxItems=2)
    event=dict(type='object',required=['id','span','side','state','target','type','body_parts','region','fingers',
                                     'visibility','source_frames','unknowns','notes'],properties=dict(
        id=text,span=span,side=dict(enum=list(SIDES)),state=dict(enum=sorted(STATES)),target=dict(enum=list(TARGETS)),type=text,
        body_parts=dict(type='array',items=text),region=text,
        fingers=dict(type='object',required=list(DIGITS),additionalProperties=False,
                     properties={d:dict(enum=['open','curled','unknown']) for d in DIGITS}),
        visibility=dict(enum=['clear','partial','occluded']),
        facing=dict(enum=['palm','back','unknown']),
        occlusion_order=dict(enum=['hand_in_front','object_in_front','unknown']),
        source_frames=dict(type='array',items=dict(type='integer',minimum=0),minItems=1,uniqueItems=True),
        unknowns=dict(type='array',items=text),notes=dict(type='string',minLength=1),start_range=span,end_range=span))
    return {'$schema':'https://json-schema.org/draft/2020-12/schema', 'type':'object',
            'required':['schema','packet','annotator','review','regions','events'],
            'properties':{'schema':{'const':'contact-source-annotation/v1'},'packet':reference,'review':review,
                          'events':{'type':'array','items':event}},
            'description':'Fill the bound packet, annotator and review from annotation.template.json. '
                          'One event per anatomical hand and cited source frame; occluded fields remain unknown. '
                          'target: what the hand touches (object = the packet\'s target object; self; scene; other; unknown).'}


def target_outline(target, video, path, width=640):
    """The packet's picture of which thing is the target object: one source frame with the object's mask outlined,
    its name above. The frame is the one where the mask is largest (most of the object in view); nothing in it says
    where or when the object is touched. target: {name, observations: an npz with masks and frame_ids}."""
    with np.load(target['observations'], allow_pickle=False) as z:
        masks = z['masks'] > 0
        ids = z['frame_ids'].astype(int) if 'frame_ids' in z.files else np.arange(len(masks))
    area = masks.reshape(len(masks), -1).sum(1)
    if not area.max():
        raise ValueError('The target object has no mask to outline')
    k = int(np.argmax(area))
    frame = int(ids[k])
    image = read_frames(video, [frame])[frame]
    mask = cv2.resize(masks[k].astype(np.uint8), image.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    thick = max(2, round(max(image.shape[:2]) / 400))
    cv2.drawContours(image, contours, -1, (0, 0, 0), thick + 2)
    cv2.drawContours(image, contours, -1, (0, 255, 255), thick)
    image = cv2.resize(image, (width, max(1, round(image.shape[0] * width / image.shape[1]))), interpolation=cv2.INTER_AREA)
    head = np.full((25, width, 3), 25, np.uint8)
    cv2.putText(head, f"target object: {target['name']} (outlined, source frame {frame})"[:90], (6, 18),
                cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 255, 255), 1)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.concatenate([head, image]), [cv2.IMWRITE_JPEG_QUALITY, 94])
    return dict(**bound(path), frames=[], frame=frame, role='target')


def prepare(config, output):
    config = read(config) if isinstance(config, (str, Path)) else config
    video = str(Path(config['video']).resolve())
    cap = SourceVideo(video)
    try:
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        width, height = [int(cap.get(p)) for p in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT)]
    finally:
        cap.release()
    if n < 2 or fps <= 0:
        raise ValueError('Invalid source timeline')
    signals = None
    if config.get('signals'):
        with np.load(config['signals'], allow_pickle=False) as z:
            signals = dict(z)
    windows = select_windows(n, fps, signals, config.get('uniform', 5), config.get('per_signal', 2),
                             config.get('radius_seconds', .13))
    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    packet = out / 'packet'
    packet.mkdir()
    overview = sorted(set(np.linspace(0, n - 1, config.get('overview_count', 16)).round().astype(int).tolist()))
    dense = sorted({f for w in windows for f in range(w['span'][0], w['span'][1] + 1)})
    ids = sorted(set(overview + dense))
    frames = read_frames(video, ids)
    images = []
    for i in range(0, len(overview), 12):
        images.append(sheet(frames, overview[i:i + 12], packet / f'context_{i // 12:03d}.jpg', width=400))
    # Caller-supplied boxes must be located on source pixels, never on a fit.
    # A shared crop retains both hands and nearby object for anatomical identity.
    box = config.get('bbox_xyxy', [0, 0, width, height])
    if not (len(box) == 4 and 0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height):
        raise ValueError('Crop outside source image')
    for i, w in enumerate(windows):
        samples = list(range(w['span'][0], w['span'][1] + 1))
        for j in range(0, len(samples), 12):
            images.append(sheet(frames, samples[j:j + 12], packet / f'local_{i:03d}_{j // 12:02d}.jpg', box,
                                width=config.get('crop_width', 400)))
    from ..video_frames import stamped as make_stamped
    clip_vid = make_stamped(video, packet / 'clip_crop.mp4', crop=box, width=max(640, config.get('crop_width', 400)))
    images.append(dict(**bound(clip_vid['video']), frames=[], bbox_xyxy=box, role='video_crop'))
    source_ref = bound(video)
    # Which thing is the target object: its name and one outlined frame, never where or when it is touched.
    target = None
    if config.get('target'):
        outline = target_outline(config['target'], video, packet / 'target.jpg')
        images.append(outline)
        target = dict(name=str(config['target']['name']), outline=dict(path=outline['path'], sha256=outline['sha256'],
                                                                       frame=outline['frame']))
    # Manifest deliberately contains no original paths, screening reasons or model readings.
    manifest = dict(schema='contact-source-packet/v1', source_sha256=source_ref['sha256'], frame_count=n, fps=fps,
                    size=[width, height], images=images, frame_convention='zero-based sequential decode',
                    **({'target': target} if target else {}))
    write(packet / 'manifest.json', manifest)
    (packet / 'TASK.txt').write_text(TASK)
    template = dict(schema='contact-source-annotation/v1', packet=bound(packet / 'manifest.json'),
                    annotator=dict(instance='', fresh_context=True, saw_delivery=False),
                    review=dict(actually_viewed=False, reviewer='', notes='', images=[]), regions={}, events=[])
    write(packet / 'annotation.template.json', template)
    write(packet / 'annotation.schema.json', annotation_schema())
    write(out / 'selection.json', dict(source=source_ref, config=config, windows=windows,
                                      signals=bound(config['signals']) if config.get('signals') else None))
    return dict(packet=str(packet), manifest=bound(packet / 'manifest.json'), images=len(images),
                source_frames=len(ids), windows=len(windows))


def validate_annotation(annotation):
    """Reject fabricated provenance, out-of-packet frames and hidden/free conflation."""
    a = read(annotation) if isinstance(annotation, (str, Path)) else annotation
    if a.get('schema') != 'contact-source-annotation/v1':
        raise ValueError('Expected contact-source-annotation/v1')
    verify(a['packet'])
    packet = read(a['packet']['path'])
    who = a['annotator']
    if not who.get('instance') or who.get('fresh_context') is not True or who.get('saw_delivery') is not False:
        raise ValueError('A fresh source-only annotator declaration is required')
    review = a['review']
    if review.get('actually_viewed') is not True or not review.get('reviewer') or not review.get('notes'):
        raise ValueError('Actual source viewing with reviewer and notes is required')
    available = {r['path']: r for r in packet['images']}
    viewed = set()
    for ref in review['images']:
        if not isinstance(ref,dict) or not all(isinstance(ref.get(k),str) for k in ('path','sha256')):
            raise ValueError('Each review.images entry needs the path and sha256 from the source manifest')
        if ref['path'] not in available or ref['sha256'] != available[ref['path']]['sha256']:
            raise ValueError('Reviewed image is outside the source packet')
        verify(ref)
        viewed.update(available[ref['path']]['frames'])
    if not viewed:
        raise ValueError('No source image was opened')
    required_context = {p for p in available if Path(p).name.startswith('context_')}
    if not required_context <= {r['path'] for r in review['images']}:
        raise ValueError('Open the complete sparse source context before annotating local events')
    shown = {p for p, r in available.items() if r.get('role') == 'target'}
    if not shown <= {r['path'] for r in review['images']}:
        raise ValueError('Open the target object outline before annotating: every event says whether that object is touched')
    keys = set()
    for e in a['events']:
        missing=set(annotation_schema()['properties']['events']['items']['required'])-e.keys()
        if missing:
            raise ValueError('Source event missing fields: '+', '.join(sorted(missing))+
                             (' (target: what the hand touches; an annotation made before this field is redone on a new packet)'
                              if 'target' in missing else ''))
        if e['target'] not in TARGETS:
            raise ValueError('Event target is one of '+', '.join(TARGETS))
        lo, hi = e['span']
        if not (type(lo) is int and type(hi) is int and 0 <= lo <= hi < packet['frame_count']):
            raise ValueError('Invalid event span')
        if e['side'] not in SIDES or e['state'] not in STATES:
            raise ValueError('Invalid anatomical side or state')
        if e.get('visibility') not in ('clear', 'partial', 'occluded'):
            raise ValueError('Source visibility is required')
        if e['visibility'] == 'occluded' and e['state'] != 'unknown':
            raise ValueError('Occlusion is unknown, never observed contact or free')
        evidence = e['source_frames']
        if not evidence or any(f not in viewed or not lo <= f <= hi for f in evidence):
            raise ValueError('Event must cite actually viewed in-span source frames')
        for field in ('start_range', 'end_range'):
            if field in e and not (lo <= e[field][0] <= e[field][1] <= hi):
                raise ValueError('Boundary uncertainty must lie within event span')
        if e.get('region', 'unknown') not in {'unknown', *a['regions']}:
            raise ValueError('Undefined source region')
        if not e.get('type') or 'body_parts' not in e or 'unknowns' not in e or not e.get('notes'):
            raise ValueError('Contact type, body parts, unknowns and notes are required')
        if set(e.get('fingers', {})) != set(DIGITS) or any(v not in ('open', 'curled', 'unknown') for v in e['fingers'].values()):
            raise ValueError('Each visible digit is open, curled or unknown')
        if e['visibility'] == 'occluded' and any(v != 'unknown' for v in e['fingers'].values()):
            raise ValueError('Occluded fingers are unknown')
        for field, choices in (('facing', ('palm', 'back')), ('occlusion_order', ('hand_in_front', 'object_in_front'))):
            value = e.get(field, 'unknown')
            if value != 'unknown' and (value not in choices or e['visibility'] == 'occluded'):
                raise ValueError(f'{field} needs a directly visible source observation')
        for f in evidence:
            key = e['side'], f
            if key in keys:
                raise ValueError('Duplicate observations for one hand and source frame')
            keys.add(key)
    return a, packet
