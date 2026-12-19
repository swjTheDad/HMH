"""One resumable entry from the both-hand observation to AnyHand on the clear references.

Image generation and visual decisions belong to the calling agent. This module
prepares bound restoration jobs (or enlarged source crops), attaches their images,
and runs native tools.
"""
from pathlib import Path
from ..workflow.io import read, locked
from . import session as s
from .. import active_vision as av

OPS = {'active_init','references_export','anyhand','reference_compare'}
STAGES = {'active','references','anyhand'}
REFERENCE = {'reference-board':av.board,'reference-read':av.record,
             'reference-enhance':av.enhancement,'reference-image':av.reference_image,
             'reference-upscale':av.upscale,'reference-review':av.reference_review}
invalidate = s.invalidate


def active_session(root):
    m=s.load(root); stage=m['stages'].get('active')
    if stage:
        return Path(read(stage['record'])['result']['session']).resolve()
    found=set()
    for path in (Path(root)/'operations').glob('*/result.json'):
        folder=path.parent
        if not (folder/'completion.json').is_file():continue
        if read(folder/'request.json').get('op')!='active_init':continue
        if read(folder/'inputs.json')['dependencies'].get('semantics')!=m['stages'].get('semantics',{}).get('id'):continue
        found.add(Path(read(path)['root']).resolve())
    if len(found)>1:raise ValueError('Multiple active sessions; record the intended active stage first')
    return next(iter(found),None)


def sync(root, active):
    """Append-only rejections/readings must invalidate already exported stages."""
    m=s.load(root); row=m['stages'].get('active',{})
    if row.get('status')=='complete':
        recorded={str(Path(r['path']).resolve()) for r in row['files'] if Path(r['path']).parent==active/'readings'}
        current={str(p.resolve()) for p in (active/'readings').glob('*.json')}
        if current!=recorded:invalidate(root,'active','Source observations changed; re-record active stage')
    m=s.load(root)
    if m['stages'].get('references',{}).get('status')=='complete':
        exported=read(s.result(root,'references')['generated_hands'])['items']
        current=av.selected_references(active)
        anchors={(a['side'],a['frame']) for a in av.knowledge(active)['anchors']}
        old={(r['side'],r['frame']):r for r in exported}
        if current!=old or set(current)!=anchors:
            invalidate(root,'references','Reference selection/review changed; export current references again')


def reference_queue(active):
    k=av.knowledge(active);selected=av.selected_references(active,k); pending=[]
    jobs={}
    decisions={}
    for p in sorted((active/'reference_reviews').glob('*.json')):
        review=read(p);decisions[review['job']['path']]=review
    for p in sorted((active/'enhancements').glob('*/request.json'),key=lambda p:p.stat().st_mtime_ns):
        job=read(p); key=(job['side'],job['frame']); row=k['rows'].get(key)
        if row and row['reading']==job['reading']:jobs[key]=p
    for anchor in k['anchors']:
        key=anchor['side'],anchor['frame']
        if key in selected:continue
        item=dict(side=key[0],frame=key[1],next='reference-enhance',reason=anchor['reason'])
        if key in jobs:
            p=jobs[key]; item.update(next='generate_or_upscale_reference',job=str(p),
                review_template=str(p.parent/'review.template.json'),
                imagegen_arguments_path=str(p),note='With an image generator: call it with the job imagegen_arguments, then '
                    'reference-image; without one: reference-upscale. Then inspect the comparison and reference-review')
            attached=[]
            for cp in (active/'reference_images').glob('*/comparison.json'):
                c=read(cp)
                if c['job']==av.bound(p):attached.append(dict(comparison=str(cp),image=c['image']['path'],
                    review_template=str(cp.parent/'review.template.json')))
            if attached:item.update(next='inspect_reference_comparison',generated=attached)
            rejected=decisions.get(str(p))
            if rejected and rejected['decision']!='pass':
                item.update(next='reference-enhance',previous_decision=rejected['decision'],
                            previous_notes=rejected['notes'],note='Use a new enhancement id; resolve the observed defect first')
        pending.append(item)
    return dict(anchors=len(k['anchors']),accepted=len(selected),pending=pending)


def next_step(root):
    active=active_session(root)
    if active is not None:sync(root,active)
    packet=s.next_step(root)
    packet.update(scope='Both-hand observation, clear references and AnyHand',entry='video_task hands')
    if active is None:
        packet['hands_next']=dict(command='run',request=dict(id='active_v001',op='active_init',options={}))
    else:
        packet['active_session']=str(active);packet['source_observation']=av.next_step(active)
        packet['references']=reference_queue(active)
    return packet


FINGER_COLOURS = ((0, 220, 255), (0, 200, 0), (220, 200, 0), (220, 60, 0), (200, 0, 200))   # thumb .. pinky (BGR)


def drawn_reading(item):
    """The item's reference image with the hand AnyHand reads in it (OpenPose order: wrist and knuckles red, each
    finger its colour from knuckle to tip)."""
    import cv2
    import numpy as np
    with np.load(item['prediction'], allow_pickle=False) as z:
        uv = z['joints_input_camera'].astype(float) @ z['projection_K'].astype(float).T
    uv = uv[:, :2] / uv[:, 2:]
    image = cv2.imread(str(item['image']))
    drawn = image.copy(); width = max(2, round(image.shape[0] / 220))
    point = lambda i: tuple(int(round(x)) for x in uv[i])
    for digit, colour in enumerate(FINGER_COLOURS):
        chain = [1 + 4 * digit + k for k in range(4)]
        for a, b in zip(chain, chain[1:]):
            cv2.line(drawn, point(a), point(b), colour, width, cv2.LINE_AA)
        cv2.circle(drawn, point(chain[-1]), 2 * width, colour, -1, cv2.LINE_AA)
    for a, b in ((0, 1), (0, 5), (0, 17), (5, 9), (9, 13), (13, 17)):
        cv2.line(drawn, point(a), point(b), (0, 0, 230), width, cv2.LINE_AA)
    return image, drawn


def reading_board(item, path, height=420):
    """One AnyHand reading for review: its reference with the hand AnyHand reads in it beside the reference alone."""
    import cv2
    import numpy as np
    image, drawn = drawn_reading(item)
    scale = height / image.shape[0]
    both = np.concatenate([cv2.resize(drawn, None, fx=scale, fy=scale), cv2.resize(image, None, fx=scale, fy=scale)], 1)
    head = np.full((44, both.shape[1], 3), 30, np.uint8)
    for row, text in enumerate((f"{item['side']} hand, frame {int(item['frame'])}: the hand AnyHand reads (left) and the reference",
                                'each finger on its own finger? thumb yellow, index green, middle cyan, ring blue, pinky magenta')):
        cv2.putText(head, text, (6, 17 + 20 * row), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.concatenate([head, both], 0), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return str(path)


def finger_spread(rotations):
    """(degrees between every two readings: the mean over the 15 finger joints of the angle between their rotations,
    the reading nearest the others, the median of those angles). rotations: per reading, (15, 3, 3) joint rotations."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    joints = [Rotation.from_matrix(np.asarray(r, float)) for r in rotations]
    n = len(joints)
    angle = np.array([[np.degrees(np.mean((joints[i].inv() * joints[j]).magnitude())) for j in range(n)] for i in range(n)])
    return angle, int(angle.sum(1).argmin()), float(np.median(angle[np.triu_indices(n, 1)])) if n > 1 else 0.


def compare_references(root, options, out, runtime):
    """AnyHand on two or more candidate references of one anchor, before any is reviewed (restorations of the same
    source crop): each candidate's reading, how far apart the candidates read the fingers, and the candidate nearest
    the others. A generation may invent a finger pose; where several read the hand alike, the shared reading is not
    one generation's invention. options: {side, frame, candidates: [{image, bbox_xyxy}, ...]} (the hand's box in each
    candidate image). OUT: compare.json, board.jpg."""
    import cv2
    import numpy as np
    from ..frontend.runtime import load_runtime
    from ..workflow.backend import model_command
    from ..workflow.io import write
    active = active_session(root)
    if active is None:
        raise ValueError('Run active_init first')
    side, frame, candidates = options['side'], int(options['frame']), options['candidates']
    if (side, frame) not in {(a['side'], a['frame']) for a in av.knowledge(active)['anchors']}:
        raise ValueError('Compare candidates of an anchor')
    if len(candidates) < 2:
        raise ValueError('Compare two or more candidates')
    items = [dict(side=side, frame=frame, image=str(c['image']), bbox_xyxy=list(map(float, c['bbox_xyxy'])), confidence=.5,
                  basis='candidate', tag=f'c{k}') for k, c in enumerate(candidates)]
    dest = out / 'prediction'
    dest.mkdir(parents=True)
    write(dest / 'request.json', dict(config=dict(runtime=runtime), output=str(dest), export_projection=True,
                                      dependencies=dict(generated_hands=dict(items=items))))
    model_command(load_runtime(runtime), 'anyhand', ['-m', 'obj_retarget.workflow.anyhand_worker', '--request',
                                                     str(dest / 'request.json')], dest)
    rows = read(dest / 'anyhand_result.json')['items']
    rotations = []
    for row in rows:
        with np.load(row['prediction'], allow_pickle=False) as z:
            rotations.append(z['mano_rotation_matrices_canonical'][1:])
    angle, medoid, spread = finger_spread(rotations)
    tiles = []
    for k, row in enumerate(rows):
        _, drawn = drawn_reading(row)
        tile = cv2.resize(drawn, (round(drawn.shape[1] * 420 / drawn.shape[0]), 420))
        if k == medoid:
            cv2.rectangle(tile, (0, 0), (tile.shape[1] - 1, tile.shape[0] - 1), (0, 200, 0), 8)
        cv2.putText(tile, f"candidate {k}: {angle[k].sum() / (len(rows) - 1):.0f} deg from the others", (8, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 255), 2, cv2.LINE_AA)
        tiles.append(tile)
    head = np.full((30, sum(t.shape[1] for t in tiles), 3), 30, np.uint8)
    cv2.putText(head, f"{side} hand, frame {frame}: AnyHand on each candidate (green: nearest the others); median spread "
                f"{spread:.0f} deg over the finger joints", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1, cv2.LINE_AA)
    board = out / 'board.jpg'
    cv2.imwrite(str(board), np.concatenate([head, np.concatenate(tiles, 1)], 0), [cv2.IMWRITE_JPEG_QUALITY, 90])
    value = dict(side=side, frame=frame, medoid=medoid, medoid_image=candidates[medoid]['image'], spread_deg=spread,
                 candidates=[dict(c, reading=r['prediction'], mean_deg_to_others=float(angle[k].sum() / (len(rows) - 1)))
                             for k, (c, r) in enumerate(zip(candidates, rows))], board=str(board),
                 next='open the board: attach the candidate nearest the others (reference-image), inspect its comparison '
                      'and review it; the others stay unreviewed. A wide spread means the source does not pin the fingers: '
                      'generate more candidates, or say it in the review')
    write(out / 'compare.json', value)
    return value


def reading_name(item):
    return f"{item['side']}_{int(item['frame']):06d}"


def execute(root, request):
    root=Path(root).resolve()
    if set(request)-{'command','request'}:raise ValueError('Hands entry accepts command and request')
    command=request.get('command','next'); payload=dict(request.get('request',{}))
    if command=='next':return next_step(root)
    s.result(root,'semantics')
    active=active_session(root)
    if active is not None:sync(root,active)
    if command=='run':
        if payload.get('op') not in OPS:raise ValueError('The hands entry runs only active_init, reference_compare, references_export and anyhand')
        from .operations import execute as run
        return run(root,payload)
    if command=='record':
        if payload.get('stage') not in STAGES:raise ValueError('Not a hands-stage record')
        return s.record(root,payload)
    if command in REFERENCE:
        if active is None:raise ValueError('Run active_init first')
        # The active session's own lock: an object operation holding the compute lock must not block these reads.
        with locked(root/'.hands.lock'):
            if command=='reference-enhance':
                payload=dict(payload,profile='temporal_source_v1',review_comparison_required=True)
            value=REFERENCE[command](active,payload)
            sync(root,active)
            return value
    raise ValueError('Unknown hands command')
