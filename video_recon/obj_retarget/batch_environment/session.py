"""Immutable stage requests, resumable attempts, and honest visual evidence."""
import hashlib
import json
import re
from pathlib import Path
import cv2
import numpy as np
from ..workflow.io import read, write, locked, stamp
from .data import normalize_manifest, image


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,95}', value):
        raise ValueError('Use a short filename-safe id')
    return value


def init(root, manifest_path):
    root = Path(root).resolve()
    if root.exists() and any(root.iterdir()):
        raise ValueError('Use a new empty session directory')
    manifest = normalize_manifest(read(manifest_path), Path(manifest_path).resolve().parent)
    for row in manifest['videos']:
        identifier(row['id'])
    root.mkdir(parents=True, exist_ok=True)
    write(root/'manifest.json', manifest)
    return dict(session=str(root), videos=len(manifest['videos']), next='overview')


def manifest(root):
    return read(Path(root)/'manifest.json')


def signature(root, request):
    m = manifest(root); paths = []
    for row in m['videos']:
        paths.extend(row[k] for k in ('video', 'cameras', 'observations') if k in row)
        if row.get('depth_dir'):
            paths.extend(str(p) for p in sorted(Path(row['depth_dir']).glob('*.npy')))
    # Selected evidence/dependency signatures are copied into stage requests by callers.
    code = [(p.name, sha(p)) for p in sorted(Path(__file__).parent.glob('*.py'))]
    package=Path(__file__).parent.parent
    for name in ('scene.py','workflow/blender_mcp_render.py','workflow/blender_render_runtime.py','corrections.py'):
        code.append((name,sha(package/name)))
    plugin = request.get('plugin')
    if plugin:
        code.append((plugin['path'], sha(plugin['path'])))
    evidence = []
    for key in [request.get('survey'), *request.get('readings',[]), *request.get('reviews',[])]:
        if key: evidence.append(reading(root,key))
    dependencies = []
    for key in ('fit_stage','render_stage','registration_stage'):
        if request.get(key):
            r = result(root, request[key]); dependencies.append([key,r['signature'],r['outputs']])
    return digest([m, request, [stamp(p) for p in paths], code, evidence, dependencies])


def result(root, stage):
    path = Path(root)/'runs'/identifier(stage)/'result.json'
    r = read(path)
    if signature(root, r['request']) != r['signature']:
        raise ValueError('Stage inputs/code changed; use a new id: ' + stage)
    for item in r['outputs']:
        if not Path(item['path']).is_file() or sha(item['path']) != item['sha256']:
            raise ValueError('Stage output changed: ' + item['path'])
    return r


def run(root, request):
    root = Path(root).resolve(); name = identifier(request['id'])
    stage = root/'runs'/name
    with locked(root/'.lock'):
        sig = signature(root, request)
        if (stage/'request.json').exists():
            old = read(stage/'request.json')
            if old != dict(request=request, signature=sig):
                raise ValueError('An existing id has different inputs; choose a new version/id')
        else:
            write(stage/'request.json', dict(request=request, signature=sig))
        if (stage/'result.json').exists():
            return dict(stage=name, cached=True, **result(root, name)['summary'])
        attempts = stage/'attempts'; attempts.mkdir(exist_ok=True)
        out = attempts/f'{len(list(attempts.iterdir()))+1:04d}'; out.mkdir()
        try:
            kind = request['kind']
            if kind == 'overview':
                summary = overview(root, request, out)
            elif kind == 'fit':
                from .fitting import fit
                summary = fit(root, request, out)
            elif kind == 'render':
                from .rendering import render
                summary = render(root, request, out)
            elif kind == 'register':
                from .registration import register
                summary = register(root, request, out)
            elif kind == 'export':
                from .delivery import export
                summary = export(root, request, out)
            else:
                raise ValueError('Unknown stage kind: ' + kind)
            outputs = [dict(path=str(p), sha256=sha(p)) for p in sorted(out.rglob('*')) if p.is_file()]
            record = dict(request=request, signature=sig, summary=summary, outputs=outputs)
            write(stage/'result.json', record)
            return dict(stage=name, cached=False, **summary)
        except Exception as exc:
            write(out/'failure.json', dict(error=type(exc).__name__, message=str(exc)))
            raise


def board(out, tiles, *, kind, context):
    """Each tile carries native evidence; composite coordinates never replace native pixels."""
    members = []; images = []
    width, height = 768, 432
    for i, tile in enumerate(tiles):
        p = Path(tile['path']); im = cv2.imread(str(p))
        if im is None:
            raise ValueError('Cannot read board member: ' + str(p))
        scale = min(width/im.shape[1], height/im.shape[0])
        w, h = round(im.shape[1]*scale), round(im.shape[0]*scale)
        canvas = np.zeros((height+34, width, 3), np.uint8)
        canvas[34:34+h, :w] = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
        cv2.putText(canvas, f"{tile['video']} f{tile['frame']} {tile.get('view','source')}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .7, (255,255,255), 2)
        images.append(canvas)
        members.append(dict(**tile, sha256=sha(p), size=list(im.shape[1::-1]),
                            tile_index=i, display_scale=scale, display_offset=[0,34]))
    while len(images) < 4:
        images.append(np.zeros_like(images[0]))
    composite = np.vstack([np.hstack(images[:2]), np.hstack(images[2:4])])
    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out.with_suffix('.jpg')), composite, [cv2.IMWRITE_JPEG_QUALITY, 92])
    b = dict(schema='environment-board/v1', kind=kind, image=str(out.with_suffix('.jpg')),
             image_sha256=sha(out.with_suffix('.jpg')), members=members, context=context)
    write(out.with_suffix('.json'), b)
    return str(out.with_suffix('.json'))


def overview(root, request, out):
    m = manifest(root); rows = {r['id']:r for r in m['videos']}; tiles = []
    selected = request.get('videos', list(rows))
    for vid in selected:
        row = rows[vid]
        frames = request.get('frames', {}).get(vid, np.unique(np.linspace(0,row['frames']-1,3,dtype=int)).tolist())
        for frame in frames:
            p = out/f'{vid}_f{frame:06d}.png'; cv2.imwrite(str(p), image(row, frame))
            tiles.append(dict(path=str(p), video=vid, frame=frame))
    boards = [board(out/f'board_{i//4:03d}', tiles[i:i+4], kind='source', context={}) for i in range(0,len(tiles),4)]
    template = dict(kind='survey', actually_viewed=False, reviewer='', boards=boards,
                    answers=dict(same_physical_scene=None, required_surfaces=[], notes=''))
    write(out/'answer_template.json', template)
    return dict(boards=boards, answer_template=str(out/'answer_template.json'), next='Open boards, then record survey; mark regions on native member images')


def verify_board(path):
    b = read(path)
    if sha(b['image']) != b['image_sha256']:
        raise ValueError('Board image changed')
    for item in b['members']:
        if sha(item['path']) != item['sha256']:
            raise ValueError('Board member changed')
    return b


def record(root, answer):
    if answer.get('actually_viewed') is not True or not str(answer.get('reviewer','')).strip():
        raise ValueError('Actual viewing and a named reviewer are required')
    if not answer.get('boards') or answer.get('kind') not in ('survey','regions','review','registration'):
        raise ValueError('Need viewed boards and a supported reading kind')
    boards = [verify_board(p) for p in answer['boards']]
    members = {(a['video'], a['frame']) for b in boards for a in b['members']}
    answers = answer['answers']
    if answer['kind'] == 'survey':
        if answers.get('same_physical_scene') is not True or not answers.get('required_surfaces'):
            raise ValueError('Split different/moving scenes into separate sessions; identify required contact surfaces')
        if {r['id'] for r in manifest(root)['videos']} - {v for v,f in members}:
            raise ValueError('Survey must cover every video')
    elif answer['kind'] == 'regions':
        for r in answers.get('regions', []) + answers.get('edges', []) + answers.get('junctions',[]):
            if (r['video'], r['frame']) not in members:
                raise ValueError('Region/edge has no viewed source member')
            key = 'polygon' if 'polygon' in r else 'line' if 'line' in r else 'points'
            p = np.asarray(r[key],float)
            if p.ndim != 2 or p.shape[1] != 2 or len(p) < (3 if key=='polygon' else 1 if key=='points' else 2) or not np.isfinite(p).all():
                raise ValueError('Invalid native-pixel polygon/line')
    elif answer['kind'] == 'review':
        if not answers.get('checks') or any(v not in ('pass','revise','uncertain','not_visible') for v in answers['checks'].values()):
            raise ValueError('Review checks need explicit pass/revise/uncertain/not_visible values')
    record = dict(**answer, image_hashes=[b['image_sha256'] for b in boards],
                  board_hashes=[sha(p) for p in answer['boards']],
                  members=[dict(video=v,frame=f) for v,f in sorted(members)])
    key = digest(record)[:20]; record['id'] = key
    path = Path(root)/'readings'/f'{key}.json'
    if not path.exists():
        write(path,record)
    return dict(reading=key, kind=answer['kind'])


def reading(root, key, kind=None):
    r = read(Path(root)/'readings'/f'{identifier(key)}.json')
    if kind and r['kind'] != kind:
        raise ValueError('Wrong reading kind')
    boards = [verify_board(p) for p in r['boards']]
    if [sha(p) for p in r['boards']] != r['board_hashes']:
        raise ValueError('Reading board metadata changed')
    if [b['image_sha256'] for b in boards] != r['image_hashes']:
        raise ValueError('Reading board changed')
    if digest({k:v for k,v in r.items() if k!='id'})[:20] != key:
        raise ValueError('Reading record changed')
    return r


def status(root):
    root = Path(root); stages = []; deliveries=[]
    for p in sorted((root/'runs').glob('*/request.json')):
        row = read(p); r = p.parent/'result.json'
        stages.append(dict(id=p.parent.name, kind=row['request']['kind'], state='complete' if r.exists() else 'failed_or_interrupted'))
        if r.exists() and row['request']['kind']=='export':
            summary=read(r)['summary']; definition=read(summary['definition'])
            coverage=read(definition['coverage'])
            deliveries.append(dict(id=p.parent.name,status=summary['status'],definition=summary['definition'],
                                   missing_frames=len(coverage['missing_frames']),issues=coverage['issues'],updated=r.stat().st_mtime_ns))
    records = [read(p) for p in sorted((root/'readings').glob('*.json'))]
    kinds = {r['kind'] for r in records}; done = {s['kind'] for s in stages if s['state']=='complete'}
    next_action = ('overview' if 'overview' not in done else 'view and record survey' if 'survey' not in kinds
                   else 'view native images and record regions/boundaries' if 'regions' not in kinds
                   else 'fit' if 'fit' not in done else 'render' if 'render' not in done
                   else 'view comparisons and record review' if 'review' not in kinds else 'export (validates coverage)')
    delivery=max(deliveries,key=lambda d:d['updated']) if deliveries else None
    if delivery:
        next_action=('complete: use the exported definition' if delivery['status']=='accepted_sampled_visual_review'
                     else 'draft: inspect coverage.json, resolve uncertain surfaces and missing review frames before a new export')
        delivery.pop('updated')
    return dict(videos=len(manifest(root)['videos']), stages=stages,
                readings=[dict(id=r['id'],kind=r['kind']) for r in records], delivery=delivery,next=next_action)
