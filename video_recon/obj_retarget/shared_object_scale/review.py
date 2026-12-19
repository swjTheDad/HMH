"""Native MCP source-camera renders and hash-bound, human/model authored review."""
from pathlib import Path
import time
import cv2
import numpy as np

from ..workflow.io import read, write
from .geometry import project
from .workflow import check, finish, load_result, operation, stamp


def compose(source, rgba, crop):
    """Same camera/crop/display scale for source, overlay and pure object."""
    if rgba.shape[:2] != source.shape[:2]:
        rgba = cv2.resize(rgba, source.shape[1::-1], interpolation=cv2.INTER_AREA)
    alpha = rgba[:, :, 3:4].astype(float)/255
    overlay = (source*(1-alpha*.7)+rgba[:, :, :3]*alpha*.7).astype('uint8')
    pure = (np.full_like(source, 30)*(1-alpha)+rgba[:, :, :3]*alpha).astype('uint8')
    x0, y0, x1, y1 = crop
    tiles = [im[y0:y1, x0:x1] for im in (source, overlay, pure)]
    if not tiles[0].size:
        raise ValueError('Empty comparison crop')
    factor = min(420/tiles[0].shape[1], 620/tiles[0].shape[0])
    size = (max(1, round(tiles[0].shape[1]*factor)), max(1, round(tiles[0].shape[0]*factor)))
    return np.hstack([cv2.resize(im, size, interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_CUBIC) for im in tiles])


def overviews(boards, out):
    """Four same-scale comparison strips per readable 1320x960 overview."""
    result = []
    for start in range(0, len(boards), 4):
        subset = boards[start:start+4]
        canvas = np.full((480*((len(subset)+1)//2), 1320, 3), 30, 'uint8')
        members = []
        for i, board in enumerate(subset):
            im = cv2.imread(board['path']); factor = min(660/im.shape[1], 480/im.shape[0])
            im = cv2.resize(im, (round(im.shape[1]*factor), round(im.shape[0]*factor)), interpolation=cv2.INTER_AREA)
            x, y = (i%2)*660, (i//2)*480; canvas[y:y+im.shape[0], x:x+im.shape[1]] = im
            members.extend([dict(path=board['path'], sha256=board['sha256']), *board['members']])
        p = out/f'overview_{start//4:03d}.jpg'; cv2.imwrite(str(p), canvas, [cv2.IMWRITE_JPEG_QUALITY, 94])
        result.append(dict(samples=[b['sample'] for b in subset], **stamp(p), members=members))
    return result


def render(result_path, output, sample_ids=None):
    from ..workflow.blender_mcp_render import BlenderMCPRenderer
    result, request, mesh, _ = load_result(result_path)
    out, cached = operation(output, dict(kind='render', result=stamp(result_path), samples=sample_ids))
    if cached:
        return cached
    started = time.monotonic()
    rows = {s['id']: s for s in request['samples']}
    selected = [s for s in result['samples'] if sample_ids is None or s['id'] in sample_ids]
    if not selected or sample_ids and set(sample_ids) != {s['id'] for s in selected}:
        raise ValueError('Unknown render sample id')
    jobs = []
    for i, s in enumerate(selected):
        row = rows[s['id']]
        jobs.append(dict(frame=s['frame'], view=s['id'], pose=np.asarray(s['pose_camera_shared']),
                         K=np.asarray(row['K']), vertices=np.empty((0, 3)), size=row['size'], path=str(out/f'native_{i:04d}.png')))
    # Existing MCP renderer serializes shared Blender mutations and keeps receipts.
    with BlenderMCPRenderer(request['mesh'], result['shared_scale'], rows[selected[0]['id']]['size'],
                            np.empty((0, 3)), np.empty((0, 3), int), output=out/'mcp', mesh_colors=request.get('mesh_colors')) as renderer:
        images = []
        for start in range(0, len(jobs), 8):
            images.extend(renderer.batch(jobs[start:start+8], save_blend=start+8 >= len(jobs)))
    boards = []
    for i, (s, native) in enumerate(zip(selected, images)):
        row = rows[s['id']]; source = cv2.imread(row['source']); rgba = cv2.imread(native['path'], cv2.IMREAD_UNCHANGED)
        uv, _ = project(mesh.vertices, result['shared_scale'], np.asarray(s['pose_shared']), np.asarray(row['K']), np.asarray(row['camera_shared']))
        points = [uv]
        if row.get('mask'):
            y, x = np.where(cv2.imread(row['mask'], 0) > 0); points.append(np.c_[x, y])
        else:
            # Without observed target bounds, retain the entire source to avoid hiding misalignment.
            points.append(np.array([[0, 0], np.asarray(row['size'])-1]))
        pts = np.concatenate(points); lo = np.floor(pts.min(0)-20).astype(int); hi = np.ceil(pts.max(0)+21).astype(int)
        lo = np.clip(lo, 0, np.asarray(row['size'])-1); hi = np.clip(hi, lo+1, row['size'])
        crop = np.r_[lo, hi].tolist(); strip = compose(source, rgba, crop)
        board = np.full((strip.shape[0]+40, strip.shape[1], 3), 30, dtype='uint8'); board[40:] = strip
        cv2.putText(board, f"{s['id']} | source / overlay / mesh | S={result['shared_scale']:.5f}", (8, 26), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1)
        p = out/f'comparison_{i:04d}.jpg'; cv2.imwrite(str(p), board, [cv2.IMWRITE_JPEG_QUALITY, 94])
        boards.append(dict(sample=s['id'], crop_xyxy=crop, **stamp(p), members=[stamp(row['source']), stamp(native['path'])]))
    overview = overviews(boards, out)
    report = dict(schema='shared-scale-render/v1', result=stamp(result_path), boards=boards, overviews=overview,
                  seconds=time.monotonic()-started, actually_viewed=False)
    write(out/'render.json', report)
    template = dict(actually_viewed=False, reviewer='', viewed_boards=[], samples=[dict(id=s['id'],
                    decision='uncertain', checks=dict(extent='uncertain', endpoints='uncertain', proportions='uncertain',
                    alignment='uncertain', anchor='uncertain'), notes='') for s in selected])
    write(out/'review_template.json', template)
    check(request['input_files'])
    return finish(out, render=str(out/'render.json'), boards=len(boards), overviews=len(overview), seconds=report['seconds'], template=str(out/'review_template.json'), next='View overviews, enlarge unclear comparisons, then record review; rendering is not acceptance')


def review(render_path, answer_path, output):
    packet = read(render_path); answer = read(answer_path); check([packet['result']])
    if packet.get('schema') != 'shared-scale-render/v1':
        raise ValueError('Invalid render packet')
    if answer.get('actually_viewed') is not True or not str(answer.get('reviewer', '')).strip():
        raise ValueError('Actual image viewing and reviewer required')
    boards = {str(Path(b['path']).resolve()): b for b in packet['boards']+packet.get('overviews', [])}
    viewed = {str(Path(p).resolve()) for p in answer.get('viewed_boards', [])}
    if not viewed or not viewed <= set(boards):
        raise ValueError('List only actually viewed current comparison boards')
    files = [stamp(render_path), stamp(answer_path), packet['result']]; covered = set()
    for p in viewed:
        b = boards[p]; check([b, *b['members']]); covered.update(b['samples'] if 'samples' in b else [b['sample']])
        files.extend([dict(path=b['path'], sha256=b['sha256']), *b['members']])
    answers = answer.get('samples', [])
    if len({s['id'] for s in answers}) != len(answers) or {s['id'] for s in answers} != covered:
        raise ValueError('One explicit judgment per viewed sample')
    allowed = {'pass', 'revise', 'uncertain', 'not_visible'}
    required = {'extent', 'endpoints', 'proportions', 'alignment', 'anchor'}
    for s in answers:
        checks = s.get('checks', {})
        if s['decision'] not in allowed or not s.get('notes') or set(checks) != required or not set(checks.values()) <= allowed:
            raise ValueError('Complete checks and visible evidence notes required')
        if s['decision'] == 'pass' and any(x != 'pass' for x in checks.values()):
            raise ValueError('Cannot pass an unresolved sample')
    expected = {b['sample'] for b in packet['boards']}
    # Partial render/review cannot accept samples absent from the full validation.
    result = read(packet['result']['path']); all_samples = {s['id'] for s in result['samples']}
    unresolved = [s for s in answers if s['decision'] != 'pass']
    unresolved += [dict(id=s, decision='unreviewed') for s in sorted(all_samples-covered)]
    record = dict(schema='shared-scale-review/v1', result=packet['result'], files=files, reviewer=answer['reviewer'],
                  actually_viewed=True, samples=answers, accepted=not unresolved and covered == expected == all_samples,
                  unresolved=unresolved)
    out, cached = operation(output, dict(kind='review', render=stamp(render_path), answer=stamp(answer_path)))
    if cached:
        return cached
    write(out/'review.json', record)
    return finish(out, review=str(out/'review.json'), accepted=record['accepted'], unresolved=len(unresolved))
