"""Hand evidence in every frame: AnyHand or HaMeR on each source frame's hand.

The clear references give a few strong keys. The source frames are blurred and the hands
small, but there is one in every frame. The reader on each frame's hand box gives weak keys:
the same fields as a key (hands.py), with a confidence of `weight` times how well the wrist
is seen and how big the hand is. A dense key never places a grip. It adds image evidence
between the strong keys: the hand's turn and keypoints while it holds (track.py), and its
fingers, turn and keypoints while it is free (the fit). At the strong keys' frames the two
can be compared (`agreement`), which says how far to trust the dense ones in this video.

The hand box comes from the 2D body keypoints alone: centred past the wrist along the
forearm, sized by the forearm's length in the image. No body fit is needed.

Dense finger angles are uncertain on small or blurred hands. These keys enter only as
the hand's turn and keypoints, weakly, after keys that jump away from their neighbours'
turn (a flipped hand) are dropped (`clean`).
"""
import json
from pathlib import Path

import numpy as np

from .hands import anyhand_key, curls

WRIST, ELBOW = {'left': 9, 'right': 10}, {'left': 7, 'right': 8}
DEFAULTS = dict(model='anyhand', weight=.3, min_score=.3, reach=.45, size=1.1, full_px=120., least=.25, window=5, jump_deg=45.,
                same_hand=.3, same_box=.8)
MODELS = {'anyhand': 'AnyHand-WiLoR', 'hamer': 'HaMeR'}
# weight: a dense key's confidence at best (a clear reference's is about .65); min_score: wrist and elbow keypoint
# scores below this give no box; the box is centred `reach` forearms past the wrist and `size` forearms wide; a hand
# box of full_px frame pixels or more counts fully, smaller ones down to `least`. clean: a key whose turn is more than
# jump_deg from the mean turn of its hand's keys within `window` frames is dropped; so are both keys of a frame whose
# left and right readings are one hand (read_twice): their keypoints cover the same place (each within same_hand of the
# smaller hand from the other's nearest one, whichever joint it is), or their boxes lie on each other (same_box of the
# smaller inside the larger: the wrists were drawn on one place).


def boxes(clip, side, options=None):
    """Per frame: the hand's box in frame pixels (x0, y0, x1, y1) and its weight, or None."""
    o = dict(DEFAULTS, **(options or {}))
    k = clip.frame_size[0] / clip.size[0]                     # observation pixels -> frame pixels
    W, H = clip.frame_size
    out = []
    for f in range(clip.n):
        w, e = clip.keypoints[f, WRIST[side]] * k, clip.keypoints[f, ELBOW[side]] * k
        score = min(clip.keypoint_scores[f, WRIST[side]], clip.keypoint_scores[f, ELBOW[side]])
        forearm = np.linalg.norm(w - e)
        if score < o['min_score'] or forearm < 5:
            out.append(None)
            continue
        centre, half = w + o['reach'] * (w - e), o['size'] * forearm / 2
        box = [max(0., centre[0] - half), max(0., centre[1] - half), min(W - 1., centre[0] + half), min(H - 1., centre[1] + half)]
        if box[2] - box[0] < 8 or box[3] - box[1] < 8:
            out.append(None)
            continue
        size = min(1., max(o['least'], (box[2] - box[0]) / o['full_px']))
        out.append((list(map(int, np.round(box))), float(o['weight'] * score * size)))
    return out


def cached(folder, key, model):
    """FOLDER/dense's readings when they are of the same hand boxes (`key`) by the same model, else None."""
    from ..workflow.io import read
    result = Path(folder) / 'dense' / 'prediction' / 'anyhand_result.json'
    if not (result.is_file() and (Path(folder) / 'dense' / 'items.json').is_file()
            and (Path(folder) / 'dense' / 'items.json').read_text() == key):
        return None
    found = read(result)
    reader = found.get('reader') or next((k for k, v in MODELS.items() if v == found.get('model')), None)
    return [dict(item, reader=model) for item in found['items']] if reader == model else None


def predict(clip, out, runtime=None, options=None, log=print, model='anyhand', reuse=None, shared=None):
    """Read every hand box, cached in OUT/dense; keep the AnyHand file contract for either model. `reuse`: another run's
    folder whose dense readings are taken when they are of the same boxes by the same model (no second inference).
    `shared`: a folder the runs of one video have in common (its session's cache): the readings are made there once,
    under the boxes and the model, and OUT/dense only names them, so no run holds its own two thousand small files
    (nor does the cache of a person-alone fit hash and copy them)."""
    from ..frontend.runtime import load_runtime
    from ..workflow.backend import model_command
    from ..workflow.io import locked, read, write
    if model not in MODELS:
        raise ValueError(f'Unknown dense hand reader {model!r}; choose anyhand or hamer')
    out = Path(out).resolve() / 'dense'
    items = []
    for side in ('left', 'right'):
        for f, entry in enumerate(boxes(clip, side, options)):
            if entry is not None:
                items.append(dict(frame=f, side=side, image=str(Path(clip.frames_dir) / f'{f:06d}.png'), bbox_xyxy=entry[0],
                                  confidence=entry[1], basis='source_frame'))
    key = json.dumps(items, sort_keys=True)
    found = cached(out.parent, key, model)
    if found is not None:
        return found

    def take(folder):                       # OUT/dense names the readings of another folder
        source = Path(folder) / 'dense'
        (out / 'prediction').mkdir(parents=True, exist_ok=True)
        write(out / 'prediction' / 'anyhand_result.json',
              dict(read(source / 'prediction' / 'anyhand_result.json'), reused_from=str(source.resolve())))
        (out / 'items.json').write_text(key)
        return cached(out.parent, key, model)

    if reuse and cached(reuse, key, model) is not None:
        log(f'dense: {MODELS[model]} readings of {reuse} reused')
        return take(reuse)
    import os
    runtime = runtime or os.environ.get('OBJ_RETARGET_WORKFLOW_RUNTIME') or Path(__file__).resolve().parents[2] / 'configs' / 'workflow_runtime.json'

    def infer(folder):                      # the model on every box, into FOLDER/prediction
        dest = folder / 'prediction'
        dest.mkdir(parents=True, exist_ok=True)
        # A failed switch must not leave an old result pointing at partially replaced arrays.
        (dest / 'anyhand_result.json').unlink(missing_ok=True)
        write(dest / 'request.json', dict(config=dict(runtime=str(runtime)), output=str(dest), export_projection=True,
                                          dependencies=dict(generated_hands=dict(items=items))))
        log(f'dense: {MODELS[model]} on {len(items)} source hands')
        model_command(load_runtime(runtime), model, ['-m', f'obj_retarget.workflow.{model}_worker', '--request', str(dest / 'request.json')], dest)
        prediction = read(dest / 'anyhand_result.json')
        prediction['reader'] = model
        prediction['items'] = [dict(item, reader=model) for item in prediction['items']]
        write(dest / 'anyhand_result.json', prediction)
        (folder / 'items.json').write_text(key)

    if shared:
        import hashlib
        weights = load_runtime(runtime).get(model, {}).get('checkpoint')
        stamp = [str(weights), Path(weights).stat().st_size, Path(weights).stat().st_mtime_ns] if weights and Path(weights).is_file() else None
        store = Path(shared).resolve() / 'dense' / hashlib.sha256(json.dumps([key, model, stamp]).encode()).hexdigest()[:32]
        with locked(str(store) + '.lock'):                 # two passes of one video: the second waits and takes it
            if cached(store, key, model) is None:
                infer(store / 'dense')
        return take(store)
    infer(out)
    return cached(out.parent, key, model)


def packed(items):
    """{prediction file: its arrays} of the items whose reader left one pack of all its readings beside them
    (workflow.hamer_worker.PACK): a thousand readings read as one file."""
    from ..workflow.hamer_worker import PACK
    out = {}
    for folder in sorted({str(Path(i['prediction']).parent) for i in items if i.get('prediction')}):
        pack = Path(folder) / PACK
        if not pack.is_file():
            continue
        with np.load(pack, allow_pickle=False) as z:
            names, arrays = [str(n) for n in z['names']], {k: z[k] for k in z.files if k != 'names'}
        for i, name in enumerate(names):
            out[str(Path(folder) / name)] = {k: v[i] for k, v in arrays.items()}
    return out


def dense_keys(clip, items):
    """The worker's items as keys (hands.py fields); the box's frame is the whole source frame."""
    whole = (0., 0., float(clip.frame_size[0]), float(clip.frame_size[1]))
    known = packed(items)
    keys = []
    for item in items:
        key = anyhand_key(item, whole, clip, known.get(str(item['prediction'])))
        key.update(name=f"dense_{key['name']}", image=None, dense=True, reader=item.get('reader', 'anyhand'),
                   box=item.get('bbox_xyxy'))
        keys.append(key)
    return keys


def agreement(dense, keys):
    """At each strong key's frame and hand: the dense key's turn (deg), worst digit curl gap (deg) and keypoint
    distance (observation px) from the strong one."""
    by = {(k['side'], k['frame']): k for k in dense}
    rows = []
    for k in keys:
        d = by.get((k['side'], k['frame']))
        if d is None:
            continue
        turn = float(np.degrees(np.arccos(np.clip((np.trace(d['rotation'].T @ k['rotation']) - 1) / 2, -1, 1))))
        a, b = curls(np.asarray(d['joints'])), curls(np.asarray(k['joints']))
        rows.append(dict(key=k['name'], turn_deg=round(turn, 1), worst_digit_deg=round(max(abs(a[x].sum() - b[x].sum()) for x in a), 1),
                         keypoint_px=round(float(np.median(np.linalg.norm(d['keypoints'] - k['keypoints'], axis=1))), 2),
                         confidence=round(d['confidence'], 3)))
    return rows


def read_twice(dense, same_hand=DEFAULTS['same_hand'], same_box=DEFAULTS['same_box']):
    """Frames whose left and right readings are one hand: the boxes of both hands fell on the hand the camera sees (the
    other hidden behind the body or the object), so the reader saw one hand twice. Their keypoints then cover the same
    place, joint labels aside (a mirrored reading puts its thumb where the other has its little finger): the median
    distance from each keypoint to the other reading's nearest, both ways, is within same_hand of the smaller hand. Or
    their boxes lie on each other (same_box of the smaller inside the larger): the body keypoints drew both wrists on one
    place, and whatever the reader made of it, it is not two hands. Two hands side by side on one handle are neither."""
    by = {}
    for k in dense:
        if k.get('keypoints') is not None:
            by.setdefault(int(k['frame']), {})[k['side']] = k
    twice = []
    for f, sides in sorted(by.items()):
        if len(sides) < 2:
            continue
        a, b = (np.asarray(sides[s]['keypoints'], float) for s in ('left', 'right'))
        size = max(min(np.ptp(a, 0).max(), np.ptp(b, 0).max()), 1.)
        d = np.linalg.norm(a[:, None] - b[None], axis=-1)
        cover = (np.median(d.min(1)) + np.median(d.min(0))) / 2
        boxes = [sides[s].get('box') for s in ('left', 'right')]
        inside = 0.
        if all(x is not None for x in boxes):
            (p, q) = (np.asarray(x, float) for x in boxes)
            overlap = max(0., min(p[2], q[2]) - max(p[0], q[0])) * max(0., min(p[3], q[3]) - max(p[1], q[1]))
            inside = overlap / max(min(np.prod(p[2:] - p[:2]), np.prod(q[2:] - q[:2])), 1.)
        if cover <= same_hand * size or inside >= same_box:
            twice.append(f)
    return twice


def clean(dense, options=None):
    """Drop dense keys that jump away from their neighbours' turn (a flipped or mistaken hand), and both keys of a frame
    where one hand was read as both (read_twice): which hand it is cannot be told from the reading, and the hidden hand
    following it would be pulled onto the other one. The neighbouring frames and the body carry those frames."""
    from scipy.spatial.transform import Rotation
    o = dict(DEFAULTS, **(options or {}))
    twice = set(read_twice(dense, o['same_hand'], o['same_box']))
    dense = [k for k in dense if int(k['frame']) not in twice]
    kept = []
    for side in ('left', 'right'):
        mine = sorted((k for k in dense if k['side'] == side), key=lambda k: k['frame'])
        frames = np.array([k['frame'] for k in mine])
        for k in mine:
            near = [m for m, f in zip(mine, frames) if 0 < abs(f - k['frame']) <= o['window']]
            if len(near) < 2:
                continue
            mean = Rotation.from_matrix(np.stack([m['rotation'] for m in near])).mean()
            if np.degrees((mean.inv() * Rotation.from_matrix(k['rotation'])).magnitude()) <= o['jump_deg']:
                kept.append(k)
    return kept
