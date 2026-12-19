"""Holds: a hand's grip decided once for each hold, from all of its frames (docs/HUMANFIT.md, Holds).

A hold is a run of frames over which a hand grasps the object without sliding (the semantics). A key outside every such
run (a touch, a slide) is a hold of its own. A hand does not move on the object while it holds it, so every frame of a
hold shows the same grip, seen from wherever the object then is. One generated clear reference therefore does not decide
the grip alone: a generated reference has shown an index finger stretched along a pole where the source frames, read by
three models, showed a fist.

Candidates are the hold's keys (AnyHand on the clear references) and readings borrowed from its other frames (AnyHand
on the source frames: the body-only pass's dense keys). The borrowed ones are the most confident reading, then those
apart from every candidate already taken in turn on the object or in a digit's curl. Each is placed on the object by
the touch-up.

Each candidate is carried with the object through the hold and compared with every frame's reading there:
- `image`: the median distance of its keypoints, in hand sizes, over the frames;
- `explains`: the share of frames where it is within `near` of the reading;
- how it holds: the touch-up's measure (digits through the object, the verdict, grasp, thumb against the fingers).

Candidates are ordered sound first (nothing through the object, no FIX, enough parts on it); of those the image cannot
tell apart, the one that holds best (grasp); then the rest by the image (rank). The first is the default.
One board per hold shows each candidate's digits from the camera and end-on along the object, and the grip carried over
other frames of the hold. An agent chooses another candidate, edits one (keys.edit), borrows a frame's reading by name,
or infers what no frame shows (VIDEO_TASK.md).

    python -B -m obj_retarget.humanfit holds BENCH                       (after keys: candidates, boards, holds.json)
    python -B -m obj_retarget.humanfit hold BENCH HOLD --choose NAME --why TEXT
"""
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from .body import DIGITS

DEFAULTS = dict(borrow=3, turn_deg=25., digit_deg=40., frames=40, near=.25)
# borrow: readings taken from the hold's other frames at most; turn_deg, digit_deg: how far apart from every candidate
# already taken a reading must lie (turn on the object, a digit's summed curl) to be another candidate; frames: the hold's
# frames compared at most (spread over it); near: a frame is explained within this many hand sizes.
ARRAYS = ('rows', 'rotation', 'keypoints', 'joints', 'image_keypoints')


def save_key(key, path):
    Path(path).write_text(json.dumps({k: (np.asarray(v).tolist() if k in ARRAYS else v) for k, v in key.items()}))


def load_key(path):
    return {k: (np.asarray(v, float) if k in ARRAYS else v) for k, v in json.loads(Path(path).read_text()).items()}


def find(states, keys):
    """The holds of the keys' hands. states: per side, a state per frame (semantics); keys: the bench's holding keys.
    Per hand, each run of frames grasping without sliding, with the keys inside; a key outside them is its own hold."""
    from .clip import GRASP, runs
    out = []
    for side, state in states.items():
        grasping = np.isin(state, GRASP) & (state != 'slide')
        mine = sorted((k for k in keys if k['side'] == side), key=lambda k: k['frame'])
        used = set()
        for a, b in runs(grasping):
            inside = [k['name'] for k in mine if a <= k['frame'] <= b]
            out.append(dict(id=f'{side}_{a:06d}_{b:06d}', side=side, frames=[int(a), int(b)], keys=inside))
            used.update(inside)
        out += [dict(id=f"{side}_{int(k['frame']):06d}_{int(k['frame']):06d}", side=side, frames=[int(k['frame'])] * 2,
                     keys=[k['name']]) for k in mine if k['name'] not in used]
    return sorted(out, key=lambda h: (h['frames'][0], h['side']))


def borrowed_readings(bench):
    """The body-only pass's AnyHand readings of the source frames (dense.py), cleaned; none where it has not run."""
    from types import SimpleNamespace
    from .dense import clean, dense_keys
    result = Path(bench.sources['body_only']).parent / 'dense' / 'prediction' / 'anyhand_result.json'
    if not result.is_file():
        return []
    clip = SimpleNamespace(K=bench.K, size=bench.size, frame_size=bench.frame_size, n=len(bench.K))
    return clean(dense_keys(clip, json.loads(result.read_text())['items']))


def on_object(poses, key):
    """A reading's turn on the object (rotation matrix), from its camera turn and the object's pose at its frame."""
    return np.asarray(poses[key['frame']])[:3, :3].T @ np.asarray(key['rotation'])


def apart(poses, a, b, o):
    """Whether two readings differ in turn on the object or in a digit's curl beyond the options."""
    from .hands import curls
    R = on_object(poses, a).T @ on_object(poses, b)
    turn = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    ca, cb = curls(np.asarray(a['joints'])), curls(np.asarray(b['joints']))
    return turn > o['turn_deg'] or max(abs(ca[d].sum() - cb[d].sum()) for d in DIGITS) > o['digit_deg']


def borrow(poses, hold, keys, readings, options=None, bench=None):
    """The readings to borrow for a hold: of the hand's readings on its frames, the most confident, then those apart from
    every candidate taken (the keys and those borrowed), most confident first, up to `borrow`."""
    o = dict(DEFAULTS, **(options or {}))
    a, b = hold['frames']
    pool = sorted((r for r in readings if r['side'] == hold['side'] and a <= r['frame'] <= b), key=lambda r: -r['confidence'])
    if bench is not None:                                                      # only readings of the hand on the object
        pool = [r for r in pool if on_the_object(bench, r)]
    taken, out = list(keys), []
    for r in pool:
        if len(out) >= o['borrow']:
            break
        if not out or all(apart(poses, c, r, o) for c in taken):
            taken.append(r); out.append(r)
    return out


def on_the_object(bench, reading, near=.5, points=2000):
    """Whether a reading lies on the object in its frame's image (its keypoints' median distance from the object's
    projection within `near` hand sizes): a hand holding the object is where the object is. A reading off it is of the
    other hand or of nothing (the body keypoints that place the boxes swap sides when the person turns, and one hand
    is read where the other is for a stretch of frames), and is no evidence of this grip."""
    from scipy.spatial import cKDTree
    g = int(reading['frame'])
    P, K = np.asarray(bench.poses[g]), np.asarray(bench.K[g])
    v = bench.object_vertices[:: max(1, len(bench.object_vertices) // points)]
    uv = (v @ P[:3, :3].T + P[:3, 3]) @ K.T
    uv = uv[uv[:, 2] > 0]
    uv = uv[:, :2] / uv[:, 2:]
    kp = np.asarray(reading['keypoints'])
    size = float(np.ptp(kp, 0).max())
    return len(uv) > 0 and float(np.median(cKDTree(uv).query(kp)[0])) <= near * max(size, 1e-6)


def evidence(bench, readings, side, frames):
    """The readings of this hand on these frames that lie on the object (on_the_object), by frame."""
    return {int(r['frame']): r for r in readings if r['side'] == side and frames[0] <= r['frame'] <= frames[1] and on_the_object(bench, r)}


@torch.no_grad()
def carried(bench, hand, frames, by):
    """A placed hand carried with the object to each frame against the reading there (by: frame -> reading, on the
    object): per frame with one, the median distance of its keypoints from the reading's, in the reading's hand size."""
    from .touchup import OPENPOSE
    j = hand.posed()[1].cpu().numpy()[OPENPOSE]                                   # object frame
    out = {}
    for g in frames:
        r = by.get(int(g))
        if r is None:
            continue
        P, K = np.asarray(bench.poses[g]), np.asarray(bench.K[g])
        uv = (j @ P[:3, :3].T + P[:3, 3]) @ K.T
        uv = uv[:, :2] / uv[:, 2:]
        size = float(np.ptp(np.asarray(r['keypoints']), 0).max())
        out[int(g)] = float(np.median(np.linalg.norm(uv - np.asarray(r['keypoints']), axis=1))) / max(size, 1e-6)
    return out


@torch.no_grad()
def wrist_over(bench, hand, frames):
    """How far (degrees) the wrist bends past its range with the hand carried over these frames, against the forearm of
    the person fitted alone at each (body.WRIST_LIMITS): frame -> degrees, {} without that pass. A grip whose hand no arm
    can hold over the hold makes the fit bend the wrist past its range or pull the elbow off the image."""
    R, out = hand.hand_turn(), {}
    for g in frames:
        f = bench.forearm(hand.key['side'], int(g))
        if f is not None:
            out[int(g)] = float(torch.rad2deg(hand.hand.wrist_bend_excess(R, f).max()))
    return out


def spread(a, b, count):
    """Up to `count` frames spread evenly over [a, b]."""
    return np.unique(np.linspace(a, b, min(count, b - a + 1)).round().astype(int))


def judge(bench, hold, hand, source, by, o):
    """A candidate's row: how it looks over the hold (by: its readings on the object) and how it holds."""
    errors = carried(bench, hand, spread(*hold['frames'], o['frames']), by)
    m = hand.measure()
    e = np.array(list(errors.values()))
    row = dict(name=hand.key['name'], source=source, frame=int(hand.key['frame']),
               image=round(float(np.median(e)), 3) if len(e) else None, explains=round(float((e <= o['near']).mean()), 2) if len(e) else None,
               frames=len(e), verdict=m['verdict']['call'], through=m['through'], grasp=m['grasp'], thumb_vs_fingers=m['thumb_vs_fingers_deg'],
               touching=m['verdict']['touching'], keypoints_px=m['keypoints_px'])
    from .audit import TOLERANCES as T
    past = np.array(list(wrist_over(bench, hand, spread(*hold['frames'], o['frames'])).values()))
    if len(past):
        row['wrist_past_deg'] = round(float(np.median(past)), 1)                 # over the hold, against each frame's forearm
        row['wrist_past_share'] = round(float((past > T['wrist_range_deg']).mean()), 2)
    if hold.get('relation'):
        row['relation'] = related(bench, hand, hold['relation'], spread(*hold['frames'], 12))
    return row


def related(bench, hand, relation, frames):
    """How a hand keeps a hold's relation (relate): each named part's gap to its region (mm; a part 'free' should be off
    the surface) and whether all keep it (within twice the audit's contact_mm); for each part the relation says the
    object hides, the share of the frames where it does hide most of it."""
    from .audit import TOLERANCES as T
    from .carry import hidden, owners
    with torch.no_grad():
        v = hand.posed()[0].cpu().numpy()
    gaps, ok = {}, True
    for part, where in relation['parts'].items():
        members = ('index', 'middle', 'ring', 'pinky') if part == 'fingers' else (part,)
        skin = np.concatenate([v[hand.mano.parts[g].cpu().numpy()] for g in members])
        if where == 'free':
            gap = float(np.abs(bench.geo.distance(skin)).min()) / bench.s * 1000
            ok &= gap > T['contact_mm']
        else:
            from scipy.spatial import cKDTree
            pts = bench.regions.points_of(where)[0]
            gap = float(cKDTree(pts).query(skin)[0].min()) / bench.s * 1000
            ok &= gap <= 2 * T['contact_mm']
        gaps[part] = round(gap, 1)
    shown = {}
    owner = owners(hand)
    for part, by in (relation.get('hidden') or {}).items():
        if by != 'object':
            continue
        members = ('index', 'middle', 'ring', 'pinky') if part == 'fingers' else (part,)
        shares = [np.mean([hidden(bench, v, owner, f)[g] for g in members]) for f in frames]
        shown[part] = round(float(np.mean([x >= .5 for x in shares])), 2)
    return dict(gaps_mm=gaps, ok=bool(ok), hidden_frames=shown)


def rank(rows, margin=.3, step=10.):
    """The candidates in order (indices). Sound first: nothing through the object, no FIX, as many parts on it as a hold
    needs (the audit's min_digits), and where an agent wrote the hold's relation (relate), keeping it. Of the sound ones, those the image cannot tell apart from the best (within `margin`
    hand sizes over the hold: the source frames' readings are about that uncertain) by how they hold (grasp, the
    contacts' Ferrari-Canny quality, in steps of `step`: closer is no difference), then by the image; then the others
    by the image. On one clip's right hold the image ranked a hand
    holding with one edge first (grasp 5) and, 0.25 hand sizes behind it, a fist round the pole's end (grasp 35). Among
    those close ones, a hand an arm can hold over the hold (its wrist within its range against the forearm of the person
    fitted alone, wrist_over: median past it within the audit's wrist_range_deg) comes before one it cannot."""
    from .audit import TOLERANCES as T
    unsound = lambda r: (bool(r['through']) or r['verdict'] == 'fix' or r['touching'] < T['min_digits']
                         or (r.get('relation') is not None and not r['relation']['ok']))      # the agent's relation decides
    image = lambda r: r['image'] if r['image'] is not None else np.inf
    sound = [i for i, r in enumerate(rows) if not unsound(r)]
    best = min((image(rows[i]) for i in sound), default=np.inf)
    reach = lambda r: (r.get('wrist_past_deg') or 0.) > T['wrist_range_deg']       # no arm holds it so over the hold
    close = sorted((i for i in sound if image(rows[i]) <= best + margin),
                   key=lambda i: (reach(rows[i]), -(rows[i]['grasp'] // step), image(rows[i])))
    rest = sorted((i for i in sound if i not in close), key=lambda i: image(rows[i]))
    return close + rest + sorted((i for i in range(len(rows)) if i not in sound), key=lambda i: image(rows[i]))


def prepare(out, device='cuda', options=None, log=print):
    """Every hold of a keys bench (keys.prepare first): candidates placed, compared over the hold, a board each;
    OUT/holds.json. The keys keep their bench state (an agent's edits); borrowed readings are placed automatically and
    kept as bench entries of their own (OUT/<name>/key.json, state.json), editable like keys."""
    from .keys import Bench, read
    o = dict(DEFAULTS, **(options or {}))
    out = Path(out)
    record = read(out / 'keys.json')
    src = record['sources']
    bench = Bench(src['session'], src['object'], src['body_only'], out, src['contacts'], src['skip'], device, record.get('settings'))
    readings = borrowed_readings(bench)
    log(f'holds: {len(readings)} source-frame readings to borrow from')
    found = find(bench.states, list(bench.keys.values()))
    (out / 'holds').mkdir(exist_ok=True)
    before = {h['id']: h for h in (read(out / 'holds.json')['holds'] if (out / 'holds.json').is_file() else [])}
    decided = {i: h for i, h in before.items() if h.get('decision')}
    rows = []
    for hold in found:
        if before.get(hold['id'], {}).get('relation'):            # an agent's relation stays
            hold['relation'] = before[hold['id']]['relation']
        keys = [bench.keys[n] for n in hold['keys']]
        lent = borrow(bench.poses, hold, keys, readings, o, bench)
        hands = []
        for k in keys:
            state = out / k['name'] / 'state.json'
            save_key(k, out / k['name'] / 'key.json')                             # humanfit rebuilds the hand from it
            hand = bench.hand(k['name'])
            if state.is_file():                       # as humanfit takes it: a digit an older touch-up bent past its
                hand.restore(read(state)).fix(hand.past_range(), set(hand.named))       # range comes back into it
            else:
                hand.place().settle()
            hands.append((hand, 'key'))
        for r in lent:                                    # placed once; again they keep their state (an agent's edits)
            folder = out / r['name']; folder.mkdir(exist_ok=True)
            save_key(r, folder / 'key.json')
            if (folder / 'state.json').is_file():
                hand = bench.hand(r['name']).restore(read(folder / 'state.json'))
                hand.fix(hand.past_range(), set(hand.named))
            else:
                hand = bench.hand(r['name']).place().settle()
                hand.save(folder / 'state.json')
            hands.append((hand, 'borrowed'))
        a, b = hold['frames']
        for folder in sorted(p.parent for p in out.glob('*/key.json')):    # an agent's keyframes in the hold (keys.derive)
            key = load_key(folder / 'key.json')
            if key.get('carried_from') and key['side'] == hold['side'] and a <= int(key['frame']) <= b and (folder / 'state.json').is_file():
                hands.append((bench.hand(folder.name).restore(read(folder / 'state.json')), 'keyframe'))
        by = evidence(bench, readings, hold['side'], hold['frames'])
        hold['evidence'] = dict(readings=sum(1 for r in readings if r['side'] == hold['side'] and hold['frames'][0] <= r['frame'] <= hold['frames'][1]),
                                on_object=len(by))
        judged = [(judge(bench, hold, h, s, by, o), h) for h, s in hands]
        judged = [judged[i] for i in rank([r for r, _ in judged])]
        board = board_of(bench, hold, judged, out / 'holds' / f"{hold['id']}.jpg")
        hold.update(candidates=[r for r, _ in judged], choice=judged[0][0]['name'] if judged else None, decision=None, board=str(board))
        kept = decided.get(hold['id'])
        if kept and all((out / n / 'state.json').is_file() for n in [kept['choice']] + [p['name'] for p in kept.get('phases') or []]):
            hold.update(choice=kept['choice'], decision=kept['decision'], phases=kept.get('phases'))   # an agent's decision stays
        log(f"hold {hold['id']}: " + '; '.join(f"{r['name']} image {r['image']} {r['verdict']} grasp {r['grasp']}" for r, _ in judged))
        rows.append(hold)
    write_holds(out, rows)
    return rows


def write_holds(out, rows):
    (Path(out) / 'holds.json').write_text(json.dumps(dict(holds=rows), indent=1))


def choose(out, hold_id, name, why, phases=None):
    """An agent's choice for a hold: one of its candidates, or any bench entry by name (a key, a reading borrowed from
    another frame or hold, a keyframe); with the reason. phases: [(name, first, last), ...] in order, for a hold whose
    hand turns or shifts on the object while its contact stays (docs/HUMANFIT.md, Phases): each entry holds over its
    frames, the hand carried from one to the next between them."""
    path = Path(out) / 'holds.json'
    rows = json.loads(path.read_text())['holds']
    hold = next((h for h in rows if h['id'] == hold_id), None)
    if hold is None:
        raise ValueError(f"{hold_id}: no such hold ({', '.join(h['id'] for h in rows)})")
    a, b = hold['frames']
    phases = [dict(name=n, frames=[int(x), int(y)]) for n, x, y in (phases or [])]
    for p in phases:
        if not a <= p['frames'][0] <= p['frames'][1] <= b:
            raise ValueError(f"phase {p['name']} {p['frames']}: outside the hold's frames {a}-{b}")
    if any(p['frames'][0] <= q['frames'][1] for q, p in zip(phases, phases[1:])):
        raise ValueError('phases: in order and apart (frames between them carry the hand from one to the next)')
    for n in [name] + [p['name'] for p in phases]:
        if not (Path(out) / n / 'state.json').is_file():
            raise ValueError(f'{n}: no bench entry (state.json); a borrowed reading or a keyframe needs one first')
    # a choice is made on the hold's board: an entry edited after it was drawn has numbers and pictures the board does
    # not show (an agent once chose by a board that still showed a hand it had already turned palm-in)
    board = Path(hold.get('board') or '')
    named = {c['name'] for c in hold.get('candidates') or []} | {name} | {p['name'] for p in phases}
    stale = sorted(n for n in named if board.is_file() and (Path(out) / n / 'state.json').is_file()
                   and (Path(out) / n / 'state.json').stat().st_mtime > board.stat().st_mtime)
    if stale:
        raise ValueError(f"{', '.join(stale)}: edited after the hold's board was drawn; run `humanfit holds BENCH` to "
                         'redraw the candidates with their current hands, look again, then choose')
    hold.update(choice=phases[0]['name'] if phases else name, phases=phases or None,
                decision=dict(op='choose', candidate=name, phases=phases or None, why=why))
    write_holds(out, rows)
    return hold


def relate(out, hold_id, relation, device='cuda'):
    """An agent's relation for a hold (docs/HUMANFIT.md, Relations): where each part holds in the object's own names
    (regions.py), which parts the object or something else hides, on what evidence. Checked against the object's
    regions; kept in holds.json; candidates are then judged against it (related) and a hand can be solved to it
    (KeyHand.relate)."""
    from .keys import open_bench
    path = Path(out) / 'holds.json'
    rows = json.loads(path.read_text())['holds']
    hold = next((h for h in rows if h['id'] == hold_id), None)
    if hold is None:
        raise ValueError(f"{hold_id}: no such hold ({', '.join(h['id'] for h in rows)})")
    parts = relation.get('parts') or {}
    known = {'thumb', 'index', 'middle', 'ring', 'pinky', 'fingers', 'palm'}
    if not parts or set(parts) - known:
        raise ValueError(f'relation parts: {sorted(known)} (got {sorted(parts)})')
    _, bench = open_bench(out, device)
    for part, where in parts.items():
        if where != 'free':
            bench.regions.mask(where)                                 # raises with the names that exist
    for part, by in (relation.get('hidden') or {}).items():
        if by not in ('object', 'other hand', 'body', 'blur', 'frame'):
            raise ValueError(f"hidden {part}: by object, other hand, body, blur or frame (got {by})")
    if relation.get('basis') not in ('seen', 'propagated', 'inferred'):
        raise ValueError("relation basis: seen (on these frames), propagated (seen on others, carried), inferred (common sense)")
    hold['relation'] = dict(relation)
    write_holds(out, rows)
    return hold


def board_of(bench, hold, judged, path):
    """One board per hold: per candidate, its numbers, its digits from the camera and end-on along the object, and the
    grip carried over other frames of the hold."""
    from .keys import PANEL, label
    rows = []
    for i, (row, hand) in enumerate(judged):
        text = np.full((PANEL, PANEL, 3), 250, np.uint8)
        lines = [f"{i}: {row['name']}", f"  {row['source']}, frame {row['frame']}{'  (default)' if i == 0 else ''}",
                 f"image over the hold: {row['image']} hand sizes", f"  explains {row['explains']} of {row['frames']} frames",
                 f"{row['verdict'].upper()}{'  through: ' + ','.join(row['through']) if row['through'] else ''}",
                 f"grasp {row['grasp']:.0f}  thumb-fingers {row['thumb_vs_fingers']}", f"touching {row['touching']}  kp {row['keypoints_px']} px"]
        if row.get('wrist_past_deg') is not None:
            lines += [f"wrist past its range: {row['wrist_past_deg']} deg (median), {100 * row['wrist_past_share']:.0f}% of the hold"]
        if row.get('relation'):
            rel = row['relation']
            lines += [f"relation {'KEPT' if rel['ok'] else 'BROKEN'}: " + ' '.join(f'{g} {x:.0f}mm' for g, x in rel['gaps_mm'].items())]
            if rel['hidden_frames']:
                lines += ['hidden by the object in ' + ' '.join(f'{g} {100 * x:.0f}%' for g, x in rel['hidden_frames'].items()) + ' of frames']
        for n, line in enumerate(lines):
            cv2.putText(text, line, (8, 26 + 24 * n), cv2.FONT_HERSHEY_SIMPLEX, .45, (30, 30, 30), 1, cv2.LINE_AA)
        shot = bench.scene(hand)['shot']
        panels = [label(text, f"hold {hold['id']}"), shot('camera', 'digits', 'digits: T red I orange M yellow R blue P violet'),
                  shot('end', 'digits', 'end-on, camera side down')] + bench.through_grasp(hand, count=4)
        row_image = np.concatenate(panels, 1)
        rows.append(row_image)
    if not rows:
        return None
    width = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 4), (0, width - r.shape[1]), (0, 0)), constant_values=255) for r in rows]
    cv2.imwrite(str(path), np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return path
