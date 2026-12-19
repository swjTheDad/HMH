"""A clip's hand as the sequence solver sees it, from a keys bench (keys.py), and its answer as a HandTrack v1 file.

The readings are the body-only pass's dense hand readings (dense.py: one per frame and hand box, from whichever reader
ran there), or another reader's file in the same format (`readings=`). Which hand a reading is of is decided by continuity, not by a vote (`identity`):
  - a reading whose wrist lies clearly nearer the other arm's wrist (the body-only joints) is the other hand's;
  - a frame whose left and right readings lie on one hand holds one reading: it may continue a chain, never start one;
  - the longest run of readings whose turn on the object agrees frame to frame anchors the hand's chain, which then
    grows both ways; a reading off the chain is 'unlinked' (kept, weaker: often the other hand, not always), one on
    the other hand's place 'ambiguous' (left out).
The scene carries the person's own SMPL-X hand, the object's geometry and pose per frame, the camera, the person masks
and the body-only arm (shoulder, elbow, wrist, and the person's upper-arm and forearm lengths)."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from ..body import ELBOWS, SHOULDERS, WRISTS
from . import solver as S

IDENTITY = dict(same_hand=.5, wrist_share=.5, link_deg=35., anchor=3, reanchor=6)
# same_hand: a left and a right reading this close (median joint gap, share of the smaller hand) are one hand;
# wrist_share: a reading is the other hand's when its wrist is nearer that arm's wrist and this far (hand sizes) from its
# own; link_deg: neighbouring readings of one hand turn less than this on the object; anchor: the shortest run that
# anchors a chain; reanchor: this many unlinked readings agreeing in a row start the chain again (the hand changed).


def other(side):
    return 'left' if side == 'right' else 'right'


def readings_file(bench, path=None):
    """The dense readings' file: PATH, else the body-only pass's (OUT/dense/prediction/anyhand_result.json)."""
    return Path(path) if path else Path(bench.sources['body_only']).parent / 'dense' / 'prediction' / 'anyhand_result.json'


def dense_items(bench, path=None):
    """The dense reader result (items, model name), or ([], None) where none ran."""
    result = readings_file(bench, path)
    if not result.is_file():
        return [], None
    data = json.loads(result.read_text())
    return data['items'], data.get('reader') or data.get('model', 'anyhand')


def readings_of(bench, side, a, b, items=None):
    """One hand's readings over frames a..b: dicts(key (hands.py fields), frame, kp [21,2], size px, turn on the object)."""
    from ..dense import dense_keys
    items = dense_items(bench)[0] if items is None else items
    items = [i for i in items if i['side'] == side and a <= int(i['frame']) <= b]
    clip = SimpleNamespace(K=bench.K, size=bench.size, frame_size=bench.frame_size, n=len(bench.K))
    rows = []
    for k in dense_keys(clip, items):
        f = int(k['frame'])
        kp = np.asarray(k['keypoints'], float)
        rows.append(dict(key=k, frame=f, kp=kp, size=float(np.ptp(kp, 0).max()),
                         turn=Rotation.from_matrix(bench.poses[f][:3, :3].T @ np.asarray(k['rotation']))))
    return sorted(rows, key=lambda r: r['frame'])


def identity(bench, own, others, side, o=IDENTITY):
    """Marks each of own's readings: why = None (this hand's), 'other hand', 'ambiguous' or 'unlinked' (module doc)."""
    oside = other(side)
    by = {r['frame']: r for r in others}
    for r in own:
        f, kp, size = r['frame'], r['kp'], r['size']
        r['why'], r['coincident'] = None, False
        mine = theirs = None
        if bench.arm_joints is not None:
            p = lambda j: (bench.K[f] @ bench.arm_joints[f, j])[:2] / (bench.K[f] @ bench.arm_joints[f, j])[2]
            mine, theirs = np.linalg.norm(kp[0] - p(WRISTS[side])), np.linalg.norm(kp[0] - p(WRISTS[oside]))
            if theirs < .8 * mine and mine > o['wrist_share'] * size:
                r['why'] = 'other hand'
                continue
        q = by.get(f)
        if q is not None and np.median(np.linalg.norm(kp - q['kp'], axis=1)) <= o['same_hand'] * max(min(size, q['size']), 1.):
            r['coincident'] = not (mine is not None and mine < .8 * theirs)
    angle = lambda x, y: float(np.degrees((x['turn'].inv() * y['turn']).magnitude()))
    linked = lambda x, y: angle(x, y) <= o['link_deg']
    cand = [r for r in own if r['why'] is None]
    start, best, i = None, 0, 0                                       # the longest run that agrees with itself
    while i < len(cand):
        j = i
        while (j + 1 < len(cand) and not cand[i]['coincident'] and not cand[j + 1]['coincident']
               and linked(cand[j], cand[j + 1]) and cand[j + 1]['frame'] - cand[j]['frame'] <= 3):
            j += 1
        if j - i + 1 >= o['anchor'] and j - i + 1 > best:
            start, best = i, j - i + 1
        i = j + 1
    if start is None:
        for r in cand:
            r['why'] = 'unlinked'
        return own

    def chain(seq):
        last, pending = seq[0], []
        for r in seq[1:]:
            if linked(last, r):
                last = r
                for x in pending:
                    x['why'] = 'unlinked'
                pending = []
            elif r['coincident']:
                r['why'] = 'ambiguous'
            else:
                pending.append(r)
                if len(pending) >= o['reanchor'] and all(linked(x, y) for x, y in zip(pending, pending[1:])):
                    last, pending = pending[-1], []
        for x in pending:
            x['why'] = 'unlinked'

    chain(cand[start:])
    chain(cand[:start + 1][::-1])
    return own


def scene_for(bench, side, a, b, name='', readings=None):
    """Frames a..b of one hand: (Scene, person masks, count of the readings kept and left out by why); readings: the
    dense readings' file (readings_file)."""
    items, model = dense_items(bench, readings)
    own = identity(bench, readings_of(bench, side, a, b, items), readings_of(bench, other(side), a, b, items), side)
    T = b - a + 1
    readings = [[] for _ in range(T)]
    why = {}
    for r in own:
        why[r['why'] or 'kept'] = why.get(r['why'] or 'kept', 0) + 1
        if r['why'] in (None, 'unlinked'):
            k = r['key']
            readings[r['frame'] - a].append(dict(rows=np.asarray(k['rows'], float), R_cam=np.asarray(k['rotation'], float),
                                                 uv=np.asarray(k['keypoints'], float), model=model or 'dense',
                                                 weak=r['why'] == 'unlinked'))
    hand = bench.body.hands[side]
    if not hasattr(hand, 'rest_faces'):
        S.add_rest_skin(hand, bench.body.rest()[0], bench.body.faces)
    arm = None
    if bench.arm_joints is not None:                  # the body-only arm, and the person's own bone lengths over the clip
        J = bench.arm_joints
        sh, el, wr = (J[:, ids[side]] for ids in (SHOULDERS, ELBOWS, WRISTS))
        arm = dict(wrist=wr[a:b + 1], elbow=el[a:b + 1], shoulder=sh[a:b + 1],
                   upper=float(np.median(np.linalg.norm(el - sh, axis=1))), lower=float(np.median(np.linalg.norm(wr - el, axis=1))))
    from .. import units
    steady = units.steady_of(bench)                    # the clip's camera: at rest (None), or its path
    scene = S.Scene(hand, bench.s, bench.geo, bench.poses[a:b + 1, :3, :4], bench.K[a:b + 1], readings,
                    frames=np.arange(a, b + 1), regions={}, name=name or side, arm=arm,
                    steady=None if steady is None else steady[a:b + 1])
    scene.bench = bench
    if not any(readings) and arm is not None:
        from ..body import ROTVEC_BASE, axis_angle_to_matrix
        import torch
        with np.load(bench.sources['body_only'], allow_pickle=False) as motion:
            if 'rotvec' in motion:
                rv = torch.as_tensor(motion['rotvec'][a:b + 1], dtype=torch.float32, device=scene.device)
                R_cam = bench.body.rotation(axis_angle_to_matrix(rv[:, 0]), rv, WRISTS[side]).cpu().numpy()
                inverse = scene.pose[:, :, :3].transpose(0, 2, 1)
                base = ROTVEC_BASE[side]
                scene.body_hand = dict(R=inverse @ R_cam, p=np.einsum('tij,tj->ti', inverse, arm['wrist'] - scene.pose[:, :, 3]),
                                       rows=rv[:, base:base + 15].cpu().numpy())
                why['body_prior_available'] = T
    masks = [bench.people[f].astype(np.float32) for f in range(a, b + 1)]
    return scene, masks, why


def object_masks(bench, a, b):
    """The object's own visible masks of frames a..b, from the clip's observations (as the person masks are read)."""
    handoff = json.loads((Path(bench.out) / 'handoff.json').read_text())
    with np.load(handoff['observations']['path'], allow_pickle=False) as z:
        return [(m > 0).astype(np.float32) for m in z['masks'][a:b + 1]]


def add_regions(scene, segments):
    """The segments' named regions as surface points and normals (object frame); '*' is the whole surface."""
    for seg in segments:
        for c in seg['contacts']:
            r = c['region']
            if r not in scene.regions and r != '*':
                pts = np.asarray(scene.bench.regions.points_of(r)[0], float)
                scene.regions[r] = (pts, scene.geo.normal(pts))


def all_faces(bench):
    """Every named face of the object (F1, F2, ...), joined: what '*' becomes in a HandTrack file."""
    faces = []
    for k in range(1, 256):
        try:
            bench.regions.points_of(f'F{k}')
        except Exception:
            break
        faces.append(f'F{k}')
    return ','.join(faces)


def contact_contract(scene, solver, spec):
    """The contacts and per-frame activity the HandTrack and its audit consume."""
    contacts, active = [], []
    anywhere = None
    for c in solver.contacts:
        region = c['region']
        if region == '*':                       # the contract names regions: anywhere on the object is every face
            anywhere = anywhere or all_faces(scene.bench) or '*'
            region = anywhere
        contacts.append(dict(id=c['id'], part=c['part'], region=region, mode=c['mode'], source=c['source'],
                             **({'spread': c['spread']} if c.get('spread') else {})))
        active.append(c['active'].cpu().numpy())
    by_part = {}
    for c in solver.contacts:
        by_part.setdefault((c['segment'], c['part']), c)
    for i, (seg, (pa, pb)) in enumerate([(si, rel) for si, s in enumerate(spec.segments) for rel in s.get('oppose', [])]):
        ca, cb = by_part[(seg, pa)], by_part[(seg, pb)]
        contacts.append(dict(id=f'o{i}', relation='oppose', a=ca['id'], b=cb['id']))
        active.append(ca['active'].cpu().numpy() & cb['active'].cpu().numpy())
    anchors = {cid: x.detach().cpu().numpy().tolist() for cid, x in solver.anchors.items()}
    active = np.stack(active, 1) if active else np.zeros((scene.T, 0), bool)
    return contacts, active, anchors


def export(path, scene, solver, spec, record, mesh, object_scale, note=''):
    """HandTrack v1 (npz + json, handtrack.py) from a solved scene."""
    r = solver.result()
    T = scene.T
    ev = solver.ev
    contacts, active, anchors = contact_contract(scene, solver, spec)
    in_span = spec.contact_frames(T)
    free = S.spans_mask(T, [s['span'] for s in spec.segments if s.get('free')])
    valid = ev['has'] | in_span | free
    prior_only = not ev['has'].any()
    position_sigma = np.where(in_span, 5., 20.) if not prior_only else np.full(T, 20.)
    rotation_sigma = np.where(ev['has'], np.minimum(ev['sig_rot'], 8.), 8.)
    rows_sigma = 6.
    if prior_only:
        rotation_sigma[:] = solver.o['rot_floor_deg'] * solver.o['weak_sigma']
        rows_sigma = solver.o['rows_floor_deg'] * solver.o['weak_sigma']
    arrays = dict(frame_ids=np.asarray(scene.frames, np.int64), valid=valid.astype(bool),
                  rotation=r['R'].astype(np.float32), position=r['p'].astype(np.float32), rows=r['rows'].astype(np.float32),
                  contact_active=active.astype(bool),
                  # the solved track's own uncertainty, not the readings': the downstream makes small corrections only
                  sigma_position_mm=position_sigma.astype(np.float32), sigma_rotation_deg=rotation_sigma.astype(np.float32),
                  sigma_rows_deg=np.full((T, 15), rows_sigma, np.float32))
    judged = record.get('feasible', {}).get('assessment') or {}      # the strict check's three tiers (hand_feasibility)
    meta = dict(version='handtrack-v1', side=scene.hand.side, scale_s=float(scene.s), object_mesh=str(mesh),
                object_scale=float(object_scale), solved=bool(judged.get('solved', False)),
                **(dict(verdict=judged['verdict'], coverage=judged.get('coverage', {})) if judged.get('verdict') else {}),
                contacts=contacts, anchors=anchors,
                spec=json.dumps([dict(span=[int(scene.frames[s['span'][0]]), int(scene.frames[s['span'][1]])], line=s.get('line', ''),
                                      note=s.get('note', ''),
                                      motion='free' if s.get('free') else 'hold' if s.get('still')
                                      else next((c['mode'] for c in s['contacts']), 'surface'),
                                      facing=s.get('facing')) for s in spec.segments]),
                solver=dict(name='handseq', notes=note, record=record))
    from ..handtrack import pixel_bindings
    bindings = pixel_bindings(contacts, scene.bench.regions) if contacts else {}
    if bindings:
        meta['pixel_bindings'] = bindings
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path.with_suffix('.npz'), **arrays)
    path.with_suffix('.json').write_text(json.dumps(meta, indent=1, default=float))
    return path.with_suffix('.npz')
