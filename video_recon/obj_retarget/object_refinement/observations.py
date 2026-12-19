"""Surface observations: where the registered features (identity.py) show in each frame, found in the image alone.

A check that asks each candidate pose where to look lets a wrong pose excuse itself: a pose that puts a label under
the person's arm calls it hidden while the label shows elsewhere, and a correlation search around a wrong pose matches
a dull patch far from the real label. So the features are found in the source frames (original
pixels) without any pose. Candidates are found as the feature was at its registration (patches standing apart from the
object's colour by its delta_e, strokes joined by its close; a looser colour rule takes dark creases and handwriting
for a drawn logo), and scored by their look (the feature's registered patch warped onto them and correlated, and their
colour; a patch whose print does not correlate with the registered one by `correlation` is not it, whatever its
colour). From the registration frame the feature is followed forward and back: each frame takes the best-looking
candidate within a gate of where it was, moved by the Lucas-Kanade flow of its neighbourhood, of an area within `size`
times its last and no longer than `grow` times its registered extent (it may come nearer, turning only shrinks it:
strokes joined to the shading of an edge make a tall box of a small logo); lost, it is taken up again only by a
clearly best and unique candidate near where its flow took it, within `reacquire_gap` frames of where it was last seen.
Later, a print that looks the same may be its twin on an alike face (a box can carry the same logo on two opposite
faces): it is not this feature until registered as another one at a frame where a registered feature agrees.
A frame says present (where, how well it looks), not_detected (nothing that looks like it near where it was) or
not_assessable (the person over where it was, the object off the image or too blurred to tell, or long after it was
lost a look-alike shows), with the reason. Not finding a feature says nothing about which way
it faces: only a pose predicts that it should show, and that comparison belongs to the audit, not to these records.
ROOT/surface_observations.json, board beside the identity.
"""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

OBSERVE = dict(min_area=12, size=3., grow=1.5, correlation=.4, gate=1.5, score=.5, reacquire=.7, unique=.8, reacquire_gap=8,
               blur=.3, person=.5, erode=1, person_pad=6, alternatives=3, match=.6, search=.6, scales=(.9, 1., 1.1))
# match, search, scales: the registered patch drawn in the shape the feature last had, moved by the flow, is also searched
# for within `search` of its size at these scales; a normalised correlation of `match` makes it a candidate. A small or
# faint print (a label on an end, a small tag) that no colour patch parts from the board is found this way.
# erode: the object's mask is eroded this little and the person not widened for candidates (print sits by the hands
# and at the object's edge as it turns away); person_pad widens the person only
# to call a lost feature's place covered.
CONSISTENT = dict(error=.75, facing=.2, shown=.5, area=.5, person=.5)
# A trajectory contradicts a present observation where it puts the feature's centre more than `error` of its observed
# size from where it shows ("elsewhere") or turns its face from the camera below the cosine `facing` ("away"); a
# not-detected one where its face turns toward the camera (cosine over `shown`) at least `area` of the feature's typical
# observed size, its centre on the object's mask with no more than `person` of the person over it ("unseen"). Not
# detected is weaker: the tracker lost it, or something small covers it; it ranks candidates, it does not move poses.


def look(gray, corners, shown, feature):
    """How much a candidate (its min-area rectangle's corners, the mean colour of its print pixels) looks like the
    feature: (score, correlation, colour similarity). The feature's patch is warped onto the candidate four ways round
    (its print may turn in the image)."""
    colour = float(np.exp(-np.linalg.norm(shown - feature['lab']) / 20.))
    ref = cv2.cvtColor(feature['patch_image'], cv2.COLOR_BGR2GRAY).astype(float)
    best = -1.
    for shift in range(4):
        H = cv2.getPerspectiveTransform(np.roll(corners, shift, 0).astype(np.float32), feature['patch_corners'])
        seen = cv2.warpPerspective(gray, H, (ref.shape[1], ref.shape[0]), flags=cv2.INTER_LINEAR)
        valid = cv2.warpPerspective(np.ones_like(gray), H, (ref.shape[1], ref.shape[0]), flags=cv2.INTER_NEAREST) > 0
        a, b = seen[valid].astype(float), ref[valid]
        if a.size > 20 and a.std() > 1e-6 and b.std() > 1e-6:
            best = max(best, float(np.mean((a - a.mean()) * (b - b.mean())) / (a.std() * b.std())))
    return .5 * max(best, 0.) + .5 * colour, best, colour


def match(gray, quad, feature, o):
    """The registered patch drawn in a quad's shape, searched for around it (`search` of its size, at `scales`): the best
    place as a candidate {centre, corners, area, score, correlation, colour} or None."""
    side = float(np.ptp(quad, 0).max()); pad = int(o['search'] * side) + 2
    x0, y0 = np.floor(quad.min(0) - .25 * side).astype(int); x1, y1 = np.ceil(quad.max(0) + .25 * side).astype(int)
    if x1 - x0 < 6 or y1 - y0 < 6:
        return None
    H = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.]]) @ cv2.getPerspectiveTransform(feature['patch_corners'], quad.astype(np.float32))
    template = cv2.warpPerspective(feature['patch_gray'], H, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR)
    valid = cv2.warpPerspective(np.ones(feature['patch_gray'].shape, np.uint8), H, (x1 - x0, y1 - y0), flags=cv2.INTER_NEAREST)
    centre = np.array([(x0 + x1) / 2, (y0 + y1) / 2]); best = None
    for s in o['scales']:
        t = cv2.resize(template, None, fx=s, fy=s); m = cv2.resize(valid, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
        th, tw = t.shape                                  # the search window, cut to the image (print near its edge)
        rx0, ry0 = max(int(centre[0] - tw / 2 - pad), 0), max(int(centre[1] - th / 2 - pad), 0)
        rx1, ry1 = min(int(centre[0] + tw / 2 + pad) + 1, gray.shape[1]), min(int(centre[1] + th / 2 + pad) + 1, gray.shape[0])
        if rx1 - rx0 < tw or ry1 - ry0 < th or m.sum() < 20:
            continue
        r = np.nan_to_num(cv2.matchTemplate(gray[ry0:ry1, rx0:rx1].astype(np.float32), t, cv2.TM_CCOEFF_NORMED, mask=m),
                          nan=-1., posinf=-1., neginf=-1.)
        y, x = np.unravel_index(int(np.argmax(r)), r.shape)
        if best is None or r[y, x] > best[0]:
            moved = np.array([rx0 + x + tw / 2, ry0 + y + th / 2]) - centre
            best = (float(r[y, x]), ((quad - centre) * s + centre + moved).astype(np.float32))
    if best is None:
        return None
    return dict(centre=best[1].mean(0), corners=best[1], area=int(cv2.contourArea(best[1])), score=best[0], correlation=best[0],
                colour=1., origin='matched')


def candidates(gray, lab, region, feature, o):
    """Patches of the object standing apart from its colour as the feature did when registered (its delta_e, strokes up
    to its close_px apart joined), scored by look: [{centre, corners, area, score, correlation, colour}]."""
    from .identity import joined, print_pixels
    if region.sum() < o['min_area']:
        return []
    shown = print_pixels(lab, region, feature['delta_e'])
    n, label, stats, centres = cv2.connectedComponentsWithStats(joined(shown, feature.get('close_px', 0), region).astype(np.uint8))
    out = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < o['min_area']:
            continue
        points = np.stack(np.nonzero(label == i)[::-1], 1).astype(np.float32)
        corners = cv2.boxPoints(cv2.minAreaRect(points))
        score, correlation, colour = look(gray, corners, lab[(label == i) & shown].mean(0), feature)
        out.append(dict(centre=centres[i], corners=corners, area=int(stats[i, cv2.CC_STAT_AREA]), score=score,
                        correlation=correlation, colour=colour))
    return out


def flow(previous, current, centre, size):
    """The median Lucas-Kanade motion of the corners near a point from one frame to the next (the point if none)."""
    window = np.zeros(previous.shape, np.uint8)
    r = int(max(2 * size, 24)); x, y = np.round(centre).astype(int)
    window[max(y - r, 0):y + r, max(x - r, 0):x + r] = 255
    points = cv2.goodFeaturesToTrack(previous, 30, .01, 3, mask=window)
    if points is None:
        return np.zeros(2)
    ahead, status, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None, winSize=(21, 21), maxLevel=3)
    ok = status[:, 0] > 0
    return np.median((ahead - points)[ok, 0], 0) if ok.any() else np.zeros(2)


def follow(feature, images, regions, objects, people, sharp, start, o):
    """The feature followed from its registration frame through the frames: a record per frame (module docstring).
    regions: the object's pixels clear of the person; objects: whether the object shows at all."""
    n = len(images)
    grays = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in images]
    labs = {}
    lab_of = lambda f: labs.setdefault(f, cv2.cvtColor(images[f], cv2.COLOR_BGR2LAB).astype(float))
    corners0 = np.asarray(feature['registration']['corners'], np.float32)
    records = {start: dict(frame=start, state='present', centre=corners0.mean(0).tolist(), corners=corners0.tolist(), score=1.,
                           origin='registration', reason='')}
    median_sharp = float(np.median([s for s in sharp if s > 0])) if any(s > 0 for s in sharp) else 0.
    registered, extent = cv2.contourArea(corners0), max(cv2.minAreaRect(corners0)[1])
    within = lambda c, area: area / o['size'] <= c['area'] <= area * o['size'] and max(cv2.minAreaRect(c['corners'])[1]) <= o['grow'] * extent
    for step in (1, -1):
        centre, size, f = corners0.mean(0), float(np.sqrt(registered)), start + step
        last, area, quad = start, registered, corners0.copy()
        while 0 <= f < n:
            moved = flow(grays[f - step], grays[f], centre, size)
            centre = centre + moved; quad = quad + moved
            found = [c for c in candidates(grays[f], lab_of(f), regions[f], feature, o)
                     if within(c, registered) and c['correlation'] >= o['correlation']]
            recent = abs(f - last) <= o['reacquire_gap']         # long lost, a look-alike may be a twin elsewhere
            matched = match(grays[f], quad, feature, o) if recent else None
            if matched is not None and matched['correlation'] >= o['match'] and within(matched, registered):
                found.append(matched)
            gated = [c for c in found if recent and within(c, area) and c['score'] >= o['score']
                     and np.linalg.norm(c['centre'] - centre) <= o['gate'] * max(size, 8.)]
            alternatives = [dict(centre=np.round(c['centre'], 1).tolist(), score=round(c['score'], 3))
                            for c in sorted(found, key=lambda c: -c['score'])[:o['alternatives']]]
            pick, origin = (max(gated, key=lambda c: c['score']), 'tracked') if gated else (None, '')
            near = [c for c in found if np.linalg.norm(c['centre'] - centre) <= 2 * o['gate'] * max(size, 8.)]
            if pick is None and near and recent:                # lost a few frames: not taken up far from its flow
                ranked = sorted(near, key=lambda c: -c['score'])
                if ranked[0]['score'] >= o['reacquire'] and (len(ranked) == 1 or ranked[1]['score'] < o['unique'] * ranked[0]['score']):
                    pick, origin = ranked[0], 'reacquired'
            if pick is not None:
                centre, size, last, area = pick['centre'], float(np.sqrt(max(pick['area'], 1))), f, pick['area']
                quad, origin = np.asarray(pick['corners'], np.float32), pick.get('origin', origin)
                records[f] = dict(frame=f, state='present', centre=np.round(centre, 1).tolist(), corners=np.round(pick['corners'], 1).tolist(),
                                  score=round(pick['score'], 3), origin=origin, reason='', alternatives=alternatives)
            else:
                x, y = np.round(centre).astype(int)
                r = int(max(size, 6))
                under = people[f][max(y - r, 0):y + r, max(x - r, 0):x + r]
                if not objects[f]:
                    state, reason = 'not_assessable', 'the object is not in the image'
                elif under.size and under.mean() > o['person']:
                    state, reason = 'not_assessable', 'the person is over where it was'
                elif median_sharp and sharp[f] < o['blur'] * median_sharp:
                    state, reason = 'not_assessable', 'the object is too blurred to tell'
                elif not recent and found and max(c['score'] for c in found) >= o['reacquire']:
                    state, reason = 'not_assessable', 'long lost; a look-alike shows, perhaps a twin on an alike face'
                else:
                    state, reason = 'not_detected', ('nothing that looks like it near where it was' if found else
                                                     'no patch of its colour on the object')
                records[f] = dict(frame=f, state=state, centre=None, corners=None, score=None, origin='', reason=reason,
                                  last_seen_near=np.round(centre, 1).tolist(), alternatives=alternatives)
            f += step
    return [records[f] for f in range(n)]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def observe(root, request=None):
    """{"features": [names] (default all), "options"} -> ROOT/surface_observations.json: per feature and frame its
    record, and a board per feature (ROOT/surface_identity/observed_NAME.jpg)."""
    from .identity import PROPOSE, features, object_region, path, source_frames
    from .session import inputs
    from ..workflow.io import write
    r = dict(request or {}); o = dict(OBSERVE, **(r.get('options') or {}))
    root = Path(root).resolve(); _, p = inputs(root)
    registered = features(root, 1.)
    marks = [m for m in registered if not r.get('features') or m['name'] in r['features']]
    if r.get('features') and not marks:
        raise ValueError('No registered feature by those names: identity propose, then register one')
    if not registered:                             # the last feature removed: no marks, bound to this identity
        with np.load(p['observations'], allow_pickle=False) as raw:
            n, width = len(raw['K']), raw['masks'].shape[2]
        video = cv2.VideoCapture(p['video']); k = video.get(cv2.CAP_PROP_FRAME_WIDTH) / width; video.release()
        out = dict(schema='object-surface-observations/v1', image_space='source pixels', source_scale=k, frames=n,
                   features={}, inputs=dict(video=dict(path=p['video'], sha256=digest(p['video'])),
                                            observations=dict(path=p['observations']),
                                            identity=dict(path=str(path(root)), sha256=digest(path(root)))), options=o)
        write(root / 'surface_observations.json', out)
        return dict(observations=str(root / 'surface_observations.json'), states={}, boards=[],
                    note='no registered feature: the solves take no marks')
    images, k = source_frames(root)
    for m in marks:                                # found as at its registration (strokes joined in source pixels)
        m['delta_e'] = m['appearance'].get('delta_e', PROPOSE['delta_e'])
        m['close_px'] = int(round(m['appearance'].get('close', 0) * k))
        m['patch_gray'] = cv2.cvtColor(m['patch_image'], cv2.COLOR_BGR2GRAY).astype(np.float32)
    with np.load(p['observations'], allow_pickle=False) as raw:
        obs = {key: raw[key] for key in ('masks', 'people')}
    n = len(images); images = [images[f] for f in range(n)]
    regions = [object_region(obs['masks'][f], obs['people'][f], k, o['erode'], 0) for f in range(n)]
    objects = [bool(obs['masks'][f].any()) for f in range(n)]
    people = [cv2.resize(cv2.dilate((obs['people'][f] > 0).astype(np.uint8), np.ones((2 * o['person_pad'] + 1,) * 2, np.uint8)),
                         None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST) > 0 for f in range(n)]
    sharp = [float(cv2.Laplacian(cv2.cvtColor(images[f], cv2.COLOR_BGR2GRAY), cv2.CV_64F)[regions[f]].var()) if regions[f].any() else 0.
             for f in range(n)]
    out = json.loads((root / 'surface_observations.json').read_text()) if (root / 'surface_observations.json').is_file() else {}
    out.update(schema='object-surface-observations/v1', image_space='source pixels', source_scale=k, frames=n,
               inputs=dict(video=dict(path=p['video'], sha256=digest(p['video'])), observations=dict(path=p['observations']),
                           identity=dict(path=str(path(root)), sha256=digest(path(root)))), options=o)
    out.setdefault('features', {})
    for name in [n for n in out['features'] if n not in {m['name'] for m in registered}]:
        del out['features'][name]                  # removed features leave nothing behind
    boards = []
    for m in marks:
        records = follow(m, images, regions, objects, people, sharp, int(m['registration']['frame']), o)
        out['features'][m['name']] = records
        boards.append(board(root / 'surface_identity' / f"observed_{m['name']}.jpg", images, regions, records, m['name']))
    write(root / 'surface_observations.json', out)
    states = {name: {s: sum(x['state'] == s for x in recs) for s in ('present', 'not_detected', 'not_assessable')}
              for name, recs in out['features'].items()}
    return dict(observations=str(root / 'surface_observations.json'), states=states, boards=boards)


def board(path, images, regions, records, name, every=2, per_row=10):
    """Every `every`-th frame's object crop with the feature where it was found (green), else its state (red)."""
    present = [x['frame'] for x in records if x['state'] == 'present']
    lo, hi = max(min(present) - 12, 0), min(max(present) + 24, len(records) - 1)
    cells = []
    for f in range(lo, hi + 1, every):
        ys, xs = np.nonzero(regions[f]) if regions[f].any() else (np.array([0, images[f].shape[0] - 1]), np.array([0, images[f].shape[1] - 1]))
        x0, y0, x1, y1 = max(xs.min() - 40, 0), max(ys.min() - 30, 0), xs.max() + 40, ys.max() + 30
        image = images[f].copy(); x = records[f]
        if x['state'] == 'present':
            cv2.polylines(image, [np.asarray(x['corners']).round().astype(np.int32)], True, (0, 220, 0), 2, cv2.LINE_AA)
        crop = image[y0:y1, x0:x1]
        crop = cv2.resize(crop, (int(200 * crop.shape[1] / crop.shape[0]), 200))
        crop = cv2.copyMakeBorder(crop, 22, 0, 0, max(0, 110 - crop.shape[1]), cv2.BORDER_CONSTANT, value=(30, 30, 30))
        text = f"f{f} {x['score']:.2f}" if x['state'] == 'present' else f"f{f} {x['state'].replace('not_', 'no ')}"
        cv2.putText(crop, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, .42, (255, 255, 255) if x['state'] == 'present' else (80, 80, 255), 1, cv2.LINE_AA)
        cells.append(crop)
    h = max(c.shape[0] for c in cells); w = max(c.shape[1] for c in cells)
    cells = [cv2.copyMakeBorder(c, 0, h - c.shape[0], 0, w - c.shape[1], cv2.BORDER_CONSTANT, value=(245, 245, 245)) for c in cells]
    rows = [np.concatenate(cells[i:i + per_row] + [np.full_like(cells[0], 245)] * (per_row - len(cells[i:i + per_row])), 1)
            for i in range(0, len(cells), per_row)]
    head = np.full((28, rows[0].shape[1], 3), 30, np.uint8)
    cv2.putText(head, f'{name}: found in the image alone (green), else why not', (6, 19), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), np.concatenate([head] + rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return str(path)


def predicted(feature, pose, K):
    """Where a pose puts a feature: its quad (pixels), centre, and whether its face turns toward the camera."""
    cam = feature['points'] @ pose[:3, :3].T + pose[:3, 3]
    quad = (cam @ K.T)[:, :2] / (cam @ K.T)[:, 2:]
    return quad, quad.mean(0), bool((pose[:3, :3] @ feature['normal']) @ (-cam.mean(0)) > 0)


def evidence(root):
    """(surface_observations record, {observations, identity: sha256}) or (None, None): what a solve binds to."""
    from .identity import path as identity_path
    path = Path(root) / 'surface_observations.json'
    from .point_tracks import binding
    tracks = binding(root)
    extra = {'point_tracks': tracks['sha256']} if tracks else {}
    if not path.is_file():
        return None, extra or None
    record = json.loads(path.read_text()); identity = digest(identity_path(root))
    if record['inputs']['identity']['sha256'] != identity:
        raise ValueError('The surface identity changed after the observations: observe again')
    return record, dict(observations=digest(path), identity=identity, **extra)


def marks(root, scale, K, cameras):
    """The session's present feature observations as the solver's marks (solver.mark_residual), or None: per observation
    its frame, the feature's centre (object frame, scene units) and face normal, where it shows and its size (observation
    pixels: source pixels over the source scale), its look as the weight."""
    from .identity import features
    from .point_tracks import rows as tracked_rows
    record, _ = evidence(root)
    accumulated = []
    if record is not None:
        k = record['source_scale']
        for m in features(root, scale):
            for x in record['features'].get(m['name'], []):
                if x['state'] == 'present':
                    size = np.sqrt(max(cv2.contourArea(np.asarray(x['corners'], np.float32)), 1.)) / k
                    accumulated.append((x['frame'],m['points'].mean(0),m['normal'],np.asarray(x['centre'],float)/k,size,x['score'],m['name']))
    point = tracked_rows(root,scale)
    if accumulated:
        labels = ('frame','local','normal','pixels','size','weight','name')
        marks_found = {k:np.asarray(v) for k,v in zip(labels,zip(*accumulated))}
        if point is not None:
            marks_found = {k:np.concatenate([v,point[k]]) for k,v in marks_found.items()}
    elif point is not None:
        marks_found = point
    else:
        return None
    return dict(marks_found,K=np.asarray(K,float),world_to_camera=np.linalg.inv(cameras))


def consistency(root, poses, scale, K, masks, people):
    """Where a trajectory (camera poses) contradicts the surface observations (CONSISTENT), per feature:
    {name: {elsewhere, away, unseen: [frames], present, not_detected, error (median, in observed sizes)}}; {} without
    observations. masks, people: the observation-resolution object and person masks."""
    from .identity import features
    record, _ = evidence(root)
    if record is None:
        return {}
    k = record['source_scale']; o = CONSISTENT; out = {}
    for m in features(root, scale):
        rows = record['features'].get(m['name'], [])
        shown = [x for x in rows if x['state'] == 'present']
        typical = float(np.median([cv2.contourArea(np.asarray(x['corners'], np.float32)) for x in shown])) / k**2 if shown else 0.
        found = dict(elsewhere=[], away=[], unseen=[], error=[])
        for x in rows:
            f = x['frame']
            if x['state'] == 'not_assessable':
                continue
            quad, centre, _ = predicted(m, poses[f], K[f])
            cam = m['points'].mean(0) @ poses[f][:3, :3].T + poses[f][:3, 3]
            cosine = float(-(poses[f][:3, :3] @ m['normal']) @ cam / np.linalg.norm(cam))
            if x['state'] == 'present':
                size = np.sqrt(max(cv2.contourArea(np.asarray(x['corners'], np.float32)), 1.)) / k
                error = float(np.linalg.norm(centre - np.asarray(x['centre']) / k)) / size
                found['error'].append(error)
                if cosine < o['facing']:
                    found['away'].append(f)
                elif error > o['error']:
                    found['elsewhere'].append(f)
            elif cosine > o['shown'] and typical:
                x0, y0 = np.round(centre).astype(int)
                h, w = masks[f].shape
                if (0 <= x0 < w and 0 <= y0 < h and masks[f][y0, x0] > 0
                        and cv2.contourArea(quad.astype(np.float32)) >= o['area'] * typical):
                    r = max(int(np.sqrt(typical) / 2), 1)
                    if (people[f][max(y0 - r, 0):y0 + r + 1, max(x0 - r, 0):x0 + r + 1] > 0).mean() <= o['person']:
                        found['unseen'].append(f)
        out[m['name']] = dict(elsewhere=found['elsewhere'], away=found['away'], unseen=found['unseen'], present=len(shown),
                              not_detected=sum(x['state'] == 'not_detected' for x in rows),
                              error=round(float(np.median(found['error'])), 3) if found['error'] else None)
    return out


def agrees(root, run, name, frame, tolerance=.75):
    """Whether a feature is seen at a frame where a run's pose puts it: found there (observe first), its face toward
    the camera at that pose, and its centre within `tolerance` of its size from where the pose projects it."""
    from .identity import features
    obs_path = Path(root) / 'surface_observations.json'
    if not obs_path.is_file():
        return False
    record = json.loads(obs_path.read_text())['features'].get(name, [None] * (frame + 1))[frame]
    if not record or record['state'] != 'present':
        return False
    with np.load(Path(run) / 'object_motion.npz', allow_pickle=False) as z:
        pose, K_obs, scale = z['poses_camera'][frame], z['intrinsics'][frame], float(z['scale'])
    feature = next(m for m in features(root, scale) if m['name'] == name)
    k = json.loads(obs_path.read_text())['source_scale']
    quad, centre, facing = predicted(feature, pose, K_obs * np.array([[k], [k], [1]]))
    observed = np.asarray(record['corners'])
    size = np.sqrt(max(cv2.contourArea(observed.astype(np.float32)), 1.))
    return facing and float(np.linalg.norm(centre - np.asarray(record['centre']))) <= tolerance * size
