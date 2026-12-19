"""HandTrack coverage and schedule overlay; legacy grip scheduling stays isolated."""
import copy
import json

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .body import HANDS, WRISTS
from .clip import NEAR, runs


def coverage(tracks, n):
    out = {side: np.zeros(n, bool) for side in HANDS}
    for tr in tracks:
        out[tr.side][tr.arrays['frame_ids'][tr.arrays['valid']]] = True
    return out


def uncovered_clip(clip, tracks):
    """Split old holding intervals at valid coverage, including phases and grip fitting."""
    out = copy.copy(clip)
    out.hands = {s: np.array(clip.hands[s], copy=True) for s in HANDS}
    for s, mask in coverage(tracks, clip.n).items():
        out.hands[s][mask] = 'free'
    out.handtrack_coverage = coverage(tracks, clip.n)
    return out


def blend_rotation(a, b, w):
    return Slerp([0., 1.], Rotation.from_matrix(np.stack([a, b])))(w).as_matrix()


def blend_rows(a, b, w):
    return np.stack([Rotation.from_matrix(blend_rotation(x, y, w)).as_rotvec()
                     for x, y in zip(Rotation.from_rotvec(a).as_matrix(), Rotation.from_rotvec(b).as_matrix())])


EDGE = 8   # reference frames (1/30 s, units.py) over which the fingers ease from a track's edge into the free hand beside it


def eased(clip, g, start, side, f, edge, w):
    """The wrist target at frame f, w of the way from the free hand to the target at a coverage edge.

    A frame with a target of its own blends toward the edge's target in the object's frame. A free frame takes the start
    pose's wrist (where the image has the free hand) and adds the edge's correction to it, scaled by w: the track's
    wrist minus the start's at the edge frame (camera), and the track's turn relative to the start's hand there (the
    hand's own frame). The hand keeps moving as the image has it while the track's offset fades out; a target held at
    the edge's place on the object dragged a hand that let go and moved away (one clip's free wrist 17 px off the image
    for five frames after its track ended)."""
    pos, rot = g['position'][f], g['rotation'][f]
    if start is None or g['weight'][f] != 0:
        return (1 - w) * pos + w * g['position'][edge], blend_rotation(rot, g['rotation'][edge], w)
    wrist = WRISTS[side]
    offset = clip.to_camera(edge, g['position'][edge]) - start['joints'][edge, wrist]
    position = clip.to_object(f, start['joints'][f, wrist] + w * offset)
    hand = start['wrists'][side]
    turn = hand[edge].T @ clip.object_pose[edge, :3, :3] @ g['rotation'][edge]        # the track's hand in the start's
    rotation = clip.object_pose[f, :3, :3].T @ hand[f] @ blend_rotation(np.eye(3), turn, w)
    return position, rotation


def overlay(clip, fingers, targets, tracks, follow, refine=None, start=None):
    """Install exact valid rows, then blend existing approach/release windows; where none borders a coverage edge, the
    fingers and the wrist target ease from the edge into the free hand (frames the old schedule leaves free) over EDGE
    frames (a track that covers free frames ends in free
    motion, and its rows differ from the old schedule's: one clip's thumb jumped 47-70 deg in the frame after coverage).

    Missing targets keep the old schedule. Distinct files on one side may be adjacent
    but may not overlap on valid frames. A new attach episode with different anchors
    is a new contact id, since v1 stores one anchor set per id.
    """
    covered = coverage(tracks, clip.n)
    from . import units
    from .handtrack import disposition, spec_lines
    edge_frames = units.frames(EDGE, clip)
    for side in HANDS:
        g = targets[side]
        g['holding'] = clip.holding(side).copy()
        g['coverage'] = covered[side]
        g['solved'] = np.zeros(clip.n, bool)
        guess = np.zeros(clip.n, bool)             # frames of tracks nothing judged: initial guesses, for Track
        g['confidence_position'] = np.zeros(clip.n)
        g['confidence_rotation'] = np.zeros(clip.n)
        g['sigma_position_mm'] = np.ones(clip.n)
        g['sigma_rotation_deg'] = np.ones(clip.n)
        g['sigma_rows_deg'] = np.ones((clip.n, 15))
        contacts, anchors, active = [], {}, []
        for index, tr in enumerate(tracks):
            if tr.side != side:
                continue
            a, meta = tr.arrays, tr.meta
            take = a['valid']
            ids = a['frame_ids'][take]
            fingers[side][ids] = a['rows'][take]
            for key in ('position', 'rotation', 'sigma_position_mm', 'sigma_rotation_deg', 'sigma_rows_deg'):
                g[key][ids] = a[key][take]
            g['weight'][ids] = 1.  # target presence; confidence and holding have separate fields
            g['stay'][ids] = 0.
            g['strap'][ids] = False
            g['digits'][ids] = np.nan  # arbitrary patch plans have no minimum fingertip count
            g['solved'][ids] = meta['solved']
            guess[ids] = disposition(meta)[0] == 'refine'
            names = {c['id']: f'{index}/{c["id"]}' for c in meta['contacts']}
            for c in meta['contacts']:
                c = dict(c)
                c['id'] = names[c['id']]
                if 'relation' in c:
                    c['a'], c['b'] = names[c['a']], names[c['b']]
                contacts.append(c)
            anchors.update({names[k]: v for k, v in meta.get('anchors', {}).items()})
            physical = [j for j, c in enumerate(meta['contacts']) if c.get('mode') in ('surface', 'attach')]
            on_contact = a['contact_active'][take][:, physical].any(1)
            g['holding'][ids] = on_contact
            on = np.zeros((clip.n, len(meta['contacts'])), bool)
            on[ids] = a['contact_active'][take]
            active.append(on)
        g['contacts_json'] = np.asarray(json.dumps(dict(contacts=contacts, anchors=anchors,
            tracks=[dict(path=tr.path, meta=tr.meta, action=disposition(tr.meta)[0],
                         frames=[int(tr.arrays['frame_ids'][0]), int(tr.arrays['frame_ids'][-1])])
                    for tr in tracks if tr.side == side])))
        g['contact_active'] = np.concatenate(active, axis=1) if active else np.zeros((clip.n, 0), bool)
        g['confidence_position'][covered[side]] = g['sigma_position_mm'][covered[side]] ** -2
        g['confidence_rotation'][covered[side]] = g['sigma_rotation_deg'][covered[side]] ** -2
        # A judged file is final input to the body fit, whatever its verdict (handtrack.disposition): one that failed
        # the strict check, or had too little evidence, is reported for the agent to decide, not solved again here.
        # Only an initial guess (a file nothing judged) runs Track, on its coverage; no static grips, slip or stay.
        if refine is not None:
            for lo, hi in runs(covered[side] & guess & clip.valid):
                frames = np.arange(lo, hi + 1)
                phase = dict(hold=g['holding'][frames], approach=np.zeros(len(frames)), release=np.zeros(len(frames)),
                             regrip=np.zeros(len(frames), bool), closing=np.zeros(len(frames)), digits=np.zeros(len(frames)),
                             coverage=np.ones(len(frames), bool), contacts_json=g['contacts_json'],
                             contact_active=g['contact_active'][frames],
                             **{k: g[k][frames] for k in ('sigma_position_mm', 'sigma_rotation_deg', 'sigma_rows_deg')})
                fingers[side][frames], g['position'][frames], g['rotation'][frames] = refine(
                    side, frames, [], fingers[side][frames], g['position'][frames], g['rotation'][frames], phase)
        # Existing near-state windows define the boundary duration. No fabricated phases/aperture stops.
        near = np.isin(clip.hands[side], NEAR) & ~covered[side] & clip.valid
        blended = np.zeros(clip.n, bool)
        for lo, hi in runs(covered[side]):
            for a, b in runs(near):
                if b != lo - 1 and a != hi + 1:
                    continue
                edge = lo if b == lo - 1 else hi
                blended[a:b + 1] = True
                for f in range(a, b + 1):
                    u = (f - a + 1) / (b - a + 2) if edge == lo else (b - f + 1) / (b - a + 2)
                    w = u * u * (3 - 2 * u)
                    fingers[side][f] = blend_rows(fingers[side][f], fingers[side][edge], w)
                    g['position'][f], g['rotation'][f] = eased(clip, g, start, side, f, edge, w)
                    g['weight'][f] = max(g['weight'][f], follow * u)
        for lo, hi in runs(covered[side]):
            for edge, step in ((lo, -1), (hi, 1)):
                for k in range(1, edge_frames + 1):
                    f = edge + step * k
                    if not 0 <= f < clip.n or covered[side][f] or blended[f] or not clip.valid[f] or clip.hands[side][f] != 'free':
                        break                                    # the old schedule's own grips and windows keep their rows
                    u = 1 - k / (edge_frames + 1); w = u * u * (3 - 2 * u)
                    fingers[side][f] = blend_rows(fingers[side][f], fingers[side][edge], w)
                    # the wrist eases out too, as in a near window (a free wrist let go at the edge turned 42 deg in a frame)
                    g['position'][f], g['rotation'][f] = eased(clip, g, start, side, f, edge, w)
                    g['weight'][f] = max(g['weight'][f], follow * u)
    return fingers, targets
