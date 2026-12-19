"""What the image and the solution say over time, set against the agent's lines: the structured interaction timeline.

Per hand and frame (`signals`):
  readings   kept readings of this hand (dense, identity in scene.py), and whether only unlinked ones
  visible    share of the solved hand's skin on the person mask and not behind the object (rendered depth)
  behind     share behind the object's surface along the camera ray
  apart      the readings' nearest joint to the object's image, in hand sizes (solver.image_apart)
  obj_mm / obj_deg   the object's motion per frame (person mm, degrees)
  slide_mm   the solved wrist's motion on the object per frame (person mm)
  gap_mm     the solved hand's nearest patch (palm or a pad) to the surface (person mm)
  contact_gap, skin_mm, flesh_mm, crossing   the whole-body audit's ruler on this track (measure.py): the worst active
             contact patch's gap to its region, the skin's depth in the object, the object in the flesh, fingers through it
  side       the 'behind' candidate's evidence minus the 'front' one's (> 0: the image prefers the hand in front)
Per line (`segment`), the agent's own fields kept as written (why, confidence, alternatives, ...), what the evidence says (seen share, hidden stretches and the seen frames that can be carried into
them, readings, a saturating front/behind vote and its key frames, the object's motion against the span's ends, the
hand's travel on the object, the palm against the region the line names) and flags, each naming who acts:
  agent   hidden_long, shown_but_unread, side_weak, early_start, late_end, conflict (a carried wrist far from the body's),
          hold_off_image (a hold or attach line whose hand, kept on the object, lies off its readings for a while),
          out_of_reach (the wrist beyond the arm's reach from the body's shoulder for a while):
          look at the review board (boards.py) and edit the line (split it, name another region, a facing) or list the
          flag in the line's "confirmed" (it stays in the timeline, marked, and gets no board)
  solver  jitter_on_object (a hold or attach line whose hand moves on the object), drift_on_object (a contact patch of one
          wanders from its place over the line), off_named_region, and by the whole-body audit's ruler off_surface (a
          contact patch off its region), skin_in_object, object_in_flesh, finger_through: a solver issue to fix in code,
          not in the line."""
import json
from pathlib import Path

import numpy as np
import torch

from . import measure as MS
from . import occlusion as OC
from . import scene as SC
from . import solver as S
from . import spec as SP

EVIDENCE = ('image', 'turn', 'seen', 'cover', 'hidden')
SEEN, HIDDEN, MIN_RUN = .4, .15, 5        # visible share of the solved hand's skin: seen / hidden; shortest hidden run
STILL_OBJ_MM = 3.                         # the object at rest below this (person mm per frame)
# (frames here are reference frames of 1/30 s, units.py: the signals' obj_mm, obj_deg and slide_mm are normalised to
# them and measured in the world, a fixed frame, so a moving camera does not move the object; MIN_RUN is converted to
# the clip's frames where it is used)
NAMED_MM = 15.                            # the palm this far from the region its line names is off it
DRIFT_MM = 15.                            # a hold's contact patch this far (p90) from its place on the object has wandered
OFF_IMAGE = .5                            # a held hand this many hand sizes off its readings (MIN_RUN frames) does not hold there
REACH_CM = 5.                             # a wrist this far beyond the arm's reach from the shoulder (bones + a lean) is not reached


def covers(part, patch):
    """Whether a line's part ('index.pad.1-2', 'palm', 'thumb.pad.2') includes one of the solver's patches ('index.pad.1')."""
    if part == patch:
        return True
    a, b = part.rsplit('.', 1), patch.rsplit('.', 1)
    if len(a) < 2 or len(b) < 2 or a[0] != b[0] or not b[1].isdigit():
        return False
    lo, _, hi = a[1].partition('-')
    return lo.isdigit() and int(lo) <= int(b[1]) <= int(hi or lo)


def runs(mask):
    """[(a, b)] index runs where mask is True."""
    out, start = [], None
    for i, m in enumerate(list(mask) + [False]):
        if m and start is None:
            start = i
        if not m and start is not None:
            out.append((start, i - 1)); start = None
    return out


def object_depth(bench, frames, batch=8):
    """The object's nearest surface depth (camera z, scene units; 0 = none) over the bench image, per frame."""
    from pytorch3d.renderer import MeshRasterizer
    from ..render import raster_settings
    from pytorch3d.structures import Meshes
    from pytorch3d.utils import cameras_from_opencv_projection
    W, H = bench.size
    device = bench.device
    v = torch.as_tensor(bench.object_vertices, dtype=torch.float32, device=device)
    f = torch.as_tensor(bench.object_faces, dtype=torch.int64, device=device)
    out = np.zeros((len(frames), H, W), np.float32)
    for k in range(0, len(frames), batch):
        ids = frames[k:k + batch]
        R = torch.as_tensor(np.stack([bench.poses[t][:3, :3] for t in ids]), dtype=torch.float32, device=device)
        t_ = torch.as_tensor(np.stack([bench.poses[t][:3, 3] for t in ids]), dtype=torch.float32, device=device)
        K = torch.as_tensor(np.stack([bench.K[t] for t in ids]), dtype=torch.float32, device=device)
        cams = cameras_from_opencv_projection(R, t_, K, torch.tensor([[H, W]] * len(ids), device=device))
        frag = MeshRasterizer(cameras=cams, raster_settings=raster_settings((H, W), len(f), len(ids), device))(
            Meshes(verts=[v] * len(ids), faces=[f] * len(ids)))
        z = frag.zbuf[..., 0].cpu().numpy()
        out[k:k + len(ids)] = np.where(z > 0, z, 0)
    return out


def signals(bench, side, track, candidates=None, readings=None):
    """Per frame signals of one hand (module doc); track: its HandTrack npz; candidates: {'front': npz, 'behind': npz};
    readings: the dense readings' file the solve used."""
    z = np.load(track, allow_pickle=False)
    ids = np.asarray(z['frame_ids']); a, b = int(ids[0]), int(ids[-1])
    scene, masks, _ = SC.scene_for(bench, side, a, b, readings=readings)
    o = S.O
    ev = S.evidence(scene, o)
    hand, s, T = bench.body.hands[side], bench.s, len(ids)
    f32 = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=hand.device)
    with torch.no_grad():
        skin = hand.whole(f32(z['rows']), f32(z['rotation']), f32(z['position']), s).cpu().numpy()        # object frame
        own = hand.place(f32(z['rows']), f32(z['rotation']), f32(z['position']), s)[0]                   # patches index these
        patches = S.HT.patches(hand)
        pads = torch.cat([patches[n].sample(own) for n in S.PATCHES], 1).cpu().numpy()
        palm = patches['palm'].sample(own).cpu().numpy()
        centres = torch.stack([patches[n].sample(own).mean(1) for n in S.PATCHES], 1).cpu().numpy()    # [T, 16, 3]
        joints = hand.place(f32(z['rows']), f32(z['rotation']), f32(z['position']), s)[1][:, S.OPENPOSE].cpu().numpy()
    P, K = bench.poses[a:b + 1], bench.K[a:b + 1]
    jc = np.einsum('tij,tnj->tni', P[:, :3, :3], joints) + P[:, None, :3, 3]
    ju = np.einsum('tij,tnj->tni', K, jc); ju = ju[..., :2] / ju[..., 2:]
    beyond = None
    if bench.arm_joints is not None:                   # the solved wrist beyond the arm's reach from the body's shoulder (cm)
        from ..body import ELBOWS, SHOULDERS, WRISTS
        J = bench.arm_joints
        bones = (np.median(np.linalg.norm(J[:, ELBOWS[side]] - J[:, SHOULDERS[side]], axis=1))
                 + np.median(np.linalg.norm(J[:, WRISTS[side]] - J[:, ELBOWS[side]], axis=1)))
        beyond = (np.linalg.norm(jc[:, 0] - J[a:b + 1, SHOULDERS[side]], axis=1) - bones) * 100 / s
    image = np.full(T, np.nan)                         # the solved hand off its readings, in hand sizes (no reading: nan)
    for t in np.flatnonzero(ev['has']):
        image[t] = np.median(np.linalg.norm(ju[t] - ev['uv'][t], axis=-1)) / max(float(ev['px'][t]), 1.)
    cam = np.einsum('tij,tnj->tni', P[:, :3, :3], skin) + P[:, None, :3, 3]
    uvw = np.einsum('tij,tnj->tni', K, cam)
    uv = uvw[..., :2] / uvw[..., 2:]
    W, H = bench.size
    u = np.clip(np.round(uv[..., 0]).astype(int), 0, W - 1); v = np.clip(np.round(uv[..., 1]).astype(int), 0, H - 1)
    inframe = (uv[..., 0] >= 0) & (uv[..., 0] < W) & (uv[..., 1] >= 0) & (uv[..., 1] < H)
    rows_t = np.arange(T)[:, None]
    people = np.stack([bench.people[f] for f in range(a, b + 1)])
    on_person = people[rows_t, v, u] & inframe
    zo = object_depth(bench, list(range(a, b + 1)))[rows_t, v, u]
    behind = (zo > 0) & (cam[..., 2] > zo + 3 * s / 1000) & inframe
    from .. import units
    steady = getattr(scene, 'steady', None)           # the object's own motion: in a fixed frame, per reference frame
    Pw = P if steady is None else steady @ np.concatenate([P[:, :3, :4], np.tile([[[0., 0., 0., 1.]]], (len(P), 1, 1))], 1)
    tpos, Rr = Pw[:, :3, 3], Pw[:, :3, :3]
    per = lambda x: units.per_reference(x, units.fps_of(bench), 1)
    d = scene.geo.distance(pads.reshape(-1, 3)).reshape(pads.shape[:2])
    out = dict(frames=ids, readings=np.array([len(r) for r in scene.readings]),
               weak=np.array([bool(r) and all(x.get('weak') for x in r) for r in scene.readings]),
               person=on_person.mean(1), behind=behind.mean(1), visible=(on_person & ~behind).mean(1),
               apart=S.image_apart(scene, ev),
               obj_mm=per(np.r_[0, np.linalg.norm(np.diff(tpos, axis=0), axis=1)] * 1000 / s),
               obj_deg=per(np.r_[0, np.degrees(np.arccos(np.clip((np.einsum('tij,tij->t', Rr[1:], Rr[:-1]) - 1) / 2, -1, 1)))]),
               slide_mm=per(np.r_[0, np.linalg.norm(np.diff(z['position'], axis=0), axis=1)] * 1000 / s),
               min_run=np.int64(units.frames(MIN_RUN, units.fps_of(bench))),
               gap_mm=np.abs(d).min(1) * 1000 / s, palm=palm.astype(np.float32), centres=centres.astype(np.float32), image=image,
               **({} if beyond is None else dict(beyond_cm=beyond)),
               scale=np.float32(s))
    if candidates and all(Path(candidates.get(k, '')).is_file() for k in ('front', 'behind')):
        occ = OC.build(scene, ev, masks)
        ev['sig_uv'] = np.where(occ['unseen'], ev['sig_uv'] * OC.UNSEEN_SIGMA, ev['sig_uv'])
        init = S.initial(scene, ev); init['p_read'] = init['p'].copy()
        e = {}
        for label in ('front', 'behind'):
            c = np.load(candidates[label], allow_pickle=False)
            sv = S.Solver(scene, ev, dict(init, R=c['rotation'].astype(float), p=c['position'].astype(float), rows=c['rows'].astype(float)),
                          o, lambda *x, **k: None, occ)
            sv.o = dict(sv.o, w_seen=1., w_cover=1., w_hidden=1., w_objfront=1., w_objcover=0., w_outline=0.)
            with torch.no_grad():
                t = sv.terms('place')
            e[label] = sum(t[k].cpu().numpy() for k in EVIDENCE if k in t)
        out['side'] = e['behind'] - e['front']
        diff = np.abs(out['side'])
        out['side_scale'] = float(np.median(diff[diff > 0])) if (diff > 0).any() else 1.
    m = MS.measure(bench, side, track)
    gaps = m['gap_mm']
    out.update(contact_gap=np.where(np.isfinite(gaps).any(1), np.nanmax(np.where(np.isfinite(gaps), gaps, -np.inf), 1), np.nan)
               if gaps.shape[1] else np.full(T, np.nan), skin_mm=m['skin_mm'], flesh_mm=m['flesh_mm'], crossing=m['crossing'])
    return out


def side_vote(sig, idx):
    """front (+) / behind (-) from the candidates' per-frame evidence over frames idx; each frame's vote saturates (log)
    so a few wild frames cannot decide alone; margin = |vote| per frame; key frames = the most decisive."""
    if 'side' not in sig:                    # one candidate: along the camera ray the hand meets the object on one side only
        return dict(side='one', why='the front and behind starts coincide: nothing to decide')
    x = sig['side'][idx] / sig['side_scale']
    vote = np.sign(x) * np.log1p(np.abs(x))
    total, margin = float(vote.sum()), float(np.abs(vote.sum()) / max(len(idx), 1))
    order = np.argsort(-np.abs(vote))
    key = [int(sig['frames'][idx[k]]) for k in order[:5] if abs(vote[k]) > 1.5]
    return dict(side='unknown' if margin < .05 else ('front' if total > 0 else 'behind'), margin=round(margin, 3),
                decisive_frames=int((np.abs(vote) > 1.5).sum()), key_frames=key)


def segment(sig, line, bench=None, carried=(), record=None, index=None):
    """One line's structured entry: the line, the evidence under it and the flags (module doc). record: the hand's solve
    record (report.json), whose forearm judge, held contacts and branches add the agent's flags; index: this line's
    place among the hand's lines (its segment in the record)."""
    min_run = int(sig['min_run']) if 'min_run' in sig else MIN_RUN       # in this clip's frames (signals)
    f = sig['frames']
    a, b = line['span']
    idx = np.flatnonzero((f >= a) & (f <= b))
    vis = sig['visible'][idx]
    seen = vis >= SEEN
    seen_frames = f[idx][seen]
    hidden = []
    for i, j in runs(vis < HIDDEN):
        if j - i + 1 >= min_run:
            h0, h1 = int(f[idx[i]]), int(f[idx[j]])
            before, after = seen_frames[seen_frames < h0], seen_frames[seen_frames > h1]
            hidden.append(dict(hidden=[h0, h1], from_before=int(before[-1]) if len(before) else None,
                               from_after=int(after[0]) if len(after) else None))
    kept = (sig['readings'][idx] > 0) & ~sig['weak'][idx]
    moving = sig['obj_mm'][idx] > STILL_OBJ_MM
    mv = np.flatnonzero(moving)
    motion = dict(moving_share=round(float(moving.mean()), 2), first_motion=int(f[idx[mv[0]]]) if len(mv) else None,
                  last_motion=int(f[idx[mv[-1]]]) if len(mv) else None)
    slide = sig['slide_mm'][idx]
    seg = dict(span=[a, b], line=line.get('contact', ''), motion_mode=line.get('motion', ''), facing=line.get('facing'),
               agent={k: v for k, v in line.items() if k not in ('span', 'hand', 'contact', 'motion', 'facing', 'confirmed')},
               seen_share=round(float(seen.mean()), 2), hidden=hidden,
               readings=dict(kept=int(kept.sum()), weak_only=int(((sig['readings'][idx] > 0) & sig['weak'][idx]).sum()),
                             none=int((sig['readings'][idx] == 0).sum())),
               side=side_vote(sig, idx), object_motion=motion,
               hold=dict(slide_mm_per_frame=round(float(np.median(slide)), 1), slide_p90=round(float(np.percentile(slide, 90)), 1),
                         gap_mm_p90=round(float(np.percentile(sig['gap_mm'][idx], 90)), 1)))
    if 'contact_gap' in sig:                            # the audit's ruler (measure.py) on this line
        g = sig['contact_gap'][idx]
        seg['audit'] = dict(gap_p90=round(float(np.nanpercentile(g, 90)), 1) if np.isfinite(g).any() else None,
                            skin_mm=round(float(sig['skin_mm'][idx].max()), 1),
                            flesh_mm=round(float(np.nanmax(sig['flesh_mm'][idx])), 1) if np.isfinite(sig['flesh_mm'][idx]).any() else None,
                            crossing_frames=int((sig['crossing'][idx] > 0).sum()))
    compiled = SP.compile_line(line)
    seg['contacts'] = [dict(part=c['part'], region=c['region'], mode=c['mode']) for c in compiled['contacts']]
    seg['oppose'] = compiled['oppose']
    flags = []
    if len(idx) and not sig['readings'][idx].any():
        flags.append(dict(who='agent', what='no_hand_reading', frames=[int(f[idx[0]]), int(f[idx[-1]])],
                          ask='No finger pose was observed by a hand reader in this interval. Check the source, neighboring '
                              'visible grips and contact geometry. Record which parts and changes remain uncertain.'))
    for h in hidden:
        n = h['hidden'][1] - h['hidden'][0] + 1
        if n >= 15:
            seen_ends = ' and '.join(f'f{x}' for x in (h['from_before'], h['from_after']) if x is not None)
            flags.append(dict(who='agent', what='hidden_long', frames=h['hidden'],
                              ask=f"hidden {n} frames: confirm the grip carried from {seen_ends}, or split the line where the grip changed"
                                  if seen_ends else f'hidden {n} frames and never seen in the line: is the contact right at all?'))
    for i, j in runs((vis >= .5) & ~kept):
        if j - i + 1 >= 8:
            flags.append(dict(who='agent', what='shown_but_unread', frames=[int(f[idx[i]]), int(f[idx[j]])],
                              ask='the solved hand is in view but no reading was linked to it: is the hand seen there '
                                  '(the readings missed it) or hidden (the hand is misplaced)?'))
    sv = seg['side']
    if (sv.get('side') == 'unknown' or (sv.get('margin', 1) < .15 and sv.get('decisive_frames', 0) < 3)) and not line.get('facing'):
        flags.append(dict(who='agent', what='side_weak', frames=sv.get('key_frames', []),
                          ask='in front of or behind the object is barely decided: say which side of the hand the camera sees '
                              '("facing": palm / back), or name the face the hand is on'))
    if motion['first_motion'] is not None and motion['first_motion'] - a > 15:
        flags.append(dict(who='agent', what='early_start', frames=[a, motion['first_motion']],
                          ask=f'the span starts {motion["first_motion"] - a} frames before the object moves: is the hand already on it?'))
    if motion['last_motion'] is not None and b - motion['last_motion'] > 15:
        flags.append(dict(who='agent', what='late_end', frames=[motion['last_motion'], b],
                          ask=f'the object rests from f{motion["last_motion"]}: is the hand still on it to f{b}?'))
    for c in carried:
        if c.get('conflict') and a <= c['frames'][0] <= b:
            flags.append(dict(who='agent', what='conflict', frames=c['frames'], ask=c['conflict']))
    held = line.get('motion', 'surface') in ('hold', 'attach')
    parts = [i for i, n in enumerate(S.PATCHES) if any(covers(c['part'], n) for c in seg['contacts'])]
    if held and parts and 'centres' in sig:            # each touching patch against its own place over the line
        x = sig['centres'][idx][:, parts]
        off = np.linalg.norm(x - np.median(x, 0), axis=-1) * 1000 / float(sig['scale'])
        seg['hold']['drift_mm_p90'] = round(float(np.percentile(off, 90, axis=0).max()), 1)
        if seg['hold']['drift_mm_p90'] > DRIFT_MM:
            flags.append(dict(who='solver', what='drift_on_object', frames=[a, b],
                              ask=f"a contact patch wanders {seg['hold']['drift_mm_p90']} mm (p90) from its place on the object "
                                  'over the hold'))
    if 'beyond_cm' in sig:                              # beyond what the arm reaches from the shoulder (with a lean's slack)
        far = sig['beyond_cm'][idx] > REACH_CM
        seg['beyond_reach_cm_max'] = round(float(sig['beyond_cm'][idx].max()), 1)
        for i, j in runs(far):
            if j - i + 1 >= min_run:
                flags.append(dict(who='agent', what='out_of_reach', frames=[int(f[idx[i]]), int(f[idx[j]])],
                                  ask=f"the hand lies {np.median(sig['beyond_cm'][idx][i:j + 1]):.0f} cm beyond the arm's reach from "
                                      'the shoulder here: is the region, the face or the span right (or did the grip change while '
                                      'hidden)?'))
    if held and 'image' in sig:                         # held fixed on the object yet off the image: slid or regripped?
        off = np.nan_to_num(sig['image'][idx], nan=0.) > OFF_IMAGE
        for i, j in runs(off):
            if j - i + 1 >= min_run:
                flags.append(dict(who='agent', what='hold_off_image', frames=[int(f[idx[i]]), int(f[idx[j]])],
                                  ask=f"held where the line holds it, the hand lies {np.nanmedian(sig['image'][idx][i:j + 1]):.1f} hand "
                                      'sizes off its readings here: did it slide or regrip (split the line, or motion surface), '
                                      'or are these readings the other hand?'))
    if seg['hold']['slide_mm_per_frame'] > 3 and held:  # surface may slide
        flags.append(dict(who='solver', what='jitter_on_object', frames=[a, b],
                          ask=f"the hand moves {seg['hold']['slide_mm_per_frame']} mm a frame on the object (p90 {seg['hold']['slide_p90']})"))
    if 'contact_gap' in sig:                            # what the whole-body audit will find on this hand, at its own limits
        L = MS.LIMITS
        for what, x, limit, ask in (
                ('off_surface', np.nan_to_num(sig['contact_gap'][idx], nan=0.), L['gap_mm'],
                 'a contact patch stays {:.0f} mm off its region (its nearest quarter)'),
                ('skin_in_object', sig['skin_mm'][idx], L['skin_mm'], 'the skin goes {:.0f} mm into the object'),
                ('object_in_flesh', np.nan_to_num(sig['flesh_mm'][idx], nan=0.), L['flesh_mm'], 'the object enters the flesh {:.0f} mm'),
                ('finger_through', sig['crossing'][idx], 0., 'a finger goes through the object ({:.0f} fingers)')):
            for i, j in runs(x > limit):
                if j - i + 1 >= (2 if what != 'off_surface' else min_run):
                    flags.append(dict(who='solver', what=what, frames=[int(f[idx[i]]), int(f[idx[j]])],
                                      ask=ask.format(float(np.max(x[i:j + 1])))))
    named = sorted({c['region'] for c in seg['contacts'] if c['part'] == 'palm' and c['region'] != '*'})
    if bench is not None and named:                     # the palm on the region its line names (any region: faces, bands, parts)
        pts = np.concatenate([np.asarray(bench.regions.points_of(r)[0], float) for r in named])
        from scipy.spatial import cKDTree
        tree = cKDTree(pts)
        palm = sig['palm'][idx]
        dist = tree.query(palm.reshape(-1, 3))[0].reshape(palm.shape[:2]).min(1) * 1000 / bench.s
        on = dist < NAMED_MM
        seg['palm_on_named_region'] = round(float(on.mean()), 2)
        for i, j in runs(~on):
            if j - i + 1 >= 4:
                hid = any(h['hidden'][0] <= f[idx[i]] <= h['hidden'][1] for h in hidden)
                flags.append(dict(who='solver', what='off_named_region', frames=[int(f[idx[i]]), int(f[idx[j]])],
                                  ask=f"the palm should be on {'/'.join(named)} but lies {np.median(dist[i:j + 1]):.0f} mm from it"
                                      + (' while hidden: carry the seen contact' if hid else '')))
    if held and seg['contacts']:
        from ..pixel_regions import alternatives as region_alts
        atoms = [atom for c in seg['contacts'] for grp in region_alts(c['region']) for atom in grp if atom]
        if atoms and all(at.startswith(('pin(', 'anchor(', 'image_disk(')) for at in atoms):
            flags.append(dict(who='agent', what='pixel_region_on_hold', frames=[int(a), int(b)],
                              ask='this hold uses only single-frame 2D pixel regions (pin/anchor/image_disk), which bind '
                                  'camera-projected patches instead of intrinsic 3D object surfaces and prevent wrap-around '
                                  'opposition as the object moves or turns: rewrite using 3D regions from BENCH/regions.jpg '
                                  "(faces/edges F1..Fn and axial bands B1..B10, e.g. 'palm @ F3&B3-B7; fingers.pad @ F3&B3-B7; "
                                  "thumb.pad @ F2/F3&B3-B7' or 'palm <-> ring/pinky.pad @ B1-B2; index/middle.pad @ B1-B2; "
                                  "thumb.pad @ B1-B2'), or confirm only when no 3D F/B region applies"))
        if seg['oppose']:
            roots = {c['part'].split('.')[0] for c in seg['contacts']}
            missing_outer = [d for d in ('ring', 'pinky') if d not in roots]
            if missing_outer:
                flags.append(dict(who='agent', what='incomplete_hold_anatomy', frames=[int(a), int(b)],
                                  ask=f"this opposing hold leaves {', '.join(missing_outer)} (and palm if wrapping) "
                                      'unconstrained, which leaves outer fingers hanging flat in neutral pose and weakens '
                                      '6D wrench closure: include all participating grasp parts (palm, index/middle.pad, '
                                      'ring/pinky.pad, thumb.pad) on the 3D F/B region, or confirm if the source genuinely '
                                      'shows a precision two-finger pinch with outer fingers extended'))
    if record:
        flags += record_flags(record, line, index, f[idx])
    for x in flags:                                     # what the agent looked at and confirmed (the line's "confirmed")
        x['confirmed'] = x['what'] in line.get('confirmed', ())
    seg['flags'] = flags
    return seg


def record_flags(record, line, index, frames):
    """The agent's flags from the solve record over one line's frames: the wrist where the visible forearm cannot put it
    (forearm judge), a required contact the hand could not reach without bending the wrist past its range (held
    contacts the arm refused), no alternative of a union region feasible (branches), a line that pulls the hand off the
    image for a stretch (the solver's line_cost), and a hold the image keeps away from one grip for a stretch (the
    solver's hold report: strained)."""
    out = []
    a, b = line['span']
    seen = sorted(x for x in (record.get('forearm') or {}).get('conflict_frames', []) if a <= x <= b)
    if seen:
        mask = np.isin(frames, seen)
        for i, j in runs(mask):
            if j - i + 1 >= MIN_RUN:
                out.append(dict(who='agent', what='forearm_conflict', frames=[int(frames[i]), int(frames[j])],
                                ask='the wrist lies where the forearm seen in the image cannot put it: is the face or region '
                                    "right, did the grip change while hidden, or are these this hand's readings?"))
    refused = {k: v for k, v in (record.get('contacts_off') or {}).items()
               if k.endswith(f'#{index}') and (v.get('arm_refused', 0) > 0 or v.get('image_refused', 0) > 0)}
    if refused:                                         # one flag per line, every refused contact in it
        why = [w for w, key in (('bend the wrist past its range', 'arm_refused'),
                                ('carry the hand away from where the image shows it', 'image_refused'))
               if any(v.get(key, 0) > 0 for v in refused.values())]
        out.append(dict(who='agent', what='contact_refused', frames=[int(a), int(b)],
                        ask='; '.join(f"{k.rsplit('#', 1)[0]} {v['median_mm']} mm off in {v['frames']}/{v['active']} frames"
                                      for k, v in refused.items())
                            + f": reaching these would {' or '.join(why)}, so the line and the "
                              f"{'arm' if why == ['bend the wrist past its range'] else 'arm or the image'} disagree: "
                              'another face, edge or grip?'))
    judged = (record.get('feasible') or {}).get('assessment') or {}      # the whole-body fit's strict check on this hand
    failing = sorted({f for c in (judged.get('checks') or {}).values() for f in c.get('failed_frames', []) if a <= f <= b})
    if failing:
        from ..handtrack_audit import conflict_summary
        out.append(dict(who='agent', what='strict_fail', frames=[int(failing[0]), int(failing[-1])],
                        ask=f"the strict hand check (the whole-body fit's) fails on {len(failing)} of this line's "
                            f"{b - a + 1} frames: {'; '.join(conflict_summary(judged, a, b)) or 'see report.json'}. The fit will "
                            'follow this hand as written and report it, not solve it again: is a part, the region or the '
                            'facing off (change the line), or is the hand right and the named contact only nearly met '
                            '(confirm, and decide after the fit: humanfit_repair or keep it with the reason)?'))
    branches = record.get('branches') or []
    regions = [c.rsplit('@', 1)[1] for c in line.get('contact', '').split(';') if '@' in c]
    union = any(',' in r or '|' in r for r in regions)
    if union and branches and all((x.get('feasible') or {}).get('verdict') == 'fail' for x in branches):
        best = record.get('branch')
        out.append(dict(who='agent', what='no_feasible_branch', frames=[int(a), int(b)],
                        ask='no alternative of the union region gives a feasible hand ('
                            + '; '.join(f"{x['branch']}: {x['feasible']['failing']}/{x['feasible']['frames']} failing"
                                        + (f", forearm conflict {x['forearm']['conflict']}" if 'forearm' in x else '')
                                        for x in branches)
                            + f'); solved on {best}: name the face the hand is on, or another contact'))
    for x in record.get('line_cost') or []:
        if x['segment'] == index:
            out.append(dict(who='agent', what='line_off_image', frames=[int(x['frames'][0]), int(x['frames'][1])],
                            ask=f"this line carries the hand up to {x['hands']:.2f} hand sizes further off its readings than "
                                'the image put it: an opposition the hand does not make here, the wrong parts or region, '
                                "or readings of the other hand?"))
    for ev in (record.get('hold_consistency') or {}).get('events', []):
        if ev['segment'] == index and ev['state'] == 'incompatible':
            frames = ev['conflict'][0] if ev.get('conflict') else ev['frames']
            out.append(dict(who='agent', what='hold_incompatible', frames=[int(max(frames[0], a)), int(min(frames[1], b))],
                            ask='over time the image moves the palm on the object (a steady drift, or away and back), which '
                                'one grip cannot do: a slide, a regrip, the wrong parts, or readings or an object pose that '
                                'are off here? (split the line or make it surface where the hand really moves)'))
    for hold in record.get('holds') or []:
        for f0, f1, deg, mm, hands in hold.get('strained', []):
            if f0 <= b and f1 >= a:
                image = (f'{hands:.2f} hand sizes further off its readings than without the fixed grip'
                         if hands is not None and np.isfinite(hands) else 'image readings unavailable in this interval')
                out.append(dict(who='agent', what='hold_strained', frames=[int(max(f0, a)), int(min(f1, b))],
                                ask=f'the fixed grip is strained here (hand up to {deg:.0f} deg / '
                                    f'{mm:.0f} mm off the grip, {image}): a slide, a regrip, or the wrong parts or region? (split the line '
                                    'there, or make it surface)'))
    return out


def check(bench_dir, lines_path, out_dir, device='cuda', log=print):
    """Signals for every solved hand in OUT_DIR, the structured timeline (OUT/timeline.json) and a signal board per hand
    (OUT/check/signals_<side>.jpg, the signals in OUT/check/signals_<side>.npz). Returns the timeline."""
    from ..keys import open_bench
    out_dir = Path(out_dir)
    _, bench = open_bench(bench_dir, device)
    lines = json.loads(Path(lines_path).read_text())
    report = json.loads((out_dir / 'report.json').read_text()) if (out_dir / 'report.json').is_file() else {'hands': {}}
    timeline = dict(lines=str(lines_path), hands={})
    for side in ('left', 'right'):
        mine = [l for l in lines if l['hand'] == side]
        track = out_dir / f'{side}.npz'
        if not mine or not track.is_file():
            continue
        cands = {k: str(out_dir / 'candidates' / f'{side}@{k}.npz') for k in ('front', 'behind')}
        sig = signals(bench, side, track, cands, report.get('readings'))
        (out_dir / 'check').mkdir(exist_ok=True)
        np.savez_compressed(out_dir / 'check' / f'signals_{side}.npz', **{k: np.asarray(v) for k, v in sig.items()})
        carried = report['hands'].get(side, {}).get('carried', []) or []
        timeline['hands'][side] = [segment(sig, l, bench, carried, report['hands'].get(side), i) for i, l in enumerate(mine)]
        board(sig, mine, side, out_dir / 'check' / f'signals_{side}.jpg')
        for s_ in timeline['hands'][side]:
            log(side, s_['span'], [(x['who'], x['what'], x['frames']) for x in s_['flags'] if not x['confirmed']])
    (out_dir / 'timeline.json').write_text(json.dumps(timeline, indent=1, ensure_ascii=False))
    return timeline


def board(sig, lines, side, out_jpg):
    """The signals over the frames, the lines' spans shaded."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    f = sig['frames']
    rows = [('readings kept', sig['readings'] - .5 * sig['weak'], (0, 1.2)), ('visible share', sig['visible'], (0, 1)),
            ('behind the object', sig['behind'], (0, 1)), ('apart (hand sizes)', np.nan_to_num(sig['apart'], nan=-.1), (-.1, 2)),
            ('off its readings (hand sizes)', np.nan_to_num(sig.get('image', np.full(len(sig['frames']), np.nan)), nan=-.1), (-.1, 2)),
            ('beyond reach (cm)', sig.get('beyond_cm', np.zeros(len(sig['frames']))), None),
            ('object mm/frame', sig['obj_mm'], None), ('slide on object mm/frame', sig['slide_mm'], None),
            ('gap to surface mm', np.minimum(sig['gap_mm'], 60), (0, 60)),
            ('contact gap, audit (mm)', np.minimum(np.nan_to_num(sig.get('contact_gap', np.zeros(len(sig['frames']))), nan=-1.), 30), (-1, 30)),
            ('skin in object (mm)', sig.get('skin_mm', np.zeros(len(sig['frames']))), None)]
    if 'side' in sig:
        rows.append(('side: + front / - behind', sig['side'] / sig['side_scale'], None))
    fig, axes = plt.subplots(len(rows), 1, figsize=(12, 1.25 * len(rows)), sharex=True)
    for ax, (name, y, lim) in zip(axes, rows):
        for l in lines:
            ax.axvspan(l['span'][0], l['span'][1], color='#ffe9b0', zorder=0)
        ax.plot(f, y, lw=1.2, color='#1f5fa8')
        if name.startswith('side'):
            ax.axhline(0, color='k', lw=.6)
        if lim:
            ax.set_ylim(*lim)
        ax.set_ylabel(name, rotation=0, ha='right', va='center', fontsize=8)
        ax.tick_params(labelsize=7)
    axes[0].set_title(f'{side} hand: lines shaded', fontsize=9)
    axes[-1].set_xlabel('frame', fontsize=8)
    fig.tight_layout()
    fig.savefig(out_jpg, dpi=110)
    plt.close(fig)
