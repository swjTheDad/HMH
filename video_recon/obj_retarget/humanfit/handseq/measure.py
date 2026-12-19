"""A HandTrack's own hand measured with the whole-body audit's ruler: its contacts by handtrack.ContactPlan (the gap of
each contact patch to its region: its nearest quarter, handtrack.patch_gap), the skin's depth in the object, the object
in the hand's flesh and the fingers through it (audit.inside_one), at the audit's own tolerances. What the audit will say
of this hand if the whole-body fit keeps it; the sequence hands' health and checks read these, not a ruler of their own."""
import json
from pathlib import Path

import numpy as np
import torch

from .. import handtrack as HT
from ..audit import TOLERANCES, inside_one

LIMITS = dict(gap_mm=HT.CONTACT.gap_mm, skin_mm=TOLERANCES['penetration_mm'], deep_mm=TOLERANCES['deep_mm'],
              flesh_mm=TOLERANCES['swallow_mm'])


def measure(bench, side, track, device='cuda'):
    """Per frame of a HandTrack (npz): dict(frames [T], contacts [K] (id, part, region, mode), gap_mm [T, K] (nan where a
    contact is not active), skin_mm [T] the skin's deepest point in the object, flesh_mm [T] the object in the flesh (nan:
    no object near), crossing [T] fingers through the object)."""
    path = Path(track)
    z = np.load(path, allow_pickle=False)
    meta = json.loads(path.with_suffix('.json').read_text())
    hand, s = bench.body.hands[side], bench.s
    f32 = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)
    with torch.no_grad():
        v, j = hand.place(f32(z['rows']), f32(z['rotation']), f32(z['position']), s)
    T = len(z['frame_ids'])
    active = np.asarray(z['contact_active'], bool)
    contacts = [c for c in meta['contacts'] if 'part' in c]
    gap = np.full((T, len(contacts)), np.nan)
    if contacts:
        plan = HT.ContactPlan(hand, bench.regions, meta['contacts'], meta.get('anchors', {}))
        with torch.no_grad():
            _, details = plan.evaluate(v, active, s)
        column = {c['id']: k for k, c in enumerate(meta['contacts'])}
        for k, c in enumerate(contacts):
            on = active[:, column[c['id']]]
            gap[on, k] = details[c['id']]['gap_mm'].cpu().numpy()[on]
    V, J = v.cpu().numpy(), j.cpu().numpy()
    d = bench.geo.distance(V.reshape(-1, 3)).reshape(T, -1)
    skin = np.maximum(-d.min(1), 0) * 1000 / s
    flesh, crossing = np.full(T, np.nan), np.zeros(T)
    for t in range(T):
        flesh[t], crossing[t] = inside_one(hand, J[t], bench.geo, s)
    return dict(frames=np.asarray(z['frame_ids']), contacts=[dict(id=c['id'], part=c['part'], region=c['region'], mode=c['mode'],
                                                                 **({'spread': c['spread']} if c.get('spread') else {}))
                                                            for c in contacts],
                gap_mm=gap, skin_mm=skin, flesh_mm=flesh, crossing=crossing)


def summary(m, a, b):
    """Frames a..b of a measure: per contact part the median gap, and the worst of each over the frames."""
    k = (m['frames'] >= a) & (m['frames'] <= b)
    gaps = {}
    for i, c in enumerate(m['contacts']):
        x = m['gap_mm'][k, i]
        if np.isfinite(x).any():
            gaps[c['part']] = round(float(np.nanmedian(x)), 1)
    worst = np.nanmax(m['gap_mm'][k], axis=1) if m['gap_mm'].shape[1] else np.full(int(k.sum()), np.nan)
    finite = worst[np.isfinite(worst)]
    return dict(gap_mm=gaps, gap_p90=round(float(np.percentile(finite, 90)), 1) if len(finite) else None,
                skin_mm=round(float(m['skin_mm'][k].max()), 1) if k.any() else None,
                flesh_mm=round(float(np.nanmax(m['flesh_mm'][k])), 1) if np.isfinite(m['flesh_mm'][k]).any() else None,
                crossing_frames=int((m['crossing'][k] > 0).sum()))


def wrist_evidence(bench, side, data, solver=None):
    """Use the candidate's fitted arm, rather than a displaced body-only elbow."""
    from ..body import ELBOWS
    from .solver import arm_from
    hand = bench.body.hands[side]
    tensor = lambda x: torch.as_tensor(x, dtype=torch.float32, device=hand.device)
    frames = data['frame_ids'].astype(int)
    P = bench.poses[frames]
    rotation = tensor(P[:, :3, :3] @ data['rotation'])
    if solver is not None and solver.arm is not None:
        wrist = tensor(np.einsum('nij,nj->ni', P[:, :3, :3], data['position']) + P[:, :3, 3])
        direction = (arm_from(solver.arm, wrist)[1] if solver.o.get('arm_ik') and 'shoulder' in solver.arm
                     else solver.arm['forearm'])
    elif bench.arm_joints is not None:
        wrist = np.einsum('nij,nj->ni', P[:, :3, :3], data['position']) + P[:, :3, 3]
        direction = tensor(wrist - bench.arm_joints[frames, ELBOWS[side]])
    else:
        return None
    with torch.no_grad():
        value = hand.wrist_bend_excess(rotation, direction).rad2deg()
        seen = torch.einsum('nji,nj->ni', rotation, torch.nn.functional.normalize(direction, dim=-1))
        components = seen @ hand.wrist_axes.T
        singular = (components[:, :2].norm(dim=-1) < 1e-6) & (components[:, 2] < 0)
        value[singular] = 180.
        value[~torch.isfinite(direction).all(-1) | (direction.norm(dim=-1) <= 1e-9)] = torch.nan
    return dict(value=value.cpu().numpy(), limit=TOLERANCES['wrist_range_deg'])


def feasibility(bench, side, track, solver=None):
    """Use the common strict contract on a sequence candidate and its evidence."""
    from ..hand_feasibility import verify
    from ..hands import openpose_of_skin
    with np.load(track, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    meta = json.loads(Path(track).with_suffix('.json').read_text())
    hand = bench.body.hands[side]
    frames = data['frame_ids'].astype(int)
    tensor = lambda x: torch.as_tensor(x, dtype=torch.float32, device=hand.device)
    with torch.no_grad():
        v, j = hand.place(tensor(data['rows']), tensor(data['rotation']), tensor(data['position']), bench.s)
    plan = HT.ContactPlan(hand, bench.regions, meta['contacts'], meta.get('anchors', {}))
    wrist = wrist_evidence(bench, side, data, solver)
    image = None
    if solver is not None:
        with torch.no_grad():
            _, uv = solver.camera(j[:, openpose_of_skin()])
        residual = (uv - solver.uv).norm(dim=-1).cpu().numpy()
        image = dict(value=np.median(residual, axis=1), limit=3 * np.median(solver.ev['sig_uv'], axis=1),
                     observed=solver.has.cpu().numpy())
    result = verify(hand, bench.geo, plan, v, j, data['contact_active'], bench.s, frame_ids=frames,
                    valid=data['valid'], wrist=wrist, image=image)['assessment']
    failed = result['checks']['image']['failed_frames']
    if image is not None and failed:
        from .mesh_review import numbers
        points, estimate = solver.uv.cpu().numpy(), uv.cpu().numpy()
        result['checks']['image']['samples'] = [
            dict(frame=int(frames[i]), source_px=numbers(points[i]), projected_px=numbers(estimate[i]),
                 residual_px=numbers(residual[i]), median_px=float(image['value'][i]),
                 limit_px=float(image['limit'][i]), K=bench.K[frames[i]].tolist())
            for i in np.flatnonzero(np.isin(frames, failed))]
    return result
