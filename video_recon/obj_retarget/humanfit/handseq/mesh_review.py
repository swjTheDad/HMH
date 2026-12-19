"""Carry a hand observation through to the mesh that the body fit will export."""
import json

import numpy as np

from ..body import HANDS, WRISTS
from ..hands import openpose_of_body
from .forearm import evaluate, project

PENDING = 'pending_final_mesh_review'
PHYSICAL = ('geometry', 'opposition', 'bone_path', 'wrist')
OBSERVATION = ('wrist_uv', 'wrist_visible', 'line_visible', 'line_start', 'line_end',
               'angle_uncertainty_rad', 'tolerance_px')


def numbers(values):
    a = np.asarray(values)
    return np.where(np.isfinite(a), a, None).tolist()


def wrist_samples(frames, observed, state, K):
    """Original COCO evidence and the candidate projection in observation pixels."""
    ids = np.flatnonzero(observed['wrist_visible'] | observed['line_visible'])
    K = np.broadcast_to(K, (len(frames), 3, 3))
    return dict(frames=frames[ids].astype(int).tolist(), K=numbers(K[ids]),
                source={k: numbers(observed[k][ids]) for k in OBSERVATION},
                projected_px=numbers(state['wrist_uv'][ids]), error_px=numbers(state['wrist_point_px'][ids]),
                status=state['status'][ids].tolist())


def deferred(record):
    """Only a replayable dense image disagreement can enter the mesh review."""
    a = record.get('feasible', {}).get('assessment', {})
    checks = a.get('checks', {})
    failed = {k for k, v in checks.items() if v.get('failed_frames')}
    arm = record.get('forearm') or {}
    if failed != {'image'} or a.get('unmeasured') or arm.get('conflict_frames'):
        return []
    samples = checks['image'].get('samples', [])
    frames = checks['image']['failed_frames']
    on_hold = set(record.get('opposing_hold_frames', ()))
    seen = arm.get('samples', {})
    wrist = {f for f, visible, status in zip(seen.get('frames', ()),
             seen.get('source', {}).get('wrist_visible', ()), seen.get('status', ())) if visible and status == 'compatible'}
    if not set(frames) <= on_hold & wrist or {s['frame'] for s in samples} != set(frames):
        return []
    for k in PHYSICAL:
        row = checks.get(k, {})
        passed = {f for f, v in zip(a.get('frames', ()), row.get('status', ())) if v == 'pass'}
        if not on_hold <= passed:
            return []
    return frames


def camera_matches(saved, received):
    return np.allclose(saved, received, rtol=1.e-7, atol=1.e-7)


def body_wrist(clip, side, motion, sampled, held):
    """Repeat the forearm check with the same sensor, tolerances and intrinsics."""
    f = np.asarray(sampled.get('frames', []), int)
    if not len(f):
        return dict(status='unassessed', frames=[], compatible=0, conflict=0, unknown=len(held))
    inside = np.isin(f, held)
    ids = f[inside]
    if not len(ids) or not camera_matches(np.asarray(sampled['K'])[inside], clip.K[ids]):
        return dict(status='unassessed', reason='no matching observation camera and held samples',
                    frames=[], compatible=0, conflict=0, unknown=len(held))
    source = {k: np.asarray(sampled['source'][k], dtype=bool if 'visible' in k else float)[inside] for k in OBSERVATION}
    eye = np.broadcast_to(np.eye(3), (len(ids), 3, 3))
    pose = np.concatenate((eye, np.zeros((len(ids), 3, 1))), axis=2)
    joints = motion['joints_camera'][ids, WRISTS[side]]
    result = evaluate(source, joints, eye, pose, clip.K[ids], valid=clip.valid[ids])
    samples = wrist_samples(ids, source, result, clip.K[ids])
    status = result['status']
    point = source['wrist_visible'] & (status != 'unknown')
    count = int((status == 'conflict').sum())
    return dict(status='conflict' if count else 'compatible' if point.any() else 'unassessed', frames=samples['frames'],
                compatible=int((point & (status == 'compatible')).sum()), conflict=count, unknown=int(len(held) - point.sum()),
                conflict_frames=ids[status == 'conflict'].tolist(), samples=samples)


def body_dense(clip, side, motion, sample):
    """Recompute the original all-21 median. Source mask support is a separate observation."""
    from scipy.ndimage import binary_dilation
    from ..body import DIGITS, TIPS
    from .forearm import Config, _inside

    f = sample['frame']
    if not 0 <= f < clip.n or not clip.valid[f] or not camera_matches(sample['K'], clip.K[f]):
        return dict(frame=f, status='unassessed', reason='no valid final mesh with the original observation camera', track=sample)
    joints = motion['joints_camera'][f, openpose_of_body(side)].copy()
    # Match HandTrack: wrist, 15 joints and the five actual skinned fingertip vertices.
    joints[4::4] = motion['vertices_camera'][f, [TIPS[side][d] for d in DIGITS]]
    uv = project(joints, clip.K[f])
    source = np.asarray(sample['source_px'])
    r = np.linalg.norm(uv - source, axis=1)
    supported = _inside(clip.people[f] & ~binary_dilation(clip.object_mask[f], iterations=Config().boundary_px), source)
    median = float(np.median(r))
    status = 'pass' if np.isfinite(median) and median <= sample['limit_px'] else 'conflict' if np.isfinite(median) else 'unassessed'
    return dict(frame=f, status=status, track=sample, final_projected_px=numbers(uv), final_residual_px=numbers(r),
                final_median_px=median if np.isfinite(median) else None,
                source_mask_support=supported.tolist(),
                supported_over_limit=np.flatnonzero(supported & (r > sample['limit_px'])).tolist())


def recheck(clip, motion, targets, feasibility):
    """Keep the native verdict and the original image measurement side by side."""
    result = {}
    for side in HANDS:
        native = feasibility['hands'][side]
        data = targets[side].get('contacts_json')
        tracks = json.loads(str(data)).get('tracks', []) if data is not None else []
        wrist, dense = [], []
        for track in tracks:
            rec = track['meta'].get('solver', {}).get('record', {})
            arm = rec.get('forearm') or {}
            frames = rec.get('opposing_hold_frames', ())
            if frames:
                wrist.append(body_wrist(clip, side, motion, arm.get('samples', {}), frames))
            frames = set(deferred(rec))
            image = rec.get('feasible', {}).get('assessment', {}).get('checks', {}).get('image', {})
            dense.extend(body_dense(clip, side, motion, s) for s in image.get('samples', []) if s['frame'] in frames)
        conflict = any(r['conflict'] for r in wrist)
        pending = any(r['status'] != 'pass' for r in dense) or any(r['status'] == 'unassessed' for r in wrist)
        verdict = ('fail' if native['verdict'] == 'fail' or conflict else 'needs_review' if pending else native['verdict'])
        result[side] = dict(verdict=verdict, native_verdict=native['verdict'], wrist=wrist, dense=dense)
    values = {r['verdict'] for r in result.values()}
    verdict = next((v for v in ('fail', 'needs_review', 'insufficient') if v in values), 'pass')
    return dict(schema='hand-final-mesh-review/v1', verdict=verdict, hands=result)
