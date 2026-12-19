"""Conservative review of unsupported arm motion during uncertain image observations.

This is a temporal evidence check, not an occlusion classifier or a pose prior.
Distances are measured relative to the moving torso, in full limb lengths.
"""
import json

import numpy as np

from . import units
from .clip import HOLD, runs
from .handtrack import holding
from .keypoints import COCO, SMPLX_OF_COCO

DEFAULTS = dict(low_score=.3, anchor_score=.5, anchor_frames=3, drift_fraction=.5, drift_frames=5)
TIME = dict(anchor_frames='frames', drift_frames='frames')      # durations in reference frames of 1/30 s (units.py)
LIMBS = {'arm': ('shoulder', 'elbow', 'wrist')}


def measure(clip, joints, targets, hide, threshold_px, options=None):
    """Rows for low-score/hidden joints against the nearest clear spans on either side.

    Clear spans need consecutive in-image detections and a fitted projection within
    the existing visible-limb allowance. Both reference poses are retained: motion
    must leave BOTH before it is suspect. Invalid frames break all reference searches.
    Declared hand contacts are outside this check. Legs need a different reference:
    a torso-relative foot moves during an ordinary bend even if it stays planted.
    """
    o = units.at_rate(dict(DEFAULTS, **(options or {})), clip, TIME)
    n = clip.n
    index = lambda name: SMPLX_OF_COCO[COCO.index(name)]
    x = joints[:, index('right_shoulder')] - joints[:, index('left_shoulder')]
    y = (joints[:, index('left_shoulder')] + joints[:, index('right_shoulder')]
         - joints[:, index('left_hip')] - joints[:, index('right_hip')]) / 2
    width = np.linalg.norm(x, axis=1)
    x = x / np.maximum(width[:, None], 1e-12)
    y = y - (y * x).sum(1)[:, None] * x
    height = np.linalg.norm(y, axis=1)
    y = y / np.maximum(height[:, None], 1e-12)
    axes = np.stack([x, y, np.cross(x, y)], axis=2)
    usable = np.asarray(clip.valid, bool) & (width > 1e-9) & (height > 1e-9) & np.isfinite(axes).all((1, 2))
    uv = joints[:, SMPLX_OF_COCO] @ clip.K.transpose(0, 2, 1)
    uv = uv[..., :2] / np.maximum(uv[..., 2:], 1e-12)
    rows = {}
    for side in ('left', 'right'):
        target = targets.get(side, {})
        active = np.asarray(target.get('contact_active', np.zeros((n, 0), bool)), bool)
        contact = active.any(1) if active.ndim == 2 else np.zeros(n, bool)
        if 'weight' in target or 'holding' in target:
            contact |= holding(target)
        contact &= np.asarray(target.get('weight', np.ones(n))) > 0
        contact |= np.isin(clip.hands[side], HOLD)
        for limb, names in LIMBS.items():
            ids = [index(side + '_' + name) for name in names]
            length = np.linalg.norm(joints[:, ids[1]] - joints[:, ids[0]], axis=1)
            length += np.linalg.norm(joints[:, ids[2]] - joints[:, ids[1]], axis=1)
            good = usable & (length > 1e-9) & np.isfinite(joints[:, ids]).all((1, 2))
            eligible = good & ~contact
            for name, j in zip(names[1:], ids[1:]):
                key = f'{side}_{name}'; k = COCO.index(key)
                score, pixels = clip.keypoint_scores[:, k], clip.keypoints[:, k]
                position = np.einsum('nji,nj->ni', axes, joints[:, j] - joints[:, ids[0]]) / np.maximum(length[:, None], 1e-12)
                inside = ((pixels[:, 0] >= 0) & (pixels[:, 0] < clip.size[0]) &
                          (pixels[:, 1] >= 0) & (pixels[:, 1] < clip.size[1]))
                clear = (eligible & inside & (score >= o['anchor_score']) & ~hide[:, k] &
                         (np.linalg.norm(uv[:, k] - pixels, axis=1) <= threshold_px))
                uncertain = eligible & ((score < o['low_score']) | ~np.isfinite(score) | hide[:, k])
                drift = np.full(n, np.nan)
                before, after, start, end = [np.full(n, -1, int) for _ in range(4)]
                for va, vb in runs(eligible):
                    clear_spans = [(va + a, va + b) for a, b in runs(clear[va:vb + 1])
                                   if b - a + 1 >= o['anchor_frames']]
                    for a, b in runs(uncertain[va:vb + 1]):
                        a, b = va + a, va + b
                        left = [v for u, v in clear_spans if v < a]
                        right = [u for u, v in clear_spans if u > b]
                        refs = []
                        if left:
                            f = left[-1]; before[a:b + 1] = f
                            refs.append(np.median(position[f - o['anchor_frames'] + 1:f + 1], axis=0))
                        if right:
                            f = right[0]; after[a:b + 1] = f
                            refs.append(np.median(position[f:f + o['anchor_frames']], axis=0))
                        if refs:
                            drift[a:b + 1] = np.min([np.linalg.norm(position[a:b + 1] - p, axis=1) for p in refs], axis=0)
                            start[a:b + 1], end[a:b + 1] = a, b
                rows.update({key + '_drift_fraction': drift, key + '_drift_before': before, key + '_drift_after': after,
                             key + '_uncertain_start': start, key + '_uncertain_end': end})
    return rows


def findings(rows, valid, options=None):
    """One review window per limb; a joint must sustain its own unsupported drift."""
    o = units.at_rate(dict(DEFAULTS, **(options or {})), float(np.asarray(rows['fps'])) if 'fps' in rows else units.REFERENCE_FPS, TIME)
    out = []
    for side in ('left', 'right'):
        for limb, names in LIMBS.items():
            names = [name for name in names[1:] if f'{side}_{name}_drift_fraction' in rows]
            if not names:
                continue
            lasting = np.full((len(valid), len(names)), -np.inf)
            for i, name in enumerate(names):
                values = np.asarray(rows[f'{side}_{name}_drift_fraction'])
                for a, b in runs((values > o['drift_fraction']) & valid):
                    if b - a + 1 >= o['drift_frames']:
                        lasting[a:b + 1, i] = values[a:b + 1]
            for a, b in runs(np.isfinite(lasting).any(1)):
                f = a + int(lasting[a:b + 1].max(1).argmax())
                name = names[int(lasting[f].argmax())]; key = f'{side}_{name}'
                anchors = [int(rows[key + suffix][f]) for suffix in ('_drift_before', '_drift_after')]
                anchors = [v for v in anchors if v >= 0]
                start, end = [int(rows[key + suffix][f]) for suffix in ('_uncertain_start', '_uncertain_end')]
                ignored = [side + '_' + j for j in LIMBS[limb][1:]
                           if f'{side}_{j}_score' in rows and
                           (not np.isfinite(rows[f'{side}_{j}_score'][f]) or
                            rows[f'{side}_{j}_score'][f] < o['anchor_score'] or
                            rows.get(f'{side}_{j}_hidden', np.zeros(len(valid)))[f])]
                route = (f'The {side} {limb} moves away from its nearest clear poses {anchors} while the named keypoint '
                         'is low-confidence or hidden and no contact is declared. This is unsupported motion, not proof '
                         f'of a wrong pose. Inspect the raw source and side views over [{start}, {end}] and the clear '
                         'anchors in both temporal directions. If the detector guessed a hidden limb, use op humanfit_local '
                         f'with edits [{{"frames": [{start}, {end}], "move": ["{side}_{limb}"], '
                         f'"ignore": {json.dumps(ignored)}, "bridge": true, "why": "source and side evidence"}}]. '
                         'Verify the bridge boundary poses first; extend to clear frames if necessary. If a stale target '
                         f'holds a free hand, also set "free_hand": "{side}". Keep genuine source-supported motion with '
                         'its evidence; do not infer a static hidden pose or alter contact timing from this finding alone.')
                out.append(dict(id=f'unobserved_limb_drift:{side}:{limb}:{a}-{b}', check='unobserved_limb_drift',
                                side=side, limb=limb, joint=name,
                                joints=[j for i, j in enumerate(names) if np.isfinite(lasting[a:b + 1, i]).any()],
                                interval=[a, b], peak_frame=f, worst=round(float(lasting[f].max()), 3),
                                unit='limb_length', threshold=o['drift_fraction'], tier='body', route=route,
                                anchor_frames=anchors, uncertain_interval=[start, end],
                                measurement=dict(score=float(rows[key + '_score'][f]) if np.isfinite(rows[key + '_score'][f]) else None,
                                                 hidden=bool(rows.get(key + '_hidden', np.zeros(len(valid)))[f]), **o)))
    return out
