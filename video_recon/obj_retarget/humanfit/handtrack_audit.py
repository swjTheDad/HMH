"""Mode-aware checks and patch anchors on the final SMPL-X skin, plus a fingertip adapter."""
import numpy as np
import torch

from .body import HANDS, DIGITS, TIPS
from .handtrack import CONTACT, PATCH_SAMPLES, RegionSurface, plan_from_target, regions_for, patch_name


def evaluate(clip, body, motion, targets, scale_s):
    """Return audit rows and per-side arrays to append to anchors.npz.

    Surface targets refresh on the region, so tangential travel is not accumulated
    slip. Attach targets remain the plan's anchors, including across invalid holes.
    """
    rows, exports = {}, {}
    regions = None
    for side in HANDS:
        g = targets[side]
        covered = np.asarray(g.get('coverage', np.zeros(clip.n, bool))) & clip.valid
        if not covered.any():
            continue
        if regions is None:
            regions = regions_for(clip, scale_s)
        plan = plan_from_target(body.hands[side], regions, g)
        frames = np.flatnonzero(covered)
        P = clip.object_pose[frames]
        V = motion['vertices_camera'][frames]
        local = np.einsum('nji,npj->npi', P[:, :3, :3], V[:, body.hands[side].vertices] - P[:, None, :3, 3])
        with torch.no_grad():
            _, details = plan.evaluate(torch.as_tensor(local, dtype=torch.float32, device=body.device),
                                       g['contact_active'][frames], scale_s)
        contacts = plan.contacts
        k = len(contacts)
        patch_points = np.full((clip.n, k, PATCH_SAMPLES, 3), np.nan)
        patch_targets = np.full_like(patch_points, np.nan)
        gaps, slips, opposed = [np.full((clip.n, k), np.nan) for _ in range(3)]
        active = g['contact_active'] & covered[:, None]
        to_numpy = lambda x: x.detach().cpu().numpy()
        for j, c in enumerate(contacts):
            if c.get('mode') == 'free':
                continue
            d = details[c['id']]
            ids = frames[active[frames, j]]
            take = active[frames, j]
            if 'relation' in c:
                opposed[ids, j] = to_numpy(d['oppose'])[take]
                continue
            patch_points[ids, j] = to_numpy(d['points'])[take]
            patch_targets[ids, j] = (np.asarray(plan.anchors[c['id']]) if c['mode'] == 'attach' else to_numpy(d['nearest'])[take])
            gaps[ids, j] = to_numpy(d['gap_mm'])[take]
            if c['mode'] == 'attach':
                slips[ids, j] = to_numpy(d['slip_mm'])[take]
        for suffix, values in (('track_surface_mm', gaps), ('track_attach_mm', slips), ('track_oppose', opposed)):
            safe = np.where(np.isfinite(values), values, -np.inf)
            peak = safe.max(1) if k else np.full(clip.n, -np.inf)
            rows[f'{side}_{suffix}'] = np.where(np.isfinite(peak), peak, np.nan)
        rows[f'{side}_track_coverage'] = covered
        rows[f'{side}_target_confidence_position'] = g['confidence_position']
        rows[f'{side}_target_confidence_rotation'] = g['confidence_rotation']
        exports[side] = dict(patch_contacts_json=g['contacts_json'], patch_active=active, patch_coverage=covered,
                             patch_scale_s=np.asarray(scale_s),
                             patch_points=patch_points, patch_targets=patch_targets, patch_gap_mm=gaps,
                             patch_attach_mm=slips, patch_oppose=opposed,
                             patch_adapter_note=np.asarray('Five-tip adapter covers only active distal pad patches close to the final fingertip. '
                                                           'Palm, middle/base pad, lateral and dorsal contacts require patch_targets; '
                                                           'surface targets may move. All patch coordinates are object-frame scene units.'))
    return rows, exports


def adapt_tips(held, exports, clip, motion, scale_s):
    """Conservative five-tip adapter. Full patch coverage and errors always accompany it."""
    import json
    from .anchors import TOUCH_MM, FAR_MM
    regions = None
    surfaces = {}
    for side, data in exports.items():
        h = held[side]
        h.update(data)
        covered = data['patch_coverage']
        h['weights'][covered] = 0.
        h['grip'][covered] = -1
        P = clip.object_pose
        tips = motion['vertices_camera'][:, [TIPS[side][d] for d in DIGITS]]
        tips = np.einsum('nji,npj->npi', P[:, :3, :3], tips - P[:, None, :3, 3])
        h['tips'][covered] = tips[covered]
        represented = np.zeros_like(data['patch_active'])
        for j, c in enumerate(json.loads(str(data['patch_contacts_json']))['contacts']):
            if c.get('mode') not in ('surface', 'attach'):
                continue
            digit, kind, segments = patch_name(c['part'])
            if kind != 'pad' or 2 not in segments:
                continue
            finger = DIGITS.index(digit)
            ids = np.flatnonzero(data['patch_active'][:, j])
            if not len(ids):
                continue
            region = c['region']
            if region not in surfaces:
                if regions is None:
                    names = regions_for(clip, scale_s)
                    regions = getattr(names, 'source_surface', names)
                surfaces[region] = RegionSurface(regions, region)
            # A patch can straddle triangles or a bevel. The mean itself may be
            # inside the object; the robot expects an anchor on the named surface.
            target, _ = surfaces[region].nearest(data['patch_targets'][ids, j].mean(1))
            gap = np.linalg.norm(tips[ids, finger] - target, axis=-1) / scale_s * 1000
            patch_gap = data['patch_gap_mm'][ids, j]
            if c['mode'] == 'attach':
                patch_gap = np.maximum(patch_gap, data['patch_attach_mm'][ids, j])
            weight = np.clip((FAR_MM - gap) / (FAR_MM - TOUCH_MM), 0., 1.) * np.clip(1 - patch_gap / (2 * CONTACT.gap_mm), 0., 1.)
            better = weight > h['weights'][ids, finger]
            chosen = ids[better]
            h['anchors'][chosen, finger] = target[better]
            h['weights'][chosen, finger] = weight[better]
            represented[ids, j] = weight > 0
        h['patch_adapter_covered'] = represented


def conflict_summary(assessment, first=None, last=None, limit=4):
    """What a strict assessment's failing frames fail on, the most frames first: ['geometry gap_mm pinky.pad.2@F1 53
    frames (median 8.1, limit 4.0)', 'image hand 50 frames (...)', 'bone_path index 4 frames (median 1.1)', ...], over
    frames first..last (all without)."""
    inside = lambda f: (first is None or f >= first) and (last is None or f <= last)
    groups = {}
    for name, check in (assessment.get('checks') or {}).items():
        names = check.get('parts')
        for c in check.get('conflicts', []):
            frames = [f for f in ([c['frame']] if 'frame' in c else c.get('frames', [])) if inside(f)]
            if c.get('status', 'fail') != 'fail' or not frames:
                continue
            contact, part = c.get('contact') or {}, c.get('part')
            if isinstance(part, int):                    # a column of the evidence: its name, or nothing when it is the only one
                part = names[part] if names and part < len(names) else None
            where = ' '.join(str(x) for x in (c.get('check') if c.get('check') != name else None,
                                              f"{contact.get('part')}@{contact.get('region')}" if contact else part)
                             if x is not None)
            groups.setdefault((name, where), []).append((frames, c.get('value', c.get('depth_mm')), c.get('threshold', c.get('limit'))))
    count = lambda found: len({f for frames, *_ in found for f in frames})
    rows = []
    for (name, where), found in sorted(groups.items(), key=lambda kv: -count(kv[1])):
        values = [v for _, v, _ in found if v is not None]
        limits = [l for *_, l in found if l is not None]
        number = (f" (median {np.median(values):.1f}" + (f", limit {np.median(limits):.1f})" if limits else ')')) if values else ''
        rows.append(f"{name}{' ' + where if where else ''} {count(found)} frames{number}")
    return rows[:limit]


def findings(clip, targets, mesh_review=None):
    """What the audit says of the hand tracks as the fit took them (handtrack.disposition), for the agent to decide:
      track_failed     a finished hand sequence fails the strict check (hand_feasibility) on some frames. The fit
                       followed it as written and did not solve it again; the finding names the frames and what fails
      track_unverified nothing failed but a check was measured nowhere: followed as written
      hold_undeclared  frames the semantics say the hand holds, that no hand track covers and no grip holds: with hand
                       tracks, the old grip search does not take them over silently
    One finding per hand and kind, with every stretch of frames in `intervals`."""
    import json
    from .clip import runs
    from .handtrack import disposition, holding
    out = []
    n = clip.n
    any_tracks = any(np.any(np.asarray(targets[s].get('coverage', False))) for s in HANDS)
    for side in HANDS:
        g = targets[side]
        reviewed = (mesh_review or {}).get('hands', {}).get(side, {})
        dense = {row['frame']: row for row in reviewed.get('dense', [])}
        covered = np.asarray(g.get('coverage', np.zeros(n, bool)), bool)
        tracks = json.loads(str(g['contacts_json'])).get('tracks', []) if 'contacts_json' in g else []
        for tr in tracks:
            action, found = disposition(tr['meta'])
            if action not in ('kept_failed', 'kept_unverified'):
                continue
            frames = np.zeros(n, bool)
            failed = [f for f in found['failed_frames'] if 0 <= f < n]
            from .handseq.mesh_review import deferred
            pending = set(deferred(tr['meta'].get('solver', {}).get('record', {})))
            if action == 'kept_failed':
                frames[[f for f in failed if f not in pending or dense.get(f, {}).get('status') != 'pass']] = True
            else:
                a, b = tr.get('frames', [0, n - 1])
                frames[a:b + 1] = True
            frames &= covered
            spans = runs(frames)
            if not spans:
                continue
            assessment = ((tr['meta'].get('solver') or {}).get('record') or {}).get('feasible', {}).get('assessment') or {}
            if pending and any(f in pending for f in np.flatnonzero(frames)):
                route = ('Compare the original dense hand pixels with the final projection in final_mesh_review.json. '
                         'The recorded median and original tolerance are both retained. Inspect visibility and hand identity '
                         'in these source frames before resolving the disagreement.')
                check, tier, worst = 'track_image_final', 'evidence', float(frames.sum())
            elif action == 'kept_failed':
                why = '; '.join(conflict_summary(assessment)) or 'see the track\'s record'
                route = (f"This hand sequence ({tr.get('path', '')}) fails the strict hand check on {int(frames.sum())} of its "
                         f"frames: {why}. The fit followed the hand as it was written and did not solve it again. Look at "
                         'the hand boards of these frames and decide: where the hand is right in the image and only the '
                         'named contact is off (a part a few mm off a narrow region), try op humanfit_repair {"run": RUN} or '
                         'keep it with that reason; where the hand is wrong, change its line (parts, region, facing, span) '
                         'in handseq, solve and check again, and run humanfit with the new tracks.')
                check, tier, worst = 'track_failed', 'contact', float(frames.sum())
            else:
                route = (f"This hand sequence ({tr.get('path', '')}) has no failing frame, but the strict check could not "
                         f"measure {', '.join(found['unmeasured']) or 'every check'} anywhere (coverage {found['coverage']}). The "
                         'fit followed it as written. Look at its strips: if the hand is where the lines say, keep it with '
                         'that; if nothing shows the hand at all, say so as a limitation.')
                check, tier, worst = 'track_unverified', 'evidence', float(frames.sum())
            out.append(dict(id=f'{check}:{side}:{spans[0][0]}-{spans[-1][1]}', check=check, side=side,
                            interval=[int(spans[0][0]), int(spans[-1][1])], intervals=[[int(a), int(b)] for a, b in spans],
                            frames=int(frames.sum()), worst=worst, unit='frames', tier=tier, route=route,
                            verdict=found['verdict'], coverage=found['coverage']))
        for row in reviewed.get('wrist', []):
            spans = runs(np.isin(np.arange(n), row.get('conflict_frames', [])))
            for a, b in spans:
                out.append(dict(id=f'track_wrist_final:{side}:{a}-{b}', check='track_wrist_final', side=side,
                                interval=[int(a), int(b)], frames=int(b-a+1), worst=float(b-a+1),
                                unit='frames', tier='contact', route='The final wrist conflicts with the original visible '
                                'forearm evidence in final_mesh_review.json. Inspect the source and fitted arm.'))
        if any_tracks:
            weight = np.asarray(g.get('weight', np.zeros(n)), float)
            bare = holding(g) & ~covered & (weight <= 0) & np.asarray(clip.valid, bool)
            spans = runs(bare)
            if spans:
                out.append(dict(id=f'hold_undeclared:{side}:{spans[0][0]}-{spans[-1][1]}', check='hold_undeclared', side=side,
                                interval=[int(spans[0][0]), int(spans[-1][1])], intervals=[[int(a), int(b)] for a, b in spans],
                                frames=int(bare.sum()), worst=float(bare.sum()), unit='frames', tier='contact',
                                route=(f'The semantics say the {side} hand holds on these frames, but no hand track covers '
                                       'them: no contact was declared, so the fit holds the hand to nothing there (the old '
                                       'grip search does not take over frames of a clip whose hands were written as '
                                       'sequences). Where the hand is on the object, add a line for these frames in handseq '
                                       '(or extend the neighbouring line), solve and check, and run humanfit again; where it '
                                       'is not, correct the semantics. To let the old grip search fit them instead, run '
                                       'humanfit with {"uncovered_holds": "grips"}.')))
    return out
