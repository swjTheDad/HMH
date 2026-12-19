"""Adapters for source screening, native hand plans and the final SMPL-X skin.

Final contact is measured on every frame, including frames the plan calls free.
No contact target, anchor weight or semantic label gates that measurement.
"""
import json
from pathlib import Path
import shutil
import time

import numpy as np

from ..video_task.contract import bound
from ..workflow.io import read, write
from .source import DIGITS, SIDES


def screen(observations, readings, source_size, output):
    """Source reader/mask cues for window selection, never independent truth."""
    from ..humanfit.hands import curls
    with np.load(observations, allow_pickle=False) as z:
        masks, people, frame_ids = z['masks'] > 0, z['people'] > 0, z['frame_ids'].astype(int)
    n = len(masks)
    factor = np.asarray(source_size) / masks.shape[:0:-1]
    centre, size = np.full((n, 2), np.nan), np.full(n, np.nan)
    for i, mask in enumerate(masks):
        y, x = np.nonzero(mask)
        if len(x):
            centre[i] = [x.mean(), y.mean()] * factor
            size[i] = np.sqrt(len(x) * np.prod(factor))
    position = np.full((n, 2, 2), np.nan)
    opening = np.full((n, 2, 5), np.nan)
    visible = np.full((n, 2), np.nan)
    lookup = {int(f): i for i, f in enumerate(frame_ids)}
    for item in read(readings)['items']:
        if item.get('basis') != 'source_frame' or item['frame'] not in lookup:
            continue
        f, s = lookup[item['frame']], SIDES.index(item['side'])
        box = np.asarray(item['bbox_xyxy'], float)
        position[f, s] = ((box[:2] + box[2:]) / 2 - centre[f]) / size[f]
        lo = np.maximum(0, np.floor(box[:2] / factor)).astype(int)
        hi = np.minimum(masks.shape[:0:-1], np.ceil(box[2:] / factor)).astype(int)
        if np.all(hi > lo):
            roi = people[f, lo[1]:hi[1], lo[0]:hi[0]] & ~masks[f, lo[1]:hi[1], lo[0]:hi[0]]
            visible[f, s] = float(roi.mean()) * float(item['confidence'])
        with np.load(item['prediction'], allow_pickle=False) as z:
            if 'joints_input_camera' in z:
                curl = curls(z['joints_input_camera'])
                opening[f, s] = [sum(curl[d]) for d in DIGITS]
    relative = np.full((n, 2), np.nan)
    relative[1:] = np.linalg.norm(np.diff(position, axis=0), axis=2) / np.diff(frame_ids)[:, None]
    np.savez_compressed(output, frame_ids=frame_ids, relative_motion=relative, finger_open=opening, visibility=visible)
    write(Path(output).with_suffix('.json'), dict(observations=bound(observations), readings=bound(readings),
          role='window selection only; reader confidence does not establish physical visibility or contact'))
    return str(output)


def plan_claims(lines, n):
    """Native line grammar, including explicit free gaps and uncertain fingers."""
    from ..humanfit.handseq.spec import compile_line, is_free
    claims = {s: [dict(side=s, span=[f, f], state='free', contact=False) for f in range(n)] for s in SIDES}
    used = set()
    for line in lines:
        spec = compile_line(line)
        side = line['hand']
        a, b = spec['span']
        if side not in SIDES or not 0 <= a <= b < n:
            raise ValueError('Native line is outside the source timeline')
        for f in range(a, b + 1):
            if (side, f) in used:
                raise ValueError('Native hand lines overlap')
            used.add((side, f))
            if is_free(line):
                continue
            claims[side][f] = dict(side=side, span=[f, f], state='contact', contact=True,
                  **({'facing': line['facing']} if line.get('facing') else {}),
                  motion=line.get('motion', 'surface'), body_parts=[c['part'] for c in spec['contacts']],
                  regions=sorted({c['region'] for c in spec['contacts']}),
                  part_regions={c['part']: [c['region']] for c in spec['contacts']}, parts_exhaustive=False)
    return [c for s in SIDES for c in claims[s]]


def ray_depth_order(local_points, pose, surface, scale, near_mm=3.):
    """Ray-cast Z-buffer depth relation from the camera origin (0,0,0) through `local_points` (object frame) onto
    the object mesh `surface`, evaluated on the front-most hand surface per angular ray bin so far-side wrapped fingers
    on a cylinder/edge never outvote the camera-visible front dorsum."""
    pts = np.asarray(local_points, float)
    if len(pts) == 0:
        return None
    cam_pts = pts @ pose[:3, :3].T + pose[:3, 3]
    if np.median(cam_pts[:, 2]) <= 1e-4:
        return None
    origin = -pose[:3, :3].T @ pose[:3, 3]
    rays = pts - origin
    d_hand = np.linalg.norm(rays, axis=1)
    dirs = rays / np.maximum(d_hand[:, None], 1e-9)
    d_obj = surface.hits(origin, dirs)
    in_front_cam = cam_pts[:, 2] > 1e-4
    if not in_front_cam.any():
        return None
    all_uv_ang = cam_pts[in_front_cam, :2] / cam_pts[in_front_cam, 2:3]
    nb_all = len(np.unique(np.floor(all_uv_ang / 0.012).astype(np.int64), axis=0))
    valid = np.isfinite(d_obj) & (d_obj > 1e-4) & in_front_cam
    if int(valid.sum()) < max(4, len(pts) // 8):
        return None
    uv_ang = cam_pts[valid, :2] / cam_pts[valid, 2:3]
    bins = np.floor(uv_ang / 0.012).astype(np.int64)
    _, inv = np.unique(bins, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    nb = int(inv.max()) + 1
    front_hand = np.full(nb, np.inf)
    front_obj = np.full(nb, np.inf)
    np.minimum.at(front_hand, inv, d_hand[valid])
    np.minimum.at(front_obj, inv, d_obj[valid])
    delta_mm = (front_hand - front_obj) / max(float(scale), 1e-9) * 1000.
    if len(delta_mm) < 2:
        return None
    if np.mean(delta_mm <= near_mm + 1.5) >= 0.65:
        return 'hand_in_front'
    if nb >= 0.5 * max(nb_all, 1) and np.mean(delta_mm > max(2.0 * near_mm, 8.0)) >= 0.65:
        return 'object_in_front'
    return None


def palm_facing_camera(centre_cam, side, wrist_R_cam=None, joints_f=None, palm_local=None, cos_min=0.25):
    """Camera-facing orientation (`'palm'` or `'back'`, else None when edge-on) of a posed hand in camera space."""
    c_norm = float(np.linalg.norm(centre_cam))
    if c_norm <= 1e-6:
        return None
    palm_cam = None
    if wrist_R_cam is not None:
        p_loc = np.array([0., -1., 0.]) if palm_local is None else np.asarray(palm_local, float)
        palm_cam = wrist_R_cam @ p_loc
    elif joints_f is not None:
        # Fallback MCP cross-product when rotvec is unavailable: wrist -> middle MCP x (pinky -> index MCP)
        wrist, idx_mcp, mid_mcp, pnk_mcp = ((20, 25, 28, 31) if side == 'left' else (21, 40, 43, 46))
        sgn = 1.0 if side == 'left' else -1.0
        n_vec = sgn * np.cross(joints_f[mid_mcp] - joints_f[wrist], joints_f[idx_mcp] - joints_f[pnk_mcp])
        n_norm = float(np.linalg.norm(n_vec))
        if n_norm > 1e-8:
            palm_cam = n_vec / n_norm
    if palm_cam is None:
        return None
    cos_val = float(-(palm_cam @ centre_cam) / c_norm)
    if abs(cos_val) >= cos_min:
        return 'palm' if cos_val > 0 else 'back'
    return None


def track_claims(tracks, n, scene=None):
    """Read the contact activity, hold intervals, and (when `scene` is provided) physical facing & ray-cast occlusion
    order of the tracks actually fitted."""
    from ..humanfit.handtrack import load_tracks, spec_lines, CONTACT
    from ..humanfit.objects import Geometry
    from ..humanfit.handseq.solver import O
    result = {s: [dict(side=s, span=[f, f], state='free', contact=False) for f in range(n)] for s in SIDES}
    refs = []
    clip = scene.clip if scene is not None else None
    geo = (Geometry(*(getattr(clip, 'contact', None) or (clip.object_vertices, clip.object_faces)))
           if clip is not None else None)
    for track in load_tracks(tracks, n=n):
        refs += [bound(track.path), bound(Path(track.path).with_suffix('.json'))]
        holds = track.meta.get('solver', {}).get('record', {}).get('holds', [])
        specs = spec_lines(track.meta)
        scale_s = float(track.meta.get('scale_s', scene.s if scene is not None else 1.0))
        hand = scene.body.hands[track.side] if scene is not None and track.side in scene.body.hands else None
        posed_skin = None
        if hand is not None and clip is not None and 'rows' in track.arrays:
            import torch
            valid_mask = np.asarray(track.arrays['valid'], bool)
            if valid_mask.any():
                t32 = lambda a: torch.as_tensor(np.asarray(a), device=hand.device, dtype=torch.float32)
                with torch.no_grad():
                    placed_all = hand.place(
                        t32(track.arrays['rows']), t32(track.arrays['rotation']), t32(track.arrays['position']), scale_s
                    )[0].cpu().numpy()
                posed_skin = placed_all
        rest_pts = getattr(hand, 'rest_vertices', None)
        for i, f in enumerate(track.arrays['frame_ids']):
            f = int(f)
            row = dict(side=track.side, span=[f, f], state='unknown', contact=None)
            if track.arrays['valid'][i]:
                active = [c for j, c in enumerate(track.meta['contacts'])
                          if track.arrays['contact_active'][i, j] and 'relation' not in c and c['mode'] != 'free']
                holding = any(h['frames'][0] <= f <= h['frames'][1] for h in holds)
                declared = next((s.get('motion') for s in specs if s['span'][0] <= f <= s['span'][1]), None)
                row.update(state='contact' if active else 'free', contact=bool(active),
                           motion=declared or ('hold' if holding else 'surface'), parts_exhaustive=False,
                           part_regions={c['part']: [c['region']] for c in active},
                           body_parts=[c['part'] for c in active], regions=sorted({c['region'] for c in active}))
                if clip is not None and 0 <= f < clip.n:
                    pose = clip.object_pose[f]
                    R_obj = track.arrays['rotation'][i].astype(float)
                    p_obj = track.arrays['position'][i].astype(float)
                    R_cam = pose[:3, :3] @ R_obj
                    local_pts = (posed_skin[i] if posed_skin is not None else
                                 ((rest_pts * scale_s) @ R_obj.T + p_obj) if rest_pts is not None else p_obj[None])
                    centre_cam = (local_pts @ pose[:3, :3].T + pose[:3, 3]).mean(0)
                    order = ray_depth_order(local_pts, pose, clip.surface_at(f, geo), scale_s, CONTACT.gap_mm)
                    if order:
                        row['occlusion_order'] = order
                    cos_cut = O['facing_cos'] if active else max(float(O['facing_cos']), 0.32)
                    facing = palm_facing_camera(centre_cam, track.side, wrist_R_cam=R_cam,
                                                palm_local=getattr(hand, 'palm_normal', None), cos_min=cos_cut)
                    if facing == 'palm' and 'palm' in row['body_parts'] and order == 'object_in_front':
                        facing = None
                    if facing:
                        row['facing'] = facing
            result[track.side][f] = row
    return [c for s in SIDES for c in result[s]], refs


def handseq_claims(bench, paths, annotation, region_map=None):
    """Add measurements at the independent source samples to finished track claims."""
    from .source import validate_annotation
    from ..humanfit.handtrack import CONTACT, patches
    from ..humanfit.handseq.checks import object_depth
    from ..humanfit.handseq.solver import O
    from scipy.spatial import cKDTree
    import torch

    claims, _ = track_claims(list(paths.values()), len(bench.K))
    observed = validate_annotation(annotation)[0]['events']
    samples = {(e['side'], f): e for e in observed if e['visibility'] != 'occluded' for f in e['source_frames']}
    by_frame = {(c['side'], c['span'][0]): c for c in claims}
    depth_frames = sorted({f for (_, f), e in samples.items() if e.get('occlusion_order') not in (None, 'unknown')})
    depth = dict(zip(depth_frames, object_depth(bench, depth_frames))) if depth_frames else {}
    tree = cKDTree(bench.regions.points) if region_map else None
    for side, path in paths.items():
        with np.load(path, allow_pickle=False) as z:
            i = [j for j, f in enumerate(z['frame_ids']) if (side, int(f)) in samples and z['valid'][j]]
            if not i:
                continue
            f = z['frame_ids'][i]
            rows, R, p = (z[k][i] for k in ('rows', 'rotation', 'position'))
        hand = bench.body.hands[side]
        tensor = lambda x: torch.as_tensor(x, device=hand.device, dtype=torch.float32)
        with torch.no_grad():
            placed, joints = hand.place(tensor(rows), tensor(R), tensor(p), bench.s)
            skin = placed.cpu().numpy()
            motion = joints[:, [0, *range(16, 21)]].cpu().numpy() * 1000 / bench.s
        pose = bench.poses[f]
        camera = np.einsum('tij,tnj->tni', pose[:, :3, :3], skin) + pose[:, None, :3, 3]
        centre = camera.mean(1)
        palm = (pose[:, :3, :3] @ R) @ hand.palm_normal
        facing = -(palm * centre).sum(1) / np.linalg.norm(centre, axis=1).clip(1e-9)
        patchset = patches(hand) if tree is not None else None
        for j, frame in enumerate(f):
            row = by_frame[side, int(frame)]
            row['motion_points_object_mm'] = motion[j].tolist()
            if abs(facing[j]) >= O['facing_cos']:
                row['facing'] = 'palm' if facing[j] > 0 else 'back'
            if frame in depth:
                order = projected_depth_order(camera[j], bench.K[frame], depth[frame], CONTACT.gap_mm * bench.s / 1000)
                if order:
                    row['occlusion_order'] = order
            if patchset is not None and row['contact']:
                points = {}
                for part in row['body_parts']:
                    xyz = patchset[part].sample(skin[j])
                    distance, index = tree.query(xyz)
                    points[part] = sorted(set(index[distance <= CONTACT.gap_mm * bench.s / 1000].tolist()))
                row['part_surface_samples'] = points
    return claims


def projected_depth_order(camera, K, depth, clearance):
    image = camera @ K.T
    uv = np.rint(image[:, :2] / image[:, 2:].clip(1e-6)).astype(int)
    w, h = depth.shape[::-1]
    inside = (camera[:, 2] > 0) & np.all((uv >= 0) & (uv < [w, h]), axis=1)
    if not inside.any():
        return None
    x, y = uv[inside].T
    all_pix_n = len(np.unique(np.c_[x // 3, y // 3], axis=0))
    hit = depth[y, x]
    over = hit > 0
    if int(over.sum()) < max(4, len(camera) // 10):
        return None
    pix = np.c_[x[over] // 3, y[over] // 3]
    _, inv = np.unique(pix, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    front_hand = np.full(int(inv.max()) + 1, np.inf)
    front_obj = np.full(int(inv.max()) + 1, np.inf)
    np.minimum.at(front_hand, inv, camera[inside, 2][over])
    np.minimum.at(front_obj, inv, hit[over])
    delta = front_hand - front_obj
    if len(delta) < 2:
        return None
    if len(delta) >= 0.5 * max(all_pix_n, 1) and np.mean(delta > clearance) >= .7:
        return 'object_in_front'
    if np.mean(delta < -clearance) >= .7:
        return 'hand_in_front'
    return None


def region_masks(regions):
    names = [f'F{i + 1}' for i in range(len(regions.planes))]
    names += regions.describe()['edges'] + [f'B{i + 1}' for i in range(regions.o['bands'])]
    if regions.part_of is not None:
        names += [f'P{p}' for p in sorted(np.unique(regions.part_of))]
    result = {}
    for name in names:
        try:
            result[name] = np.flatnonzero(regions.mask(name)).tolist()
        except ValueError:
            pass  # A band containing no surface cannot locate a contact.
    return result


def load_scene(run, output, device='cuda'):
    from ..humanfit.body import load_body_or_archived
    from ..humanfit.clip import Clip
    from ..humanfit.boards import Scene
    from ..humanfit.pipeline import parts_motion
    summary = read(Path(run) / 'summary.json')
    sources, options = summary['clip']['sources'], summary['options']
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    # Reuse the native cache, whose own extractor verifies its source/box key.
    # This audit requires no new hand/body model inference.
    cached = Path(run) / 'keypoints.npz'
    if cached.is_file() and not (output / cached.name).is_file():
        shutil.copyfile(cached, output / cached.name)
    clip = Clip.from_session(sources['session'], sources['object_motion'], output, options.get('depth'),
                             sources.get('parts', False), options.get('contact_mesh'),
                             options.get('recover', False), options.get('complete_legs', False), need_keypoints=False)
    with np.load(Path(run) / 'motion.npz', allow_pickle=False) as z:
        motion = dict(z)
    if not np.array_equal(motion['frame_ids'], np.arange(clip.n)):
        raise ValueError('Final SMPL-X needs the complete native source timeline')
    if 'shape' in motion:
        clip.betas = motion['shape'][0]
    body = load_body_or_archived(clip, motion, device)
    clip.strap_lines, clip.strap_gaps = parts_motion(Path(run) / 'parts_motion.npz')
    return Scene(clip, body, motion), motion, summary


def final_claims(scene, motion, regions):
    """Plan-independent patch distances, digit articulation, palm/back camera facing, and ray-cast hand/object
    occlusion order from final geometry.

    Existing shared surface/area tolerances define contact and a wider uncertain
    band. A point close to a mesh is a geometric candidate, not a source verdict.
    """
    from scipy.spatial import cKDTree
    from ..humanfit.body import WRISTS, fk_rotations
    from ..humanfit.handtrack import patches, touch_k, CONTACT
    from ..humanfit.handseq.solver import O
    from ..humanfit.audit import TOLERANCES
    from ..humanfit.objects import Geometry
    from ..humanfit.hands import curls, openpose_of_body
    clip = scene.clip
    geo = Geometry(*(getattr(clip, 'contact', None) or (clip.object_vertices, clip.object_faces)))
    tree = cKDTree(regions.points)
    scale = float(motion['global_scale'])
    near, far = CONTACT.gap_mm, TOLERANCES['deep_mm']
    G_R = fk_rotations(motion['rotvec']) if 'rotvec' in motion else None
    names = ['palm'] + [f'{d}.{kind}.{k}' for d in DIGITS for kind in ('pad', 'side', 'back') for k in range(3)]
    claims = []
    for side in SIDES:
        hand = scene.body.hands[side]
        patchset = patches(hand)
        cam_hand = motion['vertices_camera'][:, hand.vertices]
        local = np.einsum('nji,npj->npi', clip.object_pose[:, :3, :3],
                          cam_hand - clip.object_pose[:, None, :3, 3])
        samples, retained, counts = [], [], []
        for name in names:
            try:
                patch = patchset[name]
            except ValueError:
                continue
            samples.append(patch.sample(local))
            retained.append(name)
            counts.append(touch_k(patch))
        skin = np.stack(samples, axis=1)
        gaps = np.empty(skin.shape[:-1])
        surfaces = [clip.surface_at(f, geo) for f in range(clip.n)]
        for f in range(clip.n):
            gaps[f] = surfaces[f].distance(skin[f].reshape(-1, 3)).reshape(skin.shape[1:-1]) / scale * 1000
        # Absolute distance excludes deep penetration being counted as contact.
        patch_gaps = np.stack([np.sort(np.abs(gaps[:, i]), axis=-1)[:, k - 1] for i, k in enumerate(counts)], axis=1)
        wrist_idx = WRISTS[side]
        palm_loc = getattr(hand, 'palm_normal', None)
        for f in range(clip.n):
            gap = float(patch_gaps[f].min())
            penetration_mm = round(float(max(0., -gaps[f].min())), 3)
            touching = patch_gaps[f] <= near
            parts = [retained[i] for i in np.flatnonzero(touching)]
            absent = [p for p in ('palm', *DIGITS) if all(patch_gaps[f, i] >= far for i, name in enumerate(retained)
                       if name == p or name.startswith(p + '.'))]
            indices = tree.query(skin[f][np.abs(gaps[f]) <= near])[1].astype(int).tolist() if touching.any() else []
            by_part = {retained[i]: sorted(set(tree.query(skin[f, i][np.abs(gaps[f, i]) <= near])[1].astype(int).tolist()))
                       for i in np.flatnonzero(touching)}
            cu = curls(motion['joints_camera'][f, openpose_of_body(side)])
            # Only internal phalange bends: wrist direction must not turn a straight finger into a fist.
            # Far from the target object (free relaxed hand), 25..100 deg is neutral relaxation rather than stiff flat open.
            flex = {d: float(sum(cu[d][1:])) for d in DIGITS}
            open_cut = 45. if gap < far else 25.
            fingers = {d: 'open' if v < open_cut else 'curled' if v > 100. else 'unknown' for d, v in flex.items()}
            known = bool(motion.get('human_valid', np.ones(clip.n, bool))[f])
            row = dict(side=side, span=[f, f], contact=(gap <= near if gap <= near or gap >= far else None) if known else None,
                  state='unknown', gap_mm=round(gap, 3), penetration_mm=penetration_mm,
                  body_parts=parts, parts_exhaustive=True,
                  absent_body_parts=absent,
                  surface_samples=sorted(set(indices)), fingers=fingers if known else {}, finger_flex_deg=flex if known else {},
                  part_surface_samples=by_part,
                  motion_points_object_mm=(np.einsum('ji,pj->pi', clip.object_pose[f, :3, :3],
                      motion['joints_camera'][f, openpose_of_body(side)] - clip.object_pose[f, :3, 3]) / scale * 1000).tolist(),
                  regions=[], motion='unknown')
            if known:
                order = ray_depth_order(local[f], clip.object_pose[f], surfaces[f], scale, near)
                if order:
                    row['occlusion_order'] = order
                cos_cut = O['facing_cos'] if touching.any() else max(float(O['facing_cos']), 0.32)
                facing = palm_facing_camera(
                    cam_hand[f].mean(0), side,
                    wrist_R_cam=(G_R[f, wrist_idx] if G_R is not None else None),
                    joints_f=motion['joints_camera'][f],
                    palm_local=palm_loc,
                    cos_min=cos_cut,
                )
                if facing:
                    row['facing'] = facing
            claims.append(row)
    return claims, dict(contact_mm=near, separated_mm=far, finger_open_deg=45., finger_curled_deg=100., finger_static_deg=15.,
                        facing_cos=O['facing_cos'], occlusion_ray_cast=True,
                        all_source_frames=True, semantic_gating=False, samples_per_patch=int(skin.shape[2]))


def snapshot(session, output, run=None, lines=None, device='cuda'):
    """Export the native state without modifying the inspected session or delivery."""
    from ..video_task.session import result, load
    from ..humanfit.regions import Regions
    started = time.monotonic()
    session = Path(session).resolve()
    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    handoff = read(session / 'input.json')
    stage = load(session)['stages']['semantics']
    semantics = result(session, 'semantics')
    n = handoff['frames']['frame_count']
    layers = dict(semantics=[dict(side=s, span=[c['start'], c['end']], state=c['state'])
                              for s in SIDES for c in semantics['hands'][s]])
    refs = [bound(session / 'input.json'), bound(stage['record'])]
    masks, settings = {}, {}
    if run:
        run = Path(run).resolve()
        scene, motion, summary = load_scene(run, out / 'cache', device)
        regions = Regions(scene.clip.object_vertices, scene.clip.object_faces, float(motion['global_scale']))
        masks = region_masks(regions)
        layers['smplx'], settings = final_claims(scene, motion, regions)
        tracks = summary['options'].get('hand_tracks')
        if tracks:
            layers['handseq'], track_refs = track_claims(tracks, n, scene=scene)
            refs += track_refs
        sources = summary['clip']['sources']
        refs += [bound(run / 'summary.json'), bound(run / 'motion.npz'), bound(sources['object_motion']), bound(sources['mesh'])]
        write(out / 'regions.json', regions.describe())
    if lines:
        layers['handseq'] = plan_claims(read(lines), n)
        refs.append(bound(lines))
    data = dict(schema='contact-delivery-snapshot/v1', source_sha256=handoff['video']['sha256'], frame_count=n,
                session=str(session), run=str(run) if run else None, inputs=refs, layers=layers,
                region_masks=masks, settings=settings, finger_static_deg=15., seconds=time.monotonic() - started)
    write(out / 'snapshot.json', data)
    return dict(snapshot=bound(out / 'snapshot.json'), layers=list(layers), seconds=data['seconds'])


def boards(comparison, output, selected=None, device='cuda'):
    """Source / fitted overlay in identical source crops, plus a true non-source view."""
    import cv2
    from ..video_task.contract import verify
    from ..video_frames import read_frames
    from .source import validate_annotation
    report = read(comparison)
    verify(report['snapshot'])
    data = read(report['snapshot']['path'])
    for ref in data['inputs']:
        verify(ref)
    if not data.get('run'):
        raise ValueError('Overlay boards require a final SMPL-X run; source-only plan comparison remains available')
    a, packet = validate_annotation(report['annotation']['path'])
    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    scene, _, _ = load_scene(data['run'], out / 'cache', device)
    findings = [f for f in report['findings'] if selected is None or f['id'] in selected]
    if selected and set(selected) != {f['id'] for f in findings}:
        raise ValueError('Unknown contradiction ID')
    sample_ids = sorted({f['source_frames'][k] for f in findings for k in {0, len(f['source_frames']) // 2, len(f['source_frames']) - 1}})
    if not sample_ids:
        sample_ids = sorted({e['source_frames'][0] for e in a['events']})[:3]
        findings = [dict(id='coverage', source_frames=sample_ids, side='right', field='coverage')]
    # Original frames always decoded by the shared exact-index reader.
    scene._frames = read_frames(scene.clip.video, sample_ids)
    local = next((r for r in packet['images'] if r.get('bbox_xyxy')), None)
    box = local['bbox_xyxy'] if local else [0, 0, *packet['size']]
    images = []
    for finding in findings:
        rows = []
        ids = finding['source_frames']
        for f in sorted({ids[0], ids[len(ids) // 2], ids[-1]}):
            original = scene.source(f, box=box, height=360, alpha=0)
            overlay = scene.source(f, box=box, height=360, alpha=.5)
            # Full meshes are retained: no front-object faces are removed to expose a hand.
            other = scene.arm_close(f, finding['side'], size=360)[1]
            head = np.full((24, original.shape[1] * 2 + 360, 3), 25, np.uint8)
            text = f"f{f} {finding['side']} {finding['field']} | source / same crop overlay / non-source view"
            cv2.putText(head, text, (5, 17), cv2.FONT_HERSHEY_SIMPLEX, .43, (255, 255, 255), 1)
            rows.append(np.concatenate([head, np.concatenate([original, overlay, other], axis=1)]))
        path = out / (finding['id'] + '.jpg')
        cv2.imwrite(str(path), np.concatenate(rows), [cv2.IMWRITE_JPEG_QUALITY, 94])
        images.append(dict(**bound(path), finding=finding['id']))
    write(out / 'boards.json', dict(comparison=bound(comparison), images=images, bbox_xyxy=box, visual_acceptance=False))
    return dict(manifest=str(out / 'boards.json'), images=images)


def region_board(snapshot_path, expressions, output, frame, box=None, device='cuda'):
    """Inspect explicit region correspondence, including the invisible opposite face."""
    import cv2
    from scipy.spatial import cKDTree
    from ..humanfit.regions import Regions
    from ..humanfit.render import render, look_at
    from ..humanfit.boards import upward
    from ..video_frames import read_frames
    from ..video_task.contract import verify
    data = read(snapshot_path)
    for ref in data['inputs']:
        verify(ref)
    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    scene, motion, _ = load_scene(data['run'], out / 'cache', device)
    clip = scene.clip
    if not 0 <= frame < clip.n:
        raise ValueError('Region inspection frame outside source')
    regions = Regions(clip.object_vertices, clip.object_faces, float(motion['global_scale']))
    centres = regions.vertices[regions.faces].mean(1)
    nearest = cKDTree(regions.points).query(centres)[1]
    source = read_frames(clip.video, [frame])[frame]
    K = clip.K[frame].copy(); K[:2] *= clip.frame_size[0] / clip.size[0]
    vertices = clip.to_camera(frame, regions.vertices)
    uv = vertices @ K.T; uv = uv[:, :2] / uv[:, 2:]
    if box is None:
        lo = np.maximum(0, uv.min(0) - 30)
        hi = np.minimum(clip.frame_size, uv.max(0) + 30)
        box = np.r_[lo, hi].astype(int).tolist()
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= clip.frame_size[0] and 0 <= y0 < y1 <= clip.frame_size[1]):
        raise ValueError('Region crop outside source')
    scale = 400 / (y1 - y0)
    crop = lambda im: cv2.resize(im[y0:y1, x0:x1], (round((x1 - x0) * scale), 400))
    up = upward(clip, frame)
    toward = -vertices.mean(0); toward /= np.linalg.norm(toward)
    across = np.cross(up, toward); across /= np.linalg.norm(across)
    Kv = np.array([[880., 0, 200.], [0, 880., 200.], [0, 0, 1.]])
    rows = []
    for expression in expressions:
        own = regions.mask(expression)[nearest]
        mesh = [(vertices, regions.faces[~own], (.65, .65, .65)),
                (vertices, regions.faces[own], (.95, .25, .15))]
        over = render(mesh, K, np.eye(3), np.zeros(3), clip.frame_size, device, background=source, alpha=.55)
        views = []
        for direction in (across, -across + up):
            distance = max(np.ptp(vertices, axis=0).max() * 4, .1)
            R, t = look_at(vertices.mean(0), direction, distance, up)
            views.append(render(mesh, Kv, R, t, (400, 400), device))
        images = np.concatenate([crop(source), crop(over), *views], axis=1)
        head = np.full((24, images.shape[1], 3), 25, np.uint8)
        cv2.putText(head, f'f{frame} region {expression}: source / overlay / two non-source views',
                    (6, 17), cv2.FONT_HERSHEY_SIMPLEX, .46, (255, 255, 255), 1)
        rows.append(np.concatenate([head, images]))
    path = out / 'regions.jpg'
    cv2.imwrite(str(path), np.concatenate(rows), [cv2.IMWRITE_JPEG_QUALITY, 95])
    write(out / 'manifest.json', dict(snapshot=bound(snapshot_path), image=bound(path),
          expressions=expressions, frame=frame, bbox_xyxy=box, visual_acceptance=False))
    return dict(image=bound(path), manifest=str(out / 'manifest.json'))
