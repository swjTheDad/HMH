"""Where each holding hand's fingertips touch the object: the contact a robot hand takes from the motion.

human2robot's X-Hand (on G1) takes per hand the 16 MANO-order joints, the 5 fingertips and the hand's skin as its
posture, and per fingertip an anchor on the object's surface (object frame) with a 0-1 weight. It solves its own hand
onto the anchors and settles the contact physically (its palm and fingertips are what touch): it does not use the human
skin to the millimetre. So the contact the data carries is the anchors, and they come from the grips, the decision
(the keys an agent accepted on the workbench, else the grip search's): each fingertip of a grip within TOUCH_MM of the
surface is anchored at its nearest surface point, and holds there over the grip's frames (a hand that holds does not
slip). Frames between two grips (a regrip), approach and release carry none; touch frames carry them as far as the
grip's digits are needed there (schedule's digits against the grip's).

A fitted hand keeps its contact when its anchored fingertips stay where its grip has them: within TOUCH_MM while it
grasps, FAR_MM while it only touches (the fingers opening out of the grip or closing into it). Measured from the grip's
own tips, not from the anchors: a grip's fingertip may be anchored up to TOUCH_MM off the surface (fingers draped over
an edge, their pads on it), and a hand that keeps it there keeps the contact.
"""
import numpy as np
import torch

from .body import DIGITS, HANDS, TIPS
from .clip import GRASP
from .handtrack import holding as holding_state

TOUCH_MM, FAR_MM = 12., 30.     # human2robot's mop adapter: full weight within 12 mm of the surface, none beyond 30 mm
TIP_IDS = {side: [TIPS[side][d] for d in DIGITS] for side in HANDS}
MANO_JOINTS = {'left': [20] + list(range(25, 40)), 'right': [21] + list(range(40, 55))}   # wrist, then SMPL-X's finger order


def owners(grips, targets, n):
    """Per side, per frame: the index (into grips) of the grip whose frames those are, -1 for none. A grip owns the
    holding frames from its first to its last stop (the schedule's 'stops', else its keys' span); the first grip of a
    holding interval also those before it, the last those after it; frames between two grips are a regrip."""
    out = {}
    for side in HANDS:
        owner = np.full(n, -1)
        holding = holding_state(targets[side]) & ~np.asarray(targets[side].get('coverage', np.zeros(n, bool)))
        mine = [(i, g) for i, g in enumerate(grips) if g['side'] == side and not g.get('strap')]
        for interval in sorted({tuple(g['holding']) for _, g in mine}):
            group = sorted(((i, g) for i, g in mine if tuple(g['holding']) == interval), key=lambda x: x[1]['span'][0])
            stops = [g.get('stops') or sorted(set(g['span'])) for _, g in group]
            for f in range(interval[0], interval[1] + 1):
                if not holding[f]:
                    continue
                inside = [k for k, st in enumerate(stops) if st[0] <= f <= st[-1]]
                k = inside[0] if inside else 0 if f < stops[0][0] else len(stops) - 1 if f > stops[-1][-1] else None
                if k is not None:
                    owner[f] = group[k][0]
        out[side] = owner
    return out


def grip_anchors(clip, body, geometry, grips, targets, size):
    """Per side: anchors (n, 5, 3) object frame (scene units), the grip's fingertips there (n, 5, 3), weights (n, 5),
    grip (n,) the owning grip (-1 none), thumb to pinky."""
    import trimesh
    s, n = body.scale * size, clip.n
    mesh = trimesh.Trimesh(geometry.vertices, geometry.faces, process=False)
    owner = owners(grips, targets, n)
    out = {}
    for side in HANDS:
        hand = body.hands[side]
        f32 = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=hand.device)
        anchors, held, weights = np.zeros((n, 5, 3)), np.zeros((n, 5, 3)), np.zeros((n, 5))
        for i in np.unique(owner[side][owner[side] >= 0]):
            g, frames = grips[i], owner[side] == i
            with torch.no_grad():
                _, joints = hand.place(f32(g['fingers'])[None], f32(g['rotation'])[None], f32(g['position'])[None], s)
            tips = joints[0, 16:].cpu().numpy().astype(float)                        # the fingertip vertices
            near = geometry.distance(tips) / s * 1000 <= TOUCH_MM                      # inside counts as touching
            anchors[frames], held[frames] = trimesh.proximity.closest_point(mesh, tips)[0], tips
            share = np.clip(np.nan_to_num(np.asarray(targets[side]['digits'], float)[frames]) / max(g.get('min_digits', 3), 1), 0, 1)
            weights[frames] = near[None] * share[:, None]
        out[side] = dict(anchors=anchors, tips=held, weights=weights, grip=owner[side])
    return out


def rows(clip, motion, held, targets, s):
    """Per frame and side (nan where the hand has no grip): anchored fingertips where their grip has them (within
    TOUCH_MM grasping, FAR_MM touching), how many must be (the grip's digits needed there, the palm being one of them, at
    most the anchored ones) and how far the anchored tips moved from the grip's (median, mm)."""
    out, n = {}, clip.n
    V = motion['vertices_camera']
    for side in HANDS:
        on, needed, gap = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
        holding = holding_state(targets[side])
        available = (np.asarray(held[side]['weights']) > 0).sum(1)
        # Regrips and straps deliberately have no owner; they still expose a fingertip export gap.
        out[f'{side}_tips_available'] = np.where(holding, available, np.nan)
        out[f'{side}_tips_uncovered'] = holding & (available == 0)
        frames = np.flatnonzero(held[side]['grip'] >= 0)
        if len(frames):
            P = clip.object_pose[frames]
            local = np.einsum('nji,npj->npi', P[:, :3, :3], V[frames][:, TIP_IDS[side]] - P[:, None, :3, 3])
            dist = np.linalg.norm(local - held[side]['tips'][frames], axis=-1) / s * 1000
            anchored = held[side]['weights'][frames] > 0
            reach = np.where(np.isin(clip.hands[side][frames], GRASP), TOUCH_MM, FAR_MM)
            on[frames] = ((dist <= reach[:, None]) & anchored).sum(1)
            digits = np.nan_to_num(np.asarray(targets[side]['digits'], float)[frames], nan=3.)
            needed[frames] = np.minimum(anchored.sum(1), np.maximum(1, digits - 1))
            gap[frames] = [np.median(d[a]) if a.any() else np.nan for d, a in zip(dist, anchored)]
        out[f'{side}_tips'], out[f'{side}_tips_needed'], out[f'{side}_tips_moved_mm'] = on, needed, gap
    return out


def save(path, held, object_scale, body):
    """The anchors of a run (OUT/anchors.npz): object frame in scene units, the object's scale (mesh units to scene), and
    per side the hand's skin (the vertices its wrist and fingers move, and their faces) for export."""
    skins = {}
    if getattr(body, 'model', None) is not None:
        weights = body.model.lbs_weights.detach().cpu().numpy()
        for side in HANDS:
            skin = np.flatnonzero(weights[:, MANO_JOINTS[side]].sum(1) > .01)
            remap = np.full(len(weights), -1); remap[skin] = np.arange(len(skin))
            skins.update({f'{side}_skin_ids': skin, f'{side}_skin_faces': remap[body.faces[(remap[body.faces] >= 0).all(1)]]})
    else:
        for side in HANDS:
            skin = np.asarray(body.hands[side].whole_vertices, np.int64)
            remap = np.full(body.n_vertices, -1, np.int64); remap[skin] = np.arange(len(skin))
            skins.update({f'{side}_skin_ids': skin, f'{side}_skin_faces': remap[body.faces[(remap[body.faces] >= 0).all(1)]]})
    np.savez_compressed(path, object_scale=float(object_scale), tip_vertex_ids=np.array([TIP_IDS[s] for s in HANDS]), **skins,
                        **{f'{side}_{k}': v for side in HANDS for k, v in held[side].items()})


def draft_anchors(path, clip, motion, object_scale, body):
    """Project each frame's posed fingertips onto the object mesh (weighted by semantic holding & proximity) so early
    whole-clip joint drafts immediately emit `human_hands.npz` and `contact_targets.npz` in the standard robot schema."""
    import trimesh
    from .objects import Geometry
    n = clip.n
    s = float(motion['global_scale'])
    geo = Geometry(*(getattr(clip, 'contact', None) or (clip.object_vertices, clip.object_faces)))
    mesh = trimesh.Trimesh(geo.vertices, geo.faces, process=False)
    held = {}
    for side in HANDS:
        tips_cam = np.asarray(motion['vertices_camera'][:, TIP_IDS[side]], float)
        P = clip.object_pose
        local = np.einsum('nji,npj->npi', P[:, :3, :3], tips_cam - P[:, None, :3, 3])
        anchors = trimesh.proximity.closest_point(mesh, local.reshape(-1, 3))[0].reshape(n, 5, 3)
        dist_mm = np.maximum(geo.distance(local.reshape(-1, 3)).reshape(n, 5) / s * 1000., 0.)
        holding = clip.holding(side) if hasattr(clip, 'holding') else np.ones(n, bool)
        w = np.clip((FAR_MM - dist_mm) / (FAR_MM - TOUCH_MM), 0., 1.) * holding[:, None]
        grip = np.where(w.max(1) > 0, 0, -1).astype(np.int64)
        held[side] = dict(anchors=anchors, tips=local, weights=w, grip=grip)
    save(path, held, object_scale, body)
    return held


def export(out, anchors, motion, camera_to_world, object_pose=None, *, source_timing=None):
    """human2robot's inputs from a run: contact_targets.npz (per side targets_obj (n, 5, 3) in the object mesh's own
    coordinates, as the exported mesh, and weights (n, 5)) and human_hands.npz (per side the 16 MANO-order joints, the
    5 fingertips and the hand's skin, in the source world, scene units, like human_smplx.npz joints_world). Returns the
    two paths.

    With the object's camera poses (n, 4, 4), a target weighs only as much as the fitted hand keeps it: full while the
    fingertip is within TOUCH_MM of where its grip has it, none beyond FAR_MM (a touch frame whose hand had already
    opened 41 mm away still carried a third of a target there)."""
    from pathlib import Path
    out = Path(out)
    with np.load(anchors, allow_pickle=False) as z:
        held = dict(z)
    weights = {side: held[f'{side}_weights'] for side in HANDS}
    if object_pose is not None:
        mm = 1000. / float(motion['global_scale'])
        for side in HANDS:
            tips = motion['vertices_camera'][:, TIP_IDS[side]].astype(float)
            local = np.einsum('nji,npj->npi', object_pose[:, :3, :3], tips - object_pose[:, None, :3, 3])
            moved = np.linalg.norm(local - held[f'{side}_tips'], axis=-1) * mm
            weights[side] = weights[side] * np.clip((FAR_MM - moved) / (FAR_MM - TOUCH_MM), 0., 1.)
    timing = dict(frame_ids=motion['frame_ids'], fps=motion['fps'], **(source_timing or {}))
    patches = {k: v for k, v in held.items() if any(k.startswith(f'{s}_patch_') for s in HANDS)}
    for side in HANDS:
        for field in ('points', 'targets'):
            key = f'{side}_patch_{field}'
            if key in patches:
                patches[key + '_obj'] = patches.pop(key) / held['object_scale']
        if f'{side}_patch_adapter_note' in patches:
            patches[f'{side}_patch_adapter_note'] = np.asarray(str(patches[f'{side}_patch_adapter_note']).replace(
                'All patch coordinates are object-frame scene units.',
                'patch_points_obj/patch_targets_obj use object mesh units; contact JSON anchors retain scene units.'))
    if patches:
        patches['object_scale'] = held['object_scale']
    np.savez_compressed(out / 'contact_targets.npz', **timing, **patches, **{
        k: v for side in HANDS for k, v in ((f'{side}_targets_obj', held[f'{side}_anchors'] / held['object_scale']),
                                            (f'{side}_weights', weights[side]), (f'{side}_grip', held[f'{side}_grip']))})
    world = lambda x: np.einsum('nij,npj->npi', camera_to_world[:, :3, :3], x) + camera_to_world[:, None, :3, 3]
    hands = {}
    for side in HANDS:
        skin = held[f'{side}_skin_ids']
        hands.update({f'{side}_joints_world': world(motion['joints_camera'][:, MANO_JOINTS[side]]),
                      f'{side}_tips_world': world(motion['vertices_camera'][:, TIP_IDS[side]]),
                      f'{side}_vertices_world': world(motion['vertices_camera'][:, skin]),
                      f'{side}_faces': held[f'{side}_skin_faces'], f'{side}_source_vertex_ids': skin})
    np.savez_compressed(out / 'human_hands.npz', **timing, **hands)
    return out / 'contact_targets.npz', out / 'human_hands.npz'
