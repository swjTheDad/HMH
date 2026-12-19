"""The shared-size stage's poses of one video, for its object trajectory.

The shared size comes from rests: shared_object_scale fits one static frame per video at the shared size, resting on
its support and leaning on what it leans on (contacts); a scene fit (asset_fit correct, scene-fit) poses the rests of
every video it measured in the shared scene. Each such sample of this video (the shared export's, or the scene fit's
static sets) is written at its trajectory index with its pose in the video's source world, and every scene face it
touches there as a group of mesh vertices. Held samples (the person holds the object in that frame)
measured the size but are no rest, so they are left out. object_refinement init `static_poses` then starts the static
interval holding that frame from this pose, holds it near that pose and keeps those contacts during it,
so the trajectory agrees with the size it was given (a pole standing free next to the wall is not the
pose the size was measured in). Videos are matched by file content, as in share.

A scene fit made under a calibration request (support_roles) says how each still set is held: a set held by a
hand, hanging or unknown is no rest and gives no static pose; a rest touches its support with its bearing region
only, a lean touches the surface it leans on with any part, and the parts that never bear (a cord) touch nothing.

A still group whose whole-group pose is ambiguous (near-equal fits place material points differently) gives no static
pose: only that group is left out, and the export names it (`skipped`) with what resolves it; the other groups, and
the other videos, export as usual. The request's bearing and excluded vertex ids are read for the asset's current mesh
(vertex_ids.of): ids written for another mesh are refused, with the reason.
"""
from pathlib import Path

import numpy as np
import trimesh

from ..object_refinement.storage import sha
from ..support_surface import BAND, TOUCH, finite_top, top_surface
from .share import input_video_sha
from .task import read, write

def shared_samples(asset_dir, video):
    """(export path, samples of the shared-scale result whose video is this file); none without a shared export."""
    info = read(Path(asset_dir) / 'object' / 'asset.json')
    if not info.get('shared'):
        return None, []
    export_path = info['shared']['export']['path']
    if sha(export_path) != info['shared']['export']['sha256']:
        raise ValueError('the shared-scale export changed since share')
    shared = read(export_path)
    target = sha(video)
    ids = {v['video'] for v in shared['videos']
           if (v['registration'].get('video_sha256') or input_video_sha(shared, v['video'])) == target}
    return export_path, [s for s in read(shared['result']['path'])['samples'] if s['video'] in ids and not s.get('held')]


AMBIGUOUS = ('its whole-group static pose is ambiguous (near-equal fits place material points differently): review the '
             'material correspondences (landmarks -> supported solution, or a calibration edit) before it is exported')
UNCONFIRMED = 'its fitted pose did not pass size_basis confirmation (support contact and image agreement)'


def fitted_samples(asset_dir, source, cameras=None):
    """(calibration path, the scene fit's static sets of this source as samples): fitted_rests, refusing a video
    whose every rest was left out for an ambiguous pose."""
    path, samples, skipped = fitted_rests(asset_dir, source, cameras)
    ambiguous = [s for s in skipped if s.get('kind') != 'unconfirmed']
    if ambiguous and not samples:
        raise ValueError(f"every still group of {source} is left out: {'; '.join(sorted({s['group'] + ': ' + s['why'] for s in ambiguous}))}")
    return path, samples


def fitted_rests(asset_dir, source, cameras=None):
    """(calibration path, the scene fit's static sets of this source as samples: frame, the pose in the video's source
    world, its scale; the sets left out with why); none for another kind of calibration. cameras: observations (c2w,
    frame_ids) of the video, by default those the asset was fitted on. The fit's poses are in the camera of each set's
    first frame. A set of an ambiguous still group is left out (AMBIGUOUS), not the whole export."""
    from . import vertex_ids
    from .poses import record_sets
    path = Path(asset_dir) / 'fit' / 'calibration.json'
    record = read(path)
    if record.get('schema') != 'asset-fit-scene-fit/v1':
        return None, [], []
    audit = record.get('static_pose_audit', {})
    material_only = set(audit.get('material_only', []))
    ambiguous = set(audit.get('ambiguous', [])) - material_only
    mesh = Path(asset_dir) / 'object' / 'mesh_centered.obj'
    bearing, excluded = vertex_ids.of(record, vertex_ids.path_sha(mesh), where='the asset\'s mesh')
    entry = next(s for s in read(record['task'])['sources'] if s['id'] == source)
    with np.load(cameras or entry['observations'], allow_pickle=False) as z:
        c2w, lookup = z['c2w'], {int(f): i for i, f in enumerate(z['frame_ids'])}
    poses = record['poses'].get(source, {})
    options, contacts = record.get('options') or {}, record.get('contacts') or {}
    roles = options.get('roles') or {}
    frames = read(record['frames']) if record.get('frames') and Path(record['frames']).is_file() else {}
    reviewed = bool(frames.get('solution'))       # poses a review chose from the object's structure: their turn stands
    basis_rows = ({r['set']: r for r in (record.get('size_basis') or {}).get('samples') or [] if r.get('set')}
                  if not reviewed else {})
    samples, skipped = [], []
    for s in record_sets(record):
        if s['source'] == source and s.get('kind') == 'static' and s['id'] in poses:
            if roles.get(s['id'], 'rest') not in ('rest', 'lean'):
                continue                                    # held, hanging or unknown: no rest to keep
            if s.get('pose_group') in ambiguous:
                skipped.append(dict(set=s['id'], group=s['pose_group'], frame=int(s['representative']), why=AMBIGUOUS))
                continue
            if s['id'] in basis_rows and not basis_rows[s['id']].get('basis', True):
                skipped.append(dict(set=s['id'], group=s.get('pose_group') or s['id'],
                                    frame=int(s['representative']), why=UNCONFIRMED, kind='unconfirmed'))
                continue
            pose = c2w[lookup[int(s['frames'][0])]] @ np.asarray(poses[s['id']], float)
            c = contacts.get(s['id']) or {}
            samples.append(dict(id=s['id'], frame=int(s['representative']), source_scale=float(record['scales'][source]),
                                pose_source=pose.tolist(), bearing=bearing, exclude=excluded,
                                support=c.get('support'), lean=c.get('lean'), mode=roles.get(s['id'], 'rest'),
                                physical_group=s.get('pose_group'),
                                physical_interval=s.get('physical_interval') if s.get('pose_group') else None,
                                orientation='unidentifiable' if s.get('pose_group') in material_only else
                                            'reviewed' if reviewed else 'fitted'))
    return str(path), samples, skipped


def static_poses(asset_dir, source, motion, scene, out, touch=TOUCH, cameras=None):
    """object-static-poses/v1 for the asset's source video `source`; motion: the trajectory seed (its
    frame ids and scale); scene: the video's source scene; cameras: the video's observations (c2w), for a scene fit's
    poses. Returns the written path, or None when the asset has no shared size or no sample of this video lies on the
    trajectory's timeline. Legacy shared exports may omit a named support: gravity and
    the finite scene geometry select its bearing top. Without an up axis or a support
    role, the legacy solid-face export is retained."""
    from ..shared_object_scale.statics import distances, face_surface
    asset_dir = Path(asset_dir)
    info = read(asset_dir / 'object' / 'asset.json')
    entry = next(s for s in read(read(asset_dir / 'fit' / 'calibration.json')['task'])['sources'] if s['id'] == source)
    export, samples, skipped = ((*shared_samples(asset_dir, entry['video']), []) if info.get('shared')
                                else fitted_rests(asset_dir, source, cameras))
    if not samples:
        ambiguous_skips = [s for s in skipped if s.get('kind') != 'unconfirmed']
        if ambiguous_skips:         # nothing to export, and not because the video has no rest: say why
            raise ValueError(f"no static pose of {source} can be exported: " +
                             '; '.join(sorted({s['group'] + ': ' + s['why'] for s in ambiguous_skips})))
        return None
    with np.load(motion, allow_pickle=False) as z:
        frame_ids, scale = np.asarray(z['frame_ids']), float(z['scale'])
    mesh_path = asset_dir / 'object' / 'mesh_centered.obj'
    mesh = trimesh.load(mesh_path, force='mesh', process=False)
    extent = float(np.ptp(mesh.vertices, 0).max()) * scale
    if info.get('shared'):
        from ..shared_object_scale.statics import scene_boxes
    else:
        from .scene_fit import scene_boxes
    boxes, up = scene_boxes(scene)
    if up is None:
        support_box = next((b for b in boxes if b.get('role') == 'support'), None)
        if support_box is not None:
            up = support_box['R'][:, np.argmin(support_box['half'])]
    from .static_audit import assess, refusal_reasons, rest_findings, surface_points
    cloud = surface_points(mesh)
    poses, static_checks, posed = [], [], []
    for s in samples:
        index = np.flatnonzero(frame_ids == s['frame'])
        if not len(index):
            continue
        if not np.isclose(s['source_scale'], scale, rtol=1e-6):
            raise ValueError(f"{s['id']}: the shared size gives scale {s['source_scale']}, the trajectory has {scale}")
        P = np.asarray(s['pose_source'], float)
        world = mesh.vertices * scale @ P[:3, :3].T + P[:3, 3]
        contacts = []
        check = dict(set=s['id'], source=source, frame=int(s['frame']), measured=False, problems=[], extent=extent)
        allowed = np.setdiff1d(np.arange(len(world)), np.asarray(s.get('exclude') or [], int))   # what may touch at all
        found = distances(world, boxes)
        support, lean, bearing = None, None, None
        match = lambda x: next((n for n in found if x and (n == x or n.startswith(x + '/'))), None)
        named = s.get('support')
        named = named.get('scene_box') if isinstance(named, dict) else named
        support = match(named)
        if s.get('bearing') is not None:      # under a request: its support takes the bearing region, its lean any part
            bearing = np.intersect1d(np.asarray(s['bearing'], int), allowed)
            support = support or min(found, key=lambda n: found[n][bearing].min())
            lean = match(s.get('lean'))
        support_box = None
        if up is not None:
            choices = [b for b in boxes if b['name'] == support] if support is not None else [
                b for b in boxes if b.get('role') == 'support' or
                abs(b['R'][:, np.argmin(b['half'])] @ up) > np.cos(np.radians(30))]
            which = allowed if bearing is None else bearing
            choices = [b for b in choices if finite_top(world[which], b, up, touch * extent)[1].any()]
            if not choices:
                check['problems'].append('no_mesh_over_support')
            else:
                support_box = min(choices, key=lambda b: abs(float(finite_top(world[which], b, up, touch * extent)[2].min())))
                support = support_box['name']
                heights, over_top, top_distance = finite_top(world, support_box, up, touch * extent)
                found[support] = top_distance
                candidates = np.intersect1d(which, np.flatnonzero(over_top))
                ids = candidates[heights[candidates] <= heights[candidates].min() + touch * extent] if len(candidates) else []
                measured, _ = assess(world, cloud * scale @ P[:3, :3].T + P[:3, 3], support_box, up, ids, extent)
                check.update(measured)
                from .stability import assess as stability_assess
                check['stability'] = stability_assess(world, mesh.faces, support_box, up, bearing=bearing,
                    exclude=s.get('exclude') or [], extent=extent)
                stability = check['stability']
                stability['review_required'] = bool(s.get('mode', 'rest') == 'rest' and (
                    stability['status'] in ('unstable', 'unmeasured') or stability['missing_components']))
        else:
            check['limitation'] = 'No gravity or support role recorded; legacy solid-face contacts retained'
        lean_allowed = allowed
        if bearing is not None and lean is not None:
            from .scene_fit import lean_vertices
            lean_allowed = lean_vertices(mesh.vertices, mesh.faces, allowed, bearing, s.get('exclude') or [])
        for name, d in found.items():
            if bearing is not None and name not in (support, lean):
                continue
            which = bearing if name == support else lean_allowed if name == lean else allowed
            if which is None:
                which = allowed
            d = np.where(np.isin(np.arange(len(d)), which), d, np.inf)
            if name == support and support_box is not None:
                d = np.where(over_top, d, np.inf)
            if d.min() > touch * extent:
                continue
            ids = np.flatnonzero(d <= d.min() + touch * extent)
            near = world[ids].mean(0)
            box = min((b for b in boxes if b['name'] == name),
                      key=lambda b: np.linalg.norm(np.maximum(np.abs((near - b['centre']) @ b['R']) - b['half'], 0)))
            surface = (top_surface(support_box, up) if name == support and support_box is not None
                       else face_surface(box, near, world.mean(0)))
            # how many contact vertices lie over that finite face (a wrong face shows as few)
            uv = np.c_[(world[ids] - surface['point']) @ np.asarray(surface['tangent_u']),
                       (world[ids] - surface['point']) @ np.cross(surface['normal'], surface['tangent_u'])]
            lo, hi = np.asarray(surface['bounds_uv'][:2]), np.asarray(surface['bounds_uv'][2:])
            over = float(np.mean(np.all((uv >= lo - touch * extent) & (uv <= hi + touch * extent), 1)))
            contacts.append(dict(scene_box=name, gap=round(float(d.min()), 6), vertices=ids.tolist(),
                                 band=round(max(BAND * extent, float(d.min()) + touch * extent), 6),
                                 surface=surface, over_face=round(over, 3)))
        if not contacts:
            check['problems'].append('touches_nothing')
        certified = None
        if s.get('physical_interval'):
            a, b = s['physical_interval']
            allowed = np.flatnonzero((frame_ids >= a) & (frame_ids <= b))
            certified = [int(allowed[0]), int(allowed[-1])]
        poses.append(dict(sample=s['id'], frame=int(index[0]), source_frame=int(s['frame']), pose_world=P.tolist(),
                          physical_group=s.get('physical_group'), certified_interval=certified,
                          contacts=contacts, orientation=s.get('orientation', 'fitted')))
        static_checks.append(check)
        posed.append((check, world, s.get('physical_group')))
    if not poses:
        return None
    return write(out, dict(schema='object-static-poses/v1', units='motion_world', asset=str(asset_dir.resolve()),
                           source=source, mesh=str(mesh_path.resolve()), mesh_sha256=info['mesh_sha256'], scale=scale,
                           export=dict(path=export, sha256=sha(export)), scene=dict(path=str(Path(scene).resolve()), sha256=sha(scene)),
                           touch=touch, poses=poses, skipped=skipped, static_physics=static_checks,
                           static_failures=refusal_reasons(dict(samples=static_checks)),
                           static_findings=rest_findings(posed, source)))
