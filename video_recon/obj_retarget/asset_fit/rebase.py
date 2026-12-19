"""Object-stage inputs for a published asset, from an object session of the same video.

A fitted asset has its own canonical frame and per-video scale, so no pose of an earlier
mesh seeds the new trajectory: FoundationPose + SAM3 (the workflow fp_sam stage, on the
visible GPU) tracks the video again with the new mesh at that video's scale. The session's
video evidence is carried over: states, environment priors and part colours (mesh binding
rewritten; vertex groups and face colours need the same topology), registration, scene and
observations, which must be the ones the asset's scale was measured in (its depth units), or
a scene_depth version of them (`observations`: the same frames, cameras and masks, depth
scaled onto the same scene), which then replaces them in the handoff.
Part colours come from the asset (publish --colors) unless mesh_colors names a manifest
(bound to the asset mesh, or to the session mesh of the same topology); the session's own
colours are the last resort. The tracker renders the mesh in those colours, and the handoff
and the object session carry the same ones.

OUT: fp/ (request, poses.npz, tracking_diagnostics.json), handoff.json, the priors,
materials.json, states.json and registration.json (byte copies of the session's, so OUT holds
every small input init.json names; rebase.json records where each came from), init.json
(object_refinement, workflow guided_v2) and rebase.json. The video, observations and scene stay
where they are. An asset with a shared size also gives static_poses.json: the shared-size stage's
pose of this video's sample frame and the scene faces it touches (static_poses.py); init.json names
it, so the static interval holding that frame starts from that pose and keeps those contacts.

onto() puts that object on the video_task handoff of an earlier session of the same video,
so a new session can record the new object stage and reuse that session's hand inputs.
"""
import shutil
from pathlib import Path

import numpy as np
import trimesh

from ..object_refinement.storage import sha
from ..shape_patch.publish import rebind
from ..shape_patch.source import session_inputs
from .task import read, write

RUNTIME = Path(__file__).resolve().parents[2] / 'configs' / 'workflow_runtime.json'
SAME_ARRAYS = ('K', 'frame_ids', 'c2w', 'depth', 'masks')
OBJECT_FIELDS = ('asset', 'shared_scale', 'object_seed')
OBJECT_FROZEN = ('mesh', 'object_seed', 'shared_scale')


def derived_from(path):
    """The observations a scene_depth version was built from (its manifest), else None."""
    manifest = Path(path).parent / 'manifest.json'
    if not manifest.is_file():
        return None
    record = read(manifest)
    return record['observations']['sha256'] if record.get('schema') == 'scene-depth-observations/v1' else None


def same_observations(a, b):
    """The same frames, cameras, masks and depth units: identical arrays, or one is a
    scene_depth version of the other (its depth scaled onto the same scene)."""
    if sha(a) == sha(b) or derived_from(b) == sha(a) or derived_from(a) == sha(b):
        return True
    with np.load(a, allow_pickle=False) as x, np.load(b, allow_pickle=False) as y:
        return all(k in x.files and k in y.files and np.array_equal(x[k], y[k]) for k in SAME_ARRAYS)


def track(spec):
    """FoundationPose + SAM3 with the new mesh and scale (workflow fp_sam stage)."""
    from ..workflow.backend import execute
    write(Path(spec['output']) / 'request.json', spec)
    result = execute(spec)
    write(Path(spec['output']) / 'result.json', result)
    return result


def relation(old_vertices, generated_vertices):
    """old = generated @ matrix.T + translation over corresponding vertices (how an earlier mesh
    of the same topology sits in this asset's frame), with the fit residual."""
    X = np.c_[generated_vertices, np.ones(len(generated_vertices))]
    solution, *_ = np.linalg.lstsq(X, old_vertices, rcond=None)
    residual = np.sqrt(((X @ solution - old_vertices) ** 2).sum(1).mean()) / np.ptp(old_vertices, 0).max()
    return dict(matrix=solution[:3].T.round(6).tolist(), translation=solution[3].round(6).tolist(),
                rms_over_extent=float(residual))


def rebase(asset_dir, source, definition, out, fp_mode='sam_closed_loop_v1', mesh_colors=None, tracker=track,
           observations=None):
    asset_dir, out = Path(asset_dir), Path(out)
    if out.exists():
        raise ValueError(f'{out} exists; use a new folder')
    info_path, mesh = asset_dir / 'object' / 'asset.json', (asset_dir / 'object' / 'mesh_centered.obj').resolve()
    info = read(info_path)
    if sha(mesh) != info['mesh_sha256']:
        raise ValueError(f'{mesh} does not match its asset.json')
    scale = (info.get('source_scale') or {}).get(source)
    if not scale:
        raise ValueError(f'the asset has no scale for {source}')
    inputs = session_inputs(definition)
    if observations:   # a scene_depth version of the session's observations replaces them from here on
        if derived_from(observations) != sha(inputs['observations']):
            raise ValueError('the observations must be a scene_depth version of the session observations')
        inputs['observations'] = str(Path(observations).resolve())
    entry = next((s for s in read(read(asset_dir / 'fit' / 'calibration.json')['task'])['sources'] if s['id'] == source), None)
    if entry is None or Path(entry['video']).resolve() != Path(inputs['video']).resolve():
        raise ValueError(f'{source} of the asset is not the video of this session')
    if not same_observations(entry['observations'], inputs['observations']):
        raise ValueError('the session observations differ from the ones the asset scale was measured in')
    old = trimesh.load(inputs['mesh'], force='mesh', process=False)
    new = trimesh.load(mesh, force='mesh', process=False)
    same_topology = old.faces.shape == new.faces.shape and np.array_equal(old.faces, new.faces)
    if not same_topology and read(inputs['environment_priors']).get('groups'):
        raise ValueError('vertex groups need the same mesh topology; author them for the new mesh')
    own = asset_dir / 'object' / 'materials.json'
    colors = mesh_colors or (str(own) if own.is_file() else None) or inputs.get('mesh_colors')
    bound = read(colors).get('mesh_sha256') if colors else None
    if colors and not (bound == sha(mesh) or (bound == sha(inputs['mesh']) and same_topology)):
        raise ValueError('face colours must be bound to the asset mesh, or to the session mesh of the same topology')

    rewritten, asset = {}, dict(mesh=str(mesh), scale=float(scale))
    if colors:
        rewritten['mesh_colors'] = rebind(colors, out / 'materials.json', inputs['mesh'], mesh)
        asset['mesh_colors'] = str(out / 'materials.json')
    h = read(inputs['handoff'])
    result = tracker(dict(stage='fp_sam', episode=dict(episode_id=h.get('episode_id'), video=inputs['video']),
                          config=dict(runtime=str(RUNTIME), fp_tracking=dict(mode=fp_mode)), output=str(out / 'fp'),
                          dependencies=dict(observations=dict(path=inputs['observations']), asset=asset)))
    seed = Path(result['path'])
    with np.load(seed, allow_pickle=False) as z, np.load(inputs['observations'], allow_pickle=False) as obs:
        if not (np.array_equal(z['frame_ids'], obs['frame_ids']) and np.isclose(float(z['scale']), scale)):
            raise ValueError('the tracker output does not match the observations or the scale')

    handoff, priors = out / 'handoff.json', out / Path(inputs['environment_priors']).name
    rewritten['handoff'] = rebind(inputs['handoff'], handoff, inputs['mesh'], mesh)
    rewritten['environment_priors'] = rebind(inputs['environment_priors'], priors, inputs['mesh'], mesh)
    scale_ref = dict(path=str(info_path.resolve()), sha256=sha(info_path))
    h = read(handoff)
    h['asset'] = dict(mesh=str(mesh), scale=float(scale), units=h.get('asset', {}).get('units'),
                      review_notes=f'asset_fit asset {asset_dir.name}; scale measured in this video ({source})',
                      source_scale=dict(scale_ref, source=source), **({'mesh_colors': asset['mesh_colors']} if colors else {}))
    h['shared_scale'] = dict(scale_ref, status='asset_fit_source_scale', source_mesh_scale=float(scale),
                             note='per-video scale of the asset version; replaces the earlier scale prior')
    h['object_seed'] = dict(path=str(seed), **{k: result.get(k) for k in ('method', 'mode', 'initial_frame',
                                                                       'unobserved_frames', 'wall_seconds')})
    h['frozen'] = dict(h.get('frozen', {}), mesh=dict(path=str(mesh), sha256=sha(mesh)),
                       object_seed=dict(path=str(seed), sha256=sha(seed)), shared_scale=scale_ref)
    h['rebased_from'] = dict(definition=str(Path(definition).resolve()), handoff=inputs['handoff'], asset=str(asset_dir.resolve()))
    if observations:
        h['observations'] = dict(h['observations'], path=inputs['observations'])
        if 'observations' in h['frozen']:
            h['frozen']['observations'] = dict(path=inputs['observations'], sha256=sha(inputs['observations']))
    write(handoff, h)
    p = read(priors)
    p.update(mesh=str(mesh), mesh_sha256=sha(mesh))  # also when it named a copy of the old mesh
    write(priors, p)

    copies = {}
    for key in ('states', 'registration'):
        if inputs.get(key):
            dest = out / f'{key}.json'
            shutil.copyfile(inputs[key], dest)
            copies[key] = dict(path=str(dest), copied_from=str(Path(inputs[key]).resolve()), sha256=sha(dest))
    init = dict(handoff=str(handoff), motion=str(seed), states=copies['states']['path'], environment_priors=str(priors),
                workflow='guided_v2')
    if 'registration' in copies:
        init['registration'] = copies['registration']['path']
    if colors:
        init['mesh_colors'] = asset['mesh_colors']
    if result.get('tracking_diagnostics'):
        init['tracking_diagnostics'] = result['tracking_diagnostics']
    from .static_poses import static_poses
    statics = static_poses(asset_dir, source, seed, inputs['scene'], out / 'static_poses.json')
    if statics:
        init['static_poses'] = statics
    write(out / 'init.json', init)
    generated = Path(info.get('derived_from', {}).get('mesh', ''))
    generated = trimesh.load(generated, force='mesh', process=False) if generated.is_file() else None
    with np.load(inputs['motion'], allow_pickle=False) as z:
        old_scale = float(z['scale'])
    return write(out / 'rebase.json', dict(
        definition=str(Path(definition).resolve()), asset=str(asset_dir.resolve()), source=source, scale=float(scale),
        mesh=str(mesh), mesh_sha256=sha(mesh), old_mesh=inputs['mesh'], old_sha256=sha(inputs['mesh']), old_scale=old_scale,
        same_topology=same_topology,
        old_mesh_in_asset_frame=(relation(np.asarray(old.vertices), np.asarray(generated.vertices))
                                 if generated is not None and len(old.vertices) == len(generated.vertices) else None),
        seed=dict(result, note='new tracker run with this mesh and scale; no earlier trajectory is used'),
        static_poses=statics,
        carried=dict(copies, scene=inputs['scene'], observations=inputs['observations'],
                     mesh_colors=str(Path(colors).resolve()) if colors else None),
        rewritten=rewritten, init=str(out / 'init.json')))


def where(value):
    return Path(value['path'] if isinstance(value, dict) else value).resolve()


def onto(inputs, handoff, out):
    """The rebased object (asset mesh, scale, colours, seed) of the rebase folder INPUTS on
    another video_task handoff of the same video, e.g. the input of an earlier hand session.
    The rest of that handoff is kept; its earlier part colours and seed diagnostics are dropped."""
    from ..video_task.contract import validate_handoff
    inputs, out = Path(inputs), Path(out)
    if out.exists():
        raise ValueError(f'{out} exists; use a new file')
    record, new, h = read(inputs / 'rebase.json'), read(inputs / 'handoff.json'), read(handoff)
    used = dict(video=new['video'], observations=record['carried']['observations'], scene=record['carried']['scene'])
    for key, value in used.items():
        if where(h[key]) != where(value):
            raise ValueError(f'the handoff has another {key} than the rebased object')
    h.update({k: new[k] for k in OBJECT_FIELDS})
    frozen = {k: v for k, v in h['frozen'].items() if k not in ('mesh_colors', 'tracking_diagnostics')}
    frozen.update({k: new['frozen'][k] for k in OBJECT_FROZEN})
    if new['asset'].get('mesh_colors'):
        frozen['mesh_colors'] = dict(path=new['asset']['mesh_colors'], sha256=sha(new['asset']['mesh_colors']))
    h['frozen'] = frozen
    h['rebased_from'] = dict(new['rebased_from'], inputs=str(inputs.resolve()), onto=str(Path(handoff).resolve()))
    return write(out, validate_handoff(h))
