"""After an accepted review: publish the patched mesh as a new asset version, and rebase accepted
object trajectories onto it (new object_refinement init inputs; nothing old is modified).

The patched mesh keeps the source canonical frame (no re-centring), so poses of the
source mesh stay valid as initialisation and vertex-index groups/colours stay valid.
"""
import json
import shutil
from pathlib import Path

import numpy as np
import trimesh

from ..object_refinement.storage import sha
from .source import read, session_inputs


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=1, ensure_ascii=False))
    return str(path)


def accepted_record(review_path):
    """The patch record of a filled, accepted review whose viewed images cover every board."""
    review = read(review_path)
    record_path = review['patch_record']
    if sha(record_path) != review['patch_record_sha256']:
        raise ValueError('patch_record changed after the review template was written')
    record = read(record_path)
    if review.get('actually_viewed') is not True or not review.get('reviewer'):
        raise ValueError('review must be actually viewed and name its reviewer')
    viewed = {str(Path(p).resolve()) for p in review.get('viewed_images', [])}
    missing = [b for b in record['boards'] if str(Path(b).resolve()) not in viewed]
    if missing:
        raise ValueError('boards not viewed: ' + ', '.join(missing))
    if review.get('decision') != 'accept' or any(p.get('decision') == 'reject' for p in review['parts'].values()):
        raise ValueError('review does not accept the patch (re-run with a new plan instead)')
    return record


def publish(review_path, asset_dir):
    """asset_dir/object/{mesh_centered.obj, asset.json, asset.npz} + asset_dir/patch/ evidence."""
    record = accepted_record(review_path)
    asset_dir = Path(asset_dir)
    if asset_dir.exists():
        raise ValueError(f'{asset_dir} exists; asset versions are immutable')
    obj = asset_dir / 'object'
    obj.mkdir(parents=True)
    mesh = obj / 'mesh_centered.obj'
    shutil.copyfile(record['mesh'], mesh)
    loaded = trimesh.load(mesh, force='mesh', process=False)
    source_dir = Path(record['source_mesh']).parent
    info = read(source_dir / 'asset.json') if (source_dir / 'asset.json').is_file() else {}
    center = (np.load(source_dir / 'asset.npz')['mesh_center'] if (source_dir / 'asset.npz').is_file()
              else np.zeros(3))
    np.savez_compressed(obj / 'asset.npz', vertices=np.asarray(loaded.vertices), faces=np.asarray(loaded.faces),
                        mesh_center=center)
    info.update(mesh_sha256=sha(mesh), mesh_extent=np.ptp(loaded.vertices, 0).tolist(), mesh_faces=len(loaded.faces),
                derived_from=dict(mesh=record['source_mesh'], sha256=record['source_sha256'],
                                  patch_record=str(asset_dir / 'patch' / 'patch_record.json'),
                                  frame='same canonical frame as the source mesh (not re-centred)'))
    write(obj / 'asset.json', info)
    patch = asset_dir / 'patch'
    patch.mkdir()
    for path in [record['plan'], *record['boards']]:
        shutil.copyfile(path, patch / Path(path).name)
    shutil.copyfile(review_path, patch / 'review.json')
    write(patch / 'patch_record.json', dict(record, published_mesh=str(mesh), published_sha256=sha(mesh)))
    return dict(asset=str(asset_dir), mesh=str(mesh), mesh_sha256=sha(mesh))


def rebind(source_json, target_json, old_mesh, new_mesh):
    """Copy a JSON file, pointing every reference to old_mesh (path or sha256) at new_mesh.

    Relative paths that exist next to the source file become absolute, so the copy can
    live elsewhere. Returns the dotted keys that were rewritten.
    """
    old_real, old_sha, new_sha = str(Path(old_mesh).resolve()), sha(old_mesh), sha(new_mesh)
    base, changed = Path(source_json).parent, []

    def visit(value, key):
        if isinstance(value, dict):
            return {k: visit(v, f'{key}.{k}') for k, v in value.items()}
        if isinstance(value, list):
            return [visit(v, f'{key}[{i}]') for i, v in enumerate(value)]
        if isinstance(value, str):
            if value == old_sha:
                changed.append(key); return new_sha
            if value.startswith('/') and Path(value).exists() and str(Path(value).resolve()) == old_real:
                changed.append(key); return str(Path(new_mesh).resolve())
            if not value.startswith('/') and len(value) < 300 and (base / value).is_file():
                return str((base / value).resolve())
        return value

    write(target_json, visit(read(source_json), ''))
    return changed


def rebase(definition, mesh, out, seed='accepted'):
    """object_refinement init inputs for `mesh` from the session behind an accepted definition.

    seed='accepted' starts from the accepted trajectory (same canonical frame), 'original'
    from that session's original tracker seed.
    """
    out = Path(out)
    if out.exists():
        raise ValueError(f'{out} exists; use a new folder')
    d, inputs = read(definition), session_inputs(definition)
    old_mesh = inputs['mesh']
    if trimesh.load(old_mesh, force='mesh', process=False).faces.shape != trimesh.load(mesh, force='mesh', process=False).faces.shape:
        raise ValueError('rebase needs the same mesh topology')
    rewritten = {}
    for name in ('handoff', 'environment_priors', 'mesh_colors'):
        if inputs.get(name):
            rewritten[name] = rebind(inputs[name], out / Path(inputs[name]).name if name != 'mesh_colors'
                                     else out / 'materials.json', old_mesh, mesh)
    init = dict(handoff=str(out / Path(inputs['handoff']).name),
                motion=d['source_motion'] if seed == 'accepted' else inputs['motion'],
                states=inputs['states'], environment_priors=str(out / Path(inputs['environment_priors']).name),
                workflow='guided_v2')
    if inputs.get('registration'):
        init['registration'] = inputs['registration']
    if inputs.get('mesh_colors'):
        init['mesh_colors'] = str(out / 'materials.json')
    if seed == 'original' and inputs.get('tracking_diagnostics'):
        init['tracking_diagnostics'] = inputs['tracking_diagnostics']
    write(out / 'init.json', init)
    handoff = read(init['handoff'])
    if str(Path(handoff['asset']['mesh']).resolve()) != str(Path(mesh).resolve()):
        raise ValueError('handoff asset.mesh was not rebound')
    return write(out / 'rebase.json', dict(definition=str(Path(definition).resolve()), seed=seed, old_mesh=old_mesh,
                                           old_sha256=sha(old_mesh), mesh=str(Path(mesh).resolve()),
                                           mesh_sha256=sha(mesh), rewritten=rewritten, init=str(out / 'init.json')))
