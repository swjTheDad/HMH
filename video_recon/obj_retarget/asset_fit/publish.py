"""Accepted calibration -> immutable asset version: object/{mesh_centered.obj, asset.json,
asset.npz} in the canonical frame and units of the task (not re-centred), plus fit/ evidence.
With reviewed part colours (colors.py), object/{materials.json, face_ids.npy, mesh_colored.ply}
and colors/ evidence: every later stage, FoundationPose first, uses the same coloured mesh.

asset.json "source_scale" maps every video with accepted sets to its scale (video units per canonical
unit, the convention of object_motion_source "scale"); "reference_scale" is the reference
video's. With shared_scale, every video with a registration gets the median registered size
divided by its registration scale instead of its own depth-based scale, so videos without
accepted sets get one too; "sources_without_scale" lists the rest. "size_basis" says what the size rests on
(size_basis.py: verified, unverified or conflict); the shared-size export and the handoffs carry it on.
"""
import shutil
from pathlib import Path

import numpy as np
import trimesh

from ..object_refinement.storage import sha
from ..workflow.object_appearance import vertex_colors
from . import size_basis
from .task import checked, load, read, write


def accepted(review_path):
    """(review, record) of an accepted calibration: a review that accepts it, or the automatic acceptance of
    asset_fit correct (task.checked)."""
    review, record = checked(review_path)
    if record.get('mesh') and record.get('mesh_sha256') and sha(record['mesh']) != record['mesh_sha256']:
        raise ValueError(f"{record['mesh']} changed since its calibration record (mesh_sha256): publish what was accepted")
    from .static_audit import publication_checks, refusal_reasons
    physics = publication_checks(record)
    review = dict(review, checks=dict(review.get('checks') or {}, static_physics=physics['samples'],
                                     static_failures=refusal_reasons(physics), static_findings=physics['findings']))
    if review.get('schema') == 'asset-fit-acceptance/v1':
        return review, record
    if review.get('decision') != 'accept' or review.get('poses_ok') is not True:
        raise ValueError('the review must accept the calibration and confirm the calibrated poses (poses_ok: true)')
    interaction = {p['name'] for p in record['plan_content']['parts'] if p.get('interaction')}
    for name, part in review['parts'].items():
        if part.get('agree') is not True:
            raise ValueError(f'{name}: the reviewer does not agree with its decision; change the plan and calibrate again')
        if name in interaction and not part.get('note', '').strip():
            raise ValueError(f'{name}: interaction parts need a review note')
    return review, record


def publish(out, review_path, asset_dir, shared_scale=False, colors=None):
    review, record = accepted(review_path)
    if colors:
        color_review, color_record = checked(colors)
        if color_review.get('decision') != 'accept':
            raise ValueError('the colour review does not accept the part colours')
        if color_record['mesh_sha256'] != sha(record['mesh']):
            raise ValueError('the part colours belong to another mesh than this calibration')
    task = load(out, full=True)
    asset_dir = Path(asset_dir)
    if asset_dir.exists():
        raise ValueError(f'{asset_dir} exists; asset versions are immutable')
    scales = dict(record['scales'])
    if shared_scale:  # every registered video, also those without an accepted set
        reg = record.get('registration_scale') or {}
        if not reg:
            raise ValueError('shared_scale needs registrations for the sources')
        for source in task['sources']:
            if source.get('registration'):
                scales[source['id']] = reg['median'] / float(read(source['registration'])['source_to_task_scale'])
    obj = asset_dir / 'object'
    obj.mkdir(parents=True)
    mesh = obj / 'mesh_centered.obj'
    shutil.copyfile(record['mesh'], mesh)
    loaded = trimesh.load(mesh, force='mesh', process=False)
    canonical = Path(task['canonical_mesh']).parent
    info = read(canonical / 'asset.json')
    np.savez_compressed(obj / 'asset.npz', vertices=np.asarray(loaded.vertices), faces=np.asarray(loaded.faces),
                        mesh_center=np.load(canonical / 'asset.npz')['mesh_center'])
    info.update(mesh_sha256=sha(mesh), mesh_extent=np.ptp(loaded.vertices, 0).tolist(), mesh_faces=len(loaded.faces),
                object=task.get('object'), source_scale=scales, reference=record['reference'],
                size_basis=size_basis.summary(size_basis.of(record)),
                person_scale={x['id']: float(x['person_scale']) for x in task['sources'] if x.get('person_scale')},
                sources_without_scale=[x['id'] for x in task['sources'] if x['id'] not in scales],
                reference_scale=scales[record['reference']], shared_scale=bool(shared_scale),
                derived_from=dict(mesh=record['canonical_mesh'], sha256=record['canonical_sha256'],
                                  generated_mesh=task['frozen']['mesh'], ops=record['ops_from_generated'],
                                  calibration=str(asset_dir / 'fit' / 'calibration.json'),
                                  frame='canonical frame of the generated mesh (not re-centred)'))
    if colors:
        shutil.copyfile(color_record['face_ids'], obj / 'face_ids.npy')
        seen = Path(color_record['face_ids']).with_name('face_colors.npy')
        if seen.is_file():
            shutil.copyfile(seen, obj / 'face_colors.npy')
        materials = dict(read(color_record['materials']), mesh_sha256=sha(mesh), face_ids='face_ids.npy',
                         labels=color_review.get('labels') or color_record['labels'])
        write(obj / 'materials.json', materials)
        trimesh.Trimesh(loaded.vertices, loaded.faces, vertex_colors=vertex_colors(mesh, obj / 'materials.json'),
                        process=False).export(obj / 'mesh_colored.ply')
        evidence = asset_dir / 'colors'
        evidence.mkdir()
        for path in color_record['boards']:
            shutil.copyfile(path, evidence / Path(path).name)
        shutil.copyfile(colors, evidence / 'review.json')
        write(evidence / 'colors.json', color_record)
        info['colors'] = dict(materials=str(obj / 'materials.json'), mesh_colored=str(obj / 'mesh_colored.ply'),
                              labels=materials['labels'], record=str(evidence / 'colors.json'))
    write(obj / 'asset.json', info)
    fit = asset_dir / 'fit'
    fit.mkdir()
    for path in record['boards']:
        shutil.copyfile(path, fit / Path(path).name)
    write(fit / 'review.json', review)
    shutil.copyfile(record['plan'], fit / 'plan.json')
    write(fit / 'calibration.json', dict(record, published_mesh=str(mesh), published_sha256=sha(mesh)))
    return dict(asset=str(asset_dir), mesh=str(mesh), mesh_sha256=sha(mesh), source_scale=scales, colors=info.get('colors'))


def export_scale(asset_dir, scene, out):
    """shared_scale.json (shared-object-scale/v1: what workflow set-scale and the video handoffs read) of an asset
    published with one size in the shared scene (scene-fit, publish --shared-scale): every registered video's
    source_mesh_scale = the shared size / its registration scale; evidence "sampled" where a rest of that video gives
    the size its basis (size_basis: it ends on its support and the image confirms its pose), "registration_only" where
    other videos' rests do, "unverified" where nothing does (the size is the depth map's, or rests on a pose the image
    does not confirm). `size_basis` carries the verdict and the first limitation says it. Its status says how the
    calibration was accepted: automatic_checks (asset_fit correct's acceptance) or sampled_visual_acceptance (a
    review)."""
    from ..shared_object_scale.workflow import stamp
    from .poses import record_sets
    asset_dir, out = Path(asset_dir), Path(out)
    info, record = read(asset_dir / 'object' / 'asset.json'), read(asset_dir / 'fit' / 'calibration.json')
    if record.get('schema') != 'asset-fit-scene-fit/v1' or not info.get('shared_scale'):
        raise ValueError('export-scale needs a scene-fit calibration published with --shared-scale')
    if out.exists():
        raise ValueError(f'{out} exists; use a new folder')
    task, shared = load(Path(record['task']).parent, full=True), float(record['size']['shared'])
    acceptance = asset_dir / 'fit' / 'review.json'
    basis = size_basis.of(record)
    based = {s['source'] for s in basis['samples'] if s['basis']}       # the videos whose rests give the size
    if any(s['basis'] and s['source'] is None for s in basis['samples']):
        based |= {s['source'] for s in record_sets(record) if s['id'] in basis['basis']}
    videos = []
    for source in task['sources']:
        if source.get('registration'):
            a = float(read(source['registration'])['source_to_task_scale'])
            evidence = ('sampled' if source['id'] in based else 'registration_only' if basis['verdict'] == 'verified'
                        else 'unverified')
            why = dict(sampled={}, registration_only={'why': 'no rest of this video gives the size its basis'},
                       unverified={'why': basis['reason']})[evidence]
            videos.append(dict(video=source['id'], source_to_shared_scale=a, source_mesh_scale=shared / a,
                               evidence=evidence, **why, registration=source['registration']))
    mesh = asset_dir / 'object' / 'mesh_centered.obj'
    extent = np.ptp(trimesh.load(mesh, force='mesh', process=False).vertices, 0)
    value = dict(schema='shared-object-scale/v1',
                 status='automatic_checks' if read(acceptance).get('schema') == 'asset-fit-acceptance/v1' else 'sampled_visual_acceptance',
                 object_id=task.get('object'), mesh=stamp(mesh), scene=stamp(scene), shared_scale=shared, units='shared scene units',
                 dimensions_shared_xyz=(extent * shared).tolist(), equation='x_shared = a R x_source + t; source_mesh_scale = shared_scale / a',
                 videos=videos, acceptance=stamp(acceptance), calibration=stamp(asset_dir / 'fit' / 'calibration.json'),
                 mesh_modified=True, full_trajectories_modified=False, size_basis=size_basis.summary(basis),
                 limitations=[f"{name}: {row['verdict']} - {row['reason']}" for name, row in record['decisions'].items()
                              if row['value'] is None and row['verdict'] != 'below_min_change'])
    accepted = read(acceptance)
    if accepted.get('decision') == 'uncorrected':      # the size was fitted, the proportions are the generated ones
        value['limitations'].insert(0, 'proportions as generated, not measured: ' + (accepted.get('refused') or ['uncorrected'])[0])
    if basis['verdict'] != 'verified':                # first: every length that follows from the size inherits it
        value['limitations'].insert(0, size_basis.line(basis))
    path = write(out / 'shared_scale.json', value)
    return dict(shared_scale=path, status=value['status'], shared=shared, videos=len(videos),
                sampled=sum(v['evidence'] == 'sampled' for v in videos), size=basis['verdict'])


def export_scale_for_registrations(asset_dir, scene, out, registrations, *, expected_mesh_sha256=None):
    """Export a batch-local `shared_scale.json` (`shared-object-scale/v1`) binding NEW registered videos
    to an immutable frozen canonical asset (`asset_dir`) and its exact frozen shared size `S`:
        source_mesh_scale = S / source_to_task_scale
    Never modifies `asset_dir` and never re-fits object proportions or scale.
    """
    from ..shared_object_scale.workflow import stamp
    asset_dir, out = Path(asset_dir).resolve(), Path(out).resolve()
    info = read(asset_dir / 'object' / 'asset.json')
    record = read(asset_dir / 'fit' / 'calibration.json')
    acceptance = asset_dir / 'fit' / 'review.json'
    if record.get('schema') != 'asset-fit-scene-fit/v1' or not info.get('shared_scale'):
        raise ValueError('export_scale_for_registrations requires a scene-fit asset published with --shared-scale')
    if out.exists():
        raise ValueError(f'{out} exists; use a new folder')
    mesh = asset_dir / 'object' / 'mesh_centered.obj'
    actual_sha = sha(mesh)
    if expected_mesh_sha256 and actual_sha != expected_mesh_sha256:
        raise ValueError(f'Frozen canonical mesh hash mismatch: {actual_sha[:12]} != {expected_mesh_sha256[:12]}')
    if info.get('mesh_sha256') and actual_sha != info['mesh_sha256']:
        raise ValueError(f'Published asset mesh changed on disk: {actual_sha[:12]} != {info["mesh_sha256"][:12]}')
    shared = float(record['size']['shared'])
    if not (np.isfinite(shared) and shared > 0):
        raise ValueError(f'Invalid frozen shared_scale: {shared}')
    basis_summary = info.get('size_basis') or size_basis.summary(size_basis.of(record))
    videos = []
    for vid, reg_path in sorted(registrations.items()):
        rp = Path(reg_path).resolve()
        reg = read(rp)
        a = float(reg['source_to_task_scale'])
        if not (np.isfinite(a) and a > 0):
            raise ValueError(f'{vid}: invalid source_to_task_scale {a!r} in {rp}')
        videos.append(dict(
            video=vid,
            source_to_shared_scale=a,
            source_mesh_scale=shared / a,
            evidence='registration_only',
            why='bound to frozen canonical asset shared_scale from parent batch',
            registration=str(rp),
        ))
    if not videos:
        raise ValueError('export_scale_for_registrations requires at least one registered video')
    extent = np.ptp(trimesh.load(mesh, force='mesh', process=False).vertices, 0)
    accepted = read(acceptance)
    value = dict(
        schema='shared-object-scale/v1',
        status='automatic_checks' if accepted.get('schema') == 'asset-fit-acceptance/v1' else 'sampled_visual_acceptance',
        object_id=info.get('object'),
        mesh=stamp(mesh),
        scene=stamp(scene),
        shared_scale=shared,
        units='shared scene units',
        dimensions_shared_xyz=(extent * shared).tolist(),
        equation='x_shared = a R x_source + t; source_mesh_scale = shared_scale / a',
        videos=videos,
        acceptance=stamp(acceptance),
        calibration=stamp(asset_dir / 'fit' / 'calibration.json'),
        mesh_modified=False,
        full_trajectories_modified=False,
        frozen_parent_asset=str(asset_dir),
        size_basis=basis_summary,
        limitations=['attached to frozen canonical asset and shared scale from parent batch'],
    )
    path = write(out / 'shared_scale.json', value)
    return dict(shared_scale=path, status=value['status'], shared=shared, videos=len(videos),
                sampled=0, size=(basis_summary or {}).get('verdict', 'unknown'), mesh_sha256=actual_sha)
