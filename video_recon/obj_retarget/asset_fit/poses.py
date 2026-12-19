"""Poses and per-video scales of the selected sets with the generated mesh, for the agent's
pose review before any shape change. A wrong end, side or spin here corrupts every later
measurement, so the review drops such sets (ok: false). The outline alone does not show which
faces face the camera; the boards put the faces the video shows (its normal maps) next to the
mesh's, and every row gives the share of object pixels on a wrong face."""
from pathlib import Path

import numpy as np

from ..object_refinement.storage import sha
from . import show
from .sets import agreement, fit_sets, mesh_of, observation_slices
from .task import load, read, reviewed, template, write


def selected(selection_path):
    review, _ = reviewed(selection_path)
    sets = [s for s in review['sets'] if s.get('use', True)]
    if not sets:
        raise ValueError('the selection keeps no set')
    return sets


def faces_label(faces):
    return f" faces {faces['wrong']:.0%} wrong" if faces else ''


def plain(fits):
    return {sid: dict(fit, poses={k: np.asarray(p).tolist() for k, p in fit['poses'].items()},
                      alternatives={k: [dict(a, pose=np.asarray(a['pose']).tolist()) for a in alts]
                                    for k, alts in fit.get('alternatives', {}).items()})
            for sid, fit in fits.items()}


def alternative_boards(target, task, sets, mesh, fits, slices, mesh_label):
    """Every set with near-tie poses: its chosen pose (choice 0) next to the alternatives (choice 1, 2)."""
    shown, extra, labels = [], {}, {}
    for s in sets:
        fit = fits[s['source']]
        alts = fit['alternatives'].get(s['id'], [])
        if not alts:
            continue
        row = fit['rows'][s['id']]
        shown.append(s)
        labels[s['id']] = f"choice 0: {row['contour_px']:.2f}px lean {row['lean_deg']:+.0f} deg{faces_label(row.get('faces'))}"
        for j, a in enumerate(alts, 1):
            sid = f"{s['id']}~{j}"
            shown.append(dict(s, id=sid))
            extra.setdefault(s['source'], {})[sid] = a['pose']
            labels[sid] = f"choice {j}: {a['contour_px']:.2f}px lean {a['lean_deg']:+.0f} deg{faces_label(a.get('faces'))}"
    if not shown:
        return []
    extended = {source: dict(fit, poses={**fit['poses'], **extra.get(source, {})}) for source, fit in fits.items()}
    return show.pose_boards(target, 'alternatives', task, shown, [(f'magenta = {mesh_label}', mesh.vertices, show.MAGENTA)],
                            mesh, extended, slices, labels)


def poses(out, selection_path, name='poses_v001', mesh_path=None):
    """Set poses with the generated mesh, or (mesh_path) with a calibration of it from this
    folder: a fresh search for every set, so sets an earlier mesh posed wrongly can return."""
    out = Path(out)
    task = load(out)
    target = out / name
    if target.exists():
        raise ValueError(f'{target} exists; use a new name')
    sets = selected(selection_path)
    mesh_path = str(Path(mesh_path).resolve()) if mesh_path else task['canonical_mesh']
    mesh = mesh_of(mesh_path)
    if not np.array_equal(np.asarray(mesh.faces), np.asarray(mesh_of(task['canonical_mesh']).faces)):
        raise ValueError('the mesh must be the canonical mesh or a calibration of it (same faces)')
    slices = observation_slices(task, sets)
    fits = fit_sets(task, sets, mesh, slices)
    agree = agreement(fits)
    labels = {sid: f"{a['contour_px']:.1f}px IoU {a['iou']:.2f}{faces_label(a['faces'])}" for sid, a in agree.items()}
    name_of = 'generated mesh' if mesh_path == task['canonical_mesh'] else Path(mesh_path).parent.name + ' mesh'
    board_paths = show.pose_boards(target, 'poses', task, sets, [(f'magenta = {name_of}', mesh.vertices, show.MAGENTA)],
                                   mesh, fits, slices, labels)
    board_paths += alternative_boards(target, task, sets, mesh, fits, slices, name_of)
    record = write(target / 'poses.json', dict(
        schema='asset-fit-poses/v1', selection=str(Path(selection_path).resolve()), selection_sha256=sha(selection_path),
        mesh=mesh_path, mesh_sha256=sha(mesh_path), sets=sets, fits=plain(fits), agreement=agree, boards=board_paths))
    tied = {k for fit in fits.values() for k in fit['alternatives']}
    write(target / 'review.template.json', template(
        record, schema='asset-fit-poses-review/v1',
        sets={s['id']: dict(ok=None, note='', **(dict(choice=0) if s['id'] in tied else {})) for s in sets},
        notes='ok: true only where the outline lies on the object with the right ends, side and spin, and the '
              'faces panel shows the same faces in the same places (the same colour is the same direction; a face '
              'turned the wrong way or the wrong end shows as another colour); ok: false drops the set from '
              'calibration. A low IoU from a wrong shape is fine, a wrong pose is not. choice (sets on '
              'alternatives_*.jpg): the pose whose outline lies on the object with the faces of the video; 0 has the '
              'lowest loss, which does not settle it where the video has no normal maps: leaning towards or away '
              'from the camera gives almost the same outline, so compare the slant of the wide part with the source.'))
    return dict(poses=record, boards=board_paths, sets_with_alternatives=sorted(tied),
                median_contour_px=float(np.median([a['contour_px'] for a in agree.values()])),
                next='open every board, fill a copy of review.template.json (every set ok true/false, and choice '
                     'where alternatives are shown), then plan and calibrate')


def accepted(review_path):
    """Reviewed sets and their fits: (sets, fits with numpy poses, poses record). A set's `choice`
    j > 0 takes its j-th alternative pose."""
    review, record = reviewed(review_path)
    undecided = [k for k, v in review['sets'].items() if v.get('ok') not in (True, False)]
    if undecided:
        raise ValueError('pose review leaves sets undecided: ' + ', '.join(undecided))
    keep = [s for s in record['sets'] if review['sets'][s['id']]['ok']]
    if not keep:
        raise ValueError('pose review keeps no set')
    fits = {}
    for source, fit in record['fits'].items():
        mine = {}
        for k, p in fit['poses'].items():
            r = review['sets'].get(k, {})
            if not r.get('ok'):
                continue
            alts, choice = fit.get('alternatives', {}).get(k, []), r.get('choice', 0)
            if type(choice) is not int or not 0 <= choice <= len(alts):
                raise ValueError(f'{k}: choice must be an integer from 0 to {len(alts)}')
            mine[k] = np.asarray(alts[choice - 1]['pose'] if choice else p)
        if mine:
            fits[source] = dict(fit, poses=mine)
    return keep, fits, record


def record_sets(record):
    """The sets a calibration record measured: from the frames of asset_fit correct, or from its reviewed poses."""
    if record.get('sets') is not None:
        return record['sets']  # physical groups and moving/unknown demotions used by the scene fit itself
    if record.get('frames'):
        return read(record['frames'])['sets']
    return accepted(record['poses_review'])[0]
