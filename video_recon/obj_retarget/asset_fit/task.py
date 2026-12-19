"""Task inputs: the generated mesh in a canonical frame and the frozen source videos.

Task JSON (schema asset-fit-task/v1, absolute paths):
  {"object": "short concept name",
   "mesh": "/abs/generated_mesh.obj|glb",
   "canonical_rotation": [[...], [...], [...]],      optional proper rotation source -> canonical;
                                                       default: principal axes (longest -> z)
   "sources": [{"id": "1", "video": "/abs/source.mp4", "observations": "/abs/observations.npz",
                "registration": "/abs/registration.json", "person_scale": 0.21}, ...],   registration optional;
                                                       person_scale optional: the video's scene units per metre of
                                                       the person (the body model's scale), for checks in millimetres
   "reference": "1"}                                    source whose units the published mesh uses
"""
import json
from pathlib import Path

import numpy as np
import trimesh

from ..object_refinement.storage import sha

OBSERVATION_KEYS = ('rgb', 'masks', 'people', 'depth', 'reliable', 'K', 'frame_ids')


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    plain = lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)
    Path(path).write_text(json.dumps(value, indent=1, ensure_ascii=False, default=plain))
    return str(path)


def principal_rotation(vertices):
    """Proper rotation onto the axes of the minimum-volume oriented box: z longest, x middle,
    y shortest (independent of vertex density), with the wider end at negative z.

    Snapped to the mesh's own axes when every box axis is within 10 degrees of one
    (generated meshes usually come axis-aligned); pass canonical_rotation to override.
    """
    vertices = np.asarray(vertices, float)
    to_origin, extents = trimesh.bounds.oriented_bounds(vertices)
    axes = to_origin[:3, :3][np.argsort(extents)]  # rows: shortest, middle, longest box axis
    x, z = axes[1], axes[2]
    t = vertices @ z
    t = (t - t.min()) / np.ptp(t)
    width = lambda end: np.ptp(vertices[end] @ x) + np.ptp(vertices[end] @ axes[0])
    if width(t > .85) > width(t < .15):
        z = -z
    rotation = np.stack([x, np.cross(z, x), z])
    snapped = np.round(rotation)
    if (np.abs(snapped).sum(0) == 1).all() and (np.abs(snapped).sum(1) == 1).all() \
            and (np.abs(rotation[snapped != 0]) >= np.cos(np.radians(10))).all() and np.isclose(np.linalg.det(snapped), 1):
        return snapped
    return rotation


def init(task_path, out):
    from ..assets import prepare
    from ..shape_patch.profile import profile
    out = Path(out)
    if out.exists():
        raise ValueError(f'{out} exists; use a new folder')
    task = read(task_path)
    ids = [s['id'] for s in task['sources']]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError('sources need unique ids')
    if task.get('reference', ids[0]) not in ids:
        raise ValueError('reference must be one of the source ids')
    for s in task['sources']:
        with np.load(s['observations'], allow_pickle=False) as z:
            missing = [k for k in OBSERVATION_KEYS if k not in z.files]
            if missing:
                raise ValueError(f"{s['id']}: observations lack {missing}")
        if not Path(s['video']).is_file():
            raise ValueError(f"{s['id']}: video missing")
    raw = trimesh.load(task['mesh'], force='mesh', process=False)
    rotation = np.asarray(task.get('canonical_rotation') or principal_rotation(np.asarray(raw.vertices)), float)
    if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-6) or not np.isclose(np.linalg.det(rotation), 1):
        raise ValueError('canonical_rotation must be a proper rotation')
    out.mkdir(parents=True)
    raw_path = out / ('raw' + Path(task['mesh']).suffix)
    raw_path.write_bytes(Path(task['mesh']).read_bytes())
    prepare(raw_path, out / 'canonical', dict(source_to_canonical_rotation=rotation.tolist()))
    rows, image = profile(out / 'canonical' / 'mesh_centered.obj', out / 'profile')
    frozen = dict(mesh=stamp(task['mesh']),
                  sources={s['id']: {k: stamp(v) for k, v in s.items() if k in ('video', 'observations', 'registration', 'timeline')}
                           for s in task['sources']})
    write(out / 'task.json', dict(task, schema='asset-fit-task/v1', reference=task.get('reference', ids[0]),
                                  canonical_rotation=rotation.tolist(), frozen=frozen,
                                  canonical_mesh=str(out / 'canonical' / 'mesh_centered.obj')))
    return dict(task=str(out / 'task.json'), canonical_mesh=str(out / 'canonical' / 'mesh_centered.obj'),
                profile=image, next='survey OUT, then open the survey boards')


def stamp(path):
    p = Path(path).resolve()
    return dict(path=str(p), sha256=sha(p), size=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns)


def unchanged(frozen, full=False):
    p = Path(frozen['path'])
    if not p.is_file() or p.stat().st_size != frozen['size']:
        return False
    if full or p.stat().st_mtime_ns != frozen['mtime_ns']:
        return sha(p) == frozen['sha256']
    return True


def template(record_path, **fields):
    """Review template bound to the record's current content."""
    return dict(record=str(Path(record_path).resolve()), record_sha256=sha(record_path), actually_viewed=False,
                reviewer='', viewed_images=[], **fields)


def checked(path):
    """(acceptance, record) of an automatic acceptance (asset-fit-acceptance/v1: the checks of the tool that wrote
    the record, which it names; nobody viewed anything), or reviewed(path) for a review."""
    acceptance = read(path)
    if acceptance.get('schema') != 'asset-fit-acceptance/v1':
        return reviewed(path)
    if sha(acceptance['record']) != acceptance['record_sha256']:
        raise ValueError(f"{acceptance['record']} changed after its automatic checks")
    if acceptance.get('decision') not in ('accept', 'uncorrected'):     # uncorrected: generated proportions, size fitted
        raise ValueError('the automatic checks refused it: ' + '; '.join(acceptance.get('refused', [])))
    return acceptance, read(acceptance['record'])


def reviewed(path):
    """(review, record) of a filled review template whose author opened every board of its record."""
    review = read(path)
    record_path = review['record']
    if sha(record_path) != review['record_sha256']:
        raise ValueError(f'{record_path} changed after the review template was written')
    if review.get('actually_viewed') is not True or not review.get('reviewer'):
        raise ValueError(f'{path}: set actually_viewed to true and name the reviewer')
    record = read(record_path)
    viewed = {str(Path(p).resolve()) for p in review.get('viewed_images', [])}
    missing = [b for b in record['boards'] if str(Path(b).resolve()) not in viewed]
    if missing:
        raise ValueError(f'{path}: boards not viewed: ' + ', '.join(missing))
    return review, record


def load(out, full=False):
    """Task with its inputs checked (size/mtime, or full sha256 when full=True)."""
    task = read(Path(out) / 'task.json')
    items = [('mesh', task['frozen']['mesh'])] + [(f"{sid} {k}", f) for sid, files in task['frozen']['sources'].items()
                                                 for k, f in files.items()]
    for name, frozen in items:
        if not unchanged(frozen, full):
            raise ValueError(f'{name} changed since init: {frozen["path"]}')
    return task
