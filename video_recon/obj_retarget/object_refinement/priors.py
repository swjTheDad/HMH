"""An environment-priors template for one video: every face of its scene as a finite plane (normal, point, tangent,
bounds), the asset's parts as vertex groups, and a floor barrier. The agent keeps the relations it has seen
(docs/OBJECT_ENVIRONMENT_PRIORS.txt): copy a face's surface into a relation, pick a group, give the intervals, and say
how a contact moves where the object moves on it (motion: pinned, rolling or sliding).

Every length the agent writes is a share of the object's length (lengths: object_length): a band of .01 is one percent
of the object in any scene. No number of scene units is asked for; a relation without a band takes the defaults
(object_units)."""
from pathlib import Path

import numpy as np

from ..workflow.io import read, write
from .storage import sha

AXES = 'xyz'


def faces(scene):
    """[{face, object, role, facing, surface}] for the six faces of every box of the scene; facing is up, down or side
    against the scene's up axis."""
    from ..shared_object_scale.statics import scene_boxes
    boxes, up = scene_boxes(scene)
    rows = []
    for box in boxes:
        for axis in range(3):
            for sign in (1, -1):
                u, v = (axis + 1) % 3, (axis + 2) % 3
                normal = box['R'][:, axis] * sign
                facing = 'side' if up is None else 'up' if normal @ up > .9 else 'down' if normal @ up < -.9 else 'side'
                rows.append(dict(face=f"{box['name']}.{'+' if sign > 0 else '-'}{AXES[axis]}", object=box['name'], role=box['role'],
                                 facing=facing, surface=dict(normal=normal.tolist(), point=(box['centre'] + normal * box['half'][axis]).tolist(),
                                 tangent_u=box['R'][:, u].tolist(), bounds_uv=[-box['half'][u], -box['half'][v], box['half'][u], box['half'][v]])))
    return rows


def part_groups(mesh, colors):
    """{part label: vertex indices} from the asset's colour list (one material per face)."""
    import re
    import trimesh
    spec = read(colors)
    ids = np.load(Path(colors).parent/spec['face_ids'], allow_pickle=False)
    faces_ = np.asarray(trimesh.load(mesh, force='mesh', process=False).faces)
    groups = {}
    for k, label in enumerate(spec.get('labels') or [f'part{k}' for k in range(len(spec['palette']))]):
        name = re.sub(r'[^a-z0-9]+', '_', label.lower()).strip('_') or f'part{k}'
        vertices = np.unique(faces_[ids == k])
        if len(vertices):
            groups[name] = vertices.tolist()
    return groups


def walls(catalog, camera):
    """The camera-facing broad face of every thin obstacle (a wall or a panel: thinner than a tenth of its other sides)."""
    rows = []
    for name in dict.fromkeys(f['object'] for f in catalog if f['role'] in ('obstacle', 'support_obstacle')):
        own = [f for f in catalog if f['object'] == name]
        area = lambda f: f['surface']['bounds_uv'][2] * f['surface']['bounds_uv'][3]
        broad = max(own, key=area)
        side = min(broad['surface']['bounds_uv'][2:])
        thickness = min(abs(np.asarray(f['surface']['point']) - np.asarray(broad['surface']['point'])) @ np.abs(broad['surface']['normal'])
                        for f in own if f['face'] != broad['face'] and abs(np.dot(f['surface']['normal'], broad['surface']['normal'])) > .99)
        if thickness > .2 * side:                                   # a box, not a wall: its faces are audited, not barred
            continue
        facing = [f for f in own if abs(np.dot(f['surface']['normal'], broad['surface']['normal'])) > .99]
        rows.append(max(facing, key=lambda f: np.dot(f['surface']['normal'], camera - np.asarray(f['surface']['point']))))
    return rows


def template(handoff, out):
    h = read(handoff)
    scene = h['scene']['path']; mesh = h['asset']['mesh']; n = h['frames']['frame_count']
    colors = h['asset'].get('mesh_colors')
    colors = colors['path'] if isinstance(colors, dict) else colors
    catalog = faces(scene)
    floors = [f for f in catalog if f['role'] == 'support' and f['facing'] == 'up']
    floor = max(floors, key=lambda f: f['surface']['bounds_uv'][2] * f['surface']['bounds_uv'][3]) if floors else None
    with np.load(h['object_seed']['path'], allow_pickle=False) as z:
        camera = z['camera_to_world'][0][:3, 3]
    # a barrier's bound is the penetration tolerance (the default: no number of scene units is written here)
    barrier = lambda name, basis, surface: dict(name=name, kind='barrier', basis=basis, intervals=[[0, n - 1]], group='all',
                                                surface=surface, maximum=None, projection='contact_ray')
    relations = [barrier('floor_barrier', 'physical: no part of the object passes below the floor', floor['surface'])] if floor else []
    # A seed that enters a wall is not physical there; a barrier lets the solver push the object back out of it (a long
    # handle a little way into the wall behind it, say).
    relations += [barrier(f"{w['object']}_barrier", f"physical: nothing passes through {w['object']} ({w['face']})", w['surface'])
                  for w in walls(catalog, camera)]
    value = dict(schema='object-environment-priors/v1', units='motion_world', lengths='object_length', scene=scene, scene_sha256=sha(scene),
                 mesh=mesh, mesh_sha256=sha(mesh), actually_viewed=False, reviewer='', evidence=[],
                 groups=part_groups(mesh, colors) if colors else {},
                 relations=relations,
                 note='Fill actually_viewed, reviewer, evidence (the source images you looked at) and the contact relations you saw. '
                      'scene_faces lists every face of the scene: copy a surface into a relation. Groups are the asset parts. '
                      'minimum, maximum and sigma are shares of the object\'s length (maximum .01: within one percent of it); '
                      'leave them out for the defaults. Where the object moves on a contact, say how: motion pinned (it turns '
                      'on a point that stays put), rolling, or sliding (dragged or pushed); unsaid, the solve assumes nothing.',
                 scene_faces=catalog)
    write(out, value)
    return dict(template=str(out), faces=len(catalog), groups={k: len(v) for k, v in value['groups'].items()},
                floor=floor['face'] if floor else None,
                next='Keep the relations you saw (gap: nearest point within a band; patch: a contact surface; barrier: never '
                     'through), their bands in shares of the object\'s length, a moving contact\'s motion, bind the evidence, '
                     'save as environment_priors.json')
