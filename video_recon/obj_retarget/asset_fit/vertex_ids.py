"""Vertex ids stored beside a mesh hold only on that mesh.

A calibration made under a request keeps the load-bearing region and the parts that never bear as vertex ids. They name
the right points only on the mesh they were written on, so the record binds them to that mesh's hash (`vertex_ids`,
asset-vertex-ids/v1: mesh_sha256, vertices, bearing, exclude), every reader checks the hash and refuses another mesh
with the reason, and the one operation that changes the topology (asset_fit opening) maps the ids onto the mesh it
writes, by coordinates, and writes them back.
"""
from pathlib import Path

import numpy as np

from ..object_refinement.storage import sha

SCHEMA = 'asset-vertex-ids/v1'


def bind(mesh_path, bearing, exclude, count=None, **more):
    """The ids as a record field, bound to the mesh file they index."""
    if count is None:
        import trimesh
        count = len(trimesh.load(mesh_path, force='mesh', process=False).vertices)
    ids = [int(i) for group in (bearing or [], exclude or []) for i in group]
    if ids and (min(ids) < 0 or max(ids) >= count):
        raise ValueError(f'vertex ids out of range for {mesh_path} ({count} vertices)')
    return dict(schema=SCHEMA, mesh_sha256=sha(mesh_path), vertices=int(count),
                bearing=None if bearing is None else [int(i) for i in bearing], exclude=[int(i) for i in exclude or []], **more)


def of(record, mesh_sha, count=None, where='this mesh'):
    """(bearing ids or None, exclude ids) of a calibration record for the mesh with hash `mesh_sha` (count: its
    vertices). The record's `vertex_ids`; for a record written before the field existed, its options' ids, which index
    the mesh it published. Raises when the ids index another mesh: applied to this one they would name other points."""
    options = record.get('options') or {}
    bound = record.get('vertex_ids') or dict(mesh_sha256=record.get('published_sha256') or record.get('mesh_sha256'),
                                             bearing=options.get('bearing'), exclude=options.get('exclude') or [])
    bearing, exclude = bound.get('bearing'), bound.get('exclude') or []
    if bearing is None and not exclude:
        return None, []                                   # no ids stored: the whole hull bears, on any mesh
    if mesh_sha is not None and bound.get('mesh_sha256') and bound['mesh_sha256'] != mesh_sha:
        raise ValueError(
            f"the calibration's bearing/exclude vertex ids index mesh {str(bound['mesh_sha256'])[:12]}, but {where} is "
            f'{str(mesh_sha)[:12]}: the mesh changed after they were written (an opening carved by an earlier version of the '
            'tool copied them unchanged), so they would name other points. Carve the opening again with this version '
            '(asset_fit opening maps the ids onto the new mesh), or calibrate again on this mesh (fixed-shape with the '
            'request)')
    top = max([*(bearing or []), *exclude], default=-1)
    if count is not None and (top >= count or (bound.get('vertices') not in (None, count))):
        raise ValueError(f'the calibration\'s bearing/exclude vertex ids were written for a mesh of '
                         f"{bound.get('vertices', '?')} vertices, {where} has {count}: calibrate again on this mesh")
    return bearing, exclude


def old_index(old_vertices, vertices, tol):
    """Per vertex of the changed mesh: the old vertex it is (within tol), or -1 for a new one."""
    from scipy.spatial import cKDTree
    d, nearest = cKDTree(np.asarray(old_vertices, float)).query(np.asarray(vertices, float))
    return np.where(d <= tol, nearest, -1)


def remap(ids, index, faces, parent, old_faces, old_count):
    """Old vertex ids on the changed mesh: every vertex that is one of them (index: old_index), and every vertex of a
    triangle of the old surface whose old triangle lay wholly in the region (parent: per new triangle its old one, -1
    for new faces): the rim a cut leaves inside a region belongs to it."""
    inside = np.zeros(int(old_count), bool)
    inside[np.asarray(ids, int)] = True
    kept = np.flatnonzero((index >= 0) & inside[np.maximum(index, 0)])
    whole = inside[np.asarray(old_faces, int)].all(1)
    on = (np.asarray(parent) >= 0) & whole[np.maximum(np.asarray(parent), 0)]
    return np.union1d(kept, np.unique(np.asarray(faces, int)[on])).astype(int)


def moved(record, old_mesh_sha, old_vertices, old_faces, vertices, faces, parent, tol):
    """The record's ids on a mesh an edit made of the one they index (None when the record stores none): dict(bearing,
    exclude, counts), mapped by coordinates (remap). Raises when the ids index another mesh than the edit's base, or
    when the edit cuts the load-bearing region away."""
    bearing, exclude = of(record, old_mesh_sha, len(old_vertices), 'the mesh before the edit')
    if bearing is None and not exclude:
        return None
    index = old_index(old_vertices, vertices, tol)
    new = {name: remap(ids, index, faces, parent, old_faces, len(old_vertices))
           for name, ids in (('bearing', bearing), ('exclude', exclude)) if ids is not None}
    survived = set(index[index >= 0].tolist())
    counts = {name: dict(before=len(ids), after=int(len(new[name])), cut_away=int(len(set(map(int, ids)) - survived)))
              for name, ids in (('bearing', bearing), ('exclude', exclude)) if ids is not None}
    if bearing is not None and len(new['bearing']) < 3:
        raise ValueError('the edit leaves fewer than 3 vertices of the load-bearing region: it cuts away what the object '
                         'stands on; calibrate again on the new mesh instead')
    return dict(bearing=None if bearing is None else new['bearing'].tolist(), exclude=new['exclude'].tolist(), counts=counts)


def carried(new, new_mesh_path, count, old_mesh_sha, by):
    """moved() ids as the record field of the mesh the edit wrote."""
    return bind(new_mesh_path, new['bearing'], new['exclude'], count,
                remapped=dict(from_mesh_sha256=old_mesh_sha, by=by, counts=new['counts'],
                              rule='by coordinates: old vertices kept, plus the rim a cut leaves in a region'))


def path_sha(path):
    return sha(path) if path is not None and Path(path).is_file() else None
