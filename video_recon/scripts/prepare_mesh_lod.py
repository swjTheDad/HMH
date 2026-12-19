"""Create a faithful LOD, preserving components by default and documenting changes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh


def exact_cleanup(mesh):
    """Merge identical positions and remove only zero-area/duplicate triangles.

    No tolerance-based welding, hole filling, hull or surface-coordinate changes.
    """
    vertices, inverse = np.unique(np.asarray(mesh.vertices), axis=0, return_inverse=True)
    faces = inverse[np.asarray(mesh.faces)]
    candidate = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    positive = np.asarray(candidate.area_faces) > 0
    faces = faces[positive]
    _, unique = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
    faces = faces[np.sort(unique)]
    cleaned = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    cleaned.remove_unreferenced_vertices()
    return cleaned, {
        'identical_positions_merged': len(mesh.vertices)-len(vertices),
        'zero_area_faces_removed': int((~positive).sum()),
        'duplicate_faces_removed': int(positive.sum()-len(faces)),
        'coordinate_displacement': 0.,
        'hole_filling': False,
        'normals_reoriented': False,
    }


def allocate_faces(counts, total):
    """Preserve small components; distribute the remaining budget proportionally."""
    counts = np.asarray(counts, dtype=int)
    if total <= 0 or not len(counts) or (counts <= 0).any():
        raise ValueError('Positive face budget and nonempty components required')
    if total >= counts.sum():
        return counts
    floor = min(128, max(4, total//len(counts)))
    base = np.minimum(counts, floor)
    if base.sum() > total:
        raise ValueError('Face budget too small to retain every component')
    remaining = int(total-base.sum())
    capacity = counts-base
    quota = remaining*capacity/capacity.sum()
    extra = np.floor(quota).astype(int)
    missing = remaining-int(extra.sum())
    order = np.argsort(-(quota-extra), kind='stable')
    extra[order[:missing]] += 1
    return base+extra


def simplify_components(mesh, target, policy='all'):
    components = trimesh.graph.connected_components(
        mesh.face_adjacency, nodes=np.arange(len(mesh.faces)), min_len=1)
    components = sorted(components, key=len, reverse=True)
    selected = components if policy == 'all' else components[:1]
    if policy not in ('all', 'largest'):
        raise ValueError('Unknown component policy')
    budgets = allocate_faces([len(ids) for ids in selected], target)
    outputs, records = [], []
    for index, (ids, budget) in enumerate(zip(selected, budgets)):
        source = mesh.submesh([ids], append=True, repair=False)
        if budget >= len(source.faces):
            lod = source.copy()
        else:
            # Use the already pinned runtime dependency; trimesh's convenience
            # method needs an additional undeclared fast_simplification package.
            import open3d as o3d
            native = o3d.geometry.TriangleMesh(
                o3d.utility.Vector3dVector(np.asarray(source.vertices)),
                o3d.utility.Vector3iVector(np.asarray(source.faces)))
            reduced = native.simplify_quadric_decimation(int(budget))
            lod = trimesh.Trimesh(vertices=np.asarray(reduced.vertices),
                                  faces=np.asarray(reduced.triangles), process=False)
        if not len(lod.faces) or (source.is_watertight and not lod.is_watertight):
            raise ValueError(f'LOD damaged topology of component {index}')
        outputs.append(lod)
        records.append({'index': index, 'source_faces': len(source.faces),
                        'allocated_faces': int(budget), 'lod_faces': len(lod.faces),
                        'source_bounds': source.bounds.tolist(), 'lod_bounds': lod.bounds.tolist(),
                        'source_watertight': bool(source.is_watertight),
                        'lod_watertight': bool(lod.is_watertight),
                        'unchanged_geometry': bool(budget >= len(source.faces))})
    return trimesh.util.concatenate(outputs), records, list(map(len, components))


def closest_distances(mesh, points):
    # Keep proximity-query memory bounded for high-resolution raw generators.
    return np.concatenate([trimesh.proximity.closest_point(mesh, chunk)[1]
                           for chunk in np.array_split(points, max(1, (len(points)+255)//256))])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--faces', type=int, default=8000)
    p.add_argument('--component-policy', choices=['all','largest'], default='all',
                   help='all preserves small meaningful parts; largest is an explicit historical ablation')
    p.add_argument('--clean-exact-degeneracies', action='store_true')
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    digest = hashlib.sha256(a.input.read_bytes()).hexdigest()
    raw = trimesh.load(a.input, force='mesh', process=False)
    if not np.isfinite(raw.vertices).all() or not len(raw.faces):
        raise ValueError('Source mesh must be finite and nonempty')
    prepared, cleanup = exact_cleanup(raw) if a.clean_exact_degeneracies else (raw.copy(), None)
    if cleanup is not None:
        prepared.export(a.output/'mesh_cleaned.obj')
    mesh, allocations, component_counts = simplify_components(prepared, a.faces, a.component_policy)
    # Verify against all original geometry for the normal all-components mode.
    reference = raw if a.component_policy == 'all' else prepared.submesh(
        [max(trimesh.graph.connected_components(prepared.face_adjacency,
             nodes=np.arange(len(prepared.faces)), min_len=1), key=len)], append=True, repair=False)
    np.random.seed(12345)
    source_points, _ = trimesh.sample.sample_surface(reference, 12000)
    target_points, _ = trimesh.sample.sample_surface(mesh, 12000)
    d1 = closest_distances(mesh, source_points)
    d2 = closest_distances(reference, target_points)
    distances = np.r_[d1,d2]
    size = float(reference.extents.max())
    bbox_shift = float(np.max(np.abs(mesh.bounds-reference.bounds)))/size
    max_error = float(distances.max())/size
    report = dict(source=str(a.input), source_sha256=digest,
        source_faces=len(raw.faces), source_vertices=len(raw.vertices),
        component_policy=a.component_policy, source_watertight=bool(raw.is_watertight),
        cleanup=cleanup, prepared_faces=len(prepared.faces), prepared_watertight=bool(prepared.is_watertight),
        component_faces=component_counts, component_allocations=allocations, lod_faces=len(mesh.faces),
        source_bounds=reference.bounds.tolist(), lod_bounds=mesh.bounds.tolist(),
        source_extents=reference.extents.tolist(), lod_extents=mesh.extents.tolist(),
        sampled_surface_error_max_fraction_of_length=max_error,
        source_to_lod_max_fraction_of_length=float(d1.max())/size,
        lod_to_source_max_fraction_of_length=float(d2.max())/size,
        sampled_surface_error_p99_fraction_of_length=float(np.quantile(distances,.99))/size,
        bbox_change_max_fraction_of_length=bbox_shift,
        sampling='12000 area-weighted surface points in each direction, seed 12345; not a rigorous Hausdorff bound or a per-component surface certificate',
        operation='Explicit component policy and quadric decimation; no rescaling, reshaping, axis change or hole filling',
        decimator='Open3D 0.19.0 simplify_quadric_decimation; maximum_error=inf, boundary_weight=1.0',
        lod_watertight=bool(mesh.is_watertight), lod_winding_consistent=bool(mesh.is_winding_consistent),
        acceptance_limits=dict(sampled_surface_fraction=.002,bbox_fraction=.002),
        passed=bool(max_error<=.002 and bbox_shift<=.002),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if hashlib.sha256(a.input.read_bytes()).hexdigest() != digest:
        raise ValueError('Source mesh changed during LOD generation')
    (a.output/'lod_report.json').write_text(json.dumps(report,indent=2)+'\n')
    if not report['passed']:
        raise ValueError(f'LOD too inaccurate: sampled surface {max_error}, bbox {bbox_shift}')
    mesh.export(a.output/'mesh_lod.obj');mesh.export(a.output/'mesh_lod.glb')
    print(json.dumps(report,indent=2),flush=True)


if __name__ == '__main__':
    main()
