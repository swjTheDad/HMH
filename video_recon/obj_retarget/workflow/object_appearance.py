"""Optional face materials; never change the mesh used by geometry solvers."""
from pathlib import Path
import json
import numpy as np


def reference(handoff, request=None):
    """An explicit null in a render request selects the legacy plain view."""
    if request is not None and 'mesh_colors' in request:
        return request['mesh_colors']
    asset = handoff.get('asset', {})
    return asset.get('mesh_colors', handoff.get('mesh_colors'))


def material_data(mesh_path, value):
    if value is None:
        return {}, None
    from ..object_refinement.regions import material_regions
    from ..common import sha256
    path = Path(value['path'] if isinstance(value, dict) else value).resolve()
    if isinstance(value, dict) and value.get('sha256') and sha256(path) != value['sha256']:
        raise ValueError('Object material manifest changed')
    ids, palette, signature = material_regions(mesh_path, path)
    return dict(object_material_ids=np.asarray(ids, np.int32),
                object_palette=np.asarray(palette, np.float32)), dict(path=str(path), sha256=sha256(path), signature=signature)


def srgb_to_linear(c):
    c = np.asarray(c, float)
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    c = np.clip(np.asarray(c, float), 0, 1)
    return np.where(c <= .0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - .055)


def face_colours(mesh_path, value):
    """uint8 sRGB per face: as the videos showed it (asset_fit colors' face_colors), else its part's colour."""
    from ..object_refinement.regions import material_regions
    path = Path(value['path'] if isinstance(value, dict) else value)
    ids, palette, _ = material_regions(mesh_path, path)
    seen = json.loads(path.read_text()).get('face_colors')
    if seen:
        colours = np.load(path.parent / seen if not Path(seen).is_absolute() else seen, allow_pickle=False)
        if colours.shape != (len(ids), 3):
            raise ValueError('face_colors needs one sRGB colour per face')
        return np.clip(np.round(colours), 0, 255).astype(np.uint8)
    return np.round(255 * linear_to_srgb(np.asarray(palette))[ids]).astype(np.uint8)


def vertex_colors(mesh_path, value):
    """uint8 RGBA per vertex for renderers that take vertex colours (FoundationPose): each vertex
    takes the material covering most of its adjacent face area, in sRGB like the camera images."""
    import trimesh
    from ..object_refinement.regions import material_regions
    path = Path(value['path'] if isinstance(value, dict) else value)
    ids, palette, _ = material_regions(mesh_path, path)
    mesh = trimesh.load(mesh_path, force='mesh', process=False)
    seen = json.loads(path.read_text()).get('face_colors')
    if seen:   # each face as the videos showed it (asset_fit colors): the area-weighted mean of a vertex's faces
        colours = np.load(path.parent / seen if not Path(seen).is_absolute() else seen, allow_pickle=False).astype(float)
        if colours.shape != (len(mesh.faces), 3):
            raise ValueError('face_colors needs one sRGB colour per face')
        total, weight = np.zeros((len(mesh.vertices), 3)), np.zeros(len(mesh.vertices))
        for corner in range(3):
            np.add.at(total, mesh.faces[:, corner], colours * mesh.area_faces[:, None])
            np.add.at(weight, mesh.faces[:, corner], mesh.area_faces)
        rgb = np.round(total / np.maximum(weight, 1e-12)[:, None]).astype(np.uint8)
        return np.c_[rgb, np.full(len(rgb), 255, np.uint8)]
    votes = np.zeros((len(mesh.vertices), len(palette)))
    for corner in range(3):
        np.add.at(votes, (mesh.faces[:, corner], ids), mesh.area_faces)
    rgb = np.round(255 * linear_to_srgb(np.asarray(palette))[votes.argmax(1)]).astype(np.uint8)
    return np.c_[rgb, np.full(len(rgb), 255, np.uint8)]


def material_files(value):
    """Files to bind when handing an object's appearance to the human stage."""
    if value is None:
        return []
    path = Path(value['path'] if isinstance(value, dict) else value).resolve()
    spec = json.loads(path.read_text())
    named = [Path(spec[k]) for k in ('face_ids', 'face_colors') if spec.get(k)]
    return [path] + [p if p.is_absolute() else path.parent / p for p in named]


def scaled_copy(source_mesh, target_mesh, scale, value, output):
    """Rebind face materials only after verifying the adapter's uniform scaling."""
    if value is None:
        return None
    import trimesh
    from ..common import sha256
    arrays, provenance = material_data(source_mesh, value)
    original = trimesh.load(source_mesh, force='mesh', process=False)
    target = trimesh.load(target_mesh, force='mesh', process=False)
    if (not np.array_equal(original.faces, target.faces)
            or original.vertices.shape != target.vertices.shape
            or not np.allclose(original.vertices * scale, target.vertices, rtol=1e-6, atol=1e-7)):
        raise ValueError('Cannot transfer materials to changed mesh topology or geometry')
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    np.save(output / 'face_ids.npy', arrays['object_material_ids'])
    path = output / 'materials.json'
    path.write_text(json.dumps(dict(schema='object-diagnostic-materials/v1',
        mesh_sha256=sha256(target_mesh), face_ids='face_ids.npy',
        palette=arrays['object_palette'].tolist(), source_appearance=provenance,
        geometry_policy='Existing unit conversion only; original face order verified.'), indent=2))
    return str(path)
