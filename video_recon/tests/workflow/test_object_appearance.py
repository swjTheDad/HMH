"""Appearance survives stage handoffs without changing numerical geometry."""
import json
from pathlib import Path
import numpy as np
import pytest
import trimesh
from obj_retarget.common import sha256
from obj_retarget.workflow.object_appearance import material_data, reference, scaled_copy


@pytest.fixture
def appearance(tmp_path):
    mesh = tmp_path / 'mesh.ply'
    trimesh.creation.box().export(mesh)
    ids = tmp_path / 'face_ids.npy'
    np.save(ids, np.arange(12) % 2)
    path = tmp_path / 'materials.json'
    spec = dict(mesh_sha256=sha256(mesh), face_ids=ids.name, palette=[[.1,.7,.2],[.05,.05,.05]])
    path.write_text(json.dumps(spec))
    return mesh, path, ids, spec


def test_colours_load_from_a_path_or_a_bound_record_and_reject_a_wrong_mesh(appearance, tmp_path):
    from obj_retarget.object_refinement.regions import material_regions
    from obj_retarget.video_task.contract import bound
    mesh, colors, ids, spec = appearance
    by_path = material_regions(mesh, str(colors))
    by_record = material_regions(mesh, bound(colors))            # assets and handoffs carry {path, sha256}
    assert np.array_equal(by_path[0], by_record[0]) and np.array_equal(by_path[0], np.load(ids))
    assert reference(dict(asset=dict(mesh=str(mesh))), {'mesh_colors': None}) is None
    stale = bound(colors); colors.write_text(json.dumps(dict(spec, palette=[[1, 0, 0], [0, 0, 1]])))
    with pytest.raises(ValueError, match='changed'):
        material_regions(mesh, stale)
    spec['mesh_sha256'] = 'wrong'
    colors.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match='different mesh'):
        material_data(mesh, colors)


def test_scaled_material_adapter_verifies_faces_and_units(appearance, tmp_path):
    mesh, colors, _, _ = appearance
    scaled = trimesh.load(mesh, process=False); scaled.vertices *= 2.3
    target = tmp_path/'scaled.ply'; scaled.export(target)
    rebound = scaled_copy(mesh, target, 2.3, colors, tmp_path/'appearance')
    a, _ = material_data(mesh, colors); b, _ = material_data(target, rebound)
    assert np.array_equal(a['object_material_ids'], b['object_material_ids'])
    with pytest.raises(ValueError, match='geometry'):
        scaled_copy(mesh, target, 1., colors, tmp_path/'wrong')
    scaled.faces = scaled.faces[::-1]; scaled.export(target)
    with pytest.raises(ValueError, match='topology'):
        scaled_copy(mesh, target, 2.3, colors, tmp_path/'wrong_faces')


def test_selected_object_colors_reach_child_handoff(appearance, tmp_path, monkeypatch):
    from obj_retarget.video_task import session
    mesh, colors, _, _ = appearance
    (tmp_path/'input.json').write_text(json.dumps(dict(asset=dict(mesh=str(mesh)), object_seed=dict(path='seed'))))
    definition = tmp_path/'definition.json'
    definition.write_text(json.dumps(dict(mesh_colors=str(colors))))
    monkeypatch.setattr(session, 'load', lambda root: {'stages':{'object':{'status':'complete'}}})
    monkeypatch.setattr(session, 'result', lambda root, stage: dict(motion='accepted', definition=str(definition)))
    h = session.child_handoff(tmp_path, tmp_path/'child.json')
    assert h['object_seed']['path'] == 'accepted'
    assert h['asset']['mesh_colors'] == str(colors)
