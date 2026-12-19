"""A clip's grasp qualities and support residuals measured in worker processes are the ones measured in turn."""
from types import SimpleNamespace

import numpy as np
import trimesh

from obj_retarget.humanfit import stability
from obj_retarget.humanfit.objects import Geometry


def scene(n=24):
    rng = np.random.default_rng(5)
    box = trimesh.creation.box(extents=[.2, .1, .3])
    geometry = Geometry(np.asarray(box.vertices), np.asarray(box.faces))
    surface, faces = trimesh.sample.sample_surface(box, 60, seed=1)
    pose = np.tile(np.eye(4), (n, 1, 1))
    pose[:, :3, 3] = rng.normal(0, .05, (n, 3)) + [0, 0, 2.]
    # two "hands" of skin points: one wrapped round the box, one lying on a single face; a little off the surface
    wrapped = surface[:30] + box.face_normals[faces[:30]] * .001
    on_face = surface[30:42]
    local = np.concatenate([wrapped, on_face + box.face_normals[faces[30:42]] * .001])
    V = np.einsum('nij,vj->nvi', pose[:, :3, :3], local) + pose[:, None, :3, 3] + rng.normal(0, .0005, (n, len(local), 3))
    hands = dict(left=SimpleNamespace(vertices=np.arange(30)), right=SimpleNamespace(vertices=np.arange(30, len(local))))
    holding = dict(left=np.ones(n, bool), right=np.arange(n) % 3 != 0)
    bottom = np.asarray(box.vertices)[np.asarray(box.vertices)[:, 2] < 0]

    def support_contacts(f, geo, samples, tolerance):
        return None if f % 7 == 0 else (bottom if f % 2 else np.zeros((0, 3)))
    clip = SimpleNamespace(n=n, valid=np.arange(n) != 5, object_pose=pose, support_contacts=support_contacts,
                           support_normal=np.tile([0., 0., 1.], (n, 1)), up=np.tile([0., 0., 1.], (n, 1)))
    return clip, SimpleNamespace(hands=hands), geometry, dict(vertices_camera=V), holding


def test_frames_measured_in_worker_processes_give_the_same_rows(monkeypatch):
    clip, body, geometry, motion, holding = scene()
    monkeypatch.setenv('OBJ_RETARGET_CPU_WORKERS', '1')
    alone = stability.evaluate(clip, body, geometry, motion, holding, 1.)
    monkeypatch.setenv('OBJ_RETARGET_CPU_WORKERS', '3')
    monkeypatch.setattr(stability, 'INLINE', 4)
    monkeypatch.setattr(stability, '_pool', None)
    together = stability.evaluate(clip, body, geometry, motion, holding, 1.)
    stability._pool.shutdown()
    assert alone.keys() == together.keys()
    for key in alone:
        assert np.array_equal(alone[key], together[key], equal_nan=True), key
    assert np.nanmax(alone['left_grasp_quality']) > 0 and np.isnan(alone['left_grasp_quality'][5])
    assert np.isfinite(alone['support_residual']).sum() > 8 and np.isnan(alone['support_residual'][7])


def test_externally_suspended_asset_detection(tmp_path):
    import json
    from obj_retarget.humanfit.clip import _asset_is_externally_suspended

    def make_asset(name, roles):
        root = tmp_path / name
        (root / 'object').mkdir(parents=True)
        (root / 'fit').mkdir(parents=True)
        mesh = root / 'object' / 'mesh_centered.obj'
        mesh.write_text('v 0 0 0\n')
        cal = root / 'fit' / 'calibration.json'
        cal.write_text(json.dumps(dict(options=dict(roles=roles))))
        (root / 'object' / 'asset.json').write_text(json.dumps(dict(derived_from=dict(calibration=str(cal)))))
        return mesh

    assert _asset_is_externally_suspended(make_asset('susp', dict(s1='suspended', s2='unknown'))) is True
    assert _asset_is_externally_suspended(make_asset('held', dict(s1='held'))) is False
    assert _asset_is_externally_suspended(make_asset('rest', dict(s1='rest', s2='suspended'))) is False
    assert _asset_is_externally_suspended(make_asset('empty', {})) is False
    assert _asset_is_externally_suspended(tmp_path / 'nonexistent.obj') is False
