"""asset_fit normals: the faces a video shows (normal maps) against a posed mesh's."""
import json

import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

K = np.array([[300., 0, 160], [0, 300., 120], [0, 0, 1]])
SIZE = (320, 240)


def box():
    """x .6 (wide), y .4 (thick), z 2 (long)."""
    m = trimesh.creation.box([.6, .4, 2.])
    return trimesh.Trimesh(*trimesh.remesh.subdivide_to_size(m.vertices, m.faces, max_edge=.15), process=False)


def pose(rotation, t=(0., 0., 5.)):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = rotation, t
    return T


def standing(turn_deg):
    """The box on its end (z up the image), turned about its long axis: the wide face turns away to one side."""
    up = np.array([[1., 0, 0], [0, 0, -1], [0, 1, 0]])   # canonical z -> camera -y (up in the image)
    return up @ Rotation.from_euler('z', turn_deg, degrees=True).as_matrix()


def test_rendered_normals_face_the_camera_and_tell_faces_apart():
    pytest.importorskip('open3d')
    from obj_retarget.asset_fit import normals
    from obj_retarget.asset_fit.fit import RayRenderer
    m = box()
    renderer = RayRenderer(m.vertices, m.faces, 1., SIZE)
    T = pose(Rotation.from_euler('xyz', [20, 35, 0], degrees=True).as_matrix())
    mask, _, n = renderer.render(T, K)
    on = mask > 0
    ys, xs = np.nonzero(on)
    rays = np.stack([(xs + .5 - K[0, 2]) / K[0, 0], (ys + .5 - K[1, 2]) / K[1, 1], np.ones(len(xs))], 1)
    assert np.allclose(np.linalg.norm(n[on], axis=1), 1, atol=1e-4)
    assert ((n[ys, xs] * rays).sum(1) < 0).all()                      # facing the camera, as the maps
    assert np.median(np.abs(n[on] @ T[:3, :3]).max(1)) > .99          # a box shows its three face directions
    seen = n.astype(np.float16)
    where = normals.region(on)
    assert normals.agreement(n, seen, where)['wrong'] == 0
    turned = pose(T[:3, :3] @ Rotation.from_euler('z', 90, degrees=True).as_matrix())
    assert normals.agreement(renderer.render(turned, K)[2], seen, where)['wrong'] > .2   # the end face stays


def test_the_faces_term_picks_the_pose_whose_faces_the_video_shows_when_outlines_tie():
    """A box on its end turned +30 or -30 degrees about its long axis: almost the same outline, the wide face on
    the other side. The normal map decides."""
    pytest.importorskip('open3d')
    from obj_retarget.asset_fit.fit import ContourObjective, RayRenderer
    m = box()
    renderer = RayRenderer(m.vertices, m.faces, 1., SIZE)
    truth, mirror = pose(standing(30.)), pose(standing(-30.))
    mask, depth, n = renderer.render(truth, K)
    obs = dict(K=K[None], depth=depth[None], masks=mask[None], people=np.zeros_like(mask)[None],
               reliable=mask[None], normals=n[None].astype(np.float16))
    plain = ContourObjective({k: v for k, v in obs.items() if k != 'normals'}, 12., 4.)
    a, b = plain.measure(renderer, 0, truth), plain.measure(renderer, 0, mirror)
    assert abs(a['contour_px'] - b['contour_px']) < 1.5                # the outline hardly tells them apart
    faced = ContourObjective(obs, 12., 4.)
    a, b = faced.measure(renderer, 0, truth), faced.measure(renderer, 0, mirror)
    assert a['faces']['wrong'] < .02 and b['faces']['wrong'] > .3
    assert b['loss'] - a['loss'] > 1.


def test_index_of_finds_the_normal_maps_the_observations_were_prepared_from(tmp_path):
    from obj_retarget.asset_fit import normals
    index = tmp_path / 'moge3_index.json'
    frame = tmp_path / '000003.npz'
    n = np.zeros((48, 64, 3), np.float32)
    n[..., 2] = -1                                                    # facing the camera everywhere
    np.savez(frame, normal=n, mask=np.ones((48, 64), bool))
    index.write_text(json.dumps(dict(schema='moge3-index/v1', frames=[dict(frame=3, path=str(frame))])))
    (tmp_path / 'obs').mkdir()
    (tmp_path / 'obs' / 'request.json').write_text(json.dumps(dict(episode=dict(imports=dict(moge3=dict(index=str(index)))))))
    source = dict(id='a', observations=str(tmp_path / 'obs' / 'observations.npz'))
    assert normals.index_of(source) == str(index)
    assert normals.index_of(dict(source, normals='/explicit.json')) == '/explicit.json'
    maps = normals.load(index, [3, 4], (32, 24))
    assert maps.shape == (2, 24, 32, 3) and np.allclose(maps[0][..., 2], -1) and not maps[1].any()


def test_orientations_from_the_normal_map_include_the_true_rotation():
    """An end-on view (the box pointing away, seen from above): the faces in the map give the rotation."""
    pytest.importorskip('open3d')
    from obj_retarget.asset_fit import normals
    from obj_retarget.asset_fit.fit import RayRenderer
    m = box()
    renderer = RayRenderer(m.vertices, m.faces, 1., SIZE)
    truth = Rotation.from_euler('xyz', [-30, 25, 0], degrees=True).as_matrix()   # long axis away, tilted down
    mask, _, n = renderer.render(pose(truth), K)
    found = normals.orientations(m.vertices, m.faces, n, normals.region(mask > 0))
    flips = [np.diag(d) for d in ([1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1])]   # the box's own symmetries
    angle = lambda a, b: np.degrees(np.arccos(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1)))
    assert min(angle(r, truth @ f) for r in found for f in flips) < 10
