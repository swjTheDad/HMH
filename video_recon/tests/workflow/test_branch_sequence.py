"""Material identity decisions from geometry and independent observations."""
import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

from obj_retarget.object_refinement import branches as B


def test_surface_frames_find_non_axis_symmetry_about_an_offset_centre():
    polygon = trimesh.creation.cylinder(radius=1., height=1.5, sections=5)
    rotation = Rotation.from_euler('xyz', [13., 21., 37.], degrees=True).as_matrix()
    polygon.vertices = polygon.vertices @ rotation.T + [2., -3., .7]
    turns, report = B.discover(polygon.vertices, polygon.faces)
    expected = rotation @ Rotation.from_euler('z', 72., degrees=True).as_matrix() @ rotation.T
    assert any(np.allclose(t[:3, :3], expected, atol=.04) for t in turns)
    assert any(r['geometric_symmetry'] and abs(r['degrees'] - 72.) < 1 for r in report['candidates'])
    for t in turns:
        assert np.linalg.det(t[:3, :3]) == pytest.approx(1.)
        assert np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3))


def test_no_observation_is_unidentifiable_and_bitwise_keeps_input_labels():
    scores = np.full((30, 3), np.nan)
    selected, adopted, rows = B.choose({'colour': (scores, .05)}, np.ones(30))
    assert np.array_equal(selected, np.zeros(30)) and np.array_equal(adopted, selected)
    assert rows[0]['status'] == 'unidentifiable' and rows[0]['margin'] == 0


def test_a_bad_extra_hypothesis_does_not_hide_true_symmetry_of_the_best_two():
    score=np.zeros((12,3));score[:,2]=-1.
    _, adopted, rows=B.choose({'silhouette':(score,.03)},np.ones(12))
    assert rows[0]['status']=='unidentifiable' and not adopted.any()


def test_clear_evidence_changes_the_whole_shot_and_reports_counterfactual_margin():
    scores = np.zeros((30, 3)); scores[:, 2] = .7
    selected, adopted, rows = B.choose({'colour': (scores, .05)}, np.ones(30))
    assert np.all(selected == 2) and np.array_equal(selected, adopted)
    assert rows[0]['status'] == 'resolved' and rows[0]['margin'] > 10
    assert rows[0]['runner_up'] != 2 and rows[0]['split_stable'] == [True, True]


def test_occluded_mark_is_unknown_and_clear_neighbours_keep_identity():
    scores = np.zeros((40, 3)); scores[:, 1] = .7; scores[10:30] = np.nan
    selected, adopted, rows = B.choose({'mark': (scores, .25)}, np.ones(40))
    assert np.all(adopted == 1) and np.all(selected == 1)
    assert rows[0]['status'] == 'resolved'
    # A missing candidate score is never interpreted as disagreement.
    missing = np.array([[.8, np.nan, .2]])
    assert B.costs(missing, np.ones(1), .05)[0, 1] == 0.


def test_conflicting_independent_evidence_produces_a_finding_not_an_arbitrary_flip():
    a = np.zeros((20, 2)); a[:, 1] = .8
    b = np.zeros((20, 2)); b[:, 0] = .5
    _, adopted, rows = B.choose({'colour': (a, .05), 'normal': (b, .1)}, np.ones(20))
    assert rows[0]['status'] == 'ambiguous' and rows[0]['conflicts'] == ['normal']
    assert not adopted.any()


def test_parity_instability_is_explicit_and_cuts_do_not_propagate_identity():
    scores = np.zeros((40, 2)); scores[::2, 1] = .8; scores[1::2, 0] = .6
    _, adopted, rows = B.choose({'colour': (scores, .1)}, np.ones(40))
    assert rows[0]['status'] == 'ambiguous' and not adopted.any()
    scores[:20] = [0., .8]; scores[20:] = np.nan
    _, adopted, rows = B.choose({'colour': (scores, .1)}, np.ones(40), cuts=[20])
    assert np.all(adopted[:20] == 1) and not adopted[20:].any()
    assert [r['status'] for r in rows] == ['resolved', 'unidentifiable']


def test_a_reviewed_static_reference_does_not_need_two_duplicate_image_observations():
    scores = np.full((20, 2), np.nan); scores[9] = [-2., 0.]
    _, adopted, rows = B.choose({'static': (scores, .1, np.ones(20))}, np.zeros(20))
    assert np.all(adopted == 1) and rows[0]['status'] == 'resolved'


def test_sparse_observations_are_split_by_observation_order():
    scores = np.full((30, 2), np.nan)
    scores[::2] = [0., .8]
    _, adopted, rows = B.choose({'colour': (scores, .05)}, np.ones(30))
    assert np.all(adopted == 1)
    assert rows[0]['split_stable'] == [True, True]


def test_single_image_uses_disjoint_spatial_evidence_and_keeps_disagreement():
    channels = {'silhouette': (np.array([[.3, .8]]), .03)}
    _, adopted, rows = B.choose(channels, np.ones(1), splits=[channels, channels])
    assert adopted[0] == 1 and rows[0]['status'] == 'resolved'
    contrary = {'silhouette': (np.array([[.8, .3]]), .03)}
    _, adopted, rows = B.choose(channels, np.ones(1), splits=[channels, contrary])
    assert not adopted.any() and rows[0]['status'] == 'ambiguous'


def test_snapshot_confidence_does_not_compare_areas_across_cuts():
    from obj_retarget.asset_fit.fit import RayRenderer
    mesh = trimesh.creation.box([.6, .4, .8])
    poses = np.repeat(np.eye(4)[None], 2, 0)
    poses[:, 2, 3] = [2., 4.]
    K = np.array([[110., 0, 40], [0, 110., 30], [0, 0, 1.]])
    renderer = RayRenderer(mesh.vertices, mesh.faces, 1., (80, 60))
    rendered = [renderer.render(p, K) for p in poses]
    obs = dict(masks=np.array([r[0] for r in rendered]), depth=np.array([r[1] for r in rendered]),
               K=np.repeat(K[None], 2, 0))
    _, report = B.evaluate(obs, poses, mesh.vertices, mesh.faces, renderer.render,
                           transforms=np.eye(4)[None], cuts=[1])
    assert report['confidence'] == [1., 1.]


def test_refitted_snapshot_branches_recover_visible_structure_at_fixed_scale():
    from obj_retarget.asset_fit.fit import ContourObjective, RayRenderer, SETTINGS
    from obj_retarget.asset_fit.branch_fit import refine
    pieces = []
    for size, offset in (([.25, 1.4, .3], [-.4, 0., 0.]),
                         ([1.1, .25, .4], [.05, .58, .05]),
                         ([.3, .4, .5], [.38, -.2, .18])):
        part = trimesh.creation.box(size)
        part.vertices += offset
        pieces.append(part)
    mesh = trimesh.util.concatenate(pieces)
    K = np.array([[120., 0, 60], [0, 120., 50], [0, 0, 1.]])
    truth = np.eye(4)
    truth[:3, :3] = Rotation.from_euler('xyz', [8., -23., 6.], degrees=True).as_matrix()
    truth[2, 3] = 3.
    turn = np.eye(4); turn[:3, :3] = np.diag([-1., -1., 1.])
    turn[:3, 3] = mesh.centroid - turn[:3, :3] @ mesh.centroid
    renderer = RayRenderer(mesh.vertices, mesh.faces, 1., (120, 100))
    mask, depth, normal = renderer.render(truth, K)
    obs = dict(masks=mask[None], people=np.zeros_like(mask)[None], depth=depth[None],
               reliable=(depth > 0)[None], K=K[None], frame_ids=np.array([0]), normals=normal[None])
    poses = (truth @ turn)[None]
    objective = ContourObjective(obs, SETTINGS['truncate_px'], SETTINGS['loss_px'])
    rows = [objective.measure(renderer, 0, poses[0])]
    before = rows[0]['iou']
    refine(mesh, obs, [0], poses, rows, [[]], 1., SETTINGS)
    assert rows[0]['branch_identity']['applied']
    assert rows[0]['iou'] > before + .3
    assert rows[0]['iou'] > .9
    assert truth[:3, 1] @ poses[0, :3, 1] > .7
    correct = truth[None].copy()
    correct_rows = [objective.measure(renderer, 0, truth)]
    refine(mesh, obs, [0], correct, correct_rows, [[]], 1., SETTINGS)
    assert np.array_equal(correct, truth[None])


def test_positive_surface_transport_distinguishes_materials_and_ignores_hidden_images():
    from obj_retarget.asset_fit.fit import RayRenderer
    from obj_retarget.asset_fit.transport import observations
    mesh = trimesh.creation.box([1.2, .8, .3])
    size = (120, 100)
    K = np.array([[120., 0, 60], [0, 120., 50], [0, 0, 1.]])
    truth = np.repeat(np.eye(4)[None], 3, 0); truth[:, 2, 3] = 3.
    renderer = RayRenderer(mesh.vertices, mesh.faces, 1., size)
    mask, depth, _ = renderer.render(truth[0], K)
    image = np.full((100, 120, 3), 30, np.uint8)
    image[mask > 0] = np.random.default_rng(19).integers(40, 240, (int(mask.sum()), 3), dtype=np.uint8)
    obs = dict(rgb=np.repeat(image[None], 3, 0), masks=np.repeat(mask[None], 3, 0),
               people=np.zeros((3, 100, 120), np.uint8), depth=np.repeat(depth[None], 3, 0),
               K=np.repeat(K[None], 3, 0), frame_ids=np.arange(3))
    groups, evidence = observations(obs, truth, mesh.vertices, mesh.faces, 1, dict(before=0, after=2))
    assert evidence['status'] == 'measured' and len(groups) == 2
    assert all(row['cast'] > 0 for row in evidence['references'])
    turn = np.eye(4); turn[:3, :3] = np.diag([-1., -1., 1.])
    wrong = truth[1:2] @ turn
    target = {key: value[1:2] for key, value in obs.items()}
    recovered, report = B.evaluate(target, wrong, mesh.vertices, mesh.faces, renderer.render,
                                   transforms=np.stack([np.eye(4), turn]), matches=groups)
    assert report['applied'] and np.allclose(recovered, truth[1:2])
    obs['masks'][1] = 0; obs['people'][1] = 1
    groups, evidence = observations(obs, truth, mesh.vertices, mesh.faces, 1, dict(before=0, after=2))
    assert not groups and evidence['status'] == 'incomplete'
    assert all(row['tracked'] == 0 for row in evidence['references'])


def test_actual_rotation_and_a_symmetry_without_print_are_retained_exactly():
    from obj_retarget.asset_fit.fit import RayRenderer
    mesh = trimesh.creation.box([.6, .4, .8])
    n = 10
    poses = np.repeat(np.eye(4)[None], n, 0)
    poses[:, :3, :3] = Rotation.from_euler('y', np.linspace(0., 180., n), degrees=True).as_matrix()
    poses[:, 2, 3] = 3.
    K = np.array([[110., 0, 40], [0, 110., 30], [0, 0, 1.]])
    renderer = RayRenderer(mesh.vertices, mesh.faces, 1., (80, 60))
    frames = [renderer.render(p, K) for p in poses]
    obs = dict(rgb=np.full((n, 60, 80, 3), 180, np.uint8), masks=np.array([r[0] for r in frames]),
               depth=np.array([r[1] for r in frames]), K=np.repeat(K[None], n, 0))
    transforms = np.repeat(np.eye(4)[None], 2, 0); transforms[1, :3, :3] = np.diag([-1., -1., 1.])
    out, report = B.evaluate(obs, poses, mesh.vertices, mesh.faces, renderer.render, transforms=transforms)
    assert np.array_equal(out, poses) and not report['applied']
    assert report['runs'][0]['status'] == 'unidentifiable'
    assert Rotation.from_matrix(out[0, :3, :3].T @ out[-1, :3, :3]).magnitude() == pytest.approx(np.pi)


def test_rendered_materials_recover_a_wrong_branch_without_moving_a_correct_one():
    from obj_retarget.asset_fit.fit import RayRenderer
    mesh = trimesh.creation.box([.6, .4, .8])
    colours = np.array([[50, 160, 220], [220, 70, 50], [120, 80, 220],
                        [230, 200, 70], [80, 210, 130], [230, 110, 180]], np.uint8)
    face_id = mesh.face_normals.argmax(1) * 2 + (mesh.face_normals.min(1) < -.5)
    colours = colours[face_id]
    n, size = 12, (120, 100)
    K = np.array([[160., 0, 60], [0, 160., 50], [0, 0, 1.]])
    truth = np.repeat(np.eye(4)[None], n, 0)
    truth[:, :3, :3] = Rotation.from_euler('xyz', [[20., -35. + i, 12.] for i in range(n)], degrees=True).as_matrix()
    truth[:, 2, 3] = 3.
    renderer = RayRenderer(mesh.vertices, mesh.faces, 1., size)
    u, v = np.meshgrid(np.arange(size[0]) + .5, np.arange(size[1]) + .5)
    directions = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1).reshape(-1, 3)
    images, masks, depths = [], [], []
    for p in truth:
        origin = -(p[:3, :3].T @ p[:3, 3])
        rays = np.c_[np.broadcast_to(origin, directions.shape), directions @ p[:3, :3]]
        hit = renderer.scene.cast_rays(renderer.o3d.core.Tensor(rays.astype(np.float32)))
        ids = hit['primitive_ids'].numpy()
        image = np.zeros((len(ids), 3), np.uint8)
        valid = np.isfinite(hit['t_hit'].numpy())
        image[valid] = colours[ids[valid]]
        images.append(image.reshape(size[1], size[0], 3))
        mask, depth, _ = renderer.render(p, K)
        masks.append(mask); depths.append(depth)
    obs = dict(rgb=np.asarray(images), masks=np.asarray(masks), depth=np.asarray(depths), K=np.repeat(K[None], n, 0))
    transforms = np.repeat(np.eye(4)[None], 2, 0)
    transforms[1, :3, :3] = np.diag([-1., -1., 1.])
    correct, report = B.evaluate(obs, truth, mesh.vertices, mesh.faces, renderer.render,
                                  face_rgb=colours, transforms=transforms)
    assert np.array_equal(correct, truth) and not report['applied']
    wrong = truth @ transforms[1]
    recovered, report = B.evaluate(obs, wrong, mesh.vertices, mesh.faces, renderer.render,
                                    face_rgb=colours, transforms=transforms)
    assert report['applied'] and report['runs'][0]['status'] == 'resolved'
    assert np.allclose(recovered, truth, atol=1e-10)


def test_geometrically_equivalent_static_ambiguity_exports_without_claiming_identity(tmp_path):
    import json
    from obj_retarget.asset_fit.static_poses import fitted_samples
    fit = tmp_path/'fit'; fit.mkdir()
    observation = tmp_path/'observations.npz'
    np.savez(observation, c2w=np.eye(4)[None], frame_ids=[0])
    task = tmp_path/'task.json'
    task.write_text(json.dumps(dict(sources=[dict(id='source', observations=str(observation))])))
    record = dict(schema='asset-fit-scene-fit/v1', task=str(task),
                  static_pose_audit=dict(ambiguous=['group'], material_only=['group']),
                  sets=[dict(id='sample', source='source', kind='static', frames=[0], representative=0,
                             pose_group='group', physical_interval=[0, 0])],
                  poses=dict(source=dict(sample=np.eye(4).tolist())), scales=dict(source=1.))
    (fit/'calibration.json').write_text(json.dumps(record))
    _, samples = fitted_samples(tmp_path, 'source')
    assert len(samples) == 1 and samples[0]['orientation'] == 'unidentifiable'


def test_seed_branch_check_discovers_the_observations_normal_index(tmp_path):
    import json
    from obj_retarget.workflow.fp import branch_normals
    normal=np.zeros((6,8,3),np.float32);normal[:,:,2]=-1.
    path=tmp_path/'map.npz';np.savez(path,normal=normal)
    index=tmp_path/'index.json'
    index.write_text(json.dumps(dict(frames=[dict(frame=3,path=str(path))])))
    (tmp_path/'request.json').write_text(json.dumps(dict(episode=dict(imports=dict(moge3=dict(index=str(index)))))))
    obs=dict(masks=np.ones((1,6,8),np.uint8),frame_ids=np.array([3]))
    found=branch_normals(tmp_path/'observations.npz',obs)
    assert found.shape==(1,6,8,3) and np.all(found[0,:,:,2]==-1.)
    assert not np.any(found[:,:,:,:2])
