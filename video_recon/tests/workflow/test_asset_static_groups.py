"""Stillness is an image hypothesis; visibility samples do not create pose freedoms."""
import cv2
import numpy as np
import pytest
import torch
import trimesh

from obj_retarget.asset_fit import static_groups


def planar_sequence(moving=False, occluded=False):
    """Textured rigid rectangle supported at constant height, with a translating camera.

    Slow sliding keeps neighbouring silhouettes almost identical. Background and object
    have different depths, so a single uncompensated image displacement is insufficient.
    """
    rng = np.random.default_rng(481)
    n, h, w = 49, 160, 240
    background = cv2.GaussianBlur(rng.integers(20, 140, (h, w, 3), dtype=np.uint8), (3, 3), .6)
    texture = cv2.GaussianBlur(rng.integers(100, 250, (70, 90, 3), dtype=np.uint8), (3, 3), .6)
    object_rgb, object_mask = np.zeros_like(background), np.zeros((h, w), np.uint8)
    object_rgb[45:115, 75:165] = texture
    object_mask[45:115, 75:165] = 1
    K = np.array([[220., 0, 120], [0, 220., 80], [0, 0, 1.]])
    rgb, masks, people, depth, cameras = [], [], [], [], []
    for f in range(n):
        eye = .0027 * f
        slide = .18 * f if moving else 0.
        warp = lambda im, x, flags=cv2.INTER_LINEAR: cv2.warpAffine(im, np.array([[1., 0, x], [0, 1, 0]]), (w, h), flags=flags)
        m = warp(object_mask, slide - 220 * eye / 2., cv2.INTER_NEAREST)
        image = warp(background, -220 * eye / 3.)
        image[m > 0] = warp(object_rgb, slide - 220 * eye / 2.)[m > 0]
        person = m.copy() if occluded and 16 <= f <= 28 else np.zeros_like(m)
        if person.any():
            image[m > 0] = [200, 20, 20]
        camera = np.eye(4); camera[0, 3] = eye
        rgb.append(image); masks.append(m); people.append(person)
        depth.append(np.where(m > 0, 2., 3.)); cameras.append(camera)
    masks = np.asarray(masks)
    return dict(rgb=np.asarray(rgb), masks=masks, people=np.asarray(people), depth=np.asarray(depth),
                reliable=masks.copy(), K=np.repeat(K[None], n, 0), c2w=np.asarray(cameras), frame_ids=np.arange(n))


def test_camera_motion_is_compensated_but_slow_supported_sliding_is_not_tied():
    cv2.setNumThreads(1)
    for moving in (False, True):
        obs = planar_sequence(moving)
        rows = static_groups.assess(dict(id='source'), obs, [dict(frames=[0, 48], surfaces=['plane'])])
        assert rows[0]['status'] == ('moving' if moving else 'static')
        if moving:
            assert rows[0]['contradicted']
            a, b = obs['masks'][0] > 0, obs['masks'][1] > 0
            assert (a & b).sum() / (a | b).sum() > .93
            sets = [dict(id=str(i), source='source', kind='static', frames=[i], representative=i) for i in (0, 24, 48)]
            assert all('pose_group' not in s and s['kind'] == 'frame' for s in static_groups.attach(sets, dict(groups=rows)))


def test_full_occlusion_cannot_be_certified_by_a_track_between_visible_endpoints():
    obs = planar_sequence(occluded=True)
    row = static_groups.assess(dict(id='source'), obs, [dict(frames=[0, 48], surfaces=['plane'])])[0]
    assert row['status'] == 'unknown' and row['uncovered']


def test_motion_veto_also_removes_the_pose_tie_inside_a_visibility_sample(tmp_path):
    cameras = np.repeat(np.eye(4)[None], 3, 0); cameras[:, 0, 3] = [0., .2, .4]
    obs = tmp_path / 'obs.npz'; np.savez(obs, c2w=cameras, frame_ids=[0, 1, 2])
    pose = np.eye(4); pose[2, 3] = 3.
    sample = dict(id='sample', source='source', kind='static', frames=[0, 1, 2], representative=0, role='fit')
    grouped = static_groups.attach([sample], dict(groups=[dict(id='moving', source='source', frames=[0, 2], status='moving')]))
    sets, fits = static_groups.independent_frames(dict(sources=[dict(id='source', observations=str(obs))]), grouped,
                                                 dict(source=dict(scale=1., poses=dict(sample=pose))))
    assert len(sets) == 3 and len({s['id'] for s in sets}) == 3
    assert all(len(s['frames']) == 1 and not s.get('pose_group') for s in sets)
    for s in sets:
        assert np.allclose(cameras[s['representative']] @ fits['source']['poses'][s['id']], pose)
    assert sample['frames'] == [0, 1, 2] and sample['kind'] == 'static'


def test_p1_contact_boundaries_do_not_split_a_static_hypothesis_but_moving_state_does(tmp_path):
    from obj_retarget.asset_fit.task import write
    path = write(tmp_path / 'timeline.json', dict(segments=[
        dict(frames=[0, 9], object='rest', surfaces=['plane']),
        dict(frames=[10, 19], object='contact', surfaces=['plane']),
        dict(frames=[20, 29], object='contact', motion='moving', surfaces=['plane']),
        dict(frames=[30, 39], object='contact', surfaces=['plane'])]))
    runs = static_groups.proposals(dict(timeline=path), range(40))
    assert [r['frames'] for r in runs] == [[0, 19], [30, 39]]


def test_join_split_keeps_evidence_and_rejects_changed_evidence(tmp_path):
    from obj_retarget.object_refinement.storage import sha
    image = tmp_path / 'image.png'; image.write_bytes(b'image evidence')
    evidence = [dict(path=str(image), sha256=sha(image))]
    runs = [dict(frames=[0, 39], surfaces=['plane'])]
    split = dict(op='split', at=20, why='visible change', evidence=evidence)
    join = dict(op='join', frames=[0, 39], why='same material points across occlusion', evidence=evidence)
    assert static_groups.edit_runs(runs, [split, join])[0]['frames'] == [0, 39]
    image.write_bytes(b'changed')
    with pytest.raises(ValueError, match='changed'):
        static_groups.edit_runs(runs, [split])


def test_a_size_basis_publishes_ambiguity_for_p9_and_static_export_leaves_out_only_the_ambiguous_group(tmp_path):
    from obj_retarget.asset_fit import correct, publish
    from obj_retarget.asset_fit.task import read, write
    path = write(tmp_path / 'calibration.json', dict(
        contacts=dict(s=dict(support='plane', implied=1., gap=0., gap_sigma=0., penetration=0., sigma=.01)),
        set_agreement={}, boards=[], static_pose_audit=dict(ambiguous=['group'])))
    acceptance = correct.fixed_acceptance(tmp_path / 'acceptance.json', path, {'s'}, {'s': 'rest'}, correct.SETTINGS)
    assert read(acceptance)['decision'] == 'accept'
    assert read(acceptance)['checks']['ambiguous'] == ['group']
    publish.accepted(acceptance)
    # the static export: the ambiguous group of one video gives no static pose and is named with why; the other group
    # of that video and the other video export as usual; a video whose every rest is ambiguous says so
    from obj_retarget.asset_fit.static_poses import fitted_rests, fitted_samples
    np.savez(tmp_path / 'obs.npz', c2w=np.repeat(np.eye(4)[None], 3, 0), frame_ids=np.arange(3))
    task = write(tmp_path / 'task.json', dict(sources=[dict(id=v, observations=str(tmp_path / 'obs.npz')) for v in 'abc']))
    sets = [dict(id='a_s1', source='a', kind='static', frames=[0], representative=0, pose_group='a_g1'),
            dict(id='a_s2', source='a', kind='static', frames=[2], representative=2, pose_group='a_g2'),
            dict(id='b_s1', source='b', kind='static', frames=[1], representative=1, pose_group='b_g1'),
            dict(id='c_s1', source='c', kind='static', frames=[1], representative=1, pose_group='c_g1')]
    write(tmp_path / 'asset/fit/calibration.json', dict(
        schema='asset-fit-scene-fit/v1', task=task, sets=sets, static_pose_audit=dict(ambiguous=['a_g1', 'c_g1']),
        poses={v: {s['id']: np.eye(4).tolist() for s in sets if s['source'] == v} for v in 'abc'}, scales=dict(a=1., b=1., c=1.)))
    _, samples, skipped = fitted_rests(tmp_path / 'asset', 'a')
    assert [s['id'] for s in samples] == ['a_s2']
    assert [(s['set'], s['group']) for s in skipped] == [('a_s1', 'a_g1')] and 'ambiguous' in skipped[0]['why']
    assert [s['id'] for s in fitted_samples(tmp_path / 'asset', 'b')[1]] == ['b_s1']     # another video is untouched
    with pytest.raises(ValueError, match='ambiguous'):
        fitted_samples(tmp_path / 'asset', 'c')


def test_static_initialization_cannot_extend_a_pose_into_motion_vetoed_by_images(tmp_path):
    from obj_retarget.object_refinement.session import static_seeds
    from obj_retarget.object_refinement.storage import sha
    from obj_retarget.asset_fit.task import write
    mesh = tmp_path / 'mesh.obj'; trimesh.creation.box().export(mesh)
    pose = dict(frame=2, certified_interval=[0, 5], pose_world=np.eye(4).tolist(), contacts=[], sample='sample')
    path = write(tmp_path / 'static.json', dict(schema='object-static-poses/v1', units='motion_world', mesh_sha256=sha(mesh), poses=[pose]))
    motion = tmp_path / 'motion.npz'
    np.savez(motion, camera_to_world=np.repeat(np.eye(4)[None], 10, 0), poses_camera=np.repeat(np.eye(4)[None], 10, 0))
    paths = dict(static_poses=path, mesh=str(mesh), motion=str(motion))
    with pytest.raises(ValueError, match='image-checked physical interval'):
        static_seeds(paths, dict(static_intervals=[[0, 9]]), 10)
    rows = static_seeds(paths, dict(static_intervals=[[0, 5]]), 10)
    assert rows[0]['interval'] == [0, 5]


@pytest.mark.skipif(not torch.cuda.is_available(), reason='scene fit rasterizes on the GPU')
def test_one_world_pose_survives_camera_translation_and_size_changes_and_holdout_is_not_refitted():
    pytest.importorskip('nvdiffrast')
    from obj_retarget.asset_fit import scene_fit
    mesh = trimesh.creation.box([.6, .4, 1.])
    K = np.repeat(np.array([[[100., 0, 64], [0, 100., 48], [0, 0, 1.]]]), 3, 0)
    cameras = np.repeat(np.eye(4)[None], 3, 0); cameras[:, 0, 3] = [0., .2, -.3]
    cameras[1, :3, :3] = trimesh.transformations.rotation_matrix(.1, [0, 1, 0])[:3, :3]
    pose = np.eye(4); pose[2, 3] = 3.
    box = dict(name='plane', role='support', centre=np.array([0., -1., 3.]), R=np.eye(3), half=np.array([3., .1, 3.]))
    slots = [dict(id=str(i), source='source', role='fit' if i != 2 else 'holdout', kind='static', pose=pose.copy(),
                  unit=1., registration_scale=1., boxes=[box], up=np.array([0., 1, 0]), pose_group='still') for i in range(3)]
    blank = np.zeros((3, 96, 128), bool)
    plan = dict(axis=2, parts=[dict(name='body', range=[0, 1], measure='chords', directions=[])])
    o = scene_fit.merged(dict(surface_points=100, cover_points=50, chunk=3))
    ev = scene_fit.Evidence(K, np.linalg.inv(cameras), blank, blank, np.arange(3), slots)
    problem = scene_fit.Problem(ev, mesh.vertices, mesh.faces, plan, o)
    with torch.no_grad():
        problem.log_size.fill_(np.log(1.3)); problem.omega[0] = torch.tensor([.04, -.03, .02], device=problem.device)
        problem.delta[0] = torch.tensor([.01, .02, .03], device=problem.device)
        world = problem.world().cpu().numpy()
        R, t = (x.cpu().numpy() for x in problem.pose_camera())
    assert np.allclose(world[0], world[1]) and np.allclose(world[0], world[2])
    recovered = []
    for i in range(3):
        P = np.eye(4); P[:3, :3], P[:3, 3] = R[i], t[i]
        recovered.append(cameras[i] @ P)
    assert np.allclose(recovered[0], recovered[1], atol=2e-6)
    assert np.allclose(recovered[0], recovered[2], atol=2e-6)
    assert problem.held_out() == [] and problem.fit_slots() == [0, 1]
    assert problem.weight.cpu().numpy().tolist() == [.5, .5, 1.]


@pytest.mark.skipif(not torch.cuda.is_available(), reason='scene fit rasterizes on the GPU')
def test_symmetric_material_flips_remain_ambiguous_and_holdout_pixels_cannot_choose_them():
    pytest.importorskip('nvdiffrast')
    from obj_retarget.asset_fit import scene_fit, shared_pose
    mesh = trimesh.creation.box([.6, .4, 1.])
    K = np.repeat(np.array([[[100., 0, 64], [0, 100., 48], [0, 0, 1.]]]), 3, 0)
    cameras = np.repeat(np.eye(4)[None], 3, 0); cameras[:, 0, 3] = [0., .15, -.1]
    pose = np.eye(4); pose[2, 3] = 3.
    flipped = pose.copy(); flipped[:3, :3] = np.diag([-1., 1., -1.])
    box = dict(name='plane', role='support', centre=np.array([0., -.3, 3.]), R=np.eye(3), half=np.array([3., .1, 3.]))
    slots = [dict(id=str(i), source='source', role='fit' if i != 2 else 'holdout', kind='static', pose=pose.copy(),
                  unit=1., registration_scale=1., boxes=[box], up=np.array([0., 1, 0]), pose_group='still',
                  starts=[flipped] if i == 0 else []) for i in range(3)]
    blank = np.zeros((3, 96, 128), bool)
    plan = dict(axis=2, parts=[dict(name='body', range=[0, 1], measure='chords', directions=[])])
    o = scene_fit.merged(dict(surface_points=100, cover_points=50, chunk=3,
                             weights=dict(cover=0., faces=0.), group_search=dict(iterations=15, perturbations=0)))
    make = lambda masks: scene_fit.Problem(scene_fit.Evidence(K, np.linalg.inv(cameras), masks, blank, np.arange(3), slots),
                                          mesh.vertices, mesh.faces, plan, o)
    truth = make(blank)
    with torch.no_grad():
        rast, _ = truth.rasterize(truth.camera(truth.world(), torch.arange(3, device=truth.device)), K=truth.K_all)
        masks = (rast[..., 3] > 0).cpu().numpy()
    reports = []
    for hidden_mask in (False, True):
        evidence = masks.copy(); evidence[2] = hidden_mask
        report = shared_pose.search(make(evidence), log=lambda row: None)['still']
        assert report['status'] == 'ambiguous' and report['alternatives']
        reports.append(report)
    assert reports[0]['best']['cost'] == pytest.approx(reports[1]['best']['cost'], abs=1e-6)
    assert np.allclose(reports[0]['best']['pose_world'], reports[1]['best']['pose_world'], atol=1e-6)
