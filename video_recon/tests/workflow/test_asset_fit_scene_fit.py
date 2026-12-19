from pathlib import Path
"""asset_fit scene-fit: one shape and one size in a registered scene, from views in several videos."""
import numpy as np
import pytest
import torch
import trimesh

PLAN = dict(axis=2, parts=[dict(name='body', range=[0., 1.], measure='chords', directions=[0, 1], interaction=True)])
SIZE, K = (320, 240), np.array([[300., 0, 160], [0, 300., 120], [0, 0, 1]])


def box_mesh():
    """Canonical box: x .6 (wide), y .4 (thick), z 2 (long)."""
    m = trimesh.creation.box([.6, .4, 2.])
    return trimesh.Trimesh(*trimesh.remesh.subdivide_to_size(m.vertices, m.faces, max_edge=.15), process=False)


def look_at(eye, target):
    z = (target - eye) / np.linalg.norm(target - eye)
    y = np.array([0., -1, 0]); y = y - (y @ z) * z; y /= np.linalg.norm(y)   # camera y points down
    c2w = np.eye(4)
    c2w[:3, :3], c2w[:3, 3] = np.c_[np.cross(y, z), y, z], eye
    return c2w


def rotation(lying, yaw_deg):
    """Canonical -> scene: lying (z along the floor, y up) or standing on its end (z up), turned about up."""
    a = np.radians(yaw_deg)
    turn = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    base = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]]) if lying else np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
    return turn @ base


@pytest.mark.skipif(not torch.cuda.is_available(), reason='the scene fit rasterizes on the GPU')
@pytest.mark.parametrize('with_normals', [False, True])
def test_scene_fit_recovers_a_section_and_the_size_and_names_a_misregistered_video(with_normals):
    pytest.importorskip('nvdiffrast')
    from obj_retarget.asset_fit import calibrate, scene_fit
    mesh = box_mesh()
    V, F = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    truth_size, wider = .25, 1.12          # scene units per canonical unit; the real box is 12 % wider than the mesh
    floor = dict(name='floor', role='support', centre=np.array([0., -.01, 1.]), R=np.eye(3), half=np.array([4., .01, 4.]))
    up = np.array([0., 1, 0])
    # video: (registration scale truly, as registered, camera eye, sets (lying?, yaw, x, z))
    videos = dict(a=(1., 1., [0., .9, -1.4], [(True, 0, 0, .3), (True, 70, .1, .5), (False, 0, -.2, .4)]),
                  b=(1.3, 1.3, [1.1, 1., -1.], [(True, 30, 0, .3), (True, 110, .1, .5), (False, 40, -.2, .4)]),
                  c=(1., 1.2, [.3, .8, -1.5], [(True, 20, 0, .3), (False, 80, .1, .5)]),     # registered 20 % off
                  d=(.8, .8, [-1., 1.1, -1.2], [(True, 150, 0, .3), (True, 45, .1, .5), (False, 120, -.2, .4)]))
    o = scene_fit.merged(dict(settle=150, surface_points=1500, cover_points=150, chunk=16, joint=dict(iterations=250)))
    slots_true, slots_start, Ks, w2c = [], [], [], []
    rng = np.random.default_rng(1)
    for v, (k_true, k_said, eye, poses) in videos.items():
        c2w = look_at(np.asarray(eye) / k_true, np.array([0., 0, .4]) / k_true)
        for j, (lying, yaw, x, z) in enumerate(poses):
            R = rotation(lying, yaw)
            lift = (.2 if lying else 1.) * truth_size        # half the thickness (lying) or the length (standing)
            world = np.eye(4); world[:3, :3], world[:3, 3] = R, np.array([x, lift, z]) / k_true
            boxes = lambda k: [dict(floor, centre=floor['centre'] / k, half=floor['half'] / k)]
            slots_true.append(dict(id=f'{v}{j}', source=v, role='fit', kind='static', pose=world, unit=truth_size / k_true,
                                   registration_scale=k_true, boxes=boxes(k_true), up=up))
            start_size = 1.1 * truth_size / k_said                 # the starting size is 10 % too big
            camera = np.linalg.inv(c2w) @ world
            camera[:3, 3] *= start_size / (truth_size / k_true)    # the same image at that size
            turn = trimesh.transformations.rotation_matrix(np.radians(4), rng.normal(size=3))[:3, :3]
            start = c2w @ camera; start[:3, :3] = turn @ start[:3, :3]
            slots_start.append(dict(slots_true[-1], pose=start, unit=start_size, registration_scale=k_said, boxes=boxes(k_said)))
            Ks.append(K); w2c.append(np.linalg.inv(c2w))
    n = len(Ks)
    blank = np.zeros((n, SIZE[1], SIZE[0]), bool)
    truth = scene_fit.Problem(scene_fit.Evidence(Ks, w2c, blank, blank, np.arange(n), slots_true), V, F, PLAN, o)
    theta = torch.zeros_like(truth.theta); theta[0, 0] = float(np.log(wider))
    with torch.no_grad():
        world = truth.world(theta)
        camera = truth.camera(world, torch.arange(n, device=truth.device))
        rast, _ = truth.rasterize(camera, K=truth.K_all)
        maps = truth.normal_image(camera, rast, truth.K_all).cpu().numpy().astype(np.float16) if with_normals else None
    masks = (rast[..., 3] > 0).cpu().numpy()
    assert masks.reshape(n, -1).any(1).all()
    evidence = scene_fit.Evidence(Ks, w2c, masks, blank, np.arange(n), slots_start, normals=maps)
    result = scene_fit.fit(evidence, V, F, PLAN, dict(calibrate.GATES), o, log=lambda row: None)
    shared = 1.1 * truth_size * np.exp(result['size'])
    assert result['decided']['body.x'] == pytest.approx(wider, rel=.03), result['decisions']['body.x']['reason']
    assert result['decided']['body.y'] is None                 # as generated
    assert shared == pytest.approx(truth_size, rel=.04)
    assert result['disagree'] == ['c']
    assert np.median(result['after']) > .95
    if with_normals:   # the fitted poses show the faces the maps do (video c is left out, its poses not fitted)
        assert np.nanmax(result['faces']['after'][~result['problem'].excluded]) < .02


def test_mask_edge_offsets_find_a_dilated_or_eroded_mask_and_correct_it():
    import cv2
    from obj_retarget.asset_fit import mask_edges
    h, w = 240, 320
    big = np.zeros((h * 8, w * 8), np.uint8)   # a turned box with sub-pixel exact edges, blurred like a camera
    cv2.fillPoly(big, [cv2.boxPoints(((160 * 8, 120 * 8), (50 * 8, 150 * 8), 17.)).astype(np.int32)], 255)
    cover = cv2.resize(big.astype(np.float32) / 255, (w, h), interpolation=cv2.INTER_AREA)
    rgb = cv2.GaussianBlur(np.stack([90 + 100 * cover, 60 + 70 * cover, 40 + 40 * cover], -1), (0, 0), .8).astype(np.uint8)
    truth, kernel = cover >= .5, np.ones((3, 3), np.uint8)
    wider = cv2.dilate(truth.astype(np.uint8), kernel) > 0
    for mask, expected in ((truth, 0.), (wider, 1.), (cv2.erode(truth.astype(np.uint8), kernel) > 0, -1.)):
        xs, ys, normals = mask_edges.boundary_points(mask)
        assert np.nanmedian(mask_edges.offsets(mask, rgb, xs, ys, normals)) == pytest.approx(expected, abs=.35)
    soft, binary = mask_edges.corrected(wider, 1.)
    assert abs(int(binary.sum()) - int(truth.sum())) < .03 * truth.sum() and 0 < soft.min() + 1 and soft.max() <= 1


def test_decide_keeps_a_change_only_where_the_fits_without_a_part_of_the_videos_agree():
    from obj_retarget.asset_fit import calibrate, scene_fit
    gates, part = dict(calibrate.GATES), dict(name='body')
    assert scene_fit.decide([1.1, 1.09, 1.11], part, gates, .1)[:2] == (1.1, 'change')
    assert scene_fit.decide([.8, .78, .83, .79], part, gates, .1)[0] == pytest.approx(.795)   # the median
    assert scene_fit.decide([1.1, .9, 1.3, 1.2], part, gates, .1)[1] == 'not_significant'
    assert scene_fit.decide([1.25, 1.05, 1.3, 1.29], part, gates, .05)[1] == 'unstable'
    assert scene_fit.decide([1.01, 1.01], part, gates, .1)[1] == 'below_min_change'
    assert scene_fit.decide([1.5, 1.5], part, gates, .1)[1] == 'outside_bounds'
    assert scene_fit.decide([1.1], part, gates, .1)[1] == 'insufficient'
    assert [len(s) for s in scene_fit.subsets(list('abcdef'), 8, 1 / 3)] == [4] * 8
    assert len(scene_fit.subsets(list('abc'), 8, 1 / 3)) == 3       # every subset without one of three videos


def test_correct_chooses_rests_first_one_view_per_video_and_holds_out_whole_videos():
    from obj_retarget.asset_fit import correct
    found = {f'v{i:02d}': [dict(id=f'v{i:02d}_s1', source=f'v{i:02d}', kind='static', area=1000 + i, angle_deg=10., elongation=3.),
                           dict(id=f'v{i:02d}_m1', source=f'v{i:02d}', kind='frame', area=900, angle_deg=80., elongation=1.5)]
             for i in range(12)}
    fit, holdout = correct.choose(found, dict(correct.SETTINGS, fit_frames=10, rests=6, holdout_videos=2))
    assert len(fit) == 10 and len(holdout) == 2
    assert {s['source'] for s in holdout}.isdisjoint(s['source'] for s in fit)
    assert len({s['source'] for s in fit}) == 10                    # one view per video before any second view
    assert sum(s['kind'] == 'static' for s in fit) == 6             # rests first, up to `rests`
    assert all(s['role'] == 'fit' for s in fit) and all(s['role'] == 'holdout' for s in holdout)


def test_correct_holds_out_frames_when_the_batch_is_too_small_to_spare_videos():
    from obj_retarget.asset_fit import correct
    found = {v: [dict(id=f'{v}_s1', source=v, kind='static', area=1200, angle_deg=10., elongation=3., representative=5),
                 dict(id=f'{v}_m1', source=v, kind='frame', area=900, angle_deg=80., elongation=1.5, representative=40),
                 dict(id=f'{v}_m2', source=v, kind='frame', area=950, angle_deg=40., elongation=1.2, representative=44),
                 dict(id=f'{v}_m3', source=v, kind='frame', area=800, angle_deg=60., elongation=2., representative=120)]
             for v in ('a', 'b', 'c')}
    fit, holdout = correct.choose(found, dict(correct.SETTINGS))
    # m2 is the clearest moving frame: held out, and m1 (4 frames from it) left out of the fit, so no fitted neighbour
    assert sorted(s['id'] for s in holdout) == ['a_m2', 'b_m2', 'c_m2']
    assert all(s['role'] == 'holdout' for s in holdout) and not {s['id'] for s in holdout} & {s['id'] for s in fit}
    assert not any(s['id'].endswith('_m1') for s in fit)
    assert {s['source'] for s in fit} == {'a', 'b', 'c'}                  # every video still measured
    two = {v: c[:2] for v, c in found.items()}                            # a rest and one moving frame: nothing to spare
    assert correct.choose(two, dict(correct.SETTINGS))[1] == []
    # moving candidates 8 frames apart (the survey's spacing): one is still held out, its neighbours leave the fit
    dense = {v: [dict(id=f'{v}_s1', source=v, kind='static', area=2000, angle_deg=10., elongation=3., representative=100)]
                + [dict(id=f'{v}_m{f}', source=v, kind='frame', area=900 + f, angle_deg=f, elongation=1.5, representative=f)
                   for f in range(0, 48, 8)] for v in ('a', 'b', 'c')}
    fit, holdout = correct.choose(dense, dict(correct.SETTINGS))
    assert len(holdout) == 3 and {s['source'] for s in fit} == {'a', 'b', 'c'}
    at = lambda s: s['representative']
    for h in holdout:
        assert all(abs(at(f) - at(h)) >= 10 for f in fit if f['source'] == h['source'])
        assert any(f['kind'] == 'static' for f in fit if f['source'] == h['source'])


def test_correct_without_anything_held_out_is_unverified_not_accepted(tmp_path):
    import json
    from obj_retarget.asset_fit import correct
    record = dict(set_agreement={f'{v}_m1': dict(role='fit') for v in 'abc'}, size=dict(disagree=[]),
                  plan_content={}, misfaced=[], decisions={})
    (tmp_path / 'calibration.json').write_text(json.dumps(record))
    kept = [dict(id=f'{v}_m1', source=v, role='fit') for v in 'abc']                # three videos measured
    out = correct.accept(tmp_path / 'calibration.json', kept, {}, tmp_path / 'acceptance.json', dict(correct.SETTINGS))
    got = json.loads(Path(out).read_text())
    assert got['decision'] == 'unverified' and 'unverified' in got['refused'][0] and got['checks']['holdout_sets'] == 0
    record['set_agreement']['c_m3'] = dict(role='holdout', generated=dict(iou=.9), calibrated=dict(iou=.91))
    (tmp_path / 'calibration.json').write_text(json.dumps(record))
    out = correct.accept(tmp_path / 'calibration.json', kept, {}, tmp_path / 'acceptance2.json', dict(correct.SETTINGS))
    assert json.loads(Path(out).read_text())['decision'] == 'accept'


def test_static_poses_take_the_scene_fit_rests_in_the_video_world(tmp_path):
    """A scene-fit asset has no shared export: its rests come from the calibration, posed in each set's first camera."""
    import json
    from obj_retarget.asset_fit.static_poses import fitted_samples
    c2w = np.stack([np.eye(4)] * 3)
    c2w[2, :3, 3] = [1., 2., 3.]
    np.savez(tmp_path / 'obs.npz', c2w=c2w, frame_ids=np.array([10, 11, 12]))
    (tmp_path / 'task.json').write_text(json.dumps(dict(sources=[dict(id='v', observations=str(tmp_path / 'obs.npz'))])))
    sets = [dict(id='v_s1', source='v', kind='static', frames=[12], representative=12),
            dict(id='v_m1', source='v', kind='frame', frames=[11], representative=11)]
    (tmp_path / 'frames.json').write_text(json.dumps(dict(sets=sets)))
    camera = np.eye(4); camera[:3, 3] = [0., 0., 2.]
    (tmp_path / 'fit').mkdir()
    (tmp_path / 'fit' / 'calibration.json').write_text(json.dumps(dict(
        schema='asset-fit-scene-fit/v1', task=str(tmp_path / 'task.json'), frames=str(tmp_path / 'frames.json'),
        poses=dict(v=dict(v_s1=camera.tolist(), v_m1=camera.tolist())), scales=dict(v=.2))))
    path, samples = fitted_samples(tmp_path, 'v')
    assert path.endswith('calibration.json') and [s['id'] for s in samples] == ['v_s1']   # rests only
    assert samples[0]['frame'] == 12 and samples[0]['source_scale'] == .2
    assert np.allclose(np.asarray(samples[0]['pose_source'])[:3, 3], [1., 2., 5.])       # into the video's world


def test_with_no_outline_close_enough_only_the_size_is_fitted_on_the_best_frame():
    """Every frame left out for its outline (a thin, curved object the generated mesh cannot match within the limit):
    the best one, a rest first, still fits the size and the proportions stay as generated; frames left out for wrong
    faces never count, and with nothing posed at all the correction refuses with what to look at."""
    import pytest
    from obj_retarget.asset_fit.correct import SETTINGS, size_only
    sets = [dict(id='m1', source='v', kind='moving'), dict(id='s1', source='v', kind='static'),
            dict(id='s2', source='v', kind='static', role='holdout'), dict(id='f1', source='v', kind='static'),
            dict(id='b1', source='v', kind='static')]
    fits = dict(v=dict(rows=dict(m1=dict(contour_px=3.5), s1=dict(contour_px=6.), s2=dict(contour_px=5.2), f1=dict(contour_px=1.),
                                 b1=dict(contour_px=3.2))))
    dropped = dict(m1='outline off by 3.5 px', s1='outline off by 6 px', s2='outline off by 5.2 px',
                   f1='60% of the object on other faces', b1='outline off by 3.2 px; 90% of the object on other faces')
    best, fallback = size_only(sets, fits, dropped, SETTINGS)
    assert best['id'] == 's2' and fallback['contour_px'] == 5.2 and 'only the size' in fallback['reason']
    assert best['role'] == 'fit'                                                   # a held-out frame is fitted here
    with pytest.raises(ValueError, match='no frame could be posed'):
        size_only(sets[3:], fits, dict(f1=dropped['f1']), SETTINGS)


def test_a_single_video_batch_measures_the_one_video_it_has_and_publish_takes_uncorrected(tmp_path):
    """min_sources asks for the videos a batch has (as calibrate counts them): one video measured is enough for a
    batch of one. Publishing takes "accept" (corrected and checked) and "uncorrected" (generated proportions, size
    fitted), never "reject" or "unverified"."""
    import json
    import pytest
    from obj_retarget.asset_fit import correct
    from obj_retarget.asset_fit.task import checked
    (tmp_path / 'task.json').write_text(json.dumps(dict(sources=[dict(id='v')])))
    record = dict(task=str(tmp_path / 'task.json'), size=dict(disagree=[]), plan_content={}, misfaced=[], decisions={},
                  set_agreement={'v_m1': dict(role='fit'), 'v_m3': dict(role='holdout', generated=dict(iou=.9),
                                                                         calibrated=dict(iou=.91))})
    (tmp_path / 'calibration.json').write_text(json.dumps(record))
    kept = [dict(id='v_m1', source='v', role='fit')]
    out = correct.accept(tmp_path / 'calibration.json', kept, {}, tmp_path / 'acceptance.json', dict(correct.SETTINGS))
    assert json.loads(Path(out).read_text())['decision'] == 'accept'
    assert checked(out)[0]['decision'] == 'accept'
    fallback = dict(set=None, contour_px=None, reason='the proportion correction was not accepted: size only')
    out = correct.accept(tmp_path / 'calibration.json', kept, {}, tmp_path / 'uncorrected.json', dict(correct.SETTINGS), fallback)
    assert json.loads(Path(out).read_text())['decision'] == 'uncorrected' and checked(out)[0]['decision'] == 'uncorrected'
    out = correct.accept(tmp_path / 'calibration.json', [], {}, tmp_path / 'unfitted.json', dict(correct.SETTINGS), fallback)
    assert json.loads(Path(out).read_text())['decision'] == 'reject'                # no frame fitted: no size either
    record['set_agreement']['v_m3']['calibrated']['iou'] = .8                       # the correction fits worse
    (tmp_path / 'calibration.json').write_text(json.dumps(record))
    out = correct.accept(tmp_path / 'calibration.json', kept, {}, tmp_path / 'worse.json', dict(correct.SETTINGS))
    assert json.loads(Path(out).read_text())['decision'] == 'reject'
    with pytest.raises(ValueError, match='refused'):
        checked(out)


def test_frames_the_fit_left_out_for_wrong_faces_measure_nothing(tmp_path):
    """The fit itself leaves out frames that show wrong faces (record misfaced): a size-only fallback whose only frame
    went that way fitted nothing and is refused, not published as uncorrected."""
    import json
    from obj_retarget.asset_fit import correct
    (tmp_path / 'task.json').write_text(json.dumps(dict(sources=[dict(id='v')])))
    record = dict(task=str(tmp_path / 'task.json'), size=dict(disagree=[]), plan_content={}, misfaced=['v_s1'],
                  decisions={}, set_agreement={'v_s1': dict(role='fit')})
    (tmp_path / 'calibration.json').write_text(json.dumps(record))
    fallback = dict(set='v_s1', contour_px=5., reason='size only')
    out = correct.accept(tmp_path / 'calibration.json', [dict(id='v_s1', source='v', role='fit')], {},
                         tmp_path / 'acceptance.json', dict(correct.SETTINGS), fallback)
    assert json.loads(Path(out).read_text())['decision'] == 'reject'


@pytest.mark.skipif(not torch.cuda.is_available(), reason='the scene fit rasterizes on the GPU')
def test_a_held_object_in_one_video_keeps_the_depth_maps_size_and_its_views_verify_a_section():
    """One video, the object in a hand all along: no set touches a surface, so nothing sizes it and the size is not
    fitted (it stays exactly where the depth map put it). With too few videos to leave one out, views are left out
    instead: the object is turned through distinct views, and the section that is really wider is found wider by
    every fit. Views of one video are no independent check, so the change is reported (unverified, with its value and
    spread) and not applied. Without a contact each pose is free to turn, which a silhouette trades against the
    section, so the fits agree on a part of the change only: the right way, never past the truth."""
    pytest.importorskip('nvdiffrast')
    from obj_retarget.asset_fit import calibrate, scene_fit
    mesh = box_mesh()
    V, F = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    size, wider = .25, 1.12
    floor = dict(name='floor', role='support', centre=np.array([0., -.01, 1.]), R=np.eye(3), half=np.array([4., .01, 4.]))
    up, c2w = np.array([0., 1, 0]), look_at(np.array([0., .9, -1.4]), np.array([0., .3, .4]))
    o = scene_fit.merged(dict(settle=150, surface_points=1500, cover_points=150, chunk=16, joint=dict(iterations=250)))
    rng = np.random.default_rng(2)
    true, start = [], []
    for j, (lying, yaw, x, z) in enumerate([(True, 0, 0, .3), (True, 70, .1, .5), (False, 0, -.2, .4), (True, 130, .0, .4),
                                           (False, 60, .15, .35)]):
        world = np.eye(4); world[:3, :3], world[:3, 3] = rotation(lying, yaw), np.array([x, .75, z])     # in the air
        true.append(dict(id=f'a_m{j}', source='a', role='fit', kind='frame', pose=world, unit=size, registration_scale=1.,
                         boxes=[floor], up=up))
        turned = world.copy()
        turned[:3, :3] = trimesh.transformations.rotation_matrix(np.radians(4), rng.normal(size=3))[:3, :3] @ world[:3, :3]
        start.append(dict(true[-1], pose=turned))
    n = len(true)
    Ks, w2c, blank = [K] * n, [np.linalg.inv(c2w)] * n, np.zeros((n, SIZE[1], SIZE[0]), bool)
    truth = scene_fit.Problem(scene_fit.Evidence(Ks, w2c, blank, blank, np.arange(n), true), V, F, PLAN, o)
    theta = torch.zeros_like(truth.theta); theta[0, 0] = float(np.log(wider))
    with torch.no_grad():
        rast, _ = truth.rasterize(truth.camera(truth.world(theta), torch.arange(n, device=truth.device)), K=truth.K_all)
    masks = (rast[..., 3] > 0).cpu().numpy()
    assert masks.reshape(n, -1).any(1).all()
    result = scene_fit.fit(scene_fit.Evidence(Ks, w2c, masks, blank, np.arange(n), start), V, F, PLAN, dict(calibrate.GATES), o,
                           log=lambda row: None)
    assert result['size'] == 0. and result['size_fitted'] is False and result['sizes'] == {}      # nothing sized it
    assert result['resampled']['by'] == 'view' and result['resampled']['units'] >= 3
    row = result['decisions']['body.x']
    assert row['by'] == 'view' and len(row['fits']) > 1 and 'views were left out' in row['reason']
    assert row['verdict'] == 'unverified' and result['decided']['body.x'] is None, row['reason']
    assert 1. < min(row['fits']) and 1.02 < float(np.median(row['fits'])) < wider * 1.04          # every fit: wider
    wanted = scene_fit.unverified_changes(result['decisions'], PLAN, dict(calibrate.GATES))
    assert [w['name'] for w in wanted] == ['body.x'] and wanted[0]['by'] == 'view' and wanted[0]['fits'] == len(row['fits'])
    assert result['decided']['body.y'] is None, result['decisions']['body.y']['reason']           # as generated
    assert float(torch.abs(result['final']).max()) == 0.                                          # the shape as generated
    # the same poses seen again are one view: nothing can be left out, and the verdict says so, with the value
    again = [dict(start[0], id=f'a_m{j}') for j in range(3)]
    Ks, w2c = [K] * 3, [np.linalg.inv(c2w)] * 3
    result = scene_fit.fit(scene_fit.Evidence(Ks, w2c, masks[[0, 0, 0]], blank[:3], np.arange(3), again), V, F, PLAN,
                           dict(calibrate.GATES), o, log=lambda row: None)
    assert result['resampled']['units'] == 1
    assert {r['verdict'] for r in result['decisions'].values()} == {'insufficient'}
    assert all(len(r['fits']) == 1 for r in result['decisions'].values())
