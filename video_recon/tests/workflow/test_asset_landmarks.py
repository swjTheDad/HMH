"""asset_fit landmarks: pose only (P) against pose and a shared stretch (S), judged on holdout points."""
import json
from pathlib import Path

import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

from obj_retarget.asset_fit.landmarks import SCHEMA, diagnose, project

FAST = dict(starts=2, jitter=3, grid=13)


def scene(tmp_path, true_stretch=1., start_error=True, corners=range(8), holdout=(5, 6, 7)):
    """A box asset seen in two poses; the object seen is the asset stretched along z by true_stretch."""
    mesh = trimesh.creation.box(extents=[1., .6, .8])
    mesh.export(tmp_path / 'asset.obj')
    K = np.array([[800., 0, 320], [0, 800., 240], [0, 0, 1]])
    truth = [(Rotation.from_euler('xy', [20, 30], degrees=True).as_matrix(), np.array([0., 0., 4.])),
             (Rotation.from_euler('xy', [-15, -40], degrees=True).as_matrix(), np.array([.3, -.1, 4.5]))]
    poses = np.repeat(np.eye(4)[None], 2, 0)
    for f, (R, t) in enumerate(truth):
        turn = Rotation.from_euler('z', 6 if start_error else 0, degrees=True).as_matrix()
        poses[f, :3, :3], poses[f, :3, 3] = turn @ R, t + (np.array([.15, -.1, .2]) if start_error else 0)
    np.savez(tmp_path / 'motion.npz', poses_camera=poses, intrinsics=np.repeat(K[None], 2, 0), scale=np.asarray(1.),
             image_size=np.array([640, 480]))
    corner = np.array([[x, y, z] for x in (-.5, .5) for y in (-.3, .3) for z in (-.4, .4)])
    seen = corner * [1, 1, true_stretch]
    landmarks = []
    for i in corners:
        landmarks.append(dict(id=f'c{i}', model=corner[i].tolist(), observations=[
            dict(frame=f, uv=project(K, R, t, seen[[i]])[0].tolist(), radius_px=2., split='holdout' if i in holdout else 'fit')
            for f, (R, t) in enumerate(truth)]))
    request = dict(schema=SCHEMA, mesh=str(tmp_path / 'asset.obj'), motion=str(tmp_path / 'motion.npz'), uv_size=[640, 480],
                   landmarks=landmarks, shape=[dict(name='height', axis=[0, 0, 1], range=[.8, 1.4])])
    path = tmp_path / 'request.json'
    path.write_text(json.dumps(request))
    return path


def result(tmp_path, **kw):
    out = diagnose(scene(tmp_path, **kw), tmp_path / 'out', FAST)
    return json.loads(Path(out['result']).read_text())


def test_a_wrong_proportion_is_told_from_a_wrong_pose(tmp_path):
    r = result(tmp_path, true_stretch=1.25)
    assert r['compare']['better'] == 'shape' and abs(r['shape']['values'][0] - 1.25) < .06
    assert r['shape']['summary']['holdout']['median_px'] < .5 < r['pose']['summary']['holdout']['median_px']
    assert r['accepted'] is False and r['publish'] is False


def test_a_wrong_pose_alone_keeps_the_proportion(tmp_path):
    r = result(tmp_path, true_stretch=1.)
    assert abs(r['shape']['values'][0] - 1.) < .06 and r['pose']['summary']['holdout']['median_px'] < .5
    assert r['pose']['poses'][0]['turn_deg'] > 3                       # the pose moved off its start


def test_points_that_cannot_tell_say_so(tmp_path):
    # only the top face's corners: a stretch along z about the box centre moves them all alike, a shift of the pose
    r = result(tmp_path, true_stretch=1., corners=[1, 3, 5, 7], holdout=(7,))
    assert r['shape']['flat'] < .05


def test_the_exact_solution_is_kept_for_other_tools(tmp_path):
    """The record's numbers put every mark where the fit put it; the motion holds the solved poses, the mesh the stretch."""
    r = result(tmp_path, true_stretch=1.25)
    for name in ('pose', 'shape'):
        sol = r['solutions'][name]
        record = json.loads(Path(sol['record']).read_text())
        A, b = np.array(record['affine']['A']), np.array(record['affine']['b'])
        request = json.loads((tmp_path / 'request.json').read_text())
        model = {lm['id']: np.array(lm['model']) for lm in request['landmarks']}
        with np.load(sol['motion'], allow_pickle=False) as z:
            assert z['solved'].all()
            for row in r['observations'][name]:
                g = next(g for g in record['groups'] if row['frame'] in g['frames'])
                X = record['scale'] * (A @ model[row['landmark']] + b)
                q = project(np.array(g['K']), np.array(g['R']), np.array(g['t']), X[None])[0]
                assert np.allclose(q, row['projected'], atol=1e-6)
                T = z['poses_camera'][row['frame']]
                assert np.allclose(T[:3, :3], g['R']) and np.allclose(T[:3, 3], g['t'])
        mesh = trimesh.load(sol['mesh'], force='mesh', process=False)
        source = trimesh.load(request['mesh'], force='mesh', process=False)
        assert np.allclose(mesh.vertices, source.vertices @ A.T + b, atol=1e-6)
        assert record['inputs']['mesh']['sha256'] and record['publish'] is False
    assert abs(np.array(json.loads(Path(r['solutions']['shape']['record']).read_text())['M'])[2, 2] - r['shape']['values'][0]) < 1e-9


def test_the_whole_mesh_is_drawn_at_each_solution(tmp_path):
    import cv2
    path = scene(tmp_path, true_stretch=1.25)
    request = json.loads(path.read_text())
    writer = cv2.VideoWriter(str(tmp_path / 'clip.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 10, (640, 480))
    for _ in range(2):
        writer.write(np.full((480, 640, 3), 90, np.uint8))
    writer.release()
    request['video'] = str(tmp_path / 'clip.mp4')
    path.write_text(json.dumps(request))
    out = diagnose(path, tmp_path / 'out', FAST)
    r = json.loads(Path(out['result']).read_text())
    assert 'mesh_board_error' not in r, r.get('mesh_board_error')
    board = cv2.imread(str(tmp_path / 'out' / 'mesh_board.jpg'))
    assert board is not None and ((board[..., 1] > 150) & (board[..., 2] < 100)).sum() > 100     # a green outline


# ---- supported variants: the rests stand on their support (landmarks_support)
def look_at(eye, target):
    f = np.asarray(target, float) - eye; f /= np.linalg.norm(f)
    right = np.cross(f, [0., 0., 1.]); right /= np.linalg.norm(right)
    down = np.cross(f, right)
    C = np.eye(4); C[:3, :3] = np.stack([right, down, f], 1); C[:3, 3] = eye
    return C


BASE_OP = dict(op='scale', axis=2, range=[0., .1], factors=['k', 'k', 1], anchor=[.5, .5, 0.], blend=0.)


def standing_scene(tmp_path, size=1.1, yaw=30., lift=0., mode='rest', start_tilt=8., base_scale=None):
    """A lamp-like asset (base slab, pole, a low cord beside the base) standing on a table, seen from above at an
    angle; the truth at `size` times the motion's scale, turned `yaw`, raised `lift` off the table."""
    from obj_retarget.asset_fit import support_roles
    from obj_retarget.pipeline.decisions import sha256
    base = trimesh.creation.box(extents=[.6, .6, .1]); base.apply_translation([0, 0, .05])
    pole = trimesh.creation.box(extents=[.06, .06, .9]); pole.apply_translation([.2, 0, .55])
    cord = trimesh.creation.box(extents=[.5, .04, .02]); cord.apply_translation([.55, 0, .01])
    mesh = trimesh.util.concatenate([base, pole, cord])
    mesh.apply_translation(-(mesh.bounds[0] + mesh.bounds[1]) / 2)
    mesh_path = tmp_path / 'asset.obj'; mesh.export(mesh_path)
    mesh = trimesh.load(mesh_path, force='mesh', process=False)
    v = np.asarray(mesh.vertices)                 # base 0-7, pole 8-15, cord 16-23 (eight corners each)
    low = v[:, 2].min()
    under = [i for i in range(8) if np.isclose(v[i, 2], v[:8, 2].min())]
    request = dict(schema=support_roles.SCHEMA, asset_mesh=str(mesh_path), asset_mesh_sha256=sha256(mesh_path),
                   bearing=dict(vertices=under), exclude=dict(vertices=list(range(16, 24))),
                   rests=[dict(video='v', frames=[0, 1], mode=mode, support='table')])
    bearing_ids = support_roles.load(write_json(tmp_path / 'calib.json', request), v)['bearing_ids']
    scene = write_json(tmp_path / 'scene.json', dict(schema_version='task-scene/v1',
        coordinates=dict(world_frame='source', units='m', meters_per_unit=1., scale_status='calibrated', calibration='synthetic',
                         up_axis=[0, 0, 1]),
        objects=[dict(name='table', role='support', kind='box', position=[0, 0, -.05], quaternion_wxyz=[1, 0, 0, 0],
                      geometry=dict(half_size=[3, 3, .05]), friction=[.5, .005, .0001], provenance=dict(evidence=[], assumptions=[]))],
        goal_support='table', review=dict(status='needs_scene_review')))
    K = np.array([[900., 0, 320], [0, 900., 240], [0, 0, 1]])
    cams = [look_at(np.array([.3, -3.2, 1.8]), [0, 0, .2]), look_at(np.array([-.4, -3.0, 2.1]), [0, 0, .2])]
    scale0 = 1.
    R = Rotation.from_euler('z', yaw, degrees=True).as_matrix()
    truth = np.eye(4); truth[:3, :3] = R
    truth[2, 3] = -(v[bearing_ids] * size @ R.T)[:, 2].min() + lift
    start = truth.copy()
    start[:3, :3] = Rotation.from_euler('x', start_tilt, degrees=True).as_matrix() @ R
    start[:3, 3] += [.05, -.04, .03]
    poses = np.stack([np.linalg.inv(C) @ start for C in cams])
    np.savez(tmp_path / 'motion.npz', poses_camera=poses, intrinsics=np.repeat(K[None], 2, 0), scale=np.asarray(scale0),
             camera_to_world=np.stack(cams), frame_ids=np.arange(2), image_size=np.array([640, 480]))
    top = [v[i].tolist() for i in range(8) if np.isclose(v[i, 2], v[:8, 2].max())]
    corners = top + [v[8:16][v[8:16, 2] > v[8:16, 2].max() - 1e-9].mean(0).tolist(), v[under[0]].tolist()]
    seen_points = np.asarray(corners, float)
    if base_scale is not None:                     # the object's base is smaller in its plane than the mesh's
        from obj_retarget.asset_fit.landmarks import concrete
        from obj_retarget.shape_patch import deform
        stack = deform.apply(np.vstack([v, seen_points]), [concrete(BASE_OP, base_scale)])[0]
        seen_points = stack[len(v):]
        truth[2, 3] = -(stack[:len(v)][bearing_ids] * size @ R.T)[:, 2].min() + lift
    landmarks = []
    for i, c in enumerate(corners):
        obs = []
        for f, C in enumerate(cams):
            X = (seen_points[i] * size) @ truth[:3, :3].T + truth[:3, 3]
            w2c = np.linalg.inv(C)
            q = K @ (w2c[:3, :3] @ X + w2c[:3, 3])
            obs.append(dict(frame=f, uv=(q[:2] / q[2]).tolist(), radius_px=2., split='holdout' if i in (3, 5) else 'fit'))
        landmarks.append(dict(id=f'p{i}', model=list(map(float, c)), observations=obs))
    path = tmp_path / 'request.json'
    path.write_text(json.dumps(dict(schema=SCHEMA, mesh=str(mesh_path), motion=str(tmp_path / 'motion.npz'), uv_size=[640, 480],
                                    landmarks=landmarks, groups=[[0, 1]], support=str(tmp_path / 'calib.json'), scene=scene)))
    return path, bearing_ids


def write_json(path, value):
    Path(path).write_text(json.dumps(value))
    return str(path)


def test_a_rest_on_its_support_fits_its_size_and_stays_flat(tmp_path):
    path, _ = standing_scene(tmp_path)
    r = json.loads(Path(diagnose(path, tmp_path / 'out', FAST)['result']).read_text())
    sup = r['pose_supported']
    assert sup['summary']['holdout']['median_px'] < .5
    pose = sup['poses'][0]
    assert abs(pose['size'] - 1.1) < .02 and pose['mode'] == 'rest' and pose['support'] == 'table'
    assert pose['report']['tilt_deg'] < .01 and abs(pose['report']['heights'][0]) < 1e-9 and pose['report']['penetration'] < 1e-6
    free = r['pose']['poses'][0]['report']
    assert 'tilt_deg' in free                                       # the free fit, against the same support
    record = json.loads(Path(r['solutions']['pose_supported']['record']).read_text())
    assert abs(record['scale'] - 1.1) < .02 and record['supported'] is True
    with np.load(r['solutions']['pose_supported']['motion'], allow_pickle=False) as z:
        assert abs(float(z['scale']) - record['scale']) < 1e-12 and z['solved'].all()


def test_focal_sensitivity_explains_wrong_intrinsics_without_publishing_them(tmp_path):
    path, _ = standing_scene(tmp_path)
    motion = tmp_path / 'motion.npz'
    with np.load(motion, allow_pickle=False) as z:
        data = dict(z)
    data['intrinsics'][:, :2, :2] *= .8
    np.savez(motion, **data)
    r = json.loads(Path(diagnose(path, tmp_path / 'out', dict(FAST, focal_scales=[1.25]))['result']).read_text())
    base, corrected = r['focal_sensitivity']['samples']
    wrong = base['variants']['pose_supported']['summary']['holdout']['median_px']
    right = corrected['variants']['pose_supported']['summary']['holdout']['median_px']
    assert right < .5 and wrong > max(2 * right, 1.)
    assert corrected['variants']['pose_supported']['poses'][0]['report']['penetration'] < 1e-6
    # Optional diagnosis does not silently change the original input or the reusable solution.
    for p in (motion, r['solutions']['pose_supported']['motion']):
        with np.load(p, allow_pickle=False) as z:
            assert np.array_equal(z['intrinsics'], data['intrinsics'])
    assert r['accepted'] is False and r['publish'] is False


def test_an_object_off_its_support_shows_as_residuals_not_a_tilt(tmp_path):
    path, _ = standing_scene(tmp_path, size=1., lift=.15)           # it does not rest where the request says it does
    r = json.loads(Path(diagnose(path, tmp_path / 'out', FAST)['result']).read_text())
    assert r['pose_supported']['summary']['holdout']['median_px'] > 2 * max(r['pose']['summary']['holdout']['median_px'], .5)
    assert r['pose_supported']['poses'][0]['report']['tilt_deg'] < .01


def test_a_held_interval_keeps_a_free_pose(tmp_path):
    path, _ = standing_scene(tmp_path, mode='held', lift=.2)
    r = json.loads(Path(diagnose(path, tmp_path / 'out', FAST)['result']).read_text())
    pose = r['pose_supported']['poses'][0]
    assert pose['mode'] == 'held' and pose['support'] is None
    assert r['pose_supported']['summary']['holdout']['median_px'] < .5


def test_a_calibration_publishes_a_reviewed_supported_solution_as_it_is(tmp_path, monkeypatch):
    from obj_retarget.asset_fit import correct, sets
    from obj_retarget.pipeline.decisions import edit_problems, sha256
    path, _ = standing_scene(tmp_path)
    r = json.loads(Path(diagnose(path, tmp_path / 'out', FAST)['result']).read_text())
    solution = r['solutions']['pose_supported']['record']
    request = json.loads(path.read_text())
    edit = dict(kind='calibration', request=request['support'], why='底座平放在桌上', solution=solution,
                solution_sha256=sha256(solution))
    rec = lambda e: dict(schema='decision/v1', id='r1', stage='seeds_review', scope='batch', point='seeds', question='?',
                         kind='reopen', policy='agent', reason='看过', target=dict(stage='asset', scope='batch'), why='x', edits=[e])
    assert not [p for p in edit_problems(rec(edit)) if 'solution' in p]
    assert any('solution_sha256' in p for p in edit_problems(rec(dict(edit, solution_sha256='0' * 64))))
    free = r['solutions']['pose']['record']
    assert any('supported variant' in p for p in edit_problems(rec(dict(edit, solution=free, solution_sha256=sha256(free)))))
    # the solution as the asset's still sets take it: each set's pose where it stands (its representative frame's camera)
    video = tmp_path / 'clip.mp4'; video.write_bytes(b'not a real video; only its sha binds the solution')
    record = json.loads(Path(solution).read_text())
    record['inputs']['video'] = dict(path=str(video), sha256=sha256(video))
    Path(solution).write_text(json.dumps(record))
    with np.load(tmp_path / 'motion.npz', allow_pickle=False) as z:
        c2w = z['camera_to_world']
    np.savez(tmp_path / 'observations.npz', c2w=c2w, frame_ids=np.arange(2))
    task = dict(sources=[dict(id='v', video=str(video), observations=str(tmp_path / 'observations.npz'))],
                canonical_mesh=request['mesh'])
    still = [dict(id='v_s1', source='v', kind='static', run=[0, 1], frames=[1], representative=1, role='fit')]
    monkeypatch.setattr(sets, 'agreement_at', lambda task, s, mesh, fits, slices: {x['id']: dict(contour_px=0., iou=1., faces=None) for x in s})
    mesh = trimesh.load(request['mesh'], force='mesh', process=False)
    fits, covered = correct.solution_fits(task, still, solution, mesh, None)
    pose = np.asarray(record['groups'][0]['pose_world'])
    assert covered == still and abs(fits['v']['scale'] - record['scale']) < 1e-12
    assert np.allclose(fits['v']['poses']['v_s1'], np.linalg.inv(c2w[1]) @ pose)
    moved = c2w.copy(); moved[:, :3, 3] += .5                               # another world: refused
    np.savez(tmp_path / 'observations.npz', c2w=moved, frame_ids=np.arange(2))
    with pytest.raises(ValueError, match='camera'):
        correct.solution_fits(task, still, solution, mesh, None)


def test_a_solution_is_bound_to_everything_it_was_solved_from(tmp_path, monkeypatch):
    """A changed calibration request (rest -> held in place), landmark marks, observation intrinsics or mesh topology:
    the solution no longer holds (Codex R14-1)."""
    from obj_retarget.asset_fit import correct, sets
    from obj_retarget.pipeline.decisions import solution_problems, sha256
    path, _ = standing_scene(tmp_path)
    r = json.loads(Path(diagnose(path, tmp_path / 'out', FAST)['result']).read_text())
    solution = r['solutions']['pose_supported']['record']
    request = json.loads(path.read_text())
    edit = dict(kind='calibration', request=request['support'], why='x', solution=solution, solution_sha256=sha256(solution))
    assert solution_problems('r1', edit) == []
    calib = json.loads(Path(request['support']).read_text())
    held = dict(calib, rests=[dict(calib['rests'][0], mode='held')])
    Path(request['support']).write_text(json.dumps(held))
    assert any('inputs.support' in p or 'support' in p for p in solution_problems('r1', edit))
    Path(request['support']).write_text(json.dumps(calib))
    marks = json.loads(path.read_text()); marks['landmarks'][0]['observations'][0]['uv'][0] += 5
    path.write_text(json.dumps(marks))
    assert any('request' in p for p in solution_problems('r1', edit))
    path.write_text(json.dumps(request))
    # at use: the intrinsics and the topology
    video = tmp_path / 'clip.mp4'; video.write_bytes(b'only its sha binds the solution')
    record = json.loads(Path(solution).read_text())
    record['inputs']['video'] = dict(path=str(video), sha256=sha256(video))
    Path(solution).write_text(json.dumps(record))
    with np.load(tmp_path / 'motion.npz', allow_pickle=False) as z:
        c2w, K = z['camera_to_world'], z['intrinsics'].copy()
    still = [dict(id='v_s1', source='v', kind='static', run=[0, 1], frames=[1], representative=1, role='fit')]
    task = dict(sources=[dict(id='v', video=str(video), observations=str(tmp_path / 'observations.npz'))])
    monkeypatch.setattr(sets, 'agreement_at', lambda task, s, mesh, fits, slices: {x['id']: dict(contour_px=0., iou=1., faces=None) for x in s})
    mesh = trimesh.load(request['mesh'], force='mesh', process=False)
    masks = np.zeros((2, 480, 640), np.uint8)
    np.savez(tmp_path / 'observations.npz', c2w=c2w, frame_ids=np.arange(2), K=K, masks=masks)
    correct.solution_fits(task, still, solution, mesh, None)                  # as solved: taken
    longer = K.copy(); longer[:, :2, :2] *= 1.3
    np.savez(tmp_path / 'observations.npz', c2w=c2w, frame_ids=np.arange(2), K=longer, masks=masks)
    with pytest.raises(ValueError, match='intrinsics'):
        correct.solution_fits(task, still, solution, mesh, None)
    np.savez(tmp_path / 'observations.npz', c2w=c2w, frame_ids=np.arange(2), K=K, masks=masks)
    fewer = trimesh.Trimesh(mesh.vertices, mesh.faces[:-4], process=False)
    with pytest.raises(ValueError, match='another mesh'):
        correct.solution_fits(task, still, solution, fewer, None)


def test_a_local_edit_of_the_part_found_on_its_support_comes_as_a_shape_record(tmp_path):
    """The base smaller in its plane than the mesh's: the supported variant with that local edit finds it, the base
    flat; its candidate is the shape edit's (shape_patch record, box centred, the extents' product kept)."""
    path, _ = standing_scene(tmp_path, base_scale=.85, start_tilt=4.)
    request = json.loads(path.read_text())
    request['shape'] = [dict(name='base_in_plane', op=BASE_OP, range=[.7, 1.1])]
    path.write_text(json.dumps(request))
    r = json.loads(Path(diagnose(path, tmp_path / 'out', dict(FAST, grid=17))['result']).read_text())
    sup = r['shape_supported']
    assert abs(sup['values'][0] - .85) < .03 and sup['summary']['holdout']['median_px'] < 1.
    assert sup['summary']['holdout']['median_px'] < r['pose_supported']['summary']['holdout']['median_px']
    assert sup['poses'][0]['report']['tilt_deg'] < .01
    patch = json.loads(Path(r['solutions']['shape_supported']['patch_record']).read_text())
    assert patch['schema'] == 'shape-patch/v1' and patch['ops'][-1]['op'] == 'normalize'
    before, after = np.asarray(patch['extents_before']), np.asarray(patch['extents_after'])
    assert abs(np.prod(after / before) - 1) < 1e-6
    v = np.asarray(trimesh.load(patch['mesh'], force='mesh', process=False).vertices)
    assert np.abs((v.min(0) + v.max(0)) / 2).max() < 1e-6
    record = json.loads(Path(r['solutions']['shape_supported']['record']).read_text())
    assert record['mesh'] == patch['mesh'] and record['supported'] and record['affine'] is None
    # the shape edit the review then writes: this record and its shape-only review pass the pipeline's check
    from obj_retarget.pipeline.decisions import shape_problems, sha256
    board = tmp_path / 'out' / 'mesh_board.jpg'
    board.write_bytes(b'jpeg') if not board.is_file() else None
    review = tmp_path / 'shape_review.json'
    review.write_text(json.dumps(dict(schema='shape-patch-review/v2', patch_record_sha256=sha256(r['solutions']['shape_supported']['patch_record']),
                                      candidate_mesh_sha256=patch['mesh_sha256'], scope='shape_only', decision='accept',
                                      actually_viewed=True, size_policy='refit_shared',
                                      viewed_images=[dict(path=str(board), sha256=sha256(board))])))
    edit = dict(kind='shape', record=r['solutions']['shape_supported']['patch_record'], review=str(review), why='底座比网格小')
    assert shape_problems('r1', edit) == []


def test_a_free_rest_says_where_its_support_would_face():
    """The free variant of a rest standing flat: the support it implies is the scene's floor (in its camera)."""
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        path, _ = standing_scene(tmp, size=1., start_tilt=6.)
        r = json.loads(Path(diagnose(path, tmp / 'out', FAST)['result']).read_text())
        report = r['pose']['poses'][0]['report']
        with np.load(tmp / 'motion.npz', allow_pickle=False) as z:
            up = np.linalg.inv(z['camera_to_world'][report['frame']])[:3, :3] @ np.array([0., 0., 1.])
        assert np.degrees(np.arccos(np.clip(np.asarray(report['support_up_camera']) @ up, -1, 1))) < .5


def test_a_changed_calibrated_mesh_is_not_published(tmp_path):
    from obj_retarget.asset_fit import publish
    from obj_retarget.object_refinement.storage import sha
    mesh = tmp_path / 'mesh.obj'; trimesh.creation.box().export(mesh)
    record = tmp_path / 'calibration.json'
    record.write_text(json.dumps(dict(mesh=str(mesh), mesh_sha256=sha(mesh), boards=[], scales={})))
    acceptance = tmp_path / 'acceptance.json'
    acceptance.write_text(json.dumps(dict(schema='asset-fit-acceptance/v1', record=str(record), record_sha256=sha(record),
                                          decision='accept', refused=[])))
    publish.accepted(acceptance)
    trimesh.creation.box(extents=[2.5, 1, 1]).export(mesh)                     # the output mesh changed after it
    with pytest.raises(ValueError, match='changed since its calibration'):
        publish.accepted(acceptance)


def test_a_flat_rest_reports_its_bearing_region_on_its_support(tmp_path):
    """The supported report's heights are the bearing vertices' own (Codex R16-3): flat on the table, all near zero."""
    path, _ = standing_scene(tmp_path)
    r = json.loads(Path(diagnose(path, tmp_path / 'out', FAST)['result']).read_text())
    heights = r['pose_supported']['poses'][0]['report']['heights']
    assert max(abs(h) for h in heights) < 1e-6
