"""asset_fit: canonical axes, static frame sets, rod sections over the viewing angle, review gates."""
import json
from pathlib import Path

import numpy as np
import pytest
import trimesh

from obj_retarget.asset_fit import audit, calibrate, publish, scale_request, survey, task


def rod_on_block():
    """Elliptic rod (z 0.2-1.0) standing on a wide block (z 0-0.1)."""
    rod = trimesh.creation.cylinder(radius=.01, height=.8, sections=48)
    rod = trimesh.Trimesh(*trimesh.remesh.subdivide_to_size(rod.vertices, rod.faces, max_edge=.02))
    rod.vertices[:, 1] *= 1.3
    rod.apply_translation([0, 0, .6])
    block = trimesh.creation.box([.3, .05, .1])
    block.apply_translation([0, 0, .05])
    return trimesh.util.concatenate([rod, block])


def test_principal_rotation_snaps_to_the_mesh_axes_with_the_wide_end_low():
    v = rod_on_block().vertices
    source = np.c_[v[:, 0], -v[:, 2], v[:, 1]]  # generated frame: long axis along -y, block at the top
    R = task.principal_rotation(source)
    assert set(np.unique(R)) <= {-1., 0., 1.} and np.isclose(np.linalg.det(R), 1)
    c = source @ R.T
    assert np.argmax(np.ptp(c, 0)) == 2 and np.ptp(c[:, 0]) > np.ptp(c[:, 1])
    block = np.abs(c[:, 0]) > .05  # block vertices; the rod is 0.01 wide
    assert c[block, 2].mean() < c[:, 2].mean()
    tilt = trimesh.transformations.rotation_matrix(np.radians(20), [1, 0, 0])[:3, :3]
    assert not set(np.unique(np.round(task.principal_rotation(v @ tilt.T), 6))) <= {-1., 0., 1.}


def test_static_sets_split_when_the_mask_drifts_from_the_run_start():
    n, masks = 24, np.zeros((24, 90, 160), np.uint8)
    for i in range(n):
        masks[i, 20:70, 20 + i // 2:120 + i // 2] = 1  # 1 px every other frame: IoU with frame 0 decays
    obs = dict(rgb=np.zeros((n, 90, 160, 3), np.uint8), masks=masks, people=np.zeros_like(masks),
               frame_ids=np.arange(n))
    settings = dict(survey.SETTINGS, min_static_frames=3, min_area_px=50)
    sets = survey.static_sets(survey.frame_stats(obs, settings), masks, 'a', settings)
    assert len(sets) >= 2
    for s in sets:
        first, last = masks[s['run'][0]] > 0, masks[s['run'][1]] > 0
        assert (first & last).sum() / (first | last).sum() >= settings['static_iou']
        assert s['representative'] in s['frames']


def test_survey_board_shows_every_static_set(tmp_path, monkeypatch):
    n, masks = 60, np.zeros((60, 90, 160), np.uint8)
    for i in range(n):
        x = 20 + 12 * (i // 10)  # six rests of ten frames, each in a new place
        masks[i, 20:70, x:x + 30] = 1
    np.savez(tmp_path / 'obs.npz', rgb=np.zeros((n, 90, 160, 3), np.uint8), masks=masks, people=np.zeros_like(masks),
             frame_ids=np.arange(n))
    monkeypatch.setattr(survey, 'load', lambda out: dict(sources=[dict(id='a', observations=str(tmp_path / 'obs.npz'))]))
    shown = []
    monkeypatch.setattr(survey.rv, 'board', lambda rows, path, title=None: shown.append(rows) or str(path))
    survey.survey(tmp_path, dict(min_static_frames=3, min_area_px=50, panels_per_row=4))
    sets = json.load(open(tmp_path / 'survey' / 'survey.json'))['sources']['a']['sets']
    labels = [text for rows in shown for row in rows for _, text in row]
    assert len(sets) == 6 and len(labels) == 6
    assert all(any(text.startswith(f"a {s['id'].split('_')[-1]} ") for text in labels) for s in sets)
    assert max(len(row) for rows in shown for row in rows) <= 4


class FakeTrack:
    def __init__(self, session, vertices, sets):
        self.session, self.vertices, self.sets = session, vertices, sets
        self.set_of = [sid for sid, _ in sets for _ in range(3)]


def fake_samples(truth, mesh_section):
    def samples(track, rod):
        rows = []
        for k, (sid, phi) in enumerate(track.sets):
            d = calibrate.ellipse_width(truth(track.session), phi)
            for j in range(3):
                rows.append(dict(index=3 * k + j, phi_deg=phi, diameter_ratio=d,
                                 ratio=d / calibrate.ellipse_width(mesh_section, phi)))
        return rows
    return samples


def rod_tracks(vertices, phis):
    return [FakeTrack(f'v{k}', vertices, [(f'v{k}_s{j}', phi) for j, phi in enumerate(pair)])
            for k, pair in enumerate(phis)]


PART = dict(name='rod', range=[.3, .95], measure='rod', span=[.4, .9], section='fit')


def test_rod_section_is_fit_over_the_viewing_angle(monkeypatch):
    v = rod_on_block().vertices
    current = calibrate.rods.Rod(v, 2, PART['span']).section_ratios()
    truth = [.024, .02]
    monkeypatch.setattr(calibrate.rods, 'samples', fake_samples(lambda s: truth, current))
    trs = rod_tracks(v, [(0, 30), (60, 90), (120, 150), (170, 10), (80, 100), (45, 135)])
    result, op, _, reason = calibrate.measure_rod(PART, trs, 2, calibrate.GATES, .03)
    assert op is not None and np.allclose(op['section_ratios'], truth, rtol=.02), reason
    assert 'elliptic fit' in reason


def test_rod_axis_never_seen_side_on_keeps_the_mesh_aspect(monkeypatch):
    v = rod_on_block().vertices
    current = calibrate.rods.Rod(v, 2, PART['span']).section_ratios()
    monkeypatch.setattr(calibrate.rods, 'samples', fake_samples(lambda s: [1.1 * c for c in current], current))
    trs = rod_tracks(v, [(0, 10), (20, 30), (170, 5), (15, 25)])
    result, op, _, reason = calibrate.measure_rod(PART, trs, 2, calibrate.GATES, .03)
    assert op is not None and np.allclose(op['section_ratios'], [1.1 * c for c in current], rtol=1e-6)
    assert 'never seen side-on' in reason


def test_rod_refuses_when_a_third_of_the_videos_disagree(monkeypatch):
    v = rod_on_block().vertices
    current = calibrate.rods.Rod(v, 2, PART['span']).section_ratios()
    off = {'v0', 'v1', 'v2'}
    truth = lambda s: [.024 * (1.25 if s in off else 1), .02 * (1.25 if s in off else 1)]
    monkeypatch.setattr(calibrate.rods, 'samples', fake_samples(truth, current))
    trs = rod_tracks(v, [(0, 90), (30, 120), (60, 150), (10, 100), (40, 130), (70, 160)])
    _, op, _, reason = calibrate.measure_rod(PART, trs, 2, calibrate.GATES, .03)
    assert op is None and 'disagree' in reason


def test_rod_section_leaves_the_outlier_videos_out(monkeypatch):
    v = rod_on_block().vertices
    current = calibrate.rods.Rod(v, 2, PART['span']).section_ratios()
    truth = [.024, .02]
    doubled = lambda s: [2 * t for t in truth] if s == 'v6' else truth  # v6: a background edge read as rod
    monkeypatch.setattr(calibrate.rods, 'samples', fake_samples(doubled, current))
    phis = [(0, 30), (60, 90), (120, 150), (170, 10), (80, 100), (45, 135), (20, 110)]
    result, op, _, reason = calibrate.measure_rod(PART, rod_tracks(v, phis), 2, calibrate.GATES, .03)
    assert op is not None and result['outliers_left_out'] == ['v6'] and 'left out' in reason
    assert result['residual_per_source']['v6']['value'] > 1.9  # still reported against the section
    clean, _, _, _ = calibrate.measure_rod(PART, rod_tracks(v, phis[:6]), 2, calibrate.GATES, .03)
    assert np.allclose(result['target_section_ratios'], clean['target_section_ratios'], rtol=1e-9)
    assert np.allclose(op['section_ratios'], truth, rtol=.02)


def test_rod_change_outside_the_bounds_is_reported_blocked(monkeypatch):
    v = rod_on_block().vertices
    current = calibrate.rods.Rod(v, 2, PART['span']).section_ratios()
    monkeypatch.setattr(calibrate.rods, 'samples', fake_samples(lambda s: [.6 * c for c in current], current))
    trs = rod_tracks(v, [(0, 30), (60, 90), (120, 150), (170, 10), (80, 100), (45, 135)])
    result, op, _, reason = calibrate.measure_rod(PART, trs, 2, calibrate.GATES, .03)
    assert op is None and result['verdict'] == 'outside_bounds' and reason.startswith('outside bounds')


def test_chord_part_takes_its_most_pressing_direction(monkeypatch):
    # Direction 0 wants x0.6 (refused by the bounds), direction 1 agrees with the mesh.
    rows = lambda track, axis, rng, d: [dict(index=i, ratio=.6 if d == 0 else 1.) for i in range(len(track.set_of))]
    monkeypatch.setattr(calibrate.chords, 'samples', rows)
    part = dict(name='blade', range=[0., .2], measure='chords', directions=[0, 1])
    trs = rod_tracks(rod_on_block().vertices, [(0, 30), (60, 90), (120, 150)])
    result, op, reason = calibrate.measure_chords(part, trs, 2, calibrate.GATES, .03)
    assert op is None and result['verdict'] == 'outside_bounds'
    assert result['directions']['1']['verdict'] == 'below_min_change'


def test_both_leans_of_a_thin_object_are_refined():
    from obj_retarget.asset_fit import fit
    # The four best unrefined hypotheses all lean one way: the best level and other-lean ones join them.
    scored = [(float(i), 1., f'away{i}', 1) for i in range(6)] + [(10., 1., 'level', 0), (12., 1., 'towards', -1), (13., 1., 'towards2', -1)]
    assert {x[2] for x in fit.starts_of(scored, 4)} == {'away0', 'away1', 'away2', 'away3', 'level', 'towards'}
    assert len(fit.starts_of([(0., 1., 'a', None), (1., 1., 'b', None)], 4)) == 2  # SO(3) hypotheses: no leans


def test_twin_poses_of_a_symmetric_mesh_are_not_alternatives():
    from obj_retarget.asset_fit import fit
    from scipy.spatial.transform import Rotation
    v = rod_on_block().vertices  # unchanged by a half turn about z
    p = np.eye(4); p[2, 3] = 3.
    twin, lean = p.copy(), p.copy()
    twin[:3, :3] = np.diag([-1., -1., 1.])
    lean[:3, :3] = Rotation.from_euler('x', 20, degrees=True).as_matrix()
    assert not fit.distinct(v, 1., p, twin, .02) and fit.distinct(v, 1., p, lean, .02)


def test_pose_review_choice_takes_the_alternative(tmp_path):
    from obj_retarget.asset_fit import poses
    a, b = np.eye(4), np.eye(4)
    b[0, 3] = .5
    record = task.write(tmp_path / 'poses.json', dict(boards=[], sets=[dict(id='v1_s1', source='v1'), dict(id='v1_s2', source='v1')],
                        fits=dict(v1=dict(scale=1., poses={'v1_s1': a.tolist(), 'v1_s2': a.tolist()},
                                          alternatives={'v1_s1': [dict(pose=b.tolist(), contour_px=.6)]}))))
    review = task.template(record, sets={'v1_s1': dict(ok=True, choice=1), 'v1_s2': dict(ok=True)})
    review.update(actually_viewed=True, reviewer='unit-test')
    task.write(tmp_path / 'review.json', review)
    _, fits, _ = poses.accepted(tmp_path / 'review.json')
    assert np.allclose(fits['v1']['poses']['v1_s1'], b) and np.allclose(fits['v1']['poses']['v1_s2'], a)
    review['sets']['v1_s2']['choice'] = 1
    task.write(tmp_path / 'review.json', review)
    with pytest.raises(ValueError, match='choice'):
        poses.accepted(tmp_path / 'review.json')


def test_reviewed_needs_every_board_and_an_unchanged_record(tmp_path):
    boards = [str(tmp_path / 'a.jpg'), str(tmp_path / 'b.jpg')]
    record = task.write(tmp_path / 'record.json', dict(boards=boards))
    review = task.template(record, schema='x')
    review.update(actually_viewed=True, reviewer='me', viewed_images=boards[:1])
    task.write(tmp_path / 'review.json', review)
    with pytest.raises(ValueError, match='boards not viewed'):
        task.reviewed(tmp_path / 'review.json')
    review['viewed_images'] = boards
    task.write(tmp_path / 'review.json', review)
    task.reviewed(tmp_path / 'review.json')
    task.write(record, dict(boards=boards, changed=True))
    with pytest.raises(ValueError, match='changed'):
        task.reviewed(tmp_path / 'review.json')


def test_publish_needs_agreement_and_notes_on_interaction_parts(tmp_path):
    plan = dict(parts=[dict(name='rod', interaction=True), dict(name='frame')])
    record = task.write(tmp_path / 'calibration.json', dict(boards=[], plan_content=plan))
    review = task.template(record, decision='accept', poses_ok=True,
                           parts=dict(rod=dict(agree=True, note=''), frame=dict(agree=True, note='')))
    review.update(actually_viewed=True, reviewer='me')
    path = tmp_path / 'review.json'
    task.write(path, review)
    with pytest.raises(ValueError, match='interaction parts need a review note'):
        publish.accepted(path)
    review['parts']['rod']['note'] = 'edges match in the zoomed rod board'
    review['parts']['frame']['agree'] = False
    task.write(path, review)
    with pytest.raises(ValueError, match='does not agree'):
        publish.accepted(path)
    review['parts']['frame']['agree'] = True
    task.write(path, review)
    assert publish.accepted(path)[1]['plan_content'] == plan


def test_half_angle_mean_wraps_at_180():
    assert min(calibrate.half_angle_mean([175., 5.]), 180 - calibrate.half_angle_mean([175., 5.])) < 1e-6
    assert np.isclose(calibrate.half_angle_mean([80., 100.]), 90.)


def camera_scene(mesh, pose, size=(320, 240)):
    from obj_retarget.asset_fit import fit
    K = np.array([[300., 0, 160], [0, 300., 120], [0, 0, 1]])
    mask, depth, _ = fit.RayRenderer(mesh.vertices, mesh.faces, 1., size).render(pose, K)
    return dict(K=K[None], masks=mask[None], people=np.zeros_like(mask)[None], depth=depth[None],
                reliable=(mask > 0)[None], frame_ids=np.array([0]))


def standing_pose():
    pose = np.eye(4)
    pose[:3, :3] = trimesh.transformations.rotation_matrix(np.radians(100), [1, 0, 0])[:3, :3]
    pose[:3, 3] = [0, .45, 2.]
    return pose


def test_ray_renderer_matches_the_silhouette_renderer():
    from obj_retarget.asset_fit import fit
    from obj_retarget.shape_patch.silhouette import Silhouette
    mesh, pose = rod_on_block(), standing_pose()
    K = np.array([[300., 0, 160], [0, 300., 120], [0, 0, 1]])
    mask, depth, _ = fit.RayRenderer(mesh.vertices, mesh.faces, 1.5, (320, 240)).render(pose, K)
    assert np.array_equal(mask > 0, Silhouette(mesh.vertices, mesh.faces).render(pose, 1.5, K, (320, 240)))
    camera = (mesh.vertices * 1.5) @ pose[:3, :3].T + pose[:3, 3]
    assert camera[:, 2].min() - 1e-6 <= depth[mask > 0].min() and depth[mask > 0].max() <= camera[:, 2].max() + 1e-6


def test_true_pose_stays_a_contour_minimum_when_a_part_is_too_big():
    from obj_retarget.asset_fit import fit
    from obj_retarget.geometry import delta_pose
    truth, pose = rod_on_block(), standing_pose()
    obs = camera_scene(truth, pose)
    wrong = truth.copy()
    wrong.vertices[wrong.vertices[:, 2] <= .1 + 1e-9, :2] *= 1.25  # block part 25 % too wide and deep
    objective = fit.ContourObjective(obs, 12., 4.)
    renderer = fit.RayRenderer(wrong.vertices, wrong.faces, 1., (320, 240))
    at = lambda p: objective.measure(renderer, 0, p)['contour_px']
    steps = [dict(axis=a, degrees=d) for a in range(3) for d in (-6, -3, 3, 6)]
    steps += [dict(dx=d) for d in (-2, 2)] + [dict(dy=d) for d in (-2, 2)] + [dict(depth_fraction=d) for d in (-.03, .03)]
    assert 0 < at(pose) < 1
    assert all(at(delta_pose(pose, obs['K'][0], **d)) > at(pose) for d in steps)


def test_chords_need_several_videos_and_a_significant_change(monkeypatch):
    v = rod_on_block().vertices
    part = dict(name='block', range=[0., .1], measure='chords', directions=[0])
    ratios = {}
    monkeypatch.setattr(calibrate.chords, 'samples', lambda track, axis, span, d: [
        dict(index=i, ratio=ratios.get(track.session, [])[i]) for i in range(len(ratios.get(track.session, [])))])
    trs = [FakeTrack(f'v{k}', v, [(f'v{k}_s{j}', 0.) for j in range(2)]) for k in range(8)]
    ratios = {'v0': [.8] * 6}  # one video sees it, in many sets
    assert calibrate.measure_chords(part, trs, 2, calibrate.GATES, .03)[1] is None
    rng = np.random.default_rng(1)
    ratios = {t.session: list(1 + .06 * rng.standard_normal(6)) for t in trs}  # noise around no change
    op, reason = calibrate.measure_chords(part, trs, 2, dict(calibrate.GATES, min_change=0.), 0.)[1:]
    assert op is None and 'not significant' in reason
    ratios = {t.session: list(.82 + .03 * rng.standard_normal(6)) for t in trs}
    op = calibrate.measure_chords(part, trs, 2, calibrate.GATES, .03)[1]
    assert op is not None and abs(op['factors'][0] - .82) < .03 and op['factors'][1:] == [1., 1.]


def test_rebase_seeds_a_new_session_with_the_asset_mesh_and_scale(tmp_path):
    import json
    from obj_retarget.asset_fit import rebase
    from obj_retarget.object_refinement.storage import sha
    from obj_retarget.shape_patch import deform
    def put(name, value):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(json.dumps(value))
        return str(tmp_path / name)
    generated = tmp_path / 'generated.obj'
    rod_on_block().export(generated)
    v = trimesh.load(generated, force='mesh', process=False).vertices
    old, copy = tmp_path / 'old.obj', tmp_path / 'old_copy.obj'
    deform.save_like(generated, old, v * [-.2, -.25, .2])  # an earlier mesh: other frame and axis scales
    deform.save_like(generated, copy, v * [-.2, -.25, .2])
    (tmp_path / 'asset' / 'object').mkdir(parents=True)
    mesh = tmp_path / 'asset' / 'object' / 'mesh_centered.obj'
    deform.save_like(generated, mesh, v * [.8, 1, 1])
    n = 4
    obs = dict(K=np.tile(np.eye(3), (n, 1, 1)), frame_ids=np.arange(n), c2w=np.tile(np.eye(4), (n, 1, 1)),
               depth=np.ones((n, 2, 2)), masks=np.zeros((n, 2, 2), np.uint8))
    np.savez(tmp_path / 'obs.npz', **obs)
    np.savez(tmp_path / 'other_obs.npz', **dict(obs, depth=obs['depth'] * 2))
    np.savez(tmp_path / 'motion.npz', poses_camera=np.tile(np.eye(4), (n, 1, 1)), frame_ids=np.arange(n), scale=1.)
    video = put('1.mp4', 'video')
    task_json = put('task.json', dict(sources=[dict(id='v01', video=video, observations=str(tmp_path / 'obs.npz'))]))
    (tmp_path / 'asset' / 'fit').mkdir()
    (tmp_path / 'asset' / 'fit' / 'calibration.json').write_text(json.dumps(dict(task=task_json)))
    (tmp_path / 'asset' / 'object' / 'asset.json').write_text(json.dumps(dict(
        mesh_sha256=sha(mesh), source_scale=dict(v01=.3), derived_from=dict(mesh=str(generated)))))
    frozen = dict(handoff=put('handoff.json', dict(episode_id='e1', video=dict(path=video), asset=dict(mesh=str(old), scale=1.),
                                                   frozen=dict(mesh=dict(path=str(old), sha256=sha(old))))),
                  motion=str(tmp_path / 'motion.npz'), states=put('states.json', dict(static_intervals=[[0, 1]])), mesh=str(old),
                  registration=put('registration.json', dict(status='accepted')),
                  environment_priors=put('priors.json', dict(mesh=str(copy), mesh_sha256=sha(old), groups={}, relations=[])),
                  scene=put('scene.json', {}), observations=str(tmp_path / 'obs.npz'), video=video)
    (tmp_path / 'session' / 'runs' / 'r1').mkdir(parents=True)
    put('session/session.json', dict(frozen={k: dict(path=p) for k, p in frozen.items()}))
    definition = put('definition.json', dict(run=str(tmp_path / 'session' / 'runs' / 'r1')))

    def tracker(spec):
        assert {k: spec['dependencies']['asset'][k] for k in ('mesh', 'scale')} == dict(mesh=str(mesh.resolve()), scale=.3)
        seed = Path(spec['output']) / 'poses.npz'
        seed.parent.mkdir(parents=True)
        np.savez(seed, poses_camera=np.tile(np.eye(4), (n, 1, 1)), frame_ids=np.arange(n), scale=.3)
        return dict(path=str(seed), method='stub')
    record = task.read(rebase.rebase(tmp_path / 'asset', 'v01', definition, tmp_path / 'out', tracker=tracker))
    init = task.read(record['init'])
    handoff, priors = task.read(init['handoff']), task.read(init['environment_priors'])
    assert init['motion'] == str(tmp_path / 'out' / 'fp' / 'poses.npz') and init['workflow'] == 'guided_v2'
    assert handoff['asset']['mesh'] == str(mesh.resolve()) and handoff['asset']['scale'] == .3
    assert handoff['object_seed']['path'] == init['motion'] and handoff['frozen']['mesh']['sha256'] == sha(mesh)
    assert priors['mesh'] == str(mesh.resolve()) and priors['mesh_sha256'] == sha(mesh)
    assert np.allclose(record['old_mesh_in_asset_frame']['matrix'], np.diag([-.2, -.25, .2]), atol=1e-6)
    for key in ('states', 'registration'):  # byte copies inside OUT, each traced to the session's file
        assert init[key] == str(tmp_path / 'out' / f'{key}.json') and sha(init[key]) == sha(frozen[key])
        assert record['carried'][key]['copied_from'] == str(Path(frozen[key]).resolve())
    with pytest.raises(ValueError, match='no scale'):
        rebase.rebase(tmp_path / 'asset', 'v02', definition, tmp_path / 'out2', tracker=tracker)
    task.write(task_json, dict(sources=[dict(id='v01', video=video, observations=str(tmp_path / 'other_obs.npz'))]))
    with pytest.raises(ValueError, match='observations differ'):
        rebase.rebase(tmp_path / 'asset', 'v01', definition, tmp_path / 'out3', tracker=tracker)
    task.write(task_json, dict(sources=[dict(id='v01', video=video, observations=str(tmp_path / 'obs.npz'))]))
    faces = len(trimesh.load(old, force='mesh', process=False).faces)
    np.save(tmp_path / 'face_ids.npy', np.zeros(faces, np.int16))
    colors = put('materials.json', dict(mesh_sha256=sha(old), face_ids='face_ids.npy', palette=[[.2, .6, .1]]))
    record = task.read(rebase.rebase(tmp_path / 'asset', 'v01', definition, tmp_path / 'out4', mesh_colors=colors,
                                     tracker=tracker))
    manifest = task.read(task.read(record['init'])['mesh_colors'])
    assert manifest['mesh_sha256'] == sha(mesh) and manifest['face_ids'] == str(tmp_path / 'face_ids.npy')
    put('materials.json', dict(mesh_sha256='0' * 64, face_ids='face_ids.npy', palette=[[.2, .6, .1]]))
    with pytest.raises(ValueError, match='face colours'):
        rebase.rebase(tmp_path / 'asset', 'v01', definition, tmp_path / 'out5', mesh_colors=colors, tracker=tracker)
    np.save(tmp_path / 'asset' / 'object' / 'face_ids.npy', np.ones(faces, np.int16))
    put('asset/object/materials.json', dict(mesh_sha256=sha(mesh), face_ids='face_ids.npy', palette=[[.1, .1, .1], [.9, .8, .3]]))
    seen_by_tracker = {}
    record = task.read(rebase.rebase(tmp_path / 'asset', 'v01', definition, tmp_path / 'out6',
                                     tracker=lambda spec: seen_by_tracker.update(spec['dependencies']['asset']) or tracker(spec)))
    init = task.read(record['init'])
    assert seen_by_tracker['mesh_colors'] == init['mesh_colors'] == task.read(init['handoff'])['asset']['mesh_colors']
    assert task.read(init['mesh_colors'])['palette'] == [[.1, .1, .1], [.9, .8, .3]]  # the asset's own colours

    full = dict(schema='independent-video-input/v2', video=dict(path=video), frames=dict(frame_count=n), human={},
                object_seed=dict(path=str(tmp_path / 'motion.npz')), asset=dict(mesh=str(old), scale=1.),
                observations=dict(path=str(tmp_path / 'obs.npz')), scene=dict(path=frozen['scene']), registration={},
                precomputed=dict.fromkeys(('human3r', 'sam3', 'da3', 'moge3')), shared_scale={}, runtime='rt',
                frozen=dict(video=dict(path=video, sha256=sha(video)), mesh_colors=dict(path=colors, sha256=sha(colors))))
    h = task.read(rebase.onto(tmp_path / 'out6', put('full.json', full), tmp_path / 'full_new.json'))
    assert h['asset'] == task.read(init['handoff'])['asset'] and h['object_seed']['path'] == init['motion']
    assert h['frozen']['mesh_colors']['path'] == init['mesh_colors'] and h['frozen']['video'] == full['frozen']['video']
    assert h['frozen']['mesh']['sha256'] == sha(mesh) and h['runtime'] == 'rt'
    with pytest.raises(ValueError, match='another scene'):
        rebase.onto(tmp_path / 'out6', put('full2.json', dict(full, scene=dict(path=video))), tmp_path / 'full_new2.json')


def test_part_colours_come_back_from_a_rendered_frame():
    import cv2
    from obj_retarget.asset_fit import colors
    mesh = rod_on_block()
    V, F = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    truth = (V[F].mean(1)[:, 2] < .1).astype(int)  # 0 rod, 1 block
    paint = np.array([[40, 150, 60], [60, 200, 220]], np.uint8)  # BGR: green rod, yellow block
    K = np.array([[1400., 0, 640], [0, 1400, 480], [0, 0, 1]])  # the rod is about 11 px wide
    pose = np.eye(4)
    pose[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]  # mesh z up -> image up
    pose[:3, 3] = [0, .5, 2.5]
    caster = colors.Caster(V, F)
    ids, _ = caster.camera(K, pose, 1., (0, 0, 1280, 960))
    frame = np.zeros((960, 1280, 3), np.uint8)
    frame[ids >= 0] = paint[truth[ids[ids >= 0]]]
    frame = cv2.add(frame, np.random.default_rng(0).integers(0, 12, frame.shape, dtype=np.uint8))
    faces, rgb = colors.frame_samples(caster, frame, ids >= 0, np.zeros((960, 1280), bool), K, pose, 1., colors.SETTINGS)
    counts, lab, _ = colors.face_colors(faces, rgb, len(F))
    centres, label, seen = colors.assign(lab, counts, mesh.face_adjacency, 'auto', colors.SETTINGS)
    assert len(centres) == 2
    match = max((label == truth).mean(), (label != truth).mean())  # cluster order is arbitrary
    assert match > .97 and (~seen).any()


def test_vertex_colours_follow_the_face_parts(tmp_path):
    import json
    from obj_retarget.object_refinement.storage import sha
    from obj_retarget.workflow.object_appearance import vertex_colors
    mesh = rod_on_block()
    path = tmp_path / 'm.obj'
    mesh.export(path)
    loaded = trimesh.load(path, force='mesh', process=False)
    block = loaded.vertices[loaded.faces].mean(1)[:, 2] < .1
    np.save(tmp_path / 'ids.npy', block.astype(np.int16))
    (tmp_path / 'materials.json').write_text(json.dumps(dict(mesh_sha256=sha(path), face_ids='ids.npy',
                                                             palette=[[0., 1., 0.], [1., 1., 0.]])))
    rgba = vertex_colors(path, tmp_path / 'materials.json')
    top, bottom = loaded.vertices[:, 2] > .5, loaded.vertices[:, 2] < .05
    assert (rgba[top, :3] == [0, 255, 0]).all() and (rgba[bottom, :3] == [255, 255, 0]).all()


def test_a_printed_mark_gets_its_own_colour_and_the_vertices_show_the_face_colours(tmp_path):
    """markings() keeps a label too small for any part; vertex_colors() renders the faces as the videos showed them."""
    import json
    from obj_retarget.asset_fit import colors
    from obj_retarget.object_refinement.storage import sha
    from obj_retarget.workflow.object_appearance import vertex_colors
    box = trimesh.creation.box([1., .6, 3.])
    box = trimesh.Trimesh(*trimesh.remesh.subdivide_to_size(box.vertices, box.faces, max_edge=.1), process=False)
    assert len(np.unique(colors.sides(box, 30))) == 6                      # a box's six sides
    centre = box.triangles_center
    label = (box.face_normals[:, 1] > .9) & (np.abs(centre[:, 0]) < .15) & (np.abs(centre[:, 2] - .8) < .25)
    lab = np.tile([40., 10., 25.], (len(box.faces), 1))                    # cardboard
    lab[label] = [90., 0., 0.]                                             # a white label, about 1 % of the surface
    counts = np.full(len(box.faces), 20)
    centres = colors.assign(lab, counts, box.face_adjacency, 'auto', colors.SETTINGS)[0]
    out, marks = colors.markings(lab, counts, np.zeros(len(box.faces), int), centres, box.face_adjacency,
                                 box.area_faces, colors.SETTINGS)
    assert len(centres) == 1 and len(marks) == 1 and (out[label] == 1).all() and (out[~label] == 0).all()
    path = tmp_path / 'box.obj'
    box.export(path)
    loaded = trimesh.load(path, force='mesh', process=False)
    np.save(tmp_path / 'ids.npy', np.zeros(len(loaded.faces), np.int16))
    shown = np.tile(np.array([100, 80, 60], np.uint8), (len(loaded.faces), 1))
    shown[loaded.face_normals[:, 1] > .9] = 250                           # one side white as the videos show it
    np.save(tmp_path / 'face_colors.npy', shown)
    (tmp_path / 'materials.json').write_text(json.dumps(dict(mesh_sha256=sha(path), face_ids='ids.npy', face_colors='face_colors.npy',
                                                             palette=[[.1, .08, .05]])))
    rgba = vertex_colors(path, tmp_path / 'materials.json')
    side = loaded.vertices[:, 1] > .29
    inner = side & (np.abs(loaded.vertices[:, 0]) < .4) & (np.abs(loaded.vertices[:, 2]) < 1.4)
    assert (rgba[inner, :3] == 250).all() and (rgba[loaded.vertices[:, 1] < -.29, :3] == [100, 80, 60]).all()


def capped_rod():
    """Rod (z 0.1-0.9) with a wider cap (0.9-0.97) under a hanging loop (0.97-1.0), on a block."""
    dense = lambda m: trimesh.Trimesh(*trimesh.remesh.subdivide_to_size(m.vertices, m.faces, max_edge=.004))
    rod = trimesh.creation.cylinder(radius=.01, height=.8, sections=24); rod.apply_translation([0, 0, .5])
    cap = trimesh.creation.cylinder(radius=.015, height=.07, sections=24); cap.apply_translation([0, 0, .935])
    loop = trimesh.creation.box([.03, .036, .03]); loop.apply_translation([0, 0, .985])
    block = trimesh.creation.box([.3, .05, .1]); block.apply_translation([0, 0, .05])
    return trimesh.util.concatenate([dense(rod), dense(cap), dense(loop), block])


def test_audit_measures_omitted_interaction_parts_on_their_steady_span():
    v = np.asarray(capped_rod().vertices)
    plan = dict(axis=2, parts=[dict(name='block', range=[0, .1], measure='chords', directions=[0, 1]),
                               dict(name='rod', range=[.1, .9], measure='rod', span=[.2, .8])],
                omitted=[dict(name='cap', range=[.9, 1.], interaction=True, why='too thin'),
                         dict(name='frame', range=[.0, .1], interaction=False, why='open frame')])
    parts = audit.coverage_parts(plan, v)
    assert [p['name'] for p in parts] == ['cap'] and parts[0]['measure'] == 'rod'
    lo, hi = parts[0]['span']
    assert .9 <= lo < hi <= .97  # the cap below the loop
    plan['parts'] = plan['parts'][:1]  # the rod's stretch is no longer covered: measured too
    names = [p['name'] for p in audit.coverage_parts(plan, v)]
    assert names == ['cap', 'uncovered_0.10_0.90']


def test_scale_request_support_and_contact_pixels():
    mask = np.zeros((100, 60), bool); mask[10:90, 28:32] = True; mask[80:90, 10:50] = True  # pole on a head
    assert scale_request.support_pixel(mask) == [29, 89]
    assert scale_request.far_pixel(mask, [30, 89]) in ([28., 10.], [31., 10.])
    sources = [dict(id='v01', video='/tmp/example/a.mp4'), dict(id='v02', video='/tmp/example/b.mp4')]
    env = dict(videos=[dict(source_id='v01', video='/tmp/example/x.mp4'), dict(id='e2', video='/tmp/example/b.mp4')])
    assert set(scale_request.environment_videos(env, sources)) == {'v01', 'v02'}


def test_audit_limitations_need_a_reason_and_a_current_finding():
    found = [dict(id='coverage:cap'), dict(id='scale/alignment:image')]
    open_, recorded = audit.split_limitations(found, {'scale/alignment:image': 'v22 registration; board comparison_0021'})
    assert [f['id'] for f in open_] == ['coverage:cap'] and recorded[0]['reason'].startswith('v22')
    with pytest.raises(ValueError, match='reason'):
        audit.split_limitations(found, {'coverage:cap': ' '})
    with pytest.raises(ValueError, match='no current finding'):
        audit.split_limitations(found, {'statics:wrong_lean': 'old'})


def test_audit_reports_parts_the_verify_pass_did_not_measure():
    plan = dict(parts=[dict(name='head', interaction=True), dict(name='sleeve', interaction=False), dict(name='grip', interaction=True)])
    record = dict(verify=dict(head='below_min_change', sleeve='disagree', grip='below_min_change'),
                  passes=[dict(parts={}), dict(parts=dict(
                      head=dict(directions={'0': dict(verdict='below_min_change', sets=48), '1': dict(verdict='insufficient', sets=0)}),
                      sleeve=dict(reason='sources disagree: v05 (1.25x)'), grip=dict()))])
    found = {f['id']: f for f in audit.unsettled(record, plan)}
    assert set(found) == {'settled:sleeve', 'evidence:head:1'}
    assert found['settled:sleeve']['severity'] == 'medium' and 'v05' in found['settled:sleeve']['reason']
    assert found['evidence:head:1']['direction'] == 1


def test_scale_request_far_point_is_the_cap_drawn_nearer_the_contact():
    v = np.array([[0, 0, -1.], [0, 0, 1.], [.1, 0, 0]])
    pose = np.eye(4); pose[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]; pose[2, 3] = 5  # +z up in the image
    K = np.array([[100., 0, 50], [0, 100, 50], [0, 0, 1]])
    assert np.allclose(scale_request.far_end(v, pose, K, [50, 30]), [0, 0, 1])
    assert np.allclose(scale_request.far_end(v, pose, K, [50, 70]), [0, 0, -1])


def test_a_thin_part_running_out_of_the_image_does_not_cut_the_object_off():
    """The survey drops frames where the image edge cuts the object off (its outline there is the edge). A lamp's cord
    running out of the bottom touches the edge over a few pixels: the lamp's outline is whole and its frames count."""
    import numpy as np
    from obj_retarget.asset_fit.survey import cut_by_edge
    mask = np.zeros((100, 160), bool)
    mask[20:80, 60:120] = True                                                     # the lamp, inside the image
    mask[80:, 88:92] = True                                                        # its cord, out of the bottom
    ys, xs = np.nonzero(mask)
    box = [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]
    assert not cut_by_edge(mask, box)
    mask[60:100, 60:120] = True                                                    # the body itself reaches the edge
    ys, xs = np.nonzero(mask)
    assert cut_by_edge(mask, [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
    # a slanted pole cut off by the bottom: its contact is short against its box, but a slice of it is at the edge
    pole = np.zeros((100, 160), bool)
    for y in range(30, 100):
        x = 20 + int((y - 30) * 1.8)
        pole[y, x:x + 6] = True
    ys, xs = np.nonzero(pole)
    assert cut_by_edge(pole, [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])


def test_the_local_search_sweeps_each_step_until_it_stops_moving_around_its_start():
    """With repeat, each step is swept until a sweep moves nothing; the anchor's limits stay: a target outside them is
    not reached, and the report says it pushed against them."""
    from types import SimpleNamespace
    from obj_retarget.refine import local_search
    K = np.array([[500., 0, 320], [0, 500., 240], [0, 0, 1]])

    class Objective:                       # the loss: the projected centre's distance to a target pixel
        k = [K]
        def __init__(self, target):
            self.target = np.asarray(target, float)
        def measure(self, renderer, i, p):
            c = K @ p[:3, 3]
            return dict(loss=float(np.linalg.norm(c[:2] / c[2] - self.target)) / 10, valid_depth_pixels=10)
        def require_orientation(self, i, p):
            pass
    start = np.eye(4); start[2, 3] = 5.
    config = dict(passes=2, rotation_step_deg=4., translation_step_px=4., max_rotation_from_initial_deg=40.,
                  max_translation_from_initial_px=30., depth_step_fraction=0., max_depth_from_initial_fraction=.25)
    once, many = {}, {}
    near = Objective([340., 250.])
    a = local_search(None, near, 0, start, start, None, config, 1., once)
    b = local_search(None, near, 0, start, start, None, dict(config, repeat=20), 1., many)
    reach = lambda p: near.measure(None, 0, p)['loss']
    assert reach(b) < reach(a) and many['stop'] == 'step_stationary' and many['sweeps'] > once['sweeps']
    far = {}
    c = local_search(None, Objective([420., 240.]), 0, start, start, None, dict(config, repeat=40), 1., far)
    uv = K @ c[:3, 3]
    assert far['boundary_hit'] and abs(uv[0] / uv[2] - 320) <= 30 + 1e-6      # held within the anchor's limits
