"""Synthetic CPU tests: coordinates, identifiability, held-out scale and evidence."""
import copy
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

from obj_retarget.shared_object_scale import ScaleContext, ScaleCorrection
from obj_retarget.shared_object_scale.fitting import feature_residual, fit
from obj_retarget.shared_object_scale.geometry import box_support, plane, project, source_pose, supported_pose, support_ray_seed
from obj_retarget.shared_object_scale import workflow as w
from obj_retarget.shared_object_scale.review import review, compose, overviews


def camera(eye):
    C = np.eye(4); z = np.array([0., 0., .4])-eye; z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1]); x /= np.linalg.norm(x)
    C[:3, :3] = np.stack([x, np.cross(z, x), z], axis=1); C[:3, 3] = eye
    return C


def sample(vertices, sid='train', eye=(0., -3., 2.), scale=1.08):
    K = np.array([[450., 0, 160], [0, 450., 120], [0, 0, 1.]])
    C = camera(eye); p = np.eye(4); p[:3, 3] = [.05, .1, 0]
    support = dict(point=[0, 0, 0], normal=[0, 0, 1])
    p = supported_pose(vertices, scale, p, support)
    uv, _ = project(vertices, scale, p, K, C)
    return dict(id=sid, video=sid, frame=4, role='fit', K=K.tolist(), camera_shared=C.tolist(), pose_shared=p.tolist(),
                support=support, size=[320, 240], features=[dict(kind='point', points=vertices.tolist(), uv=uv.tolist(), sigma=1.)])


@pytest.mark.parametrize('mesh', [trimesh.creation.box([.6, .35, .9]), trimesh.creation.box([.9, .65, .08]),
                                 trimesh.creation.cylinder(radius=.25, height=.7, sections=12)])
def test_scale_recovery_different_shapes(mesh):
    v = np.asarray(mesh.vertices); rows = [sample(v), sample(v, 'b', (2., -2., 1.5))]
    ctx = ScaleContext(v, rows, scale=1., options=dict(translation_shared=.15))
    result, best = fit(ctx, solver=dict(max_evaluations=1200, max_steps=24))
    assert best['state']['scale'] == pytest.approx(1.08, abs=.003)
    assert all(ctx.audit(best['state']).values())
    assert result['visual_acceptance'] is False


def test_similarity_preserves_projection_and_dimensions():
    mesh = trimesh.creation.box(); v = mesh.vertices; s = sample(v); C = np.array(s['camera_shared'])
    T = np.eye(4); T[:3, :3] = Rotation.from_euler('xyz', [.1, -.2, .4]).as_matrix(); T[:3, 3] = [.2, -.3, .4]
    a = 1.7; p, scale = source_pose(s['pose_shared'], 1.08, a, T)
    Cs, _ = source_pose(C, 1., a, T)
    original, _ = project(v, 1.08, np.array(s['pose_shared']), np.array(s['K']), C)
    converted, _ = project(v, scale, p, np.array(s['K']), Cs)
    np.testing.assert_allclose(original, converted, atol=1e-10)
    assert scale*a == pytest.approx(1.08)


def test_arbitrary_plane_and_ray_failure():
    v = trimesh.creation.box().vertices; support = dict(normal=[1, 2, -3], point=[.2, .4, .8])
    p = supported_pose(v, 2., np.eye(4), support); n, d, B = plane(support)
    assert np.min((v*2+p[:3, 3])@n+d) == pytest.approx(0., abs=1e-12)
    np.testing.assert_allclose(B@n, 0, atol=1e-12)
    with pytest.raises(ValueError, match='parallel'):
        support_ray_seed(v, 1., np.eye(4), dict(normal=[0, 1, 0], point=[0, 1, 0]), np.eye(3), np.eye(4), [0, 0])


def test_free_depth_and_missing_anchor():
    v = trimesh.creation.box([.5, .3, .7]).vertices; row = sample(v); row.pop('support')
    with pytest.raises(ValueError, match='ambiguity'):
        ScaleContext(v, [row])
    _, cam = project(v, 1.08, np.array(row['pose_shared']), np.array(row['K']), np.array(row['camera_shared']))
    row['depth'] = dict(value_shared=float(np.median(cam[:, 2])), sigma_shared=.005)
    ctx = ScaleContext(v, [row]); _, best = fit(ctx, solver=dict(max_evaluations=1100))
    assert best['state']['scale'] == pytest.approx(1.08, abs=.005)


def test_features_extent_axis_and_support_bounds():
    p = np.eye(4); p[2, 3] = 3.; pts = np.array([[0, 0, 0], [1, 1, 0.]])
    feature = dict(kind='axis', points=pts, angle_deg=45, sigma=2)
    np.testing.assert_allclose(feature_residual(feature, 1., p, np.eye(3), np.eye(4), {}), 0, atol=1e-10)
    v = trimesh.creation.box().vertices; row = sample(v)
    row['support']['bounds_uv'] = [-.01, -.01, .01, .01]
    ctx = ScaleContext(v, [row]); assert ctx.audit(ctx.evaluate(np.zeros(ctx.count)))['support_bounds'] is False


def make_request(tmp_path):
    mesh = trimesh.creation.box([.6, .35, .9]); mesh.export(tmp_path/'mesh.ply')
    w.write(tmp_path/'scene.json', dict(coordinates=dict(units='synthetic units')))
    videos = []; samples = []
    for i, eye in enumerate([(0., -3., 2.), (2., -2., 1.5), (-2., -3., 2.)]):
        sid = f'view_{i}'; s = sample(mesh.vertices, sid, eye); s['role'] = 'validation' if i == 2 else 'fit'
        reg = dict(source_to_task_scale=1.+i*.2, source_to_task_rigid=np.eye(4).tolist(), status='accepted')
        Cs, _ = source_pose(s['camera_shared'], 1., reg['source_to_task_scale'], np.eye(4))
        np.savez(tmp_path/f'camera{i}.npz', K=[np.array(s.pop('K'))/1.], c2w=[Cs], frame_ids=[4])
        s.pop('camera_shared'); source = np.full((240, 320, 3), 80, 'uint8')
        cv2.imwrite(str(tmp_path/f'source{i}.png'), source); s['source'] = f'source{i}.png'
        videos.append(dict(id=sid, cameras=f'camera{i}.npz', camera_size=[320, 240], registration=reg))
        samples.append(s)
    request = dict(schema='shared-object-scale-request/v1', object_id='rigid_asset', scene_group='synthetic_scene',
                   units='shared synthetic units', mesh='mesh.ply', scene='scene.json', videos=videos, samples=samples,
                   solver=dict(max_evaluations=1200), initial_scale=1.)
    w.write(tmp_path/'request.json', request)
    return tmp_path/'request.json'


def test_prepare_fit_validate_profile_and_no_overwrite(tmp_path):
    req = make_request(tmp_path); summary = w.prepare(req, tmp_path/'prepared')
    assert w.prepare(req, tmp_path/'prepared') == summary
    prepared = w.read(summary['inputs']); assert prepared['samples'][0]['frame'] == 4
    assert w.read(tmp_path/'prepared/source_review_template.json')['actually_viewed'] is False
    solved = w.numerical(summary['inputs'], tmp_path/'fit')
    assert solved['shared_scale'] == pytest.approx(1.08, abs=.004)
    validated = w.validate(solved['result'], tmp_path/'validation', workers=2)
    result = w.read(validated['result'])
    assert result['shared_scale'] == solved['shared_scale'] and len(result['samples']) == 3
    assert result['samples'][-1]['role'] == 'validation'
    for s in result['samples']:
        assert s['source_scale']*s['source_to_shared_scale'] == pytest.approx(solved['shared_scale'])
    prof = w.profile(solved['result'], tmp_path/'profile', [.99, 1.08, 1.16], workers=2)
    assert prof['best_tested_scale'] == 1.08 and not prof['boundary_minimum']
    with pytest.raises(ValueError, match='new output'):
        w.operation(tmp_path/'fit', dict(kind='different'))
    (tmp_path/'mesh.ply').write_bytes(b'changed')
    with pytest.raises(ValueError, match='changed'):
        w.validate(solved['result'], tmp_path/'bad')


def test_fallback_to_seed_is_reported(tmp_path):
    # Seeds turned 20 degrees from the truth while the controls may turn 1 degree: every improving
    # endpoint sits on a bound, the gates refuse it, and the unchanged seed must not look converged.
    request = w.read(make_request(tmp_path))
    turn = Rotation.from_euler('z', 20, degrees=True).as_matrix()
    for s in request['samples']:
        p = np.array(s['pose_shared']); p[:3, :3] = turn @ p[:3, :3]; s['pose_shared'] = p.tolist()
    request.update(controls=dict(rotation_deg=1., log_scale_bound=.01, translation_shared=.001),
                   solver=dict(max_evaluations=400, keep=1))
    w.write(tmp_path/'request.json', request)
    solved = w.numerical(w.prepare(tmp_path/'request.json', tmp_path/'prepared')['inputs'], tmp_path/'fit')
    assert solved['selected'] == 'seed' and not solved['improved'] and solved['rejected_candidates']
    assert solved['status'] == 'needs_revision'
    result = w.read(solved['result'])
    assert 'within_control_bounds' in result['rejected_candidates'][0]['failed_gates']
    hits = result['rejected_candidates'][0]['at_bounds']  # names the sample and the control at its bound
    assert hits and {h['sample'] for h in hits} <= {s['id'] for s in request['samples']} | {None}
    assert {h['control'] for h in hits} <= {'rotation', 'translation', 'log_scale'}
    assert w.validate(solved['result'], tmp_path/'validation', workers=2)['status'] == 'needs_revision'


def slanted_mask(size=(240, 320), degrees=8.):
    """A wide block whose bottom edge slants by `degrees` (image y down), with a thin pole on top."""
    h, w = size; mask = np.zeros((h, w), np.uint8); xs = np.arange(60, 260)
    bottom = (180 + np.tan(np.radians(degrees)) * (xs - 160)).astype(int)
    for x, y in zip(xs, bottom):
        mask[y - 30:y + 1, x] = 255
    mask[20:160, 155:165] = 255
    return mask


def test_mask_edge_measures_the_side_line():
    angle, pixels, rms = w.edge_axis(slanted_mask(), 'bottom')
    assert angle == pytest.approx(8., abs=.5) and rms < 1. and len(pixels) > 100
    upright = np.ascontiguousarray(slanted_mask().T)  # the same block lying on its side: its right edge
    assert w.edge_axis(upright, 'right')[0] == pytest.approx(82., abs=.5)


def test_mask_edge_becomes_an_axis_feature(tmp_path):
    request = w.read(make_request(tmp_path))
    cv2.imwrite(str(tmp_path/'mask0.png'), slanted_mask())
    request['samples'][0].update(mask='mask0.png', mask_edge=dict(group='edge', side='bottom', sigma=3.))
    w.write(tmp_path/'request.json', request)
    with pytest.raises(ValueError, match='two model points'):
        w.prepare(tmp_path/'request.json', tmp_path/'prepared_bad')
    request['groups'] = dict(edge=[[-.3, 0., 0.], [.3, 0., 0.]])
    w.write(tmp_path/'request.json', request)
    prepared = w.read(w.prepare(tmp_path/'request.json', tmp_path/'prepared')['inputs'])
    feature = prepared['samples'][0]['features'][-1]
    assert feature['kind'] == 'axis' and feature['group'] == 'edge' and feature['angle_deg'] == pytest.approx(8., abs=.5)
    assert 'mask_edge' not in prepared['samples'][0]


def fake_packet(tmp_path):
    request = make_request(tmp_path); inputs = w.prepare(request, tmp_path/'prepared')['inputs']
    result = w.numerical(inputs, tmp_path/'fit')['result']; result = w.validate(result, tmp_path/'validation')['result']
    boards = []; answers = []
    for i, s in enumerate(w.read(result)['samples']):
        image = tmp_path/f'board{i}.png'; cv2.imwrite(str(image), np.full((20, 20, 3), i, 'uint8'))
        boards.append(dict(sample=s['id'], **w.stamp(image), members=[w.stamp(tmp_path/f'source{i}.png')]))
        answers.append(dict(id=s['id'], decision='pass', checks={k: 'pass' for k in ('extent', 'endpoints', 'proportions', 'alignment', 'anchor')}, notes='Synthetic test declaration, not real visual acceptance'))
    packet = tmp_path/'render.json'; w.write(packet, dict(schema='shared-scale-render/v1', result=w.stamp(result), boards=boards))
    answer = tmp_path/'answer.json'; w.write(answer, dict(actually_viewed=True, reviewer='unit-test', viewed_boards=[b['path'] for b in boards], samples=answers))
    return packet, answer, result


def test_review_hashes_coverage_and_export(tmp_path):
    packet, answer, result = fake_packet(tmp_path)
    rec = review(packet, answer, tmp_path/'review'); assert rec['accepted']
    exported = w.export(result, rec['review'], tmp_path/'delivery')
    scale = w.read(exported['shared_scale']); assert scale['status'] == 'sampled_visual_acceptance'
    assert scale['mesh_modified'] is False and scale['full_trajectories_modified'] is False
    a = w.read(answer); a['actually_viewed'] = False; w.write(tmp_path/'false.json', a)
    with pytest.raises(ValueError, match='Actual image'):
        review(packet, tmp_path/'false.json', tmp_path/'false_review')
    a['actually_viewed'] = True; a['viewed_boards'] = a['viewed_boards'][:1]; a['samples'] = a['samples'][:1]
    w.write(tmp_path/'partial.json', a); partial = review(packet, tmp_path/'partial.json', tmp_path/'partial_review')
    assert not partial['accepted']
    with pytest.raises(ValueError, match='Unresolved'):
        w.export(result, partial['review'], tmp_path/'bad_export')
    draft = w.export(result, partial['review'], tmp_path/'draft', draft=True); assert draft['status'] == 'draft'
    (tmp_path/'board0.png').write_bytes(b'tampered')
    with pytest.raises(ValueError, match='changed'):
        review(packet, answer, tmp_path/'tampered_review')
    with pytest.raises(ValueError, match='changed'):
        w.export(result, rec['review'], tmp_path/'tampered_export')


def test_external_extension_and_comparison_scale(tmp_path):
    p = tmp_path/'extension.py'
    p.write_text('from obj_retarget.shared_object_scale import ScaleCorrection\nclass Custom(ScaleCorrection):\n    def residual(self,s,c):\n        return super().residual(s,c)*1.2\n')
    from obj_retarget.corrections import load_plugin
    plugin, _ = load_plugin({'path': str(p), 'class': 'Custom'})
    assert isinstance(plugin, ScaleCorrection)
    source = np.full((100, 200, 3), 30, 'uint8'); rgba = np.zeros((100, 200, 4), 'uint8')
    result = compose(source, rgba, [10, 10, 80, 90])
    assert result.shape[1] % 3 == 0
    a, b, c = np.split(result, 3, axis=1)
    np.testing.assert_array_equal(a, b); np.testing.assert_array_equal(b, c)


def test_manifest_import_and_box_face(tmp_path):
    req = make_request(tmp_path); r = w.read(req)
    manifest = dict(schema='batch-environment/v1', scene_group=r['scene_group'], videos=r.pop('videos'))
    w.write(tmp_path/'manifest.json', manifest); r['environment_manifest'] = 'manifest.json'; w.write(req, r)
    summary = w.prepare(req, tmp_path/'prepared'); assert len(w.read(summary['inputs'])['videos']) == 3
    example = Path(__file__).resolve().parents[2]/'examples/task_scene.json'
    scene = w.read(example); item = scene['objects'][0]; item['kind'] = 'box'; item['geometry'] = dict(half_size=[.3, .4, .5])
    scene['objects'] = [item]; scene['goal_support'] = item['name']; w.write(tmp_path/'box.json', scene)
    face = box_support(tmp_path/'box.json', item['name'], axis=0, sign=-1)
    np.testing.assert_allclose(face['normal'], [-1, 0, 0])
    assert face['point'][0] == pytest.approx(item['position'][0]-.3)
    assert face['bounds_uv'] == [-.4, -.5, .4, .5]


def test_cannot_reuse_modified_completed_result(tmp_path):
    out, _ = w.operation(tmp_path/'out', dict(kind='test'))
    w.write(out/'result.json', {'value': 1})
    w.finish(out, result=str(out/'result.json'))
    w.write(out/'result.json', {'value': 2})
    with pytest.raises(ValueError, match='changed'):
        w.operation(out, dict(kind='test'))


def test_registration_review_and_camera_binding(tmp_path):
    cam = tmp_path/'camera.bin'; cam.write_bytes(b'camera_v1')
    reg = dict(status='numerically_checked_visual_review_pending', binding='current',
               review=dict(status='accepted', binding='current'), cameras_sha256=w.sha256(cam))
    assert w.registration_accepted(reg, cam)
    reg['review']['binding'] = 'old'; assert not w.registration_accepted(reg, cam)
    reg['status'] = 'accepted'; cam.write_bytes(b'camera_v2')
    with pytest.raises(ValueError, match='different camera'):
        w.registration_accepted(reg, cam)


def test_overview_covers_native_members(tmp_path):
    packet, answer, result = fake_packet(tmp_path)
    p = w.read(packet); p['overviews'] = overviews(p['boards'], tmp_path); w.write(packet, p)
    a = w.read(answer); a['viewed_boards'] = [b['path'] for b in p['overviews']]; w.write(answer, a)
    assert review(packet, answer, tmp_path/'overview_review')['accepted']
    (tmp_path/'source0.png').write_bytes(b'modified member')
    with pytest.raises(ValueError, match='changed'):
        review(packet, answer, tmp_path/'changed_overview_review')


def test_a_registered_video_no_frame_can_sample_takes_the_shared_scale_through_its_registration(tmp_path):
    packet, answer, result = fake_packet(tmp_path)
    rec = review(packet, answer, tmp_path/'review')
    scale = w.read(w.export(result, rec['review'], tmp_path/'delivery')['shared_scale'])
    assert [v['evidence'] for v in scale['videos']] == ['fit', 'fit', 'validation']
    reg = dict(source_to_task_scale=1.6, source_to_task_rigid=np.eye(4).tolist(), status='accepted')
    np.savez(tmp_path/'camera9.npz', K=[np.eye(3)], c2w=[np.eye(4)], frame_ids=[0])
    held = dict(id='held', cameras=str(tmp_path/'camera9.npz'), camera_size=[320, 240], registration=reg)
    w.write(tmp_path/'extend.json', dict(videos=[held], registered_only=[dict(video='held', why='')]))
    with pytest.raises(ValueError, match='why'):
        w.extend(tmp_path/'delivery/shared_scale.json', tmp_path/'extend.json', tmp_path/'nowhy')
    why = 'never at rest whole: one end leaves the frame whenever nobody holds it'
    w.write(tmp_path/'extend.json', dict(videos=[held], registered_only=[dict(video='held', why=why)]))
    out = w.extend(tmp_path/'delivery/shared_scale.json', tmp_path/'extend.json', tmp_path/'extended')
    extended = w.read(out['shared_scale']); row = extended['videos'][-1]
    assert out['added'] == ['held'] and extended['shared_scale'] == scale['shared_scale']
    assert extended['videos'][:3] == scale['videos'] and row['evidence'] == 'registration_only' and row['why'] == why
    assert row['source_mesh_scale'] == pytest.approx(scale['shared_scale'] / 1.6)
    with pytest.raises(ValueError, match='does not have yet'):
        w.extend(out['shared_scale'], tmp_path/'extend.json', tmp_path/'twice')
    r = w.read(tmp_path/'request.json'); r['videos'].append(dict(held, cameras='camera9.npz'))
    w.write(tmp_path/'request.json', r)
    with pytest.raises(ValueError, match='registered_only'):
        w.prepare(tmp_path/'request.json', tmp_path/'unsampled')
    r['registered_only'] = [dict(video='held', why=why)]; w.write(tmp_path/'request.json', r)
    assert len(w.read(w.prepare(tmp_path/'request.json', tmp_path/'inherits')['inputs'])['videos']) == 4
    from obj_retarget.video_task.contract import shared_scale
    asset = dict(mesh=extended['mesh']['path'], scale=row['source_mesh_scale'])
    entry = shared_scale(dict(shared_object_scale=out['shared_scale']), 'held', asset,
                         dict(source_to_shared=dict(scale=1.6)))
    assert entry['evidence'] == 'registration_only' and why in entry['limitations'][-1]
