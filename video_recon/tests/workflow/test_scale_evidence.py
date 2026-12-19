"""Evidence beyond whole untouched rests: support seeds of flat bases, finite faces in the fit, occluders,
held samples, moving frames and the timeline of the survey."""
import json

import cv2
import numpy as np
import pytest
import trimesh

from obj_retarget.asset_fit import scale_request, static_poses, survey
from obj_retarget.object_refinement.storage import sha
from obj_retarget.shared_object_scale import ScaleContext
from obj_retarget.shared_object_scale import workflow as w
from obj_retarget.shared_object_scale.audit import judge
from obj_retarget.shared_object_scale.fitting import ScaleCorrection, fit
from obj_retarget.shared_object_scale.geometry import plane, project, support_ray_seed, supported_pose

K = np.array([[420., 0, 320], [0, 420., 240], [0, 0, 1.]])
FLOOR = dict(point=[0, 0, 0], normal=[0, 0, 1])


def camera(eye, target=(0., 0., .1)):
    C = np.eye(4); z = np.asarray(target) - eye; z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1]); x /= np.linalg.norm(x)
    C[:3, :3] = np.stack([x, np.cross(z, x), z], axis=1); C[:3, 3] = eye
    return C


def silhouette(vertices, faces, pose, C, size=(640, 480), scale=1.):
    uv, _ = project(vertices, scale, pose, K, C)
    mask = np.zeros(size[::-1], np.uint8)
    cv2.fillPoly(mask, [np.round(uv[f]).astype(np.int32) for f in faces], 255)
    return mask


def flat_box():
    """A long flat box with a dense flat base (many vertices at the lowest height)."""
    box = trimesh.creation.box([1., .4, .2])
    v, f = trimesh.remesh.subdivide_to_size(box.vertices, box.faces, max_edge=.05)
    return np.asarray(v), np.asarray(f)


def test_support_seed_puts_the_bottom_edge_the_camera_sees_on_the_support_pixel():
    v, f = flat_box(); C = camera(np.array([.3, -3., 1.5]))
    truth = supported_pose(v, 1., np.eye(4), FLOOR)
    pixel = scale_request.support_pixel(silhouette(v, f, truth, C) > 0)
    seed = truth.copy(); ray = seed[:3, 3] - C[:3, 3]; seed[:3, 3] = C[:3, 3] + 1.2 * ray  # same image centre, too far
    placed = support_ray_seed(v, 1., seed, FLOOR, K, C, pixel)
    assert np.linalg.norm(placed[:3, 3] - truth[:3, 3]) < .08  # box length 1, base vertices .05 apart
    # Any lowest vertex on that ray (what the seed used to take) can be a far corner, off by more than a width:
    ray = C[:3, :3] @ np.linalg.solve(K, np.r_[pixel, 1.]); hit = C[:3, 3] - C[2, 3] / ray[2] * ray
    rotated = v @ seed[:3, :3].T
    base = np.flatnonzero(rotated[:, 2] <= rotated[:, 2].min() + 1e-9)
    assert max(np.linalg.norm(hit - rotated[k] - truth[:3, 3]) for k in base) > .4


def sample_row(v, pose, C, **extra):
    uv, _ = project(v, 1., pose, K, C)
    return dict(id='s', video='a', frame=1, role='fit', K=K.tolist(), camera_shared=C.tolist(), pose_shared=pose.tolist(),
                support=dict(FLOOR, **extra.pop('support', {})), size=[640, 480],
                features=[dict(kind='point', points=v[::50].tolist(), uv=uv[::50].tolist(), sigma=2.)], **extra)


def test_a_finite_support_holds_the_fit_inside_its_bounds():
    v, _ = flat_box(); C = camera(np.array([0., -3., 1.5]))
    outside = supported_pose(v, 1., np.eye(4), FLOOR); outside[0, 3] = .35  # the image shows it past the face's end
    bounds = [-2., -2., .8, 2.]  # the base must end before x = .8: inside up to a shift of .3
    seed = outside.copy(); seed[0, 3] = 0.
    row = sample_row(v, outside, C, support=dict(bounds_uv=bounds, tangent_u=[1, 0, 0]))
    row['pose_shared'] = seed.tolist()
    # turning held still: a tilt that lifts the far end off the face would also leave it, onto one edge
    ctx = ScaleContext(v, [row], free_scale=False, options=dict(translation_shared=.5, rotation_deg=1e-3))
    at_seed = ctx.penalty(ctx.evaluate(np.zeros(ctx.count)))
    result, best = fit(ctx, solver=dict(max_evaluations=600, max_steps=24))
    gates = ctx.audit(best['state'])
    assert gates['support_bounds'] and result['outcome']['improved']
    shift = best['state']['frames'][0]['pose_shared'][0, 3]
    assert .2 < shift <= .3 + 1e-6
    # the residual sees the face's end: a pose past it pays for it
    past = ctx.evaluate(np.zeros(ctx.count)); past['frames'][0]['pose_shared'] = outside
    assert ctx.penalty(past).max() > at_seed.max() + 1


def test_an_occluder_hides_the_model_behind_it(tmp_path):
    v, f = flat_box(); C = camera(np.array([0., -3., 1.5]))
    pose = supported_pose(v, 1., np.eye(4), FLOOR)
    full = silhouette(v, f, pose, C) > 0
    hand = np.zeros_like(full); ys, xs = np.nonzero(full); hand[ys.min():ys.max() + 1, xs.min():(xs.min() + xs.max()) // 2] = True
    cv2.imwrite(str(tmp_path / 'mask.png'), (full & ~hand).astype(np.uint8) * 255)
    cv2.imwrite(str(tmp_path / 'hand.png'), hand.astype(np.uint8) * 255)
    row = dict(sample_row(v, pose, C), mask=str(tmp_path / 'mask.png'), silhouette=dict(sigma_px=2.), features=[])
    plain = ScaleContext(v, [row], free_scale=False)
    hidden = ScaleContext(v, [dict(row, occluder_mask=str(tmp_path / 'hand.png'))], free_scale=False)
    cost = lambda ctx: float(np.sum(ScaleCorrection().residual(ctx.evaluate(np.zeros(ctx.count)), ctx) ** 2))
    assert cost(hidden) < .05 * cost(plain)


def test_mask_bounds_leave_out_the_side_an_occluder_cuts(tmp_path):
    from test_shared_object_scale import make_request
    req = make_request(tmp_path); r = w.read(req)
    mask = np.zeros((240, 320), np.uint8); mask[60:180, 100:220] = 255
    hand = np.zeros_like(mask); hand[150:200, 140:180] = 255  # in front of the bottom edge
    cv2.imwrite(str(tmp_path / 'm.png'), mask); cv2.imwrite(str(tmp_path / 'h.png'), hand)
    r['samples'][0].update(mask='m.png', occluder_mask='h.png', mask_bounds=True, held=True)
    w.write(req, r)
    prepared = w.read(w.prepare(req, tmp_path / 'prepared')['inputs'])
    extent = next(x for x in prepared['samples'][0]['features'] if x['kind'] == 'extent')
    assert extent['bounds'] == [100, 60, 219, None] and prepared['samples'][0]['held'] is True
    r['samples'][0]['held'] = 'yes'; w.write(req, r)
    with pytest.raises(ValueError, match='held'):
        w.prepare(req, tmp_path / 'prepared2')


def test_a_held_sample_need_not_rest():
    tol = dict(lean_ratio=1.5, scale=.015, misfit=3., misfit_floor=1.5)
    base = dict(penetration={}, support='floor', far_pixel=[1, 2], current_objective=1., stable=False, mirror_objective=9.,
                tip=[1, 0, 0])
    ids = lambda held: [x['id'] for x in judge(dict(s=dict(base, held=held)), dict(s={}), None, None, 1., tol)]
    assert ids(False) == ['statics:unsupported'] and ids(True) == []
    sunk = dict(base, held=True, penetration=dict(wall=.03))
    assert [x['id'] for x in judge(dict(s=sunk), dict(s={}), None, None, 1., tol)] == ['statics:through:wall']


def textured(n, h=90, w=160, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 255, (n, h, w, 3), dtype=np.uint8)


def test_survey_offers_sharp_moving_frames_and_a_timeline(tmp_path, monkeypatch):
    n = 60; masks = np.zeros((n, 90, 160), np.uint8); rgb = textured(n)
    for i in range(n):
        x = 20 if i < 10 else 20 + (i - 10)  # a rest, then it slides a pixel a frame
        if i >= 40:
            x = 50 + 9 * (i - 40) % 60  # then it jumps around (motion blur)
        masks[i, 20:70, x:x + 40] = 1
    for i in range(20, 30):  # blurred stretch
        rgb[i] = cv2.GaussianBlur(rgb[i], (0, 0), 3)
    np.savez(tmp_path / 'obs.npz', rgb=rgb, masks=masks, people=np.zeros_like(masks), frame_ids=np.arange(n))
    monkeypatch.setattr(survey, 'load', lambda out: dict(sources=[dict(id='a', observations=str(tmp_path / 'obs.npz'))]))
    result = survey.survey(tmp_path, dict(min_static_frames=3, min_area_px=50, moving_gap=5))
    report = json.load(open(tmp_path / 'survey' / 'survey.json'))['sources']['a']
    frames = [m['representative'] for m in report['moving']]
    assert frames and all(10 <= f < 40 and not 20 <= f < 30 for f in frames)  # neither the rest, the blur nor the jumps
    assert all(abs(a - b) >= 5 for a, b in zip(frames, frames[1:])) and all(m['use'] is False for m in report['moving'])
    assert any(b.endswith('timeline_a.jpg') for b in result['boards'])
    template = json.load(open(tmp_path / 'survey' / 'selection.template.json'))
    assert {s['kind'] for s in template['sets']} == {'static', 'frame'} and template['timeline'] == {'a': []}


def test_scale_request_takes_every_rest_and_the_added_frames():
    sets = [dict(id='a_s1', source='a', representative=3, sharpness=5.), dict(id='a_s2', source='a', representative=40, sharpness=9.),
            dict(id='a_m1', source='a', kind='frame', representative=20, sharpness=12.),
            dict(id='b_m1', source='b', kind='frame', representative=8, sharpness=7.)]
    picks = scale_request.sample_sets(sets, ['a', 'b', 'c'], ['b_m1', 'a_s2'])
    assert [(v, s['id'], added) for v, s, added in picks] == [('a', 'a_s2', False), ('b', 'b_m1', True)]
    mask = np.zeros((40, 40), np.uint8); mask[10:30, 10:20] = 1
    people = np.zeros_like(mask); people[10:30, 24:30] = 1
    assert scale_request.beside(mask, people) and not scale_request.beside(mask, np.roll(people, 8, axis=1))


def test_static_poses_leave_out_held_samples(tmp_path):
    video = tmp_path / 'v.mp4'; video.write_bytes(b'not a real video')
    result = tmp_path / 'result.json'
    result.write_text(json.dumps(dict(samples=[dict(id='rest', video='a', held=False), dict(id='hand', video='a', held=True)])))
    export = tmp_path / 'shared.json'
    export.write_text(json.dumps(dict(videos=[dict(video='a', registration=dict(video_sha256=sha(video)))],
                                      result=dict(path=str(result)))))
    (tmp_path / 'object').mkdir()
    (tmp_path / 'object' / 'asset.json').write_text(json.dumps(dict(shared=dict(export=dict(path=str(export), sha256=sha(export))))))
    _, samples = static_poses.shared_samples(tmp_path, video)
    assert [s['id'] for s in samples] == ['rest']
