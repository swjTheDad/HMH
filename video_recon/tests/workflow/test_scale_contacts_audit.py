"""Contacts, statics and the audit of shared_object_scale on a synthetic rod leaning on a wall."""
import json

import cv2
import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

from obj_retarget.shared_object_scale import ScaleContext, workflow as w
from obj_retarget.shared_object_scale.audit import audit, judge, variants
from obj_retarget.shared_object_scale.fitting import fit
from obj_retarget.shared_object_scale.geometry import (box_support, contact_ray_seed, mirrored_lean, plane, project,
                                                       source_pose, supported_pose)
from obj_retarget.shared_object_scale.statics import assess, leaning_on, scene_boxes, surface_centroid

WALL = .3  # front face of the wall behind the rod; the camera looks along +y
FLOOR = dict(point=[0, 0, 0], normal=[0, 0, 1])
K = np.array([[600., 0, 320], [0, 600., 240], [0, 0, 1]])


def write_scene(path):
    box = lambda name, role, position, half: dict(
        name=name, role=role, kind='box', position=position, quaternion_wxyz=[1, 0, 0, 0], geometry=dict(half_size=half),
        friction=[.8, .01, .001], provenance=dict(evidence=[], assumptions=['synthetic']))
    w.write(path, {'schema_version': 'task-scene/v1', 'goal_support': 'floor', 'review': dict(status='needs_scene_review'),
                   'coordinates': dict(world_frame='synthetic_z_up', units='m', meters_per_unit=1., scale_status='assumed',
                                       calibration='synthetic', up_axis=[0, 0, 1]),
                   'objects': [box('floor', 'support', [0, .5, -.01], [2, 2, .01]),
                               box('wall', 'obstacle', [0, WALL + .01, 1], [2, .01, 1])]})
    return path


def rod():
    """A mop: a roller head along x, a pole along z."""
    head = trimesh.creation.cylinder(radius=.04, height=.4, sections=24)
    head.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0])); head.apply_translation([0, 0, .04])
    pole = trimesh.creation.cylinder(radius=.02, height=1., sections=16); pole.apply_translation([0, 0, .58])
    return trimesh.util.concatenate([head, pole])


def camera(x=0.):
    C = np.eye(4); C[:3, :3] = np.stack([[1, 0, 0], [0, 0, -1], [0, 1, 0]], axis=1).astype(float)
    C[:3, 3] = [x, -3., .8]
    return C


def leaning(v, degrees, scale=1.):
    """Resting on the floor at the origin, the top turned towards +y (the wall) by `degrees`."""
    p = np.eye(4); p[:3, :3] = Rotation.from_euler('x', -degrees, degrees=True).as_matrix()
    return supported_pose(v, scale, p, FLOOR)


def touching(v, boxes):
    """Lean at which the rod's top meets the wall."""
    lo, hi = 0., 40.
    for _ in range(40):
        mid = (lo + hi) / 2; p = leaning(v, mid)
        world = v @ p[:3, :3].T + p[:3, 3]
        lo, hi = (mid, hi) if world[:, 1].max() < WALL else (lo, mid)
    return lo


@pytest.fixture
def setup(tmp_path):
    mesh = rod(); v = np.asarray(mesh.vertices)
    boxes, up = scene_boxes(write_scene(tmp_path / 'scene.json'))
    return mesh, v, boxes, up, tmp_path / 'scene.json'


def far_end(v, pose):
    world = v @ pose[:3, :3].T + pose[:3, 3]
    pivot = world[np.argmin(world[:, 2])]
    return int(np.argmax(np.linalg.norm(world - pivot, axis=1)))


def test_mirrored_lean_keeps_the_far_end_on_its_ray(setup):
    mesh, v, boxes, up, scene = setup
    pose = leaning(v, touching(v, boxes)); C = camera(); k = far_end(v, pose)
    mirror = mirrored_lean(v, 1., pose, FLOOR, K, C, k)
    a, b = (project(v[k:k+1], 1., p, K, C)[0][0] for p in (pose, mirror))
    assert np.linalg.norm(a - b) < 2  # the head rolls a little on the floor
    top = lambda p: v[k] @ p[:3, :3].T + p[:3, 3]
    assert top(mirror)[1] < 0 < top(pose)[1]  # towards the camera instead of the wall


def test_contact_seed_leans_a_mirrored_pose_onto_the_wall(setup):
    mesh, v, boxes, up, scene = setup
    pose = leaning(v, touching(v, boxes)); C = camera(); k = far_end(v, pose)
    mirror = mirrored_lean(v, 1., pose, FLOOR, K, C, k)
    face = box_support(scene, 'wall', None, None, toward=C[:3, 3])
    np.testing.assert_allclose(face['normal'], [0, -1, 0], atol=1e-12)
    pixel = project(v[k:k+1], 1., pose, K, C)[0][0]
    seeded = contact_ray_seed(v, 1., mirror, FLOOR, face, K, C, pixel)
    n, d, _ = plane(face)
    # on the wall's side, within what the rolling head moves its contact; the fit closes the rest
    assert np.min((v @ seeded[:3, :3].T + seeded[:3, 3]) @ n + d) == pytest.approx(0, abs=.03)
    assert np.degrees(Rotation.from_matrix(seeded[:3, :3].T @ pose[:3, :3]).magnitude()) < 3.


def test_statics_rest_tip_and_lean(setup):
    mesh, v, boxes, up, scene = setup
    centre = lambda p: surface_centroid(v, mesh.faces) @ p[:3, :3].T + p[:3, 3]
    world = lambda p: v @ p[:3, :3].T + p[:3, 3]
    angle = touching(v, boxes)
    rests = assess(world(leaning(v, angle)), centre(leaning(v, angle)), boxes, up, .005, .005)
    assert rests['stable'] and rests['contacts'] == ['floor', 'wall']
    forward = leaning(v, -angle)
    tips = assess(world(forward), centre(forward), boxes, up, .005, .005)
    assert not tips['stable'] and tips['tip'][1] < -.9  # falls towards the camera
    assert leaning_on(world(forward), centre(forward), boxes, tips['tip'], .3, ['floor']) == (None, None)
    short = leaning(v, .6 * angle)
    gap = assess(world(short), centre(short), boxes, up, .005, .005)
    name, distance = leaning_on(world(short), centre(short), boxes, gap['tip'], .3, ['floor'])
    assert not gap['stable'] and name == 'wall' and 0 < distance < .3
    sunk = leaning(v, angle); sunk[1, 3] += .05
    assert 'wall' in assess(world(sunk), centre(sunk), boxes, up, .005, .005)['penetration']


def sample_row(v, pose, sid, C, scale=1., contacts=True, scene=None):
    """Image evidence: the head's corners and the pole's top, projected at the true pose."""
    head = v[v[:, 2] < .081]; head = head[np.unique(np.round(head, 6), axis=0, return_index=True)[1]][::4]
    k = far_end(v, pose); points = np.r_[head, v[k:k+1]]
    uv, _ = project(points, scale, pose, K, C)
    row = dict(id=sid, video=sid, frame=0, role='fit', K=K.tolist(), camera_shared=C.tolist(), pose_shared=pose.tolist(),
               support=dict(FLOOR), size=[640, 480], features=[dict(kind='point', points=points.tolist(), uv=uv.tolist(), sigma=1.)])
    if contacts:
        row['contacts'] = [dict(box_support(scene, 'wall', None, None, toward=C[:3, 3]), pixel=uv[-1].tolist())]
    return row


def test_contacts_fit_from_mirrored_seeds_and_gate(setup):
    mesh, v, boxes, up, scene = setup
    truth = leaning(v, touching(v, boxes)); rows = []
    for i, x in enumerate((0., .8)):
        C = camera(x); row = sample_row(v, truth, f's{i}', C, scene=scene)
        row['pose_shared'] = mirrored_lean(v, .95, leaning(v, touching(v, boxes), .95), FLOOR, K, C, far_end(v, truth)).tolist()
        rows.append(row)
    ctx = ScaleContext(v, rows, scale=.95, options=dict(translation_shared=.2))
    _, best = fit(ctx, solver=dict(max_evaluations=1500, max_steps=30))
    assert best['state']['scale'] == pytest.approx(1., abs=.01)
    assert all(ctx.audit(best['state']).values())
    away = sample_row(v, leaning(v, .5 * touching(v, boxes)), 'gap', camera(), scene=scene)
    ctx = ScaleContext(v, [away], options=dict(initialize_contact_ray=False))
    assert ctx.audit(ctx.evaluate(np.zeros(ctx.count)))['contacts'] is False


def test_judge_groups_findings():
    tol = dict(lean_ratio=1.5, scale=.015, misfit=3., misfit_floor=1.5)
    base = dict(penetration={}, support='floor', far_pixel=[1, 2], current_objective=1.)
    samples = dict(
        flipped=dict(base, stable=False, mirror=dict(stable=True, contacts=['floor', 'wall']), mirror_objective=.5),
        short=dict(base, stable=False, towards='wall', towards_gap=.02, mirror_objective=9.),
        sunk=dict(base, stable=True, penetration=dict(wall=.03), mirror=dict(stable=False), mirror_objective=9.))
    rows = dict(flipped={}, short={}, sunk={})
    evidence = dict(contact_implied=dict(median=1.03, samples=2))
    stab = dict(change={'without_axis': -.026, 'start_-5%': .001})
    samples['off'] = dict(base, stable=True, current_objective=6., mirror_objective=40.); rows['off'] = {}
    ids = [f['id'] for f in judge(samples, rows, evidence, stab, 1., tol)]
    assert ids == ['alignment:image', 'statics:wrong_lean', 'statics:not_touching:wall', 'statics:through:wall',
                   'evidence:contacts', 'stability:scale']
    found = judge(samples, rows, evidence, stab, 1., tol)
    assert [x['sample'] for x in found[0]['samples']] == ['off'] and found[1]['samples'][0]['rests_on'] == 'wall'


def test_variants_leave_out_each_kind_of_evidence():
    s = dict(role='fit', features=[dict(kind='axis'), dict(kind='extent')], silhouette={'sigma_px': 2}, contacts=[{}])
    request = dict(initial_scale=2., samples=[s, dict(s, role='validation')])
    names = set(variants(request))
    assert names == {'without_axis', 'without_extent', 'without_silhouette', 'without_contacts', 'start_-5%', 'start_+5%'}
    assert variants(request)['start_+5%']['initial_scale'] == pytest.approx(2.1)
    only = dict(initial_scale=1., samples=[dict(role='fit', silhouette={'sigma_px': 2})])
    assert 'without_silhouette' not in variants(only)  # a sample would have no image evidence left


def test_audit_of_a_leaning_rod_is_clean_with_its_contacts(setup):
    mesh, v, boxes, up, scene = setup
    tmp = scene.parent; mesh.export(tmp / 'rod.ply')
    truth = leaning(v, touching(v, boxes)); videos, samples = [], []
    for i, x in enumerate((0., .8, -.8)):
        C = camera(x); row = sample_row(v, truth, f'view_{i}', C, scene=scene)
        reg = dict(source_to_task_scale=1., source_to_task_rigid=np.eye(4).tolist(), status='accepted')
        np.savez(tmp / f'camera{i}.npz', K=[row.pop('K')], c2w=[source_pose(C, 1., 1., np.eye(4))[0]], frame_ids=[0])
        row.pop('camera_shared'); row.pop('size'); row['role'] = 'validation' if i == 2 else 'fit'
        row['support'] = dict(scene_box='floor')
        row['contacts'] = [dict(scene_box='wall', pixel=row['contacts'][0]['pixel'])]
        cv2.imwrite(str(tmp / f'source{i}.png'), np.full((480, 640, 3), 90, 'uint8')); row['source'] = f'source{i}.png'
        videos.append(dict(id=f'view_{i}', cameras=f'camera{i}.npz', camera_size=[640, 480], registration=reg)); samples.append(row)
    w.write(tmp / 'request.json', dict(schema='shared-object-scale-request/v1', object_id='rod', scene_group='synthetic',
                                       units='synthetic units', mesh='rod.ply', scene='scene.json', videos=videos,
                                       samples=samples, initial_scale=1., controls=dict(translation_shared=.2)))
    prepared = w.prepare(tmp / 'request.json', tmp / 'prepared')
    inputs = w.read(prepared['inputs'])
    assert inputs['samples'][0]['support']['face_axis'] == 2 and inputs['samples'][0]['contacts'][0]['normal'][1] == pytest.approx(-1)
    solved = w.numerical(prepared['inputs'], tmp / 'fit')
    assert solved['shared_scale'] == pytest.approx(1., abs=.01)
    validated = w.validate(solved['result'], tmp / 'validation', workers=2)
    assert all(abs(g) < .01 for s in w.read(validated['result'])['samples'] for g in s['contact_gaps'])
    report = audit(validated['result'], tmp / 'audit', workers=2, stability=False)
    record = json.loads((tmp / 'audit' / 'audit.json').read_text())
    assert report['status'] == 'clean', record['findings']
    assert all(s['stable'] and 'wall' in s['contacts'] for s in record['samples'].values())
    assert record['evidence']['contact_implied']['median'] == pytest.approx(solved['shared_scale'], rel=.01)


def test_multistart_turns_about_the_long_axis_through_the_centre():
    from obj_retarget.shared_object_scale.audit import turned
    mesh = trimesh.creation.box(extents=[.1, .02, .4]); S = 2.
    P = np.eye(4); P[:3, :3] = Rotation.from_euler('xz', [30, 20], degrees=True).as_matrix(); P[:3, 3] = [.1, .2, 1.]
    T = turned(P, mesh, S, 90.)
    centre = lambda Q: S * Q[:3, :3] @ surface_centroid(np.asarray(mesh.vertices), mesh.faces) + Q[:3, 3]
    assert np.allclose(centre(T), centre(P)) and np.allclose(T[:3, 2], P[:3, 2])
    assert np.degrees(np.arccos(np.clip(T[:3, 0] @ P[:3, 0], -1, 1))) == pytest.approx(90)
    assert np.allclose(turned(turned(P, mesh, S, 180.), mesh, S, 180.), P)


def test_a_wide_box_closes_its_contact_at_the_corner_resting_on_the_wall_not_the_farthest_one(setup):
    """A flat carton turned 25 degrees and leaning on the wall rests there on one upper corner; the corner farthest
    from where it stands on the floor is the other one, off the wall. Only the resting corner gives back the scale."""
    from obj_retarget.shared_object_scale.audit import implied_scale
    _, _, boxes, _, _ = setup
    v = np.asarray(trimesh.creation.box([.6, .12, 1.]).vertices)
    def pose(degrees):
        p = np.eye(4); p[:3, :3] = Rotation.from_euler('zx', [25, -degrees], degrees=True).as_matrix()
        return supported_pose(v, 1., p, FLOOR)
    lo, hi = 0., 40.
    for _ in range(40):
        mid = (lo + hi) / 2; world = v @ pose(mid)[:3, :3].T + pose(mid)[:3, 3]
        lo, hi = (mid, hi) if world[:, 1].max() < WALL else (lo, mid)
    P = pose(lo); world = v @ P[:3, :3].T + P[:3, 3]; pivot = world[np.argmin(world[:, 2])]
    far, rest = np.argmax(np.linalg.norm(world - pivot, axis=1)), np.argmax(world[:, 1])
    assert far != rest and WALL - world[far, 1] > .05                # the farthest corner is off the wall
    statics = dict(world=world, pivot=pivot.tolist(), centre=world.mean(0))
    for x in (0., .8):
        k = implied_scale(dict(K=K, C=camera(x)), 1., statics, dict(scene_box='wall'), boxes)
        assert k == pytest.approx(1., abs=.005)
