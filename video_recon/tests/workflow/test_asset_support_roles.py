"""What an object stands on (asset_fit.support_roles), and the fixed-shape asset edits of the staged pipeline."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from obj_retarget.asset_fit import support_roles
from obj_retarget.pipeline.decisions import edit_problems, sha256


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return str(path)


def lamp(tmp_path):
    """A base slab (z in [-1, -.9], x < 0) with a cord-like slab beside it as low (x > 0): the cord is no bearing."""
    base = trimesh.creation.box(extents=[1., 1., .1]); base.apply_translation([-.5, 0, -.95])
    cord = trimesh.creation.box(extents=[1., .05, .02]); cord.apply_translation([.5, 0, -.99])
    pole = trimesh.creation.box(extents=[.05, .05, 1.8]); pole.apply_translation([-.5, 0, 0.])
    mesh = trimesh.util.concatenate([base, cord, pole])
    path = tmp_path / 'mesh_centered.obj'
    mesh.export(path)
    return trimesh.load(path, force='mesh', process=False), path


def test_the_bearing_region_leaves_the_excluded_parts_out_and_faces_down(tmp_path):
    mesh, path = lamp(tmp_path)
    req = write(tmp_path / 'r.json', dict(schema=support_roles.SCHEMA, asset_mesh=str(path), asset_mesh_sha256=sha256(path),
                                          bearing=dict(box=[[-2, -2, -1.01], [2, 2, -.97]]),
                                          exclude=dict(box=[[.01, -2, -1.01], [2, 2, -.9]]),
                                          rests=[dict(video='v', frames=[0, 9], mode='rest', support='table')]))
    value = support_roles.load(req, mesh.vertices)
    ids = np.asarray(value['bearing_ids'])
    assert len(ids) >= 3 and np.all(np.asarray(mesh.vertices)[ids][:, 0] <= 0)           # the cord's vertices left out
    n = support_roles.outward(mesh.vertices, mesh.faces, ids)
    assert np.allclose(n, [0, 0, -1], atol=1e-2)                                         # the base's underside
    up = np.array([0., -1., 0.])                                                         # camera y down
    for R in support_roles.orientations(n, up, (0, 90, 200)):
        assert np.allclose(R @ n, -up, atol=1e-9) and np.allclose(R @ R.T, np.eye(3), atol=1e-9)
    s = dict(source='v', frames=[3, 4])
    assert support_roles.mode_of(value, s) == 'rest' and support_roles.support_of(value, s) == 'table'
    assert support_roles.mode_of(value, dict(source='v', frames=[20])) == 'rest' and support_roles.support_of(value, dict(source='v', frames=[20])) is None
    other = trimesh.creation.box(extents=[1., 1., 1.]); other.export(tmp_path / 'other.obj')
    with pytest.raises(ValueError, match='another mesh'):
        support_roles.load(req, trimesh.load(tmp_path / 'other.obj', force='mesh', process=False).vertices)
    bad = write(tmp_path / 'bad.json', dict(schema=support_roles.SCHEMA, bearing=dict(box=[[5, 5, 5], [6, 6, 6]])))
    with pytest.raises(ValueError, match='fewer than 3'):
        support_roles.load(bad, mesh.vertices)


def record(tmp_path, kind='reopen', **extra):
    image = tmp_path / 'board.jpg'; image.write_bytes(b'jpeg')
    return dict(dict(schema='decision/v1', id='r1', stage='seeds_review', scope='batch', point='seeds', question='?',
                     kind=kind, policy='agent', reason='看过', viewed=[dict(path=str(image))],
                     target=dict(stage='asset', scope='batch'), why='x'), **extra)


def shape_files(tmp_path, scale=(1.25, 1., .8), centred=True):
    mesh = trimesh.creation.box(extents=[1., 1., 1.])
    candidate = mesh.copy(); candidate.apply_scale(scale)
    if not centred:
        candidate.apply_translation([.3, 0, 0])
    path = tmp_path / 'candidate' / 'mesh_centered.obj'; path.parent.mkdir(parents=True, exist_ok=True); candidate.export(path)
    rec = write(tmp_path / 'patch_record.json', dict(schema='shape-patch/v1', source_mesh='base.obj', source_sha256='0' * 64,
                                                     ops=[], mesh=str(path), mesh_sha256=sha256(path),
                                                     extents_before=[1., 1., 1.], extents_after=list(scale)))
    image = tmp_path / 'source.jpg'; image.write_bytes(b'img')
    review = write(tmp_path / 'review.json', dict(schema='shape-patch-review/v2', patch_record=rec, patch_record_sha256=sha256(rec),
                                                   candidate_mesh_sha256=sha256(path), scope='shape_only', decision='accept',
                                                   actually_viewed=True, size_policy='refit_shared',
                                                   viewed_images=[dict(path=str(image), sha256=sha256(image))]))
    return rec, review


def test_shape_and_calibration_edits_are_checked(tmp_path):
    req = write(tmp_path / 'req.json', dict(schema='asset-calibration-request/v1', bearing=dict(vertices=[0, 1, 2])))
    calib = dict(kind='calibration', request=req, why='底座承重')
    assert edit_problems(record(tmp_path, edits=[calib])) == []
    rec, review = shape_files(tmp_path)
    shape = dict(kind='shape', record=rec, review=review, why='高度偏大')
    assert edit_problems(record(tmp_path, edits=[shape])) == []
    assert edit_problems(record(tmp_path, edits=[shape, calib])) == []
    assert edit_problems(record(tmp_path, edits=[calib, shape]))                          # shape first
    assert edit_problems(record(tmp_path, edits=[shape, dict(kind='opening', request=req)]))   # not with openings
    big, review_big = shape_files(tmp_path / 'big', scale=(1.5, 1., 1.))                  # a size change, not an aspect
    assert any('product' in p for p in edit_problems(record(tmp_path, edits=[dict(shape, record=big, review=review_big)])))
    off, review_off = shape_files(tmp_path / 'off', centred=False)
    assert any('box centre' in p for p in edit_problems(record(tmp_path, edits=[dict(shape, record=off, review=review_off)])))
    value = json.loads(Path(review).read_text()); value['scope'] = 'final'; write(review, value)
    assert any('shape_only' in p for p in edit_problems(record(tmp_path, edits=[shape])))


def test_a_calibration_keeps_the_shape_and_fits_size_and_poses_again(tmp_path, monkeypatch):
    from obj_retarget.pipeline import compute
    base_dir, folder = tmp_path / 'asset' / '1', tmp_path / 'asset' / '2'
    (base_dir / 'asset_v001' / 'object').mkdir(parents=True)
    mesh = trimesh.creation.box(extents=[1., 1., 1.]); mesh.export(base_dir / 'asset_v001' / 'object' / 'mesh_centered.obj')
    write(base_dir / 'outputs.json', dict(asset=str(base_dir / 'asset_v001'), plan_edit=dict(kind='plan', plan='p.json'), edits=[]))
    folder.mkdir(parents=True)
    req = write(tmp_path / 'req.json', dict(schema='asset-calibration-request/v1', bearing=dict(vertices=[0, 1, 2])))
    decision = write(tmp_path / 'review' / 'decisions' / 'reopen.json', [dict(kind='reopen', target=dict(stage='asset', scope='batch'),
                                                                             why='侧躺', edits=[dict(kind='calibration', request=req, why='底座')])])
    state = dict(stages=dict(asset=dict(reopened=[decision], items=dict(batch=dict(attempts=[
        dict(n=1, dir=str(base_dir)), dict(n=2, dir=str(folder))])))))
    outputs = dict(intake=dict(videos=write(tmp_path / 'videos.json', dict(v1=dict(video='v.mp4')))),
                   scene=dict(manifest=write(tmp_path / 'manifest.json', dict(videos=[dict(id='v1')])), scene='scene.json'),
                   observations=dict(workflow=str(tmp_path / 'wf')), object=dict(object_prompt='a lamp'))
    run = SimpleNamespace(state=state, settings={}, videos=lambda: ['v1'], outputs=lambda sid: outputs[sid])
    monkeypatch.setattr(compute, 'observations_of', lambda workflow, v: 'obs.npz')
    monkeypatch.setattr(compute, 'supported_frames', lambda run, v: [])
    monkeypatch.setattr(compute, 'timeline_path', lambda run, v: 'timeline.json')
    import obj_retarget.asset_fit.scale_request as sr
    monkeypatch.setattr(sr, 'registration_path', lambda v, folder: 'reg.json')
    calls = []

    def fake_tool(*args, timeout=None):
        calls.append([str(a) for a in args[1:]])
        name = args[1]
        if name == 'fixed-shape':
            cal = write(folder / 'fit' / 'calibration.json', dict(boards=['poses_01.jpg']))
            return dict(calibration=cal, acceptance=str(folder / 'fit' / 'acceptance.json'))
        return dict(acceptance='colors.json', shared_scale='shared.json', audit='audit.json')
    monkeypatch.setattr(compute, 'tool', fake_tool)
    compute.asset(run, 'batch', folder)
    assert [c[0] for c in calls] == ['init', 'fixed-shape', 'colors', 'publish', 'export-scale', 'audit']
    assert calls[1][-2:] == ['--request', req]
    task = json.loads((folder / 'task.json').read_text())
    assert task['mesh'] == str(base_dir / 'asset_v001' / 'object' / 'mesh_centered.obj') and np.allclose(task['canonical_rotation'], np.eye(3))
    assert task['sources'][0]['timeline'] == 'timeline.json'
    out = json.loads((folder / 'outputs.json').read_text())
    assert out['edits'][-1]['kind'] == 'calibration' and out['edits'][-1]['board'] == 'poses_01.jpg'
    assert out['plan_edit']['plan'] == 'p.json' and out['base'] == str(base_dir / 'asset_v001')
    # a shape made on another mesh, or on an asset with openings, is refused
    rec, review = shape_files(tmp_path / 's')
    write(decision, [dict(kind='reopen', target=dict(stage='asset', scope='batch'), why='比例',
                          edits=[dict(kind='shape', record=rec, review=review, why='高')])])
    with pytest.raises(RuntimeError, match='another mesh'):
        compute.asset(run, 'batch', folder)
    write(base_dir / 'outputs.json', dict(asset=str(base_dir / 'asset_v001'), edits=[dict(kind='opening', request='h.json')]))
    with pytest.raises(RuntimeError, match='openings'):
        compute.asset(run, 'batch', folder)


# ---- contacts of a reviewed rest (CPU: the Problem's geometry fields only; contact/facing/support_report unchanged)
def cpu_problem(mesh, pose_world, boxes, region, flush=False, lean=-1, eye=(0., -3., 2.)):
    import torch
    from scipy.spatial import ConvexHull
    from obj_retarget.asset_fit import correct, scene_fit
    from obj_retarget.asset_fit.shape import PartShape
    p = scene_fit.Problem.__new__(scene_fit.Problem)
    p.device, p.o = torch.device('cpu'), scene_fit.merged(dict(device='cpu', bearing=[int(i) for i in region]))
    t = lambda x, dtype=torch.float64: torch.as_tensor(np.asarray(x), dtype=dtype)
    v = np.asarray(mesh.vertices)
    p.shape = PartShape(v, correct.FIXED)
    p.theta = torch.zeros((1, 3), dtype=torch.float64); p.free = torch.zeros_like(p.theta)
    p.log_size = torch.zeros((), dtype=torch.float64)
    p.length0, p.unit = float(np.ptp(v[:, 2])), t([1.])
    p.anchor_np, p.anchor = np.array([0]), t([0], torch.long)
    C = np.eye(4); C[:3, 3] = eye; C[:3, :3] = np.array([[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]])
    P = np.linalg.inv(C) @ pose_world
    p.c2w0, p.R0, p.t0 = t(C[None]), t(P[None, :3, :3]), t(P[None, :3, 3])
    p.omega = torch.zeros((1, 3), dtype=torch.float64); p.delta = torch.zeros_like(p.omega)
    hull = ConvexHull(v).vertices
    p.hull = t(hull, torch.long)
    p.bearing = t(np.intersect1d(hull, region) if len(np.intersect1d(hull, region)) >= 3 else region, torch.long)
    p.region = t(region, torch.long)
    faces = np.asarray(mesh.faces, int)
    p.region_faces = t(faces[np.isin(faces, region).all(1)].reshape(-1, 3), torch.long)
    p.faces = t(faces, torch.int32)
    area = mesh.area_faces / mesh.area_faces.sum(); rng = np.random.default_rng(0)
    p.sample_faces = t(rng.choice(len(area), 400, p=area), torch.long); p.sample_bary = t(rng.dirichlet(np.ones(3), 400))
    p.box_R = t([[b['R'] for b in boxes]]); p.box_centre = t([[b['centre'] for b in boxes]])
    p.box_half = t([[b['half'] for b in boxes]])
    p.support, p.lean = t([0], torch.long), t([lean], torch.long)
    p.flush, p.sigma = t([flush], torch.bool), t([.01])
    p.up = t([[0., 0., 1.]])
    p.contacts = [dict(support=0, lean=None if lean < 0 else lean, names=[b['name'] for b in boxes], mode='rest')]
    return p


def plane(name, centre, half):
    return dict(name=name, centre=np.asarray(centre, float), half=np.asarray(half, float), R=np.eye(3))


def test_a_lean_touches_the_wall_with_its_top_and_stands_on_its_base():
    from scipy.spatial.transform import Rotation
    from obj_retarget.asset_fit import scene_fit
    mesh = trimesh.creation.box(extents=[.2, .4, 2.])
    v = np.asarray(mesh.vertices)
    base = np.flatnonzero(v[:, 2] < -.9)
    P = np.eye(4); P[:3, :3] = Rotation.from_euler('y', 10, degrees=True).as_matrix()
    P[2, 3] = -(v @ P[:3, :3].T)[:, 2].min()
    world = v @ P[:3, :3].T + P[:3, 3]
    wall_x = world[:, 0].max()
    boxes = [plane('table', [0, 0, -.1], [10, 10, .1]), plane('wall', [wall_x + .05, 0, 2], [.05, 5, 2])]
    true = float(cpu_problem(mesh, P, boxes, base, lean=1).contact(cpu_problem(mesh, P, boxes, base, lean=1).world(), [0])[0])
    upright = np.eye(4); upright[:3, 3] = [wall_x - .3, 0, 1.]                  # stands, its base away from the wall
    q = cpu_problem(mesh, upright, boxes, base, lean=1)
    wrong = float(q.contact(q.world(), [0])[0])
    assert true < 1e-6 < wrong


def test_flush_turns_a_flat_base_square_and_leaves_a_curved_one_where_it_rests():
    from scipy.spatial.transform import Rotation
    table = [plane('table', [0, 0, -1.], [10, 10, 1.])]
    ball = trimesh.creation.icosphere(subdivisions=2, radius=1.)
    cap = np.flatnonzero(np.asarray(ball.vertices)[:, 2] < -.75)
    P = np.eye(4); P[2, 3] = 1.
    p = cpu_problem(ball, P, table, cap, flush=True)
    rest = float(p.contact(p.world(), [0])[0])
    pushed = p.world().detach().clone(); pushed[:, :, 2] -= .05
    assert rest < .05 < float(p.contact(pushed, [0])[0])     # (the cap of a coarse sphere faces down to a hair); sinking in never pays
    slab = trimesh.creation.box(extents=[1., 1., .2])
    bottom = np.flatnonzero(np.asarray(slab.vertices)[:, 2] < 0)
    flat = np.eye(4); flat[2, 3] = .1
    tilted = np.eye(4); tilted[:3, :3] = Rotation.from_euler('x', 5, degrees=True).as_matrix()
    tilted[2, 3] = -(np.asarray(slab.vertices) @ tilted[:3, :3].T)[:, 2].min()
    a, b = (cpu_problem(slab, T, table, bottom, flush=True) for T in (flat, tilted))
    assert float(a.contact(a.world(), [0])[0]) < 1e-6 < float(b.contact(b.world(), [0])[0])
    report = b.support_report()[0]
    assert abs(report['tilt_deg'] - 5.) < .1 and report['heights'][0] == pytest.approx(0., abs=1e-6) and report['heights'][2] > .04
    from obj_retarget.asset_fit.scene_fit import contacts_record      # what the calibration record keeps of it
    row = contacts_record([dict(id='s1', kind='static')], b.contacts, b.support_report())['s1']
    assert row['support'] == 'table' and row['mode'] == 'rest' and row['tilt_deg'] == report['tilt_deg']
    b.o['bearing'] = None                                               # no region named: the hull has no facing
    assert b.support_report()[0]['tilt_deg'] is None and b.support_report()[0]['gap'] == pytest.approx(0., abs=1e-6)


def test_a_size_needs_a_view_the_support_sizes_and_a_rest_that_ends_on_it(tmp_path):
    from obj_retarget.asset_fit import correct, publish
    cube = trimesh.creation.box(extents=[1., 1., 1.])
    bottom = np.flatnonzero(np.asarray(cube.vertices)[:, 2] < 0)
    P = np.eye(4); P[2, 3] = .5
    level = cpu_problem(cube, P, [plane('table', [0, 0, -.1], [20, 20, .1])], bottom, flush=True, eye=(0., -3., 0.))
    assert level.support_report()[0]['implied'] is None                    # the camera in the table's plane
    settings = dict(correct.SETTINGS)
    contacts = dict(s1=dict(support='table', implied=None, gap=0., gap_sigma=0., penetration=0., sigma=.01),
                    s2=dict(support='table', implied=1., gap=.1, gap_sigma=10., penetration=0., sigma=.01),
                    s3=dict(support='table', implied=1., gap=.001, gap_sigma=.1, penetration=0., sigma=.01),
                    s4=dict(support='table', implied=1., gap=0., gap_sigma=0., penetration=0., sigma=.01))
    roles = dict(s1='rest', s2='rest', s3='rest', s4='held')
    based, refused = correct.size_basis(contacts, {'s1', 's2', 's3', 's4'}, roles, settings)
    assert based == ['s3'] and len(refused) == 2
    record = write(tmp_path / 'calibration.json', dict(contacts=contacts, set_agreement={}, boards=[], scales={'v': 1.}))
    good = correct.fixed_acceptance(tmp_path / 'acceptance.json', record, {'s3'}, roles, settings)
    review, read_back = publish.accepted(good)                              # the publisher takes it as it is
    assert review['decision'] == 'accept' and read_back['contacts'] == contacts
    none = correct.fixed_acceptance(tmp_path / 'acceptance_none.json', record, {'s1'}, roles, settings)
    with pytest.raises(ValueError, match='refused'):
        publish.accepted(none)


def test_a_bearing_normal_straight_up_turns_down_whatever_its_direction():
    for n in (np.ones(3) / np.sqrt(3), np.array([0., 0., 1.]), np.array([.6, .8, 0.])):
        for R in support_roles.orientations(n, n, (0, 45)):
            assert np.allclose(R @ n, -n, atol=1e-9) and np.allclose(R @ R.T, np.eye(3), atol=1e-9)


def static_asset(tmp_path, mode):
    """An asset (base, a cord beside it as low, a pole) fitted standing on a table, its set held as `mode`."""
    asset = tmp_path / 'asset'
    base = trimesh.creation.box(extents=[1., 1., .1]); base.apply_translation([-.5, 0, -.95])
    cord = trimesh.creation.box(extents=[1., .05, .02]); cord.apply_translation([.5, 0, -.99])
    pole = trimesh.creation.box(extents=[.05, .05, 1.8]); pole.apply_translation([-.5, 0, 0])
    mesh_path = asset / 'object' / 'mesh_centered.obj'; mesh_path.parent.mkdir(parents=True)
    trimesh.util.concatenate([base, cord, pole]).export(mesh_path)
    v = np.asarray(trimesh.load(mesh_path, force='mesh', process=False).vertices)
    bearing = np.flatnonzero((v[:, 0] < 0) & (v[:, 2] < -.999)).tolist()
    excluded = np.flatnonzero((v[:, 0] > 0) & (v[:, 2] < -.9)).tolist()
    P = np.eye(4); P[2, 3] = 1.
    obs = tmp_path / 'observations.npz'; np.savez_compressed(obs, c2w=np.eye(4)[None], frame_ids=[0])
    task = write(tmp_path / 'task.json', dict(sources=[dict(id='v1', observations=str(obs), video=str(tmp_path / 'v.mp4'))]))
    frames = write(tmp_path / 'frames.json', dict(sets=[dict(id='s1', source='v1', kind='static', frames=[0], representative=0)]))
    write(asset / 'fit' / 'calibration.json', dict(
        schema='asset-fit-scene-fit/v1', task=task, frames=frames, scales=dict(v1=1.), poses=dict(v1=dict(s1=P.tolist())),
        options=dict(bearing=bearing, exclude=excluded, roles=dict(s1=mode)),
        contacts=dict(s1=dict(kind='static', support='table' if mode == 'rest' else None, lean=None))))
    write(asset / 'object' / 'asset.json', dict(shared_scale=True, mesh_sha256=sha256(mesh_path)))
    scene = write(tmp_path / 'scene.json', dict(schema_version='task-scene/v1',
        coordinates=dict(world_frame='source', units='m', meters_per_unit=1., scale_status='calibrated', calibration='synthetic',
                         up_axis=[0, 0, 1]),
        objects=[dict(name='table', role='support', kind='box', position=[0, 0, -.1], quaternion_wxyz=[1, 0, 0, 0],
                      geometry=dict(half_size=[3, 3, .1]), friction=[.5, .005, .0001], provenance=dict(evidence=[], assumptions=[]))],
        goal_support='table', review=dict(status='needs_scene_review')))
    motion = tmp_path / 'motion.npz'; np.savez_compressed(motion, frame_ids=[0], scale=1.)
    return asset, scene, motion, bearing, excluded


@pytest.mark.parametrize('mode', ['rest', 'held', 'suspended', 'unknown'])
def test_the_static_export_keeps_how_the_set_is_held_and_what_bears(tmp_path, mode):
    from obj_retarget.asset_fit.static_poses import static_poses
    asset, scene, motion, bearing, excluded = static_asset(tmp_path, mode)
    out = static_poses(asset, 'v1', motion, scene, tmp_path / 'static.json')
    if mode != 'rest':
        assert out is None                                   # held, hanging or unknown: no rest to keep
        return
    poses = json.loads(Path(out).read_text())['poses']
    touching = {i for c in poses[0]['contacts'] for i in c['vertices']}
    assert touching and touching <= set(bearing) and not touching & set(excluded)


def test_a_rebuilt_asset_owes_its_shape_and_calibration_edits_and_a_shape_is_checked_at_use(tmp_path, monkeypatch):
    from obj_retarget.pipeline import compute
    base = dict(asset=str(tmp_path / 'asset_v001'), edits=[dict(kind='calibration', request='r.json'),
                                                           dict(kind='shape', record='s.json', review='v.json')])
    monkeypatch.setattr(compute, 'previous_asset', lambda run, item, folder: base)
    had, dropped = compute.inherited_edits(None, 'batch', tmp_path, str(tmp_path / 'mesh.obj'))
    assert had == [] and [d['kind'] for d in dropped] == ['calibration', 'shape'] and all(d['why'] for d in dropped)
    (tmp_path / 'asset_v001' / 'object').mkdir(parents=True)
    trimesh.creation.box().export(tmp_path / 'asset_v001' / 'object' / 'mesh_centered.obj')
    monkeypatch.setattr(compute, 'applied_base', lambda decision: None, raising=False)
    shape = dict(kind='shape', record=str(tmp_path / 'missing.json'), review=str(tmp_path / 'missing_review.json'), why='x')
    with pytest.raises(RuntimeError, match='no longer holds'):
        compute.asset_fixed(SimpleNamespace(), 'batch', tmp_path / 'p7', [shape], None)


def test_a_lean_gives_the_size_a_basis_only_when_it_touches_what_it_leans_on():
    from obj_retarget.asset_fit import correct
    on = dict(support='table', implied=1., gap=0., gap_sigma=0., penetration=0., sigma=.01)
    contacts = dict(none=dict(on, lean=None), far=dict(on, lean='wall', lean_gap=.2, lean_gap_sigma=20.),
                    leans=dict(on, lean='wall', lean_gap=.001, lean_gap_sigma=.1))
    based, refused = correct.size_basis(contacts, set(contacts), {k: 'lean' for k in contacts}, dict(correct.SETTINGS))
    assert based == ['leans'] and len(refused) == 2 and all('lean' in r for r in refused)


def test_a_static_pose_from_a_reviewed_solution_says_so(tmp_path):
    from obj_retarget.asset_fit.static_poses import static_poses
    asset, scene, motion, bearing, excluded = static_asset(tmp_path, 'rest')
    frames = json.loads((tmp_path / 'frames.json').read_text())
    (tmp_path / 'frames.json').write_text(json.dumps(dict(frames, solution=dict(path='s.json', sha256='0' * 64))))
    out = static_poses(asset, 'v1', motion, scene, tmp_path / 'static.json')
    assert json.loads(Path(out).read_text())['poses'][0]['orientation'] == 'reviewed'


def test_a_request_on_the_base_mesh_holds_on_its_shape_edit(tmp_path):
    """Regions drawn on the base mesh bear on the same vertices of a shape edit of it (same count and order) when the
    fit says that is its source; without that, another mesh is refused (Codex R15-1)."""
    from obj_retarget.object_refinement.storage import sha
    from obj_retarget.shape_patch import deform
    mesh, path = lamp(tmp_path)
    req = write(tmp_path / 'r.json', dict(schema=support_roles.SCHEMA, asset_mesh=str(path), asset_mesh_sha256=sha256(path),
                                          bearing=dict(box=[[-2, -2, -1.01], [2, 2, -.97]]),
                                          exclude=dict(box=[[.01, -2, -1.01], [2, 2, -.9]])))
    base = support_roles.load(req, mesh.vertices)
    edited = deform.apply(np.asarray(mesh.vertices), [dict(op='scale', axis=2, range=[0., .1], factors=[.7, .7, 1.],
                                                           anchor=[.5, .5, 0.], blend=0.)])[0]
    with pytest.raises(ValueError, match='another mesh'):
        support_roles.load(req, edited)
    on_edit = support_roles.load(req, edited, source=dict(mesh=str(path), sha256=sha(path)))
    assert on_edit['bearing_ids'] == base['bearing_ids'] and on_edit['exclude_ids'] == base['exclude_ids']


def test_a_request_on_an_off_center_input_mesh_holds_after_canonical_centering(tmp_path):
    """Published meshes deformed by asymmetric part edits can have a nonzero bounding-box center; asset_fit init
    re-centers them via assets.prepare while keeping vertex order, so a calibration request bound to task['frozen']['mesh']
    still resolves its bearing region cleanly without accepting unrelated meshes."""
    from obj_retarget.assets import prepare
    from obj_retarget.object_refinement.storage import sha
    mesh, _ = lamp(tmp_path)
    shifted = mesh.copy()
    shifted.apply_translation([0.0085, -0.003, 0.0])
    src_path = tmp_path / 'published_mesh_centered.obj'
    shifted.export(src_path)
    src_verts = np.asarray(trimesh.load(src_path, force='mesh', process=False).vertices)
    prepare(src_path, tmp_path / 'canonical', dict(source_to_canonical_rotation=np.eye(3).tolist()))
    canon = trimesh.load(tmp_path / 'canonical' / 'mesh_centered.obj', force='mesh', process=False)

    req_box = write(tmp_path / 'r_box.json', dict(
        schema=support_roles.SCHEMA, asset_mesh=str(src_path), asset_mesh_sha256=sha(src_path),
        bearing=dict(box=[[-2, -2, -1.01], [2, 2, -.97]]),
        exclude=dict(box=[[0.0185, -2, -1.01], [2, 2, -.9]])))
    expected = support_roles.load(req_box, src_verts)
    with pytest.raises(ValueError, match='another mesh'):
        support_roles.load(req_box, canon.vertices)
    frozen_src = dict(path=str(src_path), sha256=sha(src_path))
    loaded = support_roles.load(req_box, canon.vertices, sha(tmp_path / 'canonical' / 'mesh_centered.obj'), [frozen_src])
    assert loaded['bearing_ids'] == expected['bearing_ids'] and loaded['exclude_ids'] == expected['exclude_ids']

    req_ids = write(tmp_path / 'r_ids.json', dict(
        schema=support_roles.SCHEMA, asset_mesh=str(src_path), asset_mesh_sha256=sha(src_path),
        bearing=dict(vertices=expected['bearing_ids'])))
    loaded_ids = support_roles.load(req_ids, canon.vertices, sha(tmp_path / 'canonical' / 'mesh_centered.obj'), [frozen_src])
    assert loaded_ids['bearing_ids'] == expected['bearing_ids']

    other = trimesh.creation.box(extents=[1., 1., 1.])
    other_path = tmp_path / 'other_mesh.obj'
    other.export(other_path)
    with pytest.raises(ValueError, match='another mesh'):
        support_roles.load(req_ids, canon.vertices, source=[dict(path=str(other_path), sha256=sha(other_path))])


def test_a_wall_through_the_object_between_its_corners_is_found():
    """A thin wall through the middle of a box, every corner outside it: the surface samples and the box's own points
    find it, and the size gets no basis from that rest (Codex R15-2)."""
    from obj_retarget.asset_fit import correct
    box = trimesh.creation.box(extents=[.6, .8, 1.2])
    bottom = np.flatnonzero(np.asarray(box.vertices)[:, 2] < 0)
    P = np.eye(4); P[2, 3] = .6
    wall = plane('wall', [0, 0, .6], [.045, 2., .4])
    p = cpu_problem(box, P, [plane('table', [0, 0, -.1], [5, 5, .1]), wall], bottom, flush=True)
    row = p.support_report()[0]
    assert row['penetration'] > .03 and 'wall' in row['inside_object']
    contacts = dict(s1=dict(row, kind='static', mode='rest'))
    based, refused = correct.size_basis(contacts, {'s1'}, {'s1': 'rest'}, dict(correct.SETTINGS))
    assert based == [] and refused


def test_a_wall_the_object_only_touches_is_no_obstacle_inside_it():
    """A box flush against a wall (their faces in the same plane): numerical contact, not a box inside the object,
    and the size keeps its basis (Codex R16-1)."""
    from obj_retarget.asset_fit import correct
    box = trimesh.creation.box(extents=[.6, .8, 1.2])
    bottom = np.flatnonzero(np.asarray(box.vertices)[:, 2] < 0)
    P = np.eye(4); P[2, 3] = .6
    wall = plane('wall', [-.325, 0, .6], [.025, .6, .6])                     # its face at x = -.3, the box's too
    p = cpu_problem(box, P, [plane('table', [0, 0, -.1], [5, 5, .1]), wall], bottom, flush=True)
    row = p.support_report()[0]
    assert row['inside_object'] == [] and row['penetration'] < 1e-6
    based, _ = correct.size_basis(dict(s1=dict(row, kind='static', mode='rest')), {'s1'}, {'s1': 'rest'}, dict(correct.SETTINGS))
    assert based == ['s1']


def test_open_parts_have_no_proven_interior_and_closed_parts_keep_theirs():
    from obj_retarget.asset_fit.landmarks_support import obstacles_inside
    shell = trimesh.creation.box()
    part = trimesh.Trimesh(shell.vertices,shell.faces[:-2],process=False)
    solid = trimesh.creation.box()
    solid.apply_translation([2.,0.,0.])
    combined = trimesh.util.concatenate([part,solid])
    boxes = [plane('outside',[-.56,0.,0.],[.01,.02,.01]),
             plane('near_open',[0.,0.,0.],[.02,.02,.02]),
             plane('enclosed',[2.,0.,0.],[.02,.02,.02])]
    unknown = {}
    held = obstacles_inside(combined.vertices,combined.faces,np.eye(4),1.,boxes,unknown=unknown)
    assert held == {'enclosed': .5}
    assert unknown == {'near_open':'open_surface'}


def test_enclosure_preserves_cavities_and_split_vertex_seams():
    from obj_retarget.asset_fit.landmarks_support import obstacles_inside
    outside = trimesh.creation.box(extents=[2.,2.,2.])
    cavity = trimesh.creation.box()
    cavity.invert()
    tri = trimesh.util.concatenate([outside,cavity]).triangles
    vertices = tri.reshape(-1,3)
    faces = np.arange(len(vertices)).reshape(-1,3)
    queries = [plane('void',[0.,0.,0.],[.02,.02,.02]),
               plane('wall',[.75,0.,0.],[.02,.02,.02])]
    unknown = {}
    assert obstacles_inside(vertices,faces,np.eye(4),1.,queries,unknown=unknown) == {'wall': .25}
    assert unknown == {}


def test_a_lean_finds_the_wall_its_top_touches():
    """A tilted rod on a table whose top touches a short wall far above its base: the lean surface is the one any part
    of it reaches, not only its base (Codex R16-2)."""
    from scipy.spatial import ConvexHull
    from scipy.spatial.transform import Rotation
    from obj_retarget.asset_fit import scene_fit
    rod = trimesh.creation.box(extents=[.16, .24, 1.6])
    v = np.asarray(rod.vertices)
    base = np.flatnonzero(v[:, 2] < -.7)
    P = np.eye(4); P[:3, :3] = Rotation.from_euler('y', -12, degrees=True).as_matrix()
    P[2, 3] = -(v @ P[:3, :3].T)[:, 2].min()
    world = v @ P[:3, :3].T + P[:3, 3]
    top = world[world[:, 2] > world[:, 2].max() - .05]
    wall = dict(name='wall', role='obstacle', centre=np.array([top[:, 0].min() - .05, 0, top[:, 2].mean()]),
                half=np.array([.05, .5, .2]), R=np.eye(3))
    table = dict(name='table', role='support', centre=np.array([0, 0, -.1]), half=np.array([5, 5, .1]), R=np.eye(3))
    slot = dict(pose=P, up=np.array([0., 0., 1.]), boxes=[table, wall], unit=1.)
    length = float(np.ptp(v[:, 2]))
    assert scene_fit.rests(v, base, slot, .02 * length, .25 * length)[1] is None                # from the base: too far
    hull = ConvexHull(v).vertices
    assert scene_fit.rests(v, base, slot, .02 * length, .25 * length, leans_on=hull, leans=True) == (0, 1)


def test_a_thin_support_uses_its_top_in_bearing_and_complete_mesh_penetration():
    import torch
    cube = trimesh.creation.box(extents=[.1, .1, .1])
    region = np.flatnonzero(cube.vertices[:, 2] < 0)
    pose = np.eye(4); pose[2, 3] = .03
    p = cpu_problem(cube, pose, [plane('support', [0, 0, -.01], [1, 1, .01])], region, flush=True)
    row = p.support_report()[0]
    assert row['gap'] == pytest.approx(-.02)
    assert row['penetration'] == pytest.approx(.02)
    assert row['heights'] == pytest.approx([-.02] * 3)
    p.delta.requires_grad_(True)
    opt = torch.optim.Adam([p.delta], lr=.01)
    for _ in range(180):
        opt.zero_grad(); loss = p.contact(p.world(), [0]).sum(); loss.backward(); opt.step()
    assert p.support_report()[0]['penetration'] < 1e-5
    assert abs(p.support_report()[0]['gap']) < 1e-5


@pytest.mark.parametrize('half', [[1, 1, .01], [1, 1, 1]])
def test_top_geometry_is_finite_rotated_and_independent_of_thickness(half):
    import torch
    from scipy.spatial.transform import Rotation
    from obj_retarget.support_surface import finite_top, finite_top_torch
    R = Rotation.from_rotvec([.4, -.2, .1]).as_matrix()
    up = R[:, 2]
    b = dict(plane('support', [.2, -.1, .3], half), R=R)
    local = np.array([[0, 0, half[2]], [.3, -.2, half[2] - .2], [2., 0, half[2] - .5]])
    points = local @ R.T + b['centre']
    h, over, d = finite_top(points, b, up)
    assert over.tolist() == [True, True, False]
    assert h == pytest.approx([0., -.2, -.5])
    assert d[1] < 0 < d[2]
    t = lambda x: torch.as_tensor(x, dtype=torch.float64)
    ht, ot, dt = finite_top_torch(t(points[None, None]), t(b['centre'][None, None]),
                                t(R[None, None]), t(np.array(half)[None, None]), t(up[None, None]))
    assert ht[0, 0].numpy() == pytest.approx(h)
    assert np.array_equal(ot[0, 0].numpy(), over)
    assert dt[0, 0].numpy() == pytest.approx(d)


def test_a_finite_support_finds_face_interiors_and_keeps_legal_overhang():
    cube = trimesh.creation.box(extents=[2., 2., .2])
    bottom = np.flatnonzero(cube.vertices[:, 2] < 0)
    pose = np.eye(4); pose[2, 3] = -.1
    p = cpu_problem(cube, pose, [plane('support', [0, 0, -.01], [.5, .5, .01])], bottom)
    assert p.support_report()[0]['penetration'] >= .19
    # A low appendage outside the support's footprint must not lift the bearing base.
    base = trimesh.creation.box([.4, .4, .1]); base.apply_translation([0, 0, .05])
    appendage = trimesh.creation.box([.1, .1, .3]); appendage.apply_translation([.8, 0, -.05])
    mesh = trimesh.util.concatenate([base, appendage])
    bearing = np.flatnonzero((mesh.vertices[:, 0] < .3) & (mesh.vertices[:, 2] < .01))
    q = cpu_problem(mesh, np.eye(4), [plane('support', [0, 0, -.1], [.5, .5, .1])], bearing)
    assert q.support_report()[0]['penetration'] < 1e-8
    assert abs(q.support_report()[0]['gap']) < 1e-8


def test_each_static_failure_is_recorded_without_changing_acceptance_or_publication(tmp_path):
    from obj_retarget.asset_fit import correct, publish
    from obj_retarget.object_refinement.storage import sha
    asset, scene, motion, bearing, excluded = static_asset(tmp_path, 'rest')
    path = asset / 'fit/calibration.json'; rec = json.loads(path.read_text())
    task = json.loads(Path(rec['task']).read_text()); src = task['sources'][0]
    reg = write(tmp_path / 'registration.json', dict(source_to_task_scale=1., source_to_task_rigid=np.eye(4).tolist()))
    src['registration'] = reg; write(rec['task'], task)
    np.savez(src['observations'], c2w=np.repeat(np.eye(4)[None], 2, 0), frame_ids=[0, 1],
             K=np.repeat(np.eye(3)[None], 2, 0))
    good = np.eye(4); good[2, 3] = 1.
    bad = good.copy(); bad[2, 3] -= .1
    rec.update(scene=scene, mesh=str(asset / 'object/mesh_centered.obj'),
               sets=[dict(id=k, source='v1', kind='static', frames=[i], representative=i) for i,k in enumerate(['good','bad'])],
               poses=dict(v1=dict(good=good.tolist(),bad=bad.tolist())),
               contacts={k:dict(support='table',implied=1.,gap=0.,gap_sigma=0.,penetration=0.,sigma=.01) for k in ['good','bad']},
               set_agreement=dict(good=dict(role='fit', generated=dict(iou=.9), calibrated=dict(iou=.9)),
                                  bad=dict(role='holdout', generated=dict(iou=.9), calibrated=dict(iou=.9))),
               size=dict(disagree=[]), misfaced=[], decisions={}, plan_content={}, boards=[])
    write(path, rec)
    result = correct.fixed_acceptance(tmp_path / 'acceptance.json', path, {'good'}, {}, correct.SETTINGS)
    check = json.loads(Path(result).read_text())
    assert check['decision'] == 'accept' and check['refused'] == []
    assert len(check['checks']['static_physics']) == 2
    assert any('bad' in s for s in check['checks']['static_failures'])
    assert all(f['severity'] == 'high' and 'P9' in f['route'] for f in check['checks']['static_findings'])
    kept = [dict(id='good', source='v1', role='fit'), dict(id='bad', source='v1', role='holdout')]
    for fallback in (None, dict(reason='generated proportions retained')):
        result = correct.accept(path, kept, {}, tmp_path / 'correction.json', correct.SETTINGS, fallback=fallback)
        correction = json.loads(Path(result).read_text())
        assert correction['decision'] == ('uncorrected' if fallback else 'accept')
        assert any('bad' in s for s in correction['checks']['static_failures'])
    # A previously checked acceptance gets fresh measurements; the input remains intact.
    unchecked = write(tmp_path / 'unchecked.json', dict(schema='asset-fit-acceptance/v1', record=str(path),
                       record_sha256=sha(path),decision='accept'))
    before = sha(unchecked)
    checked, _ = publish.accepted(unchecked)
    assert checked['decision'] == 'accept' and sha(unchecked) == before
    assert any('bad' in s for s in checked['checks']['static_failures'])
    # The published review also keeps these machine measurements for downstream review.
    from obj_retarget.asset_fit.task import stamp
    mesh = asset / 'object/mesh_centered.obj'
    np.savez(asset / 'object/asset.npz', mesh_center=np.zeros(3))
    video = Path(src['video']); video.write_bytes(b'synthetic video')
    task.update(canonical_mesh=str(mesh), reference='v1', frozen=dict(mesh=stamp(mesh),
                sources=dict(v1={k: stamp(src[k]) for k in ('video', 'observations', 'registration')})))
    write(rec['task'], task)
    plan = write(tmp_path / 'plan.json', correct.FIXED)
    rec.update(reference='v1', canonical_mesh=str(mesh), canonical_sha256=sha(mesh), ops_from_generated=[], plan=plan)
    write(path, rec)
    write(unchecked, dict(schema='asset-fit-acceptance/v1', record=str(path), record_sha256=sha(path), decision='accept'))
    before = sha(unchecked)
    output = tmp_path / 'published'
    publish.publish(tmp_path, unchecked, output)
    archived = json.loads((output / 'fit/review.json').read_text())
    assert archived['decision'] == 'accept' and sha(unchecked) == before
    assert any('bad' in s for s in archived['checks']['static_failures'])
    assert all(f['severity'] == 'high' for f in archived['checks']['static_findings'])


@pytest.mark.parametrize('offset', [[0., 0., -.1], [0., 0., .1], [10., 0., 0.]])
def test_static_export_records_support_failures_and_exports_up_facing_plane(tmp_path, offset):
    from obj_retarget.asset_fit.static_poses import static_poses
    asset, scene, motion, bearing, excluded = static_asset(tmp_path, 'rest')
    out = static_poses(asset, 'v1', motion, scene, tmp_path / 'good.json')
    contact = json.loads(Path(out).read_text())['poses'][0]['contacts'][0]
    assert json.loads(Path(out).read_text())['static_failures'] == []
    assert contact['surface']['normal'] == [0, 0, 1]
    assert contact['surface']['point'][2] == pytest.approx(0.)
    path = asset / 'fit/calibration.json'; rec = json.loads(path.read_text())
    pose = np.asarray(rec['poses']['v1']['s1']); pose[:3, 3] += offset
    rec['poses']['v1']['s1'] = pose.tolist(); write(path, rec)
    path = static_poses(asset, 'v1', motion, scene, tmp_path / 'bad.json')
    exported = json.loads(Path(path).read_text())
    assert len(exported['poses']) == 1
    assert any('s1' in s for s in exported['static_failures'])
    assert exported['static_physics'][0]['problems']
    assert all(f['severity'] == 'high' and 'P9' in f['route'] for f in exported['static_findings'])


def test_missing_static_scene_is_a_recorded_measurement_failure(tmp_path):
    from obj_retarget.asset_fit import publish
    from obj_retarget.object_refinement.storage import sha
    path = write(tmp_path / 'record.json', dict(schema='asset-fit-scene-fit/v1'))
    acceptance = write(tmp_path / 'acceptance.json', dict(schema='asset-fit-acceptance/v1',
                        record=path, record_sha256=sha(path), decision='accept'))
    checked, _ = publish.accepted(acceptance)
    assert checked['decision'] == 'accept'
    assert checked['checks']['static_failures']
    assert checked['checks']['static_physics'][0]['problems'] == ['scene_not_recorded']


def test_complete_top_vertices_do_not_change_unsupported_collision_sampling():
    import torch
    box = trimesh.creation.box([.6, .6, .6])
    vertices, faces = trimesh.remesh.subdivide(box.vertices, box.faces)
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    bottom = np.flatnonzero(vertices[:, 2] < -.29)
    p = cpu_problem(mesh, np.eye(4), [plane('slab', [0, 0, -.01], [1, 1, .01])], bottom)
    p.sample_faces = torch.arange(len(faces))
    p.sample_bary = torch.full((len(faces), 3), 1 / 3, dtype=torch.float64)
    p.support.fill_(-1)
    # The existing unsupported objective samples the hull and these face centres,
    # all outside the slab. Adding complete vertices is reserved for bearing tops.
    assert p.contact(p.world(), [0]).item() == pytest.approx(0.)
    p.support.fill_(0)
    assert p.contact(p.world(), [0]).item() > 1.


def test_lean_orientations_keep_bearing_down_and_tilt_top_into_lean_surface():
    up = np.array([0., -1., 0.])
    into = np.array([-1., 0., 0.])
    normal = np.array([0., 0., 1.])
    turns = support_roles.lean_orientations(normal, up, lean_into=into)
    assert turns
    for R, tag in turns:
        assert tag.startswith('lean_')
        assert (R @ normal) @ (-up) > .5                 # bearing stays on the support side, never upside down
        assert (R @ (-normal)) @ into > 0.               # upper end tilts into the lean surface
    wall = plane('wall', [0., 0., 2.], [1., 1., .05])
    # Ray enters wall from z=0 along +z: even if noisy depth placed the point behind z=2.05, entry normal is +z.
    d = support_roles.lean_direction([0., 0., 0.], [0., 0., 1.], [0., 0., 2.2], wall)
    assert np.allclose(d / np.linalg.norm(d), [0., 0., 1.])


def test_lean_contact_rejects_base_only_wall_touch_when_top_leans_away():
    from scipy.spatial.transform import Rotation
    mesh = trimesh.creation.box(extents=[.2, .4, 2.])
    v = np.asarray(mesh.vertices)
    base = np.flatnonzero(v[:, 2] < -.9)
    wrong = np.eye(4)
    wrong[:3, :3] = Rotation.from_euler('y', -15, degrees=True).as_matrix()   # leans away (-x); base corner is at max x
    placed = v @ wrong[:3, :3].T
    wrong[2, 3] = -placed[:, 2].min()
    wall_x = (placed[base, 0] + wrong[0, 3]).max()
    boxes = [plane('table', [0, 0, -.1], [10, 10, .1]), plane('wall', [wall_x + .05, 0, 2], [.05, 5, 2])]
    p = cpu_problem(mesh, wrong, boxes, base, lean=1)
    assert float(p.contact(p.world(), [0])[0]) > 1.
    assert p.support_report()[0]['lean_gap'] > .05


def test_static_export_skips_unconfirmed_size_basis_sample_alongside_confirmed_rest(tmp_path):
    from obj_retarget.asset_fit.static_poses import fitted_rests, static_poses
    asset, scene, motion, bearing, excluded = static_asset(tmp_path, 'rest')
    frames_path = tmp_path / 'frames.json'
    write(frames_path, dict(sets=[
        dict(id='s1', source='v1', kind='static', frames=[0], representative=0),
        dict(id='s2', source='v1', kind='static', frames=[0], representative=0),
    ]))
    cal_path = asset / 'fit' / 'calibration.json'
    rec = json.loads(cal_path.read_text())
    flipped = np.eye(4); flipped[:3, :3] = np.diag([1., -1., -1.]); flipped[2, 3] = 1.
    rec['poses']['v1']['s2'] = flipped.tolist()
    rec['options']['roles']['s2'] = 'rest'
    rec['contacts']['s2'] = dict(kind='static', support='table', lean=None)
    rec['size_basis'] = dict(samples=[
        dict(set='s1', source='v1', ends_on_support=True, image_confirms=True, basis=True),
        dict(set='s2', source='v1', ends_on_support=True, image_confirms=False, basis=False),
    ])
    write(cal_path, rec)
    _, samples, skipped = fitted_rests(asset, 'v1')
    assert [s['id'] for s in samples] == ['s1']
    assert [s['set'] for s in skipped] == ['s2'] and skipped[0]['kind'] == 'unconfirmed'
    out = static_poses(asset, 'v1', motion, scene, tmp_path / 'static.json')
    exported = json.loads(Path(out).read_text())
    assert [p['sample'] for p in exported['poses']] == ['s1']


def test_fixed_acceptance_publishes_explicit_suspended_or_held_request_uncorrected(tmp_path):
    from obj_retarget.asset_fit import correct, publish
    settings = dict(correct.SETTINGS)
    contacts = dict(
        s1=dict(support=None, implied=None, penetration=0.0, sigma=0.02, kind='static', lean=None, mode='suspended'),
        s2=dict(support=None, implied=None, penetration=0.0, sigma=0.02, kind='static', lean=None, mode='held'),
    )
    size_basis = dict(
        schema='asset-size-basis/v1', verdict='unverified', source='depth', fitted=False,
        depth_size=0.33, size=0.33, change=1.0, basis=[], unconfirmed=[], samples=[], refused=[],
        per_video={}, disagree=[], no_consensus=False, reason='no fitted frame touches a known surface',
    )
    record = write(tmp_path / 'calibration.json', dict(
        contacts=contacts, set_agreement={}, boards=[], scales={'v1': 0.36}, size_basis=size_basis,
    ))
    req_path = str(tmp_path / 'req.json')
    roles = dict(s1='suspended', s2='held')
    # Explicit reviewed request declaring every fitted still set suspended/held -> uncorrected (honestly unverified size)
    acc = correct.fixed_acceptance(tmp_path / 'acc_susp.json', record, {'s1', 's2'}, roles, settings, request=req_path)
    review, _ = publish.accepted(acc)
    assert review['decision'] == 'uncorrected'
    assert review['size'] == 'unverified'
    assert review['size_basis']['verdict'] == 'unverified'
    assert review['size_basis']['source'] == 'depth'
    # Without an explicit request, still refused as unverified
    no_req = correct.fixed_acceptance(tmp_path / 'acc_noreq.json', record, {'s1', 's2'}, roles, settings)
    with pytest.raises(ValueError, match='refused'):
        publish.accepted(no_req)
    # Mixed with a rest set -> still refused as unverified
    mixed = correct.fixed_acceptance(tmp_path / 'acc_mixed.json', record, {'s1', 's2'}, dict(s1='suspended', s2='rest'),
                                     settings, request=req_path)
    with pytest.raises(ValueError, match='refused'):
        publish.accepted(mixed)


def test_support_roles_allows_omitting_bearing_only_when_all_rests_are_suspended_or_held(tmp_path):
    mesh = trimesh.creation.box(extents=[0.5, 0.05, 1.2])
    ok_req = write(tmp_path / 'suspended_no_bearing.json', dict(
        schema=support_roles.SCHEMA,
        rests=[dict(video='v1', frames=[0, 50], mode='suspended'), dict(video='v2', frames=[0, 40], mode='held')],
    ))
    loaded = support_roles.load(ok_req, mesh.vertices)
    assert loaded['bearing_ids'] == []
    bad_req = write(tmp_path / 'rest_no_bearing.json', dict(
        schema=support_roles.SCHEMA,
        rests=[dict(video='v1', frames=[0, 50], mode='rest')],
    ))
    with pytest.raises(ValueError, match='region'):
        support_roles.load(bad_req, mesh.vertices)
