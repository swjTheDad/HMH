"""asset_fit joint: part sizes as a differentiable map, and sizes recovered together with poses."""
import numpy as np
import pytest
import torch
import trimesh

from obj_retarget.asset_fit.shape import PartShape

PLAN = dict(axis=2, parts=[dict(name='block', range=[0., .12]), dict(name='rod', range=[.2, 1.])],
            omitted_parts=[dict(name='neck', range=[.12, .2])])


def rod_on_block():
    """Rod (z .2-1) on a neck (z .12-.2) on a wide block (z 0-.12)."""
    rod = trimesh.creation.cylinder(radius=.02, height=.8, sections=24)
    rod = trimesh.Trimesh(*trimesh.remesh.subdivide_to_size(rod.vertices, rod.faces, max_edge=.05))
    rod.apply_translation([0, 0, .6])
    neck = trimesh.creation.box([.05, .05, .08])
    neck.apply_translation([0, 0, .16])
    block = trimesh.creation.box([.3, .1, .12])
    block.apply_translation([0, 0, .06])
    mesh = trimesh.util.concatenate([rod, neck, block])
    return trimesh.Trimesh(*trimesh.remesh.subdivide_to_size(mesh.vertices, mesh.faces, max_edge=.05), process=False)


def test_part_sizes_keep_the_rest_and_move_geometry_beyond_a_part_rigidly():
    mesh = rod_on_block()
    shape = PartShape(mesh.vertices, PLAN)
    theta = np.zeros((3, 3))
    assert np.allclose(shape.numpy(theta), mesh.vertices)
    block, neck, rod = (shape.names.index(n) for n in ('block', 'neck', 'rod'))
    theta[block] = np.log([1.2, 1., 1.5])                 # wider and taller block
    v = shape.numpy(theta)
    low = mesh.vertices[:, 2] < .1                          # block, away from the blend
    assert np.isclose(np.ptp(v[low, 0]), 1.2 * np.ptp(mesh.vertices[low, 0]), rtol=1e-6)
    assert np.allclose(v[low, 1], mesh.vertices[low, 1])
    top = mesh.vertices[:, 2] > .3                          # the rod: same shape, lifted by the block's growth
    assert np.allclose(v[top, :2], mesh.vertices[top, :2])
    assert np.allclose(v[top, 2] - mesh.vertices[top, 2], .5 * .12 * np.ptp(mesh.vertices[:, 2]) / 1.)
    assert np.allclose(shape.ranges(theta)['rod'], [(.2 + .06) / 1.06, 1.])
    theta[:] = 0
    theta[rod, :2] = np.log(1.25)                           # thicker rod about its own centre line
    v = shape.numpy(theta)
    assert np.isclose(np.ptp(v[top, 0]), 1.25 * np.ptp(mesh.vertices[top, 0]), rtol=1e-6)
    assert np.allclose(v[low], mesh.vertices[low])


@pytest.mark.skipif(not torch.cuda.is_available(), reason='the joint fit rasterizes on the GPU')
def test_joint_fit_recovers_a_part_size_that_poses_alone_cannot_explain():
    pytest.importorskip('nvdiffrast')
    from obj_retarget.asset_fit.joint import Problem, Video, merged
    mesh = rod_on_block()
    n, size = 10, (320, 240)
    K = np.array([[300., 0, 160], [0, 300., 120], [0, 0, 1]])
    poses = np.tile(np.eye(4), (n, 1, 1))
    for f in range(n):   # turning and leaning in front of the camera, 2 units away
        R = trimesh.transformations.euler_matrix(np.radians(-80 + 4 * f), np.radians(10 * f), np.radians(25 + 6 * f))
        poses[f, :3, :3], poses[f, :3, 3] = R[:3, :3], [0, .1, 2.]

    class Priors:
        relations, boxes, sampled, tolerance, spec = [], [], np.arange(8), .001, {}

    class Clip(Video):   # a video without files: a fixed camera, no environment, no person
        def __init__(self, masks=None, depth=None):
            self.vertices, self.faces, self.scale, self.poses_world = mesh.vertices, np.asarray(mesh.faces), 1., poses
            self.K, self.c2w, self.frame_ids = np.tile(K, (n, 1, 1)), np.tile(np.eye(4), (n, 1, 1)), np.arange(n)
            self.n, self.size, self.static, self.priors = n, size, [], Priors()
            self.people = np.zeros((n, size[1], size[0]), bool)
            self.masks = np.zeros(self.people.shape, bool) if masks is None else masks
            self.depth = np.ones(self.people.shape, np.float32) if depth is None else depth
            self.conf = np.full(self.people.shape, 5., np.float32)

    # The block is 25 % wider than in the mesh. Exact depth makes the overall size observable
    # (no contacts here), so the proportions and the size must both come back.
    options = merged(dict(depth='absolute', depth_units=1., iterations=900, settle=100, surface_points=4000,
                          cover_points=300, weights=dict(smooth=0.)))
    truth = Problem(Clip(), PLAN, options)
    wider = np.zeros((3, 3)); wider[truth.shape.names.index('block')] = np.log([1.25, 1., 1.])
    masks, depth = truth.render(dict(poses_world=poses, theta=wider, scale=1.), list(range(n)), size)
    fit = Problem(Clip(masks, np.where(masks, depth, 0).astype(np.float32)), PLAN, options)
    before = np.median([r['iou'] for r in fit.measure()])
    fit.solve()
    state = fit.state()
    found = {k: v['factors'] for k, v in fit.shape.report(state['theta']).items()}
    assert abs(found['block']['x'] - 1.25) < .03
    assert all(abs(x - 1) < .02 for name in ('rod', 'neck') for x in found[name].values())
    assert np.median([r['iou'] for r in fit.measure()]) > max(before, .97)


def asset_with_evidence(tmp_path, monkeypatch, factors):
    """A minimal asset version and one joint record per (kind, factor)."""
    import json
    from obj_retarget.asset_fit import rescale
    from obj_retarget.object_refinement.storage import sha
    asset = tmp_path / 'asset'
    (asset / 'object').mkdir(parents=True); (asset / 'fit').mkdir()
    mesh = asset / 'object' / 'mesh_centered.obj'
    mesh.write_text('v 0 0 0\n')
    (tmp_path / 'task.json').write_text(json.dumps(dict(sources=[dict(id='v01', video='/videos/1.mp4')])))
    (asset / 'fit' / 'calibration.json').write_text(json.dumps(dict(task=str(tmp_path / 'task.json'))))
    (asset / 'object' / 'asset.json').write_text(json.dumps(dict(
        mesh_sha256=sha(mesh), source_scale=dict(v01=.2), reference='v01', reference_scale=.2,
        colors=dict(materials=str(asset / 'object' / 'materials.json')))))
    monkeypatch.setattr(rescale, 'session_inputs', lambda definition: dict(video='/videos/1.mp4'))
    records = []
    for k, (kind, factor) in enumerate(factors):
        weights = dict(depth=0. if kind == 'contacts' else .5, environment=0. if kind == 'depth' else 1.)
        path = tmp_path / f'joint_{k}.json'
        path.write_text(json.dumps(dict(schema='asset-fit-joint/v1', options=dict(free_shape=False, weights=weights),
                                        mesh_before=dict(sha256=sha(mesh)), definition='d.json',
                                        scale=dict(before=.2, factor=factor))))
        records.append(str(path))
    return asset, records


def write_decision(tmp_path, records, factor):
    import json
    path = tmp_path / 'decisions.json'
    path.write_text(json.dumps(dict(sources=dict(v01=dict(factor=factor, evidence=records)),
                                    reviewer='test', actually_viewed=True)))
    return path


def test_rescale_needs_two_independent_fits_that_agree(tmp_path, monkeypatch):
    import json
    from obj_retarget.asset_fit.rescale import rescale
    asset, records = asset_with_evidence(tmp_path, monkeypatch, [('contacts', .94), ('depth', .95)])
    out = rescale(asset, write_decision(tmp_path, records, .945), tmp_path / 'asset_v2')
    # an asset with one size in a shared scene is not rescaled per video: the same object would have two sizes
    shared = tmp_path / 'shared_asset'
    import shutil
    shutil.copytree(asset, shared)
    info = json.loads((shared / 'object' / 'asset.json').read_text())
    (shared / 'object' / 'asset.json').write_text(json.dumps(dict(info, shared_scale=True)))
    with pytest.raises(ValueError, match='one size in the shared scene'):
        rescale(shared, write_decision(tmp_path, records, .945), tmp_path / 'shared_v2')
    info = json.loads((tmp_path / 'asset_v2' / 'object' / 'asset.json').read_text())
    assert np.isclose(info['source_scale']['v01'], .2 * .945) and np.isclose(info['reference_scale'], .2 * .945)
    assert info['colors']['materials'].startswith(str((tmp_path / 'asset_v2').resolve()))   # paths into the copy
    assert out['changes'][0]['source'] == 'v01' and info['rescaled']['changes'][0]['evidence'][1]['kind'] == 'depth'
    with pytest.raises(ValueError, match='mean'):
        rescale(asset, write_decision(tmp_path, records, .97), tmp_path / 'asset_v3')
    asset, records = asset_with_evidence(tmp_path / 'b', monkeypatch, [('contacts', .94), ('contacts', .95)])
    with pytest.raises(ValueError, match='independent'):
        rescale(asset, write_decision(tmp_path / 'b', records, .945), tmp_path / 'b' / 'asset_v2')
    asset, records = asset_with_evidence(tmp_path / 'c', monkeypatch, [('contacts', .90), ('depth', .97)])
    with pytest.raises(ValueError, match='disagree'):
        rescale(asset, write_decision(tmp_path / 'c', records, .935), tmp_path / 'c' / 'asset_v2')


def test_share_sets_one_physical_size_matched_by_video_hash(tmp_path):
    import json
    from obj_retarget.asset_fit.share import share
    from obj_retarget.object_refinement.storage import sha
    asset = tmp_path / 'asset'
    (asset / 'object').mkdir(parents=True); (asset / 'fit').mkdir()
    mesh = asset / 'object' / 'mesh_centered.obj'; mesh.write_text('v 0 0 0\n')
    videos = []
    for k in (1, 2):
        v = tmp_path / f'{k}.mp4'; v.write_bytes(bytes([k]) * 64); videos.append(v)
    (tmp_path / 'task.json').write_text(json.dumps(dict(sources=[dict(id=f'v0{k}', video=str(v)) for k, v in zip((1, 2), videos)])))
    (asset / 'fit' / 'calibration.json').write_text(json.dumps(dict(task=str(tmp_path / 'task.json'))))
    (asset / 'object' / 'asset.json').write_text(json.dumps(dict(
        mesh_sha256=sha(mesh), source_scale=dict(v01=.21, v02=.19), reference='v01', reference_scale=.21,
        shared_scale=False, colors=dict(materials=str(asset / 'object' / 'materials.json')))))

    def export(status, mesh_sha=sha(mesh), order=(1, 0)):   # video ids differ from asset ids; matched by hash
        rows = [dict(video=f'episode_{k}', source_to_shared_scale=a, registration=dict(video_sha256=sha(videos[k])))
                for k, a in zip(order, (1.05, 1.0))]
        path = tmp_path / f'shared_{status}.json'
        path.write_text(json.dumps(dict(schema='shared-object-scale/v1', status=status, mesh=dict(sha256=mesh_sha),
                                        shared_scale=.2, units='shared units', videos=rows, unresolved=[])))
        return path

    out = share(asset, export('sampled_visual_acceptance'), tmp_path / 'asset_v2')
    info = json.loads((tmp_path / 'asset_v2' / 'object' / 'asset.json').read_text())
    # videos[1] (v02) has a=1.05 and videos[0] (v01) a=1.0: each scale is S / its own a
    assert np.isclose(info['source_scale']['v02'], .2 / 1.05) and np.isclose(info['source_scale']['v01'], .2)
    assert info['shared_scale'] is True and np.isclose(info['reference_scale'], .2) and info['shared']['size'] == .2
    assert info['colors']['materials'].startswith(str((tmp_path / 'asset_v2').resolve()))
    assert {c['source']: round(c['factor'], 4) for c in out['changes']} == {'v01': round(.2 / .21, 4), 'v02': round(.2 / 1.05 / .19, 4)}
    with pytest.raises(ValueError, match='draft'):
        share(asset, export('draft'), tmp_path / 'asset_v3')
    assert share(asset, export('draft'), tmp_path / 'asset_v3', draft=True)['status'] == 'draft'
    with pytest.raises(ValueError, match='another mesh'):
        share(asset, export('sampled_visual_acceptance', mesh_sha='0' * 64), tmp_path / 'asset_v4')
    with pytest.raises(ValueError, match='immutable'):
        share(asset, export('sampled_visual_acceptance'), tmp_path / 'asset_v2')
