"""shape_patch: part edits keep topology; the rod width fit reads synthetic shaded rods."""
import cv2
import numpy as np
import trimesh
from scipy.ndimage import gaussian_filter1d

from obj_retarget.shape_patch import deform, rods


def rod_on_block():
    """Elliptic rod (z 0.2-1.0) standing on a wide block (z 0-0.1)."""
    rod = trimesh.creation.cylinder(radius=.01, height=.8, sections=48)
    rod = trimesh.Trimesh(*trimesh.remesh.subdivide_to_size(rod.vertices, rod.faces, max_edge=.02))
    rod.vertices[:, 1] *= 1.3
    rod.apply_translation([0, 0, .6])
    block = trimesh.creation.box([.3, .05, .1])
    block.apply_translation([0, 0, .05])
    return trimesh.util.concatenate([rod, block])


def test_radial_rounds_the_rod_and_leaves_the_block():
    mesh = rod_on_block()
    v, (report,) = deform.apply(mesh.vertices, [dict(op='radial', axis=2, range=[.3, .95], diameter_ratio=.02,
                                                       round=True, blend=0.)])
    mid = v[(v[:, 2] > .5) & (v[:, 2] < .7)]
    assert np.allclose(np.ptp(mid[:, :2], 0), .02, atol=1e-6)
    block = mesh.vertices[:, 2] <= .1
    assert np.array_equal(v[block], mesh.vertices[block])
    assert report['moved'] > 0 and v.shape == mesh.vertices.shape


def test_scale_keeps_the_floor_contact():
    mesh = rod_on_block()
    v, _ = deform.apply(mesh.vertices, [dict(op='scale', axis=2, range=[0., .1], factor=.88, blend=0.)])
    block = mesh.vertices[:, 2] <= .1 + 1e-9
    assert np.isclose(v[block][:, 2].min(), mesh.vertices[:, 2].min())
    assert np.isclose(np.ptp(v[block][:, 0]), .88 * .3)


def test_save_like_rewrites_only_vertices(tmp_path):
    mesh = rod_on_block()
    source = tmp_path / 'a.obj'
    mesh.export(source)
    target = deform.save_like(source, tmp_path / 'b.obj', mesh.vertices * 2)
    back = trimesh.load(target, force='mesh', process=False)
    assert np.array_equal(back.faces, trimesh.load(source, force='mesh', process=False).faces)
    assert np.allclose(back.vertices, mesh.vertices * 2)


def test_rod_width_on_shaded_compressed_stripes():
    rng, found = np.random.default_rng(0), []
    for _ in range(30):
        n = np.array([np.cos(a := rng.uniform(0, np.pi)), np.sin(a)])
        c = np.array([32., 32.]) + rng.uniform(-.5, .5, 2)
        yy, xx = np.mgrid[0:512, 0:512] / 8 + 1 / 16
        d = (xx - c[0]) * n[0] + (yy - c[1]) * n[1]
        img = np.where((d < 0)[..., None], [215., 220, 225], [40., 70, 120])
        x = np.clip(d / 2.5, -1, 1)
        shade = .55 + .45 * np.clip(np.cos(np.arcsin(x) - .4), 0, 1)
        img[np.abs(d) <= 2.5] = np.array([110., 205, 170]) * shade[np.abs(d) <= 2.5][:, None]
        img = cv2.GaussianBlur(cv2.resize(img, (64, 64), interpolation=cv2.INTER_AREA), (0, 0), .7)
        img = cv2.imdecode(cv2.imencode('.jpg', img.clip(0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 60])[1], 1)
        pts = (c[None] + rods.OFFSETS[:, None] * n[None]).astype(np.float32)
        fit = rods.fit_width(cv2.remap(img.astype(np.float32), pts[:, :1], pts[:, 1:], cv2.INTER_LINEAR)[:, 0])
        if rods.accepted(fit):
            found.append(fit['width'])
    assert len(found) >= 20
    assert 4.3 <= np.median(found) <= 5.3  # true width 5 px


def test_rod_width_refuses_the_background_strip_next_to_a_door_frame():
    """A dark rod with a wall strip and a door edge beside it, the projected axis 2.5 px off (pose
    error): the free profile spans rod + strip and doubles the width. Its 'shaded half' is the wall,
    so it looks like the background on the far side and is refused; without the door it is kept."""
    fine = np.arange(-14, 14, .05)

    def profile_at(door):
        c = np.tile([222., 220, 214], (len(fine), 1))
        c[np.abs(fine + 2.5) <= 2.5] = [25., 25, 28]  # 5 px rod centred 2.5 px left of the axis
        if door:
            c[fine > 5] = [190., 150, 110]  # door edge 5 px right of the rod
        c = gaussian_filter1d(c, .9 / .05, axis=0)
        return np.stack([np.interp(rods.OFFSETS, fine, c[:, k]) for k in range(3)], 1)

    doubled = rods.fit_width(profile_at(True))
    limits = rods.LIMITS
    assert doubled['width'] > 9 and abs(doubled['centre']) <= limits['centre_px']
    assert doubled['contrast'] >= limits['min_contrast'] and doubled['rms'] <= limits['max_rms'] * doubled['contrast']
    assert not rods.accepted(doubled)
    plain = rods.fit_width(profile_at(False))
    assert rods.accepted(plain) and 4.5 <= plain['width'] <= 5.5


def test_stretch_moves_the_far_part_rigidly():
    mesh = rod_on_block()
    v, _ = deform.apply(mesh.vertices, [dict(op='stretch', axis=2, range=[.2, 1.], factor=1.1, anchor='lo')])
    block = mesh.vertices[:, 2] <= .1 + 1e-9
    assert np.array_equal(v[block], mesh.vertices[block])
    assert np.isclose(v[:, 2].max(), 1. + .1 * .8)
    assert np.allclose(np.ptp(v[mesh.vertices[:, 2] > .99][:, :2], 0), np.ptp(mesh.vertices[mesh.vertices[:, 2] > .99][:, :2], 0))


def test_per_axis_scale_factors():
    mesh = rod_on_block()
    v, (report,) = deform.apply(mesh.vertices, [dict(op='scale', axis=2, range=[0., .1], factors=[.9, 1., 1.],
                                                       anchor=[.5, .5, 0.], blend=0.)])
    block = mesh.vertices[:, 2] <= .1 + 1e-9
    assert np.isclose(np.ptp(v[block][:, 0]), .9 * .3) and np.isclose(np.ptp(v[block][:, 1]), .05)
    assert report['factors'] == [.9, 1., 1.]


def test_gate_names_outliers_and_refuses_disagreement():
    from obj_retarget.shape_patch.plan import gate, GATES
    rows = lambda *vals: {f'{i}.mp4': dict(samples=100, value=v) for i, v in enumerate(vals, 1)}
    value, reason, verdict = gate(rows(.88, .91, .88, .87, .9, .89), 1., GATES)
    assert np.isclose(value, .885) and 'consistent' in reason and verdict == 'change'
    value, reason, _ = gate(rows(.0251, .0247, .0281, .0245, .025, .0249), .0244, GATES, allow_shape=True)
    assert value is not None and '3.mp4' in reason
    value, reason, verdict = gate(rows(.7, .9, 1.1), 1., GATES)
    assert value is None and 'disagree' in reason and verdict == 'disagree'
    value, reason, verdict = gate(rows(.99, 1.01), 1., GATES)
    assert value is None and 'min_change' in reason and verdict == 'below_min_change'
    value, reason, verdict = gate(rows(.6, .61, .6), 1., GATES)
    assert value is None and 'outside bounds' in reason and verdict == 'outside_bounds'


def test_rebind_points_paths_and_hashes_at_the_new_mesh(tmp_path):
    import json
    from obj_retarget.object_refinement.storage import sha
    from obj_retarget.shape_patch.publish import rebind
    old, new = tmp_path / 'old.obj', tmp_path / 'new.obj'
    rod_on_block().export(old)
    deform.save_like(old, new, rod_on_block().vertices * 1.01)
    (tmp_path / 'faces.npy').write_bytes(b'x')
    src = tmp_path / 'a' / 'm.json'
    src.parent.mkdir()
    (src.parent / 'faces.npy').write_bytes(b'x')
    src.write_text(json.dumps(dict(mesh=str(old), mesh_sha256=sha(old), nested=dict(asset=dict(mesh=str(old))),
                                   face_ids='faces.npy', other='keep me')))
    changed = rebind(src, tmp_path / 'b' / 'm.json', old, new)
    out = json.loads((tmp_path / 'b' / 'm.json').read_text())
    assert out['mesh'] == str(new.resolve()) and out['nested']['asset']['mesh'] == str(new.resolve())
    assert out['mesh_sha256'] == sha(new) and out['other'] == 'keep me'
    assert out['face_ids'] == str((src.parent / 'faces.npy').resolve())
    assert sorted(changed) == ['.mesh', '.mesh_sha256', '.nested.asset.mesh']


def test_profile_table_finds_the_block():
    from obj_retarget.shape_patch.profile import table
    rows = table(rod_on_block().vertices, 2)
    wide = [r['t'] for r in rows if r['extent_0'] > .2]
    assert wide and max(wide) <= .1


def test_radial_without_round_keeps_the_aspect():
    mesh = rod_on_block()
    v, _ = deform.apply(mesh.vertices, [dict(op='radial', axis=2, range=[.3, .95], diameter_ratio=.02,
                                               round=False, blend=0.)])
    mid = v[(v[:, 2] > .5) & (v[:, 2] < .7)]
    w = np.ptp(mid[:, :2], 0)
    assert np.isclose(w[1] / w[0], 1.3, atol=1e-3) and np.isclose(w.mean(), .02, atol=1e-6)


def test_gate_needs_enough_sources():
    from obj_retarget.shape_patch.plan import gate, GATES
    one = {'1.mp4': dict(samples=100, value=.8), '2.mp4': dict(samples=5, value=.8), '3.mp4': dict(samples=5, value=.8)}
    value, reason, verdict = gate(one, 1., GATES)
    assert value is None and 'need 3' in reason and verdict == 'insufficient'


def test_radial_target_holds_where_it_was_measured():
    """A tapered part: with `reference`, the measured span gets the target section."""
    cone = trimesh.creation.cone(radius=.03, height=.5, sections=48)
    cone = trimesh.Trimesh(*trimesh.remesh.subdivide_to_size(cone.vertices, cone.faces, max_edge=.01))
    block = trimesh.creation.box([.2, .2, .1])
    block.apply_translation([0, 0, -.05])
    mesh = trimesh.util.concatenate([block, cone])
    span = [.4, .5]
    v, _ = deform.apply(mesh.vertices, [dict(op='radial', axis=2, range=[.2, .9], section_ratios=[.03, .03],
                                             reference=span, blend=0.)])
    assert np.allclose(rods.Rod(v, 2, span).section_ratios(np.mean(span)), [.03, .03], rtol=.08)
