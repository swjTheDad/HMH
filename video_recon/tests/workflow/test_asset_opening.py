"""asset_fit opening: an opening the source shows, carved into the same rigid mesh, with parts of its own and checks."""
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from obj_retarget.object_refinement.storage import sha

pytest.importorskip('open3d')
needs_blender = pytest.mark.skipif(shutil.which('blender') is None, reason='needs Blender (exact boolean)')


METRE = 3.5      # mesh units per metre of the person: the box is 0.57 m long


def make_asset(root, extents=(1.4, 1.0, 2.0), scale=.055, mesh=None, scales=None, metres=None):
    """A published-looking asset: a closed box (or `mesh`) with two parts (x below / above 0) and its colours. Every
    video knows its person's scale (scene units per metre): METRE mesh units per metre, or `metres` {video: ...}."""
    import trimesh
    from obj_retarget.asset_fit import opening as O
    obj = root / 'asset_v001' / 'object'
    obj.mkdir(parents=True)
    (mesh or trimesh.creation.box(extents=extents).subdivide().subdivide().subdivide()).export(obj / 'mesh_centered.obj')
    a = trimesh.load(obj / 'mesh_centered.obj', force='mesh', process=False)
    V, F = np.asarray(a.vertices), np.asarray(a.faces)
    ids = (V[F].mean(1)[:, 0] > 0).astype(np.int16)
    np.savez_compressed(obj / 'asset.npz', vertices=V, faces=F, mesh_center=np.zeros(3))
    np.save(obj / 'face_ids.npy', ids)
    np.save(obj / 'face_colors.npy', np.where(ids[:, None] == 1, 210, 120).astype(np.uint8).repeat(3, 1))
    (obj / 'materials.json').write_text(json.dumps(dict(
        schema='object-diagnostic-materials/v1', mesh_sha256=sha(obj / 'mesh_centered.obj'), face_ids='face_ids.npy',
        face_colors='face_colors.npy', palette=[[.2, .2, .2], [.6, .6, .6]], labels=['left half', 'right half'])))
    scales = scales or {'v1': scale}
    (obj / 'asset.json').write_text(json.dumps(dict(
        mesh_sha256=sha(obj / 'mesh_centered.obj'), source_scale=scales,
        person_scale={v: k * (metres or {}).get(v, METRE) for v, k in scales.items()})))
    evidence = root / 'source.jpg'
    evidence.write_bytes(b'jpg')
    return root / 'asset_v001', O, evidence


def end_face(asset, O, root):
    faces = O.faces_board(asset, root / 'faces')['faces']
    info = json.loads((root / 'faces' / 'faces.json').read_text())['faces']
    return next(name for name in faces if abs(info[name]['normal'][2]) > .9), info


def request(asset, source, on, **change):
    r = dict(schema='asset-opening-request/v1', asset_mesh_sha256=sha(asset / 'object' / 'mesh_centered.obj'),
             name='hand hole 1', face=on, centre=[.5, .75], size=[.4, .12], corner=.6, depth=.04,
             behind=dict(grow=[.25, .8], depth=.12), metre=3.5,
             evidence=dict(frames=[str(source)], why='a dark slot with the background through it', contact='fingers hook it'))
    r.update(change)
    return {k: v for k, v in r.items() if v is not None}


def write(path, value):
    path.write_text(json.dumps(value))
    return path


def test_faces_are_seen_from_outside_with_u_right_and_v_up(tmp_path):
    asset, O, _ = make_asset(tmp_path)
    face, info = end_face(asset, O, tmp_path)
    n, u, v = (np.asarray(info[face][k]) for k in ('normal', 'u', 'v'))
    assert np.allclose(v, np.cross(n, u), atol=1e-3)
    assert abs(u[0]) > .99               # the end face is 1.4 x 1.0: u along its longer side, x
    assert (tmp_path / 'faces' / 'faces.jpg').is_file()


@needs_blender
def test_an_entrance_with_a_space_behind_leaves_a_lip_and_new_parts(tmp_path):
    import trimesh
    asset, O, evidence = make_asset(tmp_path)
    face, _ = end_face(asset, O, tmp_path)
    result = O.opening(asset, write(tmp_path / 'r.json', request(asset, evidence, face)), tmp_path / 'asset_v002')
    assert all(result['checks'].values())
    assert result['parts'] == {'hand hole 1 wall': 'P3', 'hand hole 1 lip': 'P4', 'hand hole 1 inside': 'P5'}
    record = json.loads(open(result['record']).read())
    cells = record['checks']['grid']['videos']['v1']['probe_distance_cells']
    assert cells['space'] > 0 > cells['lip +v'] and record['checks']['on_face']['changed_off_the_face'] == 0
    obj = tmp_path / 'asset_v002' / 'object'
    mesh = trimesh.load(obj / 'mesh_centered.obj', force='mesh', process=False)
    ids, colours = np.load(obj / 'face_ids.npy'), np.load(obj / 'face_colors.npy')
    assert len(ids) == len(colours) == len(mesh.faces) and mesh.is_volume
    # faces away from the cut keep their parts: the old parts by side of x
    old = trimesh.load(asset / 'object' / 'mesh_centered.obj', force='mesh', process=False)
    far = np.asarray(mesh.triangles_center)[:, 2] > 0          # the other end of the box
    assert np.array_equal(ids[far], (np.asarray(mesh.triangles_center)[far, 0] > 0).astype(int))
    assert len(mesh.faces) > len(old.faces)
    materials = json.loads((obj / 'materials.json').read_text())
    assert materials['labels'][2:] == ['hand hole 1 wall', 'hand hole 1 lip', 'hand hole 1 inside']
    assert len(materials['palette']) == 5 and materials['mesh_sha256'] == sha(obj / 'mesh_centered.obj')
    info = json.loads((obj / 'asset.json').read_text())
    assert info['edits'][-1]['kind'] == 'opening' and info['mesh_sha256'] == sha(obj / 'mesh_centered.obj')
    assert record['status'].startswith('candidate')
    assert (tmp_path / 'asset_v002' / 'opening' / 'hand_hole_1' / 'review.template.json').is_file()


@needs_blender
def test_a_pocket_without_a_space_has_a_bottom(tmp_path):
    asset, O, evidence = make_asset(tmp_path)
    face, _ = end_face(asset, O, tmp_path)
    result = O.opening(asset, write(tmp_path / 'r.json', request(asset, evidence, face, behind=None, depth=.05)),
                       tmp_path / 'asset_v002')
    assert set(result['parts']) == {'hand hole 1 wall', 'hand hole 1 bottom'} and all(result['checks'].values())


@needs_blender
def test_a_lip_too_thin_for_the_body_grid_is_refused(tmp_path):
    asset, O, evidence = make_asset(tmp_path)
    face, _ = end_face(asset, O, tmp_path)
    # the lip is 0.006 of the 2.0 thickness: 3.4 mm of the person, under two cells of humanfit's 2.5 mm body grid
    with pytest.raises(ValueError, match="grid") as caught:
        O.opening(asset, write(tmp_path / 'r.json', request(asset, evidence, face, depth=.006)), tmp_path / 'asset_v002')
    assert not (tmp_path / 'asset_v002').exists()
    refused = json.loads(Path(str(caught.value).split('record: ')[1].rstrip(')')).read_text())['checks']['grid']
    assert refused['grid_step_mm'] == 2.5 and 1.5 < refused['videos']['v1']['grid_step_mm_needed'] < 2.5
    assert refused['videos']['v1']['lip_mm'] == pytest.approx(.006 * 2. / METRE * 1000)
    # a finer body grid resolves the same lip, and the asset says which step its openings need: the handoff carries it
    result = O.opening(asset, tmp_path / 'r.json', tmp_path / 'asset_v002', dict(grid_step_mm=1.5))
    assert result['checks']['grid']
    assert json.loads((tmp_path / 'asset_v002/object/asset.json').read_text())['body_grid_step_mm'] == 1.5


@needs_blender
def test_requests_that_do_not_describe_an_opening_on_this_mesh_are_refused(tmp_path):
    asset, O, evidence = make_asset(tmp_path)
    face, _ = end_face(asset, O, tmp_path)
    cases = [(dict(asset_mesh_sha256='0' * 64), 'neither this asset version'),
             (dict(centre=[.95, .5]), 'leaves face'),
             (dict(depth=.6, behind=dict(grow=[0, 0], depth=.4)), 'through the object'),
             (dict(evidence=dict(frames=[], why='')), 'evidence'),
             (dict(face='F99'), 'faces F1')]
    for k, (change, message) in enumerate(cases):
        with pytest.raises(ValueError, match=message):
            O.opening(asset, write(tmp_path / f'r{k}.json', request(asset, evidence, face, **change)), tmp_path / f'out{k}')
    O.opening(asset, write(tmp_path / 'ok.json', request(asset, evidence, face)), tmp_path / 'asset_v002')
    again = request(tmp_path / 'asset_v002', evidence, face)
    with pytest.raises(ValueError, match='already has an opening'):
        O.opening(tmp_path / 'asset_v002', write(tmp_path / 'again.json', again), tmp_path / 'asset_v003')


def face_with(info, axis, sign=1):
    return next(name for name, f in info.items() if f['normal'][axis] * sign > .9)


@needs_blender
def test_an_entrance_past_a_round_faces_edge_is_refused(tmp_path):
    """A box around a round face would let a corner cut the side next to it: the outline must stay on the face."""
    import trimesh
    asset, O, evidence = make_asset(tmp_path, mesh=trimesh.creation.cylinder(radius=1, height=2, sections=96))
    O.faces_board(asset, tmp_path / 'faces')
    info = json.loads((tmp_path / 'faces' / 'faces.json').read_text())['faces']
    top = face_with(info, 2)
    corner = request(asset, evidence, top, centre=[.75, .75], size=[.3, .3], corner=0, depth=.08, behind=None)
    with pytest.raises(ValueError, match='leaves face'):
        O.opening(asset, write(tmp_path / 'corner.json', corner), tmp_path / 'out_corner')
    middle = request(asset, evidence, top, centre=[.5, .5], size=[.3, .3], corner=0, depth=.08, behind=None)
    result = O.opening(asset, write(tmp_path / 'middle.json', middle), tmp_path / 'asset_v002')
    assert all(result['checks'].values())


@needs_blender
def test_every_videos_body_grid_must_resolve_the_lip(tmp_path):
    """The grid is laid out in the person's millimetres, so each video is checked at its own mesh units per metre of
    the person (its person scale over its object scale), whatever its scene units: the same opening is resolved in a
    video at any scene scale, and refused, with the step it needs, in one whose person makes the lip under two cells."""
    asset, O, evidence = make_asset(tmp_path, scales={'v1': .055, 'v2': .01, 'v3': .01}, metres={'v3': 40.})
    face, _ = end_face(asset, O, tmp_path)
    with pytest.raises(ValueError, match='grid') as caught:
        O.opening(asset, write(tmp_path / 'r.json', request(asset, evidence, face, centre=[.5, .5], size=[.4, .3], depth=.08,
                                                             behind=dict(grow=[.3, .6], depth=.12))), tmp_path / 'asset_v002')
    record = json.loads(Path(str(caught.value).split('record: ')[1].rstrip(')')).read_text())
    videos = record['checks']['grid']['videos']
    assert videos['v1']['ok'] and videos['v2']['ok'] and not videos['v3']['ok']
    assert videos['v1']['lip_cells'] == pytest.approx(videos['v2']['lip_cells'])       # scene units do not matter
    assert videos['v3']['grid_step_mm_needed'] < 2.5 < videos['v1']['grid_step_mm_needed']


def dented(tmp_path):
    """A box with a dent 0.5 x 0.3 wide and 0.14 deep in its top, as a generated mesh draws a hole."""
    import trimesh
    from obj_retarget.asset_fit import opening as O
    box = trimesh.creation.box(extents=(1.4, 1.0, 2.0)).subdivide().subdivide().subdivide()
    frame = dict(normal=np.array([0, 0, 1.]), u=np.array([1., 0, 0]), v=np.array([0, 1., 0]))
    dent = O.prism(frame, np.array([0, 0, 1.]), O.outline(.25, .15, 0, 6), .05, -.14, (1, 1, 2))
    V, F, _ = O.cut(np.asarray(box.vertices), np.asarray(box.faces), [dent], O.SETTINGS)
    return trimesh.Trimesh(V, F, process=True)


@needs_blender
def test_deepening_a_dent_the_mesh_has_is_an_opening_and_a_request_inside_it_is_not(tmp_path):
    asset, O, evidence = make_asset(tmp_path, mesh=dented(tmp_path))
    O.faces_board(asset, tmp_path / 'faces')
    info = json.loads((tmp_path / 'faces' / 'faces.json').read_text())['faces']
    top = face_with(info, 2)
    frame = dict(u=info[top]['u'])
    deeper = request(asset, evidence, top, centre=[.5, .5], size=[.3, .36], corner=0, depth=.1, behind=None, frame=frame)
    result = O.opening(asset, write(tmp_path / 'deeper.json', deeper), tmp_path / 'asset_v002')
    record = json.loads(open(result['record']).read())
    assert all(result['checks'].values()) and record['checks']['removed']['volume'] > 0
    assert not record['checks']['empty']['probes']['entrance']['solid_before']      # it started inside the dent
    inside = request(asset, evidence, top, centre=[.5, .5], size=[.15, .15], corner=0, depth=.05, behind=None, frame=frame)
    with pytest.raises(ValueError, match='removed'):
        O.opening(asset, write(tmp_path / 'inside.json', inside), tmp_path / 'out_inside')


def test_a_square_face_keeps_its_axis_near_45_degrees_and_a_request_can_bind_it():
    from obj_retarget.asset_fit.opening import squarer
    turn = lambda deg: np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg)), 0.])
    for a, b in ((43, 133), (133, 43), (44.9, 134.9), (45.1, 135.1), (46, 136)):
        assert np.allclose(squarer([turn(a), turn(b)]), squarer([turn(b), turn(a)]))


def test_the_audit_follows_the_chain_of_edits_from_the_published_mesh(tmp_path):
    from obj_retarget.asset_fit.audit import edited_from
    records = []
    for k, (base, new) in enumerate((('a', 'b'), ('b', 'c'))):
        path = tmp_path / f'r{k}.json'
        path.write_text(json.dumps(dict(ok=True, base=dict(mesh_sha256=base), new=dict(mesh_sha256=new))))
        records.append(dict(kind='opening', record=str(path)))
    assert edited_from(dict(edits=records), 'a', 'c')
    assert not edited_from(dict(edits=records), 'a', 'b')          # the mesh is not where the chain ends
    assert not edited_from(dict(edits=records[1:]), 'a', 'c')      # a link is missing
    assert not edited_from(dict(), 'a', 'a')                       # no edits: the published hash must match itself


def test_a_contact_proxy_cannot_fill_the_openings_of_an_asset(tmp_path):
    from obj_retarget.humanfit.keys import openings_of, refuse_filling_proxy
    manifest = tmp_path / 'materials.json'
    manifest.write_text(json.dumps(dict(palette=[[1, 1, 1]], openings=['hand hole 1'])))
    assert openings_of(dict(path=str(manifest))) == ['hand hole 1']
    with pytest.raises(ValueError, match='would fill them'):
        refuse_filling_proxy(dict(path=str(manifest), sha256='x'), '/proxy.obj')
    refuse_filling_proxy(dict(path=str(manifest)), None)                     # no proxy: the asset mesh is touched
    manifest.write_text(json.dumps(dict(palette=[[1, 1, 1]])))
    refuse_filling_proxy(str(manifest), '/proxy.obj')                         # no openings: a proxy is fine


@needs_blender
def test_two_openings_written_on_one_mesh_apply_one_after_the_other(tmp_path):
    """A review writes every opening on the asset it sees; the second applies on the version the first made when it
    carries its face's frame and that face is unchanged. Without the frame, or on a mesh outside the lineage, refused."""
    asset, O, evidence = make_asset(tmp_path)
    O.faces_board(asset, tmp_path / 'faces')
    info = json.loads((tmp_path / 'faces' / 'faces.json').read_text())['faces']
    front, back = face_with(info, 2), face_with(info, 2, -1)
    first = request(asset, evidence, front, frame=info[front]['frame'])
    second = request(asset, evidence, back, name='hand hole 2', frame=info[back]['frame'])
    O.opening(asset, write(tmp_path / 'first.json', first), tmp_path / 'asset_v002')
    result = O.opening(tmp_path / 'asset_v002', write(tmp_path / 'second.json', second), tmp_path / 'asset_v003')
    record = json.loads(open(result['record']).read())
    assert record['request']['made_on'] == first['asset_mesh_sha256'] != record['request']['applied_on']
    materials = json.loads((tmp_path / 'asset_v003' / 'object' / 'materials.json').read_text())
    assert materials['openings'] == ['hand hole 1', 'hand hole 2']
    bare = dict(second, frame=None)
    with pytest.raises(ValueError, match='needs the face'):
        O.opening(tmp_path / 'asset_v002', write(tmp_path / 'bare.json', {k: v for k, v in bare.items() if v is not None}),
                  tmp_path / 'out_bare')
    stranger = dict(second, asset_mesh_sha256='0' * 64)
    with pytest.raises(ValueError, match='neither this asset version'):
        O.opening(tmp_path / 'asset_v002', write(tmp_path / 'stranger.json', stranger), tmp_path / 'out_stranger')
    moved = dict(second, frame=dict(info[back]['frame'], extent=[x * 1.2 for x in info[back]['frame']['extent']]))
    with pytest.raises(ValueError, match='not the face the request was written for'):
        O.opening(tmp_path / 'asset_v002', write(tmp_path / 'moved.json', moved), tmp_path / 'out_moved')


@needs_blender
def test_an_entrance_across_a_notch_in_the_face_is_refused(tmp_path):
    """An L-shaped face: its own surface keeps the notch, so an entrance across the notch's edge (which would cut the
    wall inside the notch) leaves the face, while one in the L's arm is carved."""
    import trimesh
    from obj_retarget.asset_fit import opening as O
    from obj_retarget.humanfit.regions import Regions
    cube = trimesh.creation.box(extents=(2, 2, 2)).subdivide().subdivide().subdivide()
    frame = dict(normal=np.array([0, 0, 1.]), u=np.array([1., 0, 0]), v=np.array([0, 1., 0]))
    notch = O.prism(frame, np.array([.75, .75, 0.]), O.outline(.75, .75, 0, 6), 1.5, -1.5, (1, 1, 1))  # x, y in [0, 1.5]
    V, F, _ = O.cut(np.asarray(cube.vertices), np.asarray(cube.faces), [notch], O.SETTINGS)
    asset, O, evidence = make_asset(tmp_path, mesh=trimesh.Trimesh(V, F, process=True))
    a = O.load_asset(asset)
    regions = Regions(a['vertices'], a['faces'], 4., (a['ids'], a['palette']))
    top = next(f'F{i + 1}' for i, p in enumerate(regions.planes) if p['normal'][2] > .9)
    frame = O.face_frame(regions, top)
    shares = lambda xy: (((np.asarray(xy) - frame['origin'][:2]) @ np.c_[frame['u'][:2], frame['v'][:2]]) - frame['lo']) / (frame['hi'] - frame['lo'])
    size = .42 / (frame['hi'] - frame['lo'])
    across = request(asset, evidence, top, centre=shares([-.1, .35]).tolist(), size=size.tolist(), corner=0, depth=.08, behind=None)
    with pytest.raises(ValueError, match='leaves face'):
        O.opening(asset, write(tmp_path / 'across.json', across), tmp_path / 'out_across')
    arm = request(asset, evidence, top, centre=shares([-.5, .45]).tolist(), size=size.tolist(), corner=0, depth=.08, behind=None)
    assert all(O.opening(asset, write(tmp_path / 'arm.json', arm), tmp_path / 'asset_v002')['checks'].values())


@needs_blender
@pytest.mark.parametrize('carve', ['top', 'bottom'])
def test_a_calibrations_bearing_region_follows_the_mesh_through_an_opening(tmp_path, carve):
    """The cut renumbers the vertices, so the bearing and excluded regions a calibration stored as vertex ids would
    name other points on the new mesh. The opening maps them by coordinates and writes them to the new version's
    calibration, bound to the new mesh; carved into the bearing face itself, the region keeps the rim of the hole."""
    import trimesh
    from obj_retarget.asset_fit import vertex_ids
    asset, O, evidence = make_asset(tmp_path)
    old_mesh = asset / 'object' / 'mesh_centered.obj'
    V0 = np.asarray(trimesh.load(old_mesh, force='mesh', process=False).vertices)
    bottom = np.flatnonzero(V0[:, 2] <= V0[:, 2].min() + 1e-9)               # it stands on its -z end
    side = np.flatnonzero(V0[:, 0] >= V0[:, 0].max() - 1e-9)                 # a part that never bears
    (asset / 'fit').mkdir()
    before = dict(schema='asset-fit-scene-fit/v1', published_sha256=sha(old_mesh),
                  options=dict(bearing=bottom.tolist(), exclude=side.tolist()))
    (asset / 'fit' / 'calibration.json').write_text(json.dumps(before))
    O.faces_board(asset, tmp_path / 'faces')
    info = json.loads((tmp_path / 'faces' / 'faces.json').read_text())['faces']
    face = next(name for name, f in info.items() if (f['normal'][2] > .9) == (carve == 'top') and abs(f['normal'][2]) > .9)
    result = O.opening(asset, write(tmp_path / 'r.json', request(asset, evidence, face, centre=[.5, .5])), tmp_path / 'asset_v002')
    assert result['checks']['bearing']
    new_mesh = tmp_path / 'asset_v002' / 'object' / 'mesh_centered.obj'
    V1 = np.asarray(trimesh.load(new_mesh, force='mesh', process=False).vertices)
    after = json.loads((tmp_path / 'asset_v002' / 'fit' / 'calibration.json').read_text())
    bearing, exclude = vertex_ids.of(after, sha(new_mesh), len(V1))
    assert after['vertex_ids']['mesh_sha256'] == sha(new_mesh) and after['options'] == before['options']
    assert np.allclose(V1[bearing, 2], V0[:, 2].min(), atol=1e-6)            # the same face, in the new numbers
    assert np.allclose(V1[exclude, 0], V0[:, 0].max(), atol=1e-6)
    counts = after['vertex_ids']['remapped']['counts']['bearing']
    if carve == 'top':
        assert counts == dict(before=len(bottom), after=len(bottom), cut_away=0)
    else:                                                                    # the hole took some, its rim joined
        assert counts['cut_away'] > 0 and counts['after'] > counts['before'] - counts['cut_away']
    # the numbers as they were copied before name other points on the new mesh, and are refused there
    assert np.mean(np.isclose(V1[bottom, 2], V0[:, 2].min(), atol=1e-6)) < .9
    with pytest.raises(ValueError, match='would name other points'):
        vertex_ids.of(before, sha(new_mesh), len(V1))
    record = json.loads(open(result['record']).read())
    assert record['checks']['bearing']['counts']['bearing'] == counts
