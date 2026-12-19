"""Support polygons are geometric evidence, not category rules or publication gates."""
import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

from obj_retarget.asset_fit import stability


UP = np.array([0., 0., 1.])
FLOOR = dict(name='floor', role='support', centre=np.array([0., 0., -.1]),
             half=np.array([4., 4., .1]), R=np.eye(3))


def footed_mesh():
    parts = []
    for x in (-.4, .4):
        for y in (-.3, .3):
            part = trimesh.creation.box([.1, .1, .8])
            part.apply_translation([x, y, .4]); parts.append(part)
    top = trimesh.creation.box([1., .8, .1]); top.apply_translation([0, 0, .85]); parts.append(top)
    return trimesh.util.concatenate(parts)


def test_separated_feet_are_reported_even_when_only_one_touches():
    mesh = footed_mesh()
    R = Rotation.from_rotvec([.035, .027, 0]).as_matrix()
    world = mesh.vertices @ R.T
    world[:, 2] -= world[:, 2].min()
    row = stability.assess(world, mesh.faces, FLOOR, UP)
    assert row['inferred_components'] == 4
    assert row['touching_components'] < 4 and row['missing_components']
    assert row['margin_fraction'] < 0
    assert max(p['height_fraction'] for p in row['components']) > .02
    settled = stability.assess(mesh.vertices, mesh.faces, FLOOR, UP)
    assert settled['touching_components'] == 4
    assert settled['status'] == 'stable' and settled['margin_fraction'] > 0


def test_line_and_point_support_can_be_neutral():
    assert stability.polygon([[0, -1], [0, 1]], np.zeros(2))['margin'] == 0
    assert stability.polygon([[0, 0]], np.zeros(2))['margin'] == 0
    assert stability.polygon([[0, 0]], np.ones(2))['margin'] < 0
    mesh = trimesh.creation.cylinder(radius=.2, height=1., sections=32)
    mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    mesh.apply_translation([0, 0, .2])
    row = stability.assess(mesh.vertices, mesh.faces, FLOOR, UP)
    assert row['status'] == 'neutral'


def test_thin_face_and_rotated_scene_have_same_support():
    mesh = trimesh.creation.box([1., .7, .002]); mesh.apply_translation([0, 0, .001])
    row = stability.assess(mesh.vertices, mesh.faces, FLOOR, UP)
    Q = Rotation.from_rotvec([.4, -.2, .1]).as_matrix()
    floor = dict(FLOOR, centre=Q @ FLOOR['centre'], R=Q)
    turned = stability.assess(mesh.vertices @ Q.T, mesh.faces, floor, Q @ UP, extent=row['extent'])
    assert row['status'] == turned['status'] == 'stable'
    assert turned['margin_fraction'] == pytest.approx(row['margin_fraction'])


def test_finite_footprint_checks_selected_faces_edges_and_points_in_the_support_axes():
    from obj_retarget.support_surface import bearing_over_top
    Q = Rotation.from_rotvec([.6, -.3, .4]).as_matrix()
    centre = np.array([.3, -.8, .7])
    support = dict(centre=centre, R=Q, half=np.array([.4, .4, .1]))
    vertices = np.array([[-3., -2., .1], [3., -2., .1], [0., 4., .1],
                         [-1., 0., .1], [1., 0., .1], [0., 2., .1],
                         [0., 1.1, .1], [1.1, 0., .1], [1.2, 1.2, .1]])
    faces = np.arange(9).reshape(-1, 3)
    def overlap(ids):
        return bearing_over_top(vertices @ Q.T + centre, faces, ids, support, Q @ UP)
    assert overlap([0, 1, 2]) is True   # the top is entirely inside a projected triangle
    assert overlap([3, 4]) is True      # an edge spans the top
    assert overlap([0, 8]) is False     # isolated selected points do not supply a connecting edge
    assert overlap([6, 7, 8]) is False  # projected bounding boxes overlap near a corner
    assert overlap([]) is None


def test_finite_support_does_not_count_airborne_overhang_as_contact():
    mesh = footed_mesh()
    floor = dict(FLOOR, centre=np.array([-.4, 0, -.1]), half=np.array([.15, 2., .1]))
    row = stability.assess(mesh.vertices, mesh.faces, floor, UP)
    assert row['touching_components'] == 2 and row['status'] == 'unstable'
    assert len(row['missing_components']) == 2


def test_a_low_piece_touches_within_the_exports_contact_band_and_not_beyond_it():
    """One contact band for the check: the one the static export keeps a contact in (1 % of the extent). A rest
    hovering inside it touches; one beyond it does not."""
    mesh = footed_mesh()
    near = stability.assess(mesh.vertices + np.array([0., 0., .007]), mesh.faces, FLOOR, UP)
    assert near['touching_components'] == 4 and not near['missing_components'] and near['touch_fraction'] == .01
    far = stability.assess(mesh.vertices + np.array([0., 0., .02]), mesh.faces, FLOOR, UP)
    assert far['touching_components'] == 0 and len(far['missing_components']) == 4


def uneven(short):
    """The footed mesh with one foot `short` shorter than the others (a generated mesh's feet are seldom level)."""
    mesh = footed_mesh()
    V = np.asarray(mesh.vertices).copy()
    foot = (V[:, 0] > 0) & (V[:, 1] > 0) & (V[:, 2] < 1e-9)
    V[foot, 2] += short
    return V, mesh.faces


def test_feet_level_within_the_contact_band_stand_and_a_foot_well_off_the_ground_is_reported():
    """A fourth foot half a percent short is in contact as far as the export is concerned: the rest stands on four
    feet and nothing is reported. A foot 2.5 % short is off the ground: it is missing."""
    V, F = uneven(.006)
    row = stability.assess(V, F, FLOOR, UP)
    assert row['touching_components'] == 4 and row['status'] == 'stable' and row['margin_fraction'] > 0
    V, F = uneven(.025)
    row = stability.assess(V, F, FLOOR, UP)
    assert row['missing_components'] and row['touching_components'] < row['inferred_components']


def test_large_reorientation_is_never_a_local_candidate():
    mesh = trimesh.creation.box([1., .5, .1])
    rows = stability.hypotheses(mesh.vertices, mesh.faces, UP, 8., .01)
    assert rows and all(r['turn_deg'] <= 8 for r in rows)
    assert all(np.allclose(r['normal'], -UP) for r in rows)


def test_local_settlement_recovers_full_support_and_keeps_explicit_roles():
    import torch
    if not torch.cuda.is_available():
        pytest.skip('the image evidence rasterizes on the GPU')
    pytest.importorskip('nvdiffrast')
    from obj_retarget.asset_fit import scene_fit, correct
    mesh = footed_mesh()
    eye, target = np.array([1.5, -2., 1.4]), np.array([0., 0., .4])
    forward = target - eye; forward /= np.linalg.norm(forward)
    right = np.cross(forward, UP); right /= np.linalg.norm(right)
    camera = np.eye(4); camera[:3, :3] = np.c_[right, np.cross(forward, right), forward]; camera[:3, 3] = eye
    K = np.array([[[150., 0, 64], [0, 150., 64], [0, 0, 1.]]])
    blank = np.zeros((1, 128, 128), bool)
    slot = dict(id='sample', source='source', role='fit', kind='static', pose=np.eye(4),
                unit=1., registration_scale=1., boxes=[FLOOR], up=UP)
    o = scene_fit.merged(dict(edge_bias=False, group_search=dict(iterations=60), surface_points=600))
    truth = scene_fit.Problem(scene_fit.Evidence(K, np.linalg.inv(camera)[None], blank, blank, [0], [slot]),
                              mesh.vertices, mesh.faces, correct.FIXED, o)
    with torch.no_grad():
        rast = truth.rasterize(truth.camera(truth.world(), torch.tensor([0], device=truth.device)), K=truth.K_all)[0]
        mask = (rast[..., 3] > 0).cpu().numpy()
    tilted = np.eye(4); tilted[:3, :3] = Rotation.from_rotvec([.03, .025, 0]).as_matrix()
    tilted[2, 3] = -(mesh.vertices @ tilted[:3, :3].T)[:, 2].min()
    for mode in ('rest', 'held', 'suspended', 'unknown', 'lean'):
        options = scene_fit.merged(dict(o, roles={'sample': mode}))
        p = scene_fit.Problem(scene_fit.Evidence(K, np.linalg.inv(camera)[None], mask, blank, [0],
                              [dict(slot, pose=tilted)]), mesh.vertices, mesh.faces, correct.FIXED, options)
        with torch.no_grad():
            original = p.world().cpu().numpy().copy()
            theta = torch.zeros_like(p.theta)
        stability.settle(p, theta, log=lambda row: None)
        if mode == 'rest':
            report = p.support_report()[0]['stability']
            assert report['touching_components'] == 4, p.stability_search
            assert report['status'] == 'stable'
            assert p.stability_search['sample']['status'] == 'settled'
        else:
            assert not p.stability_search
            assert np.array_equal(p.world().detach().cpu().numpy(), original)
