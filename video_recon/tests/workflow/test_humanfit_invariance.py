import os
"""The person's fit and audit do not depend on the scene's scale, the video's frame rate or the camera's motion.

One synthetic clip (a person standing on both feet, bending the trunk and swinging an arm) is written four ways: as it
is; with every scene length times four; at twice the frame rate; and seen by a camera that turns and travels. What the
fit measures over time (a planted foot still, joints moving smoothly), which feet it takes for planted, the audit's rows
and the fitted body in the world must agree. Each check has a control showing it can fail: the same measurement taken
in the camera, or per frame, does change.
"""
import copy
from pathlib import Path

import numpy as np
import pytest
import torch
import trimesh

MODEL = Path(os.environ.get('HMH_SMPLX_MODEL', str(Path(os.environ.get('HMH_DATA_ROOT', 'data')) / 'models/smplx/SMPLX_MALE.pkl')))
SECONDS, SIZE, FOCAL = 1., 320, 400.


def rotation(axis, angle):
    from scipy.spatial.transform import Rotation
    return Rotation.from_rotvec(np.asarray(axis, float) * angle).as_matrix()


def make(scale=1., fps=30., moving=False, device='cpu'):
    """The clip at one scene scale (scene units per metre), frame rate and camera, with the true body as its start."""
    from obj_retarget.humanfit.body import Body
    from obj_retarget.humanfit.clip import Clip
    from obj_retarget.humanfit.keypoints import SMPLX_OF_COCO
    n = int(round(SECONDS * fps)) + 1
    t = np.arange(n) / fps
    c = Clip()
    c.n, c.fps, c.valid, c.scale = n, float(fps), np.ones(n, bool), float(scale)
    c.smplx_model, c.gender, c.betas, c.expression = str(MODEL), 'male', np.zeros(10), np.zeros((n, 10))
    # the motion, in the world (the first camera's frame, y down): the trunk bends, the left arm swings; the feet stay
    rotvec = np.zeros((n, 53, 3))
    rotvec[:, 3, 0] = .25 * np.sin(np.pi * t / SECONDS) ** 2                 # the trunk forward and back
    rotvec[:, 16, 2] = -.6 * np.sin(np.pi * t / SECONDS) ** 2                # the left arm down and up
    rotvec[:, 17, 2] = .3
    upright = rotation([1, 0, 0], np.pi)                                    # SMPL-X y up -> the camera's y down
    from scipy.spatial.transform import Rotation
    from pytorch3d.transforms import axis_angle_to_matrix
    c.rotvec = rotvec.copy()
    c.rotvec[:, 0] = Rotation.from_matrix(upright).as_rotvec()
    body = Body(c, device)
    head_world = np.tile([0., -.6, 3.], (n, 1))
    with torch.no_grad():                                                   # the head placed so that the feet stay where they stand
        rv = body.tensor(c.rotvec)
        _, j = body(axis_angle_to_matrix(rv[:, 0]), rv, body.tensor(head_world * scale), torch.arange(n, device=device))
    feet = j[:, [60, 61, 62, 63, 64, 65]].mean(1).cpu().numpy().astype(float) / scale
    head_world = head_world - (feet - feet[0])
    # the camera: at rest at the world's origin, or turning about the vertical and travelling sideways and forward
    c2w = np.repeat(np.eye(4)[None], n, 0)
    if moving:
        for f, u in enumerate(t / SECONDS):
            c2w[f, :3, :3] = rotation([0, 1, 0], .12 * np.sin(np.pi * u / 2))
            c2w[f, :3, 3] = [.35 * u, 0., .15 * u * u]
    w2c = np.linalg.inv(c2w)
    rotvec[:, 0] = Rotation.from_matrix(w2c[:, :3, :3] @ upright).as_rotvec()
    c.rotvec = rotvec
    c.root_translation = (np.einsum('nij,nj->ni', w2c[:, :3, :3], head_world) + w2c[:, :3, 3]) * scale
    c.c2w = c2w.copy()
    c.c2w[:, :3, 3] *= scale
    c.size = (SIZE, SIZE)
    c.K = np.repeat(np.array([[FOCAL, 0, SIZE / 2], [0, FOCAL, SIZE / 2], [0, 0, 1.]])[None], n, 0)
    with torch.no_grad():
        rv = body.tensor(c.rotvec)
        vertices, joints = body(axis_angle_to_matrix(rv[:, 0]), rv, body.tensor(c.root_translation), torch.arange(n, device=device))
    joints, vertices = joints.cpu().numpy().astype(float), vertices.cpu().numpy().astype(float)
    uv = joints @ c.K.transpose(0, 2, 1)
    uv = uv[..., :2] / uv[..., 2:]
    c.keypoints, c.keypoint_scores = uv[:, SMPLX_OF_COCO], np.ones((n, 17))
    c.people = np.zeros((n, SIZE, SIZE), bool)
    for f in range(n):                                                     # the person's pixels: the box of their joints
        lo, hi = np.floor(uv[f].min(0)).astype(int).clip(0, SIZE - 1), np.ceil(uv[f].max(0)).astype(int).clip(0, SIZE - 1)
        c.people[f, lo[1]:hi[1] + 1, lo[0]:hi[0] + 1] = True
    c.object_mask, c.depth = np.zeros_like(c.people), None
    c.feet = {s: np.array(['fixed'] * n, dtype=object) for s in ('left', 'right')}
    c.hands = {s: np.array(['free'] * n, dtype=object) for s in ('left', 'right')}
    # the floor under the soles, in each frame's camera
    world = lambda x: np.einsum('nij,n...j->n...i', c.c2w[:, :3, :3], x) + c.c2w[:, None, :3, 3] if x.ndim == 3 else None
    soles = world(joints[:, [60, 61, 62, 63, 64, 65]])
    point_world, normal_world = np.array([0., soles[..., 1].max(), 3. * scale]), np.array([0., -1., 0.])
    c.floor_point = np.einsum('nij,j->ni', w2c[:, :3, :3], point_world) + w2c[:, :3, 3] * scale
    c.floor_normal = np.einsum('nij,j->ni', w2c[:, :3, :3], normal_world)
    c.up, c.support_point, c.support_normal, c.support_axes, c.support_half = c.floor_normal, c.floor_point, c.floor_normal, None, None
    c.object_pose = c.object_vertices = c.object_faces = None
    truth = dict(joints=joints, world=world(joints) / scale, seconds=t)
    return c, body, truth


VARIANTS = dict(base={}, scaled=dict(scale=4.), fast=dict(fps=60.), moving=dict(moving=True))


@pytest.fixture(scope='module')
def clips():
    if not MODEL.is_file():
        pytest.skip('SMPL-X model not installed')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    return {name: make(device=device, **kwargs) for name, kwargs in VARIANTS.items()}


def problem(clip, body, start=None, **options):
    from obj_retarget.humanfit.fit import Problem, DEFAULTS
    relaxed = {s: np.zeros((clip.n, 15, 3)) for s in ('left', 'right')}
    weights = dict(DEFAULTS['weights'], inside=0., cover=0.)               # the masks here are boxes, not silhouettes
    p = Problem(clip, body, None, relaxed, 'body', start=start,
                options=dict(dict(surface_points=30, cover_points=10, weights=weights), **options))
    p.log_size.requires_grad_(False)
    return p


def same_instants(name, values):
    """A per-frame row at the base clip's instants (every second frame of the clip at twice the rate)."""
    return np.asarray(values)[::2] if name == 'fast' else np.asarray(values)


def test_time_terms_are_the_worlds_per_second(clips):
    """A planted foot's slide and the joints' smoothness at the true motion: the same number at four times the scene
    scale, twice the frame rate and under a moving camera. Measured in the camera, the moving camera's would differ."""
    terms = {}
    for name, (clip, body, _) in clips.items():
        with torch.no_grad():
            terms[name] = {k: float(v) for k, v in problem(clip, body).terms()[1].items()}
    base = terms['base']
    assert base['smooth'] > 1e-3                                           # the motion does accelerate
    for name in ('scaled', 'moving'):
        assert terms[name]['smooth'] == pytest.approx(base['smooth'], rel=2e-2), name
        assert terms[name]['slide'] == pytest.approx(base['slide'], abs=2e-3), name
        assert terms[name]['balance'] == pytest.approx(base['balance'], abs=1e-3), name
    assert terms['fast']['smooth'] == pytest.approx(base['smooth'], rel=.1)    # the same accelerations, sampled twice as often
    assert terms['fast']['slide'] == pytest.approx(base['slide'], abs=2e-3)
    # controls: per frame, the fast clip's accelerations are a quarter (the term a sixteenth); in the camera, the moving
    # camera's own motion is taken for the feet's and the joints'
    clip, body, _ = clips['fast']
    slow = copy.copy(clip)
    slow.fps = 30.
    with torch.no_grad():
        per_frame = float(problem(slow, body).terms()[1]['smooth'])
    assert per_frame < .1 * base['smooth']
    clip, body, _ = clips['moving']
    in_camera = problem(clip, body)
    in_camera.steady = None
    with torch.no_grad():
        seen = {k: float(v) for k, v in in_camera.terms()[1].items()}
    assert seen['slide'] > base['slide'] + 1. and seen['smooth'] > 1.2 * base['smooth']


def test_planted_feet_and_audit_rows_do_not_follow_the_camera(clips):
    """Both feet stand the whole clip: planted in every variant (a moving camera moves their keypoints in the image), and
    the audit's slide and acceleration rows agree, per reference frame, in the person's centimetres."""
    from obj_retarget.humanfit.audit import findings, motion_rows
    from obj_retarget.humanfit.feet import plan
    from obj_retarget.humanfit import units
    rows = {}
    for name, (clip, body, truth) in clips.items():
        rows[name] = motion_rows(clip, truth['joints'], units.metres(clip))
        assert rows[name]['left_planted'].all() and rows[name]['right_planted'].all(), name
        assert rows[name]['slide_cm'].max() < .2, name
    base = rows['base']['acceleration_cm']
    assert base.max() > .3
    for name in ('scaled', 'moving', 'fast'):
        mine = same_instants(name, rows[name]['acceleration_cm'])
        inner = slice(1, -1)                                               # the ends have no second difference
        np.testing.assert_allclose(mine[inner], base[inner], rtol=.1, atol=.03, err_msg=name)
    # controls: in the image alone the moving camera's ankles are not still, and no foot is taken for planted
    clip, body, truth = clips['moving']
    naive = plan(clip.feet, clip.keypoints, clip.keypoint_scores, clip.people, clip.valid)
    assert not naive['left']['planted'].all()
    at_rest = copy.copy(clip)
    at_rest.c2w, at_rest._steady = None, None
    assert not motion_rows(at_rest, truth['joints'], units.metres(clip))['left_planted'].all()   # the audit's own plan too
    clip, body, truth = clips['fast']                                      # per frame, the fast clip's accelerations are a quarter
    slow = copy.copy(clip)
    slow.fps = 30.
    assert motion_rows(slow, truth['joints'], units.metres(clip))['acceleration_cm'].max() < .5 * base.max()
    # a finding's shortest stretch is a duration: three reference frames are six of the fast clip's
    n = 40
    row = lambda fps, k: dict(fps=np.float64(fps), acceleration_cm=np.r_[np.zeros(10), np.full(k, 99.), np.zeros(n - 10 - k)],
                              slide_cm=np.zeros(n), object_cm=np.zeros(n), keypoint_px=np.zeros(n), iou=np.ones(n),
                              **{f'{s}_{key}': np.zeros(n) for s in ('left', 'right')
                                 for key in ('grip_cm', 'penetration_mm', 'digits', 'reach', 'foot_cm', 'bend_deg', 'odd_deg',
                                             'odd_key_deg', 'key_deg', 'key_finger_deg', 'key_error')},
                              **{f'{s}_planted': np.zeros(n, bool) for s in ('left', 'right')})
    jumps = lambda fps, k: [f for f in findings(row(fps, k), np.ones(n, bool)) if f['check'] == 'jump']
    assert len(jumps(30., 3)) == 1 and len(jumps(60., 6)) == 1 and not jumps(60., 3) and not jumps(30., 2)


def fit_from_a_wrong_start(clip, body, iterations=160):
    """The fitted joints in the world, in the person's metres, from a start with both arms off."""
    rotvec = clip.rotvec.copy()
    rotvec[:, 16, 2] += .25; rotvec[:, 17, 2] -= .2
    p = problem(clip, body, start=dict(rotvec=rotvec, translation=clip.root_translation, size=1.), iterations=iterations)
    p.solve(log=lambda *a, **k: None)
    joints = p.result()['joints'].astype(float)
    return (np.einsum('nij,npj->npi', clip.c2w[:, :3, :3], joints) + clip.c2w[:, None, :3, 3]) / clip.scale


def test_the_fitted_body_is_the_same_in_the_world(clips):
    """From the same wrong start, the fit ends on the same body in the world, in the person's metres, whatever the
    scene's scale, the frame rate and the camera. The arms are compared more loosely under the moving camera: one image
    does not see how far an arm swings in depth, and another camera sees another depth."""
    fitted = {name: same_instants(name, fit_from_a_wrong_start(clip, body))[:, :22] for name, (clip, body, _) in clips.items()}
    gap = {name: np.linalg.norm(fitted[name] - fitted['base'], axis=-1) for name in fitted}
    trunk_and_legs, feet = list(range(16)), [7, 8, 10, 11]
    assert gap['scaled'].max() < 1e-4, float(gap['scaled'].max())
    assert np.median(gap['fast']) < .008 and gap['fast'].max() < .025, (float(np.median(gap['fast'])), float(gap['fast'].max()))
    assert np.median(gap['moving']) < .008 and gap['moving'][:, trunk_and_legs].max() < .015 and gap['moving'].max() < .07, \
        (float(np.median(gap['moving'])), float(gap['moving'][:, trunk_and_legs].max()), float(gap['moving'].max()))
    assert gap['moving'][:, feet].max() < .01
    # control: with the time terms in the camera, the moving camera drags the planted feet through the world
    clip, body, _ = clips['moving']
    in_camera = copy.copy(clip)
    in_camera._steady = None
    dragged = np.linalg.norm(fit_from_a_wrong_start(in_camera, body)[:, :22] - fitted['base'], axis=-1)
    assert dragged[:, feet].max() > 2 * gap['moving'][:, feet].max() and dragged[:, feet].max() > .015


def test_the_body_grid_is_laid_out_in_the_persons_millimetres():
    """The same object at four times the scene scale gets the same cells; a thin board is read at the same depth."""
    from obj_retarget.humanfit.objects import Geometry
    board = trimesh.creation.box(extents=[.3, .006, .2])                    # a 6 mm board, in metres at scale 1
    grids = {}
    for scale in (1., 4.):
        geometry = Geometry(board.vertices * scale, board.faces)
        grid, info = geometry.person_grid(scale, 'cpu', step_mm=2.5, margin_mm=40.)
        points = torch.tensor(np.c_[np.linspace(-.1, .1, 50), np.zeros(50), np.linspace(-.05, .05, 50)] * scale, dtype=torch.float32)
        grids[scale] = (info, grid(points).numpy() / scale)
        assert info['step_mm'] == pytest.approx(2.5, abs=.2) and not info['coarsened']
    assert grids[1.][0]['shape'] == grids[4.][0]['shape']
    np.testing.assert_allclose(grids[4.][1], grids[1.][1], atol=2e-5)
    assert grids[1.][1].max() < -.0015                                      # 3 mm inside the board, read at least half of it
    # an object too large for the cell budget gets the finest step that fits, and says so
    grid, info = Geometry(board.vertices, board.faces).person_grid(1., 'cpu', step_mm=2.5, margin_mm=40., cells=20000)
    assert info['coarsened'] and info['cells'] <= 20000 and info['step_mm'] > 2.5


def test_a_tripod_whose_estimate_jitters_is_a_camera_at_rest():
    """A camera on a tripod reads a path that jitters about one place (millimetres a frame, a frame now and then
    centimetres and half a degree off, a slow drift): at rest, nothing transformed. A camera that travels is moving,
    and a single frame's spike in its path is not taken for motion. An agent's decision overrides the path's."""
    from obj_retarget.humanfit import units
    rng = np.random.default_rng(0)
    n = 120
    still = np.repeat(np.eye(4)[None], n, 0)
    still[:, :3, 3] = rng.normal(0, .0015, (n, 3)) + np.linspace(0, .02, n)[:, None]      # metres at scale 1: jitter and drift
    for f in (30, 77):                                                                   # two frames far off
        still[f, :3, 3] += [.02, 0., 0.]
        still[f, :3, :3] = rotation([0, 1, 0], np.radians(.5))
    found = units.camera(still, 1., 30.)
    assert found['motion'] == 'at rest' and found['steady'] is None and 20 < found['drift_mm'] < 50 and found['jitter_mm'] > 1
    assert units.camera(still * [1, 1, 1, 4.], 4., 30.)['motion'] == 'at rest'            # the same at four times the scene scale
    assert units.camera(still, 1., 30., 'moving')['steady'] is not None                  # the agent's call
    walk = still.copy()
    walk[:, 0, 3] += np.linspace(0, .5, n)                                               # half a metre sideways
    found = units.camera(walk, 1., 30.)
    assert found['motion'] == 'moving' and found['drift_mm'] > 400
    place = found['steady'][:, :3, 3]
    assert np.abs(np.diff(place[:, 0])).max() < .012                                     # the 20 mm spikes are gone from the path
    assert units.camera(walk, 1., 30., 'at_rest')['steady'] is None
    with pytest.raises(ValueError):
        units.camera(walk, 1., 30., 'handheld')
