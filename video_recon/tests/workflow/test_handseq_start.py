import os
"""The sequence solver begun anywhere: a start moves where the search begins, never the priors' centres, and a
step-free replay leaves the hand where it was put."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import trimesh
from scipy.spatial.transform import Rotation

from obj_retarget.humanfit.handseq import solver as S

MODEL = Path(os.environ.get('HMH_SMPLX_MODEL', str(Path(os.environ.get('HMH_DATA_ROOT', 'data')) / 'models/smplx/SMPLX_MALE.pkl')))
T = 8


@pytest.fixture(scope='module')
def hand():
    from obj_retarget.humanfit.body import Body
    if not MODEL.is_file():
        pytest.skip('SMPL-X model not installed')
    c = SimpleNamespace(smplx_model=str(MODEL), gender='male', n=T, betas=np.zeros(10), expression=np.zeros((T, 10)),
                        scale=1., rotvec=np.zeros((T, 53, 3)))
    return Body(c, 'cpu').hands['right']


@pytest.fixture(scope='module')
def scene(hand):
    """A 6 cm box 50 cm before the camera and a right hand above it, read exactly (one reader) in every frame."""
    from obj_retarget.humanfit.objects import Geometry
    box = trimesh.creation.box(extents=[.06, .06, .06])
    pose = np.repeat(np.c_[np.eye(3), [0., 0., .5]][None], T, 0)
    K = np.repeat(np.array([[500., 0, 320], [0, 500, 240], [0, 0, 1.]])[None], T, 0)
    R = np.repeat(Rotation.from_euler('x', 90, degrees=True).as_matrix()[None], T, 0)
    p = np.c_[np.linspace(-.02, .02, T), np.full(T, -.05), np.zeros(T)]
    rows = np.zeros((T, 15, 3))
    with torch.no_grad():
        _, j = hand.place(*(torch.as_tensor(a, dtype=torch.float32) for a in (rows, R, p)), 1.)
    cam = j.numpy()[:, S.OPENPOSE] + pose[:, None, :, 3]
    uv = cam @ K[0].T
    uv = uv[..., :2] / uv[..., 2:]
    readings = [[dict(rows=rows[t], R_cam=R[t], uv=uv[t], model='exact')] for t in range(T)]
    return S.Scene(hand, 1., Geometry(box.vertices, box.faces), pose, K, readings, name='synthetic')


def options():
    # w_cross off: the scene's palm heel overlaps the box's corner at one end of its slide (bones inside it), and these
    # tests are about the evidence, templates and lines, not that physics (handtrack's own tests cover the crossing)
    return dict(S.O, place_steps=3, replace_steps=3, close_steps=3, carry=False, calibrate=False, apart_hands=0., w_cross=0.)


def test_entirely_unread_hand_can_use_a_known_start_without_image_evidence(scene, monkeypatch):
    import copy
    missing = copy.copy(scene)
    missing.readings = [[] for _ in scene.frames]
    opts = options()
    prior = S.problem(scene, opts)[2]
    with pytest.raises(ValueError, match='complete hand start'):
        S.problem(missing, opts)
    monkeypatch.setattr(S.OC, 'build', lambda *args: pytest.fail('no localized masks without readings'))
    shared = S.problem(missing, opts, masks=[None] * T, fallback=prior)
    ev, occ, initial = shared
    assert not ev['has'].any() and occ is None
    np.testing.assert_array_equal(initial['p'], prior['p'])
    missing.body_hand = prior
    np.testing.assert_array_equal(S.problem(missing, opts)[2]['rows'], prior['rows'])
    _, _, record = S.solve(missing, spec=spec(), o=opts, start=prior, mode='replay', shared=shared)
    assert still(record['replay_moved']) and not np.any(record['replay']['image'])


def test_real_solver_scores_the_projected_source_wrist(scene, monkeypatch):
    from obj_retarget.humanfit.handseq.forearm import WristProjection
    opts = options()
    shared = S.problem(scene, opts)
    previous = shared[2]
    obs = dict(wrist_visible=np.ones(T, bool), wrist_uv=shared[0]['uv'][:,0], tolerance_px=np.full(T, 4.),
               line_visible=np.zeros(T, bool), line_start=np.zeros((T,2)), line_end=np.zeros((T,2)), angle_uncertainty_rad=np.zeros(T))
    monkeypatch.setattr(scene, 'wrist_projection', WristProjection(obs, 'cpu'))
    near, _ = S.energies(scene, previous, spec(), opts, shared=shared)
    shifted = dict(previous, p=previous['p'] + [0., .04, 0.])
    far, _ = S.energies(scene, shifted, spec(), opts, shared=shared)
    assert np.all(far['source_wrist'] > near['source_wrist'])


def spec():
    return S.Spec([dict(span=[2, 5], contacts=[dict(part='palm', region='*', mode='surface'),
                                               dict(part='thumb.pad.2', region='*', mode='surface')],
                        oppose=[['thumb.pad.2', 'palm']])])


def still(moved):
    """No move beyond float32 noise (an angle near zero reads ~1e-3 deg through arccos)."""
    return moved['p_mm'] < 1e-3 and moved['rows_deg'] < 1e-3 and moved['R_deg'] < 1e-2


def moved_state(init, deg=20., mm=15., bend=.3):
    turn = Rotation.from_euler('z', deg, degrees=True).as_matrix()
    rows = init['rows'].copy(); rows[:, :, 2] += bend
    return dict(R=turn[None] @ init['R'], p=init['p'] + [mm / 1000, 0, 0], rows=rows)


def test_the_same_hand_costs_the_same_wherever_the_search_began(scene):
    o = options()
    shared = S.problem(scene, o)
    ev, occ, init = shared
    x, y = moved_state(init), moved_state(init, deg=-35., mm=-10., bend=-.2)
    e, moved = S.energies(scene, x, spec(), o, shared=shared)
    assert still(moved)
    sv = S.Solver(scene, ev, S.seeded(init, y), o, occ=occ)       # begun at y (its grid about y's path), then put at x
    sv.start(x)
    sv.touch_frames = torch.as_tensor(spec().contact_frames(T))
    sv.set_contacts(spec())
    with torch.no_grad():
        sv.refresh(sv.posed()[3])
        f = {k: v.numpy() for k, v in sv.terms('close').items()}
    assert set(e) == set(f)
    for k in e:
        np.testing.assert_allclose(f[k], e[k], rtol=1e-4, atol=1e-6, err_msg=k)


def test_the_shape_prior_keeps_its_centre_on_the_readings(scene):
    o = options()
    shared = S.problem(scene, o)
    init = shared[2]
    at_readings, _ = S.energies(scene, dict(moved_state(init), rows=init['rows']), spec(), o, shared=shared)
    bent, _ = S.energies(scene, moved_state(init, bend=.4), spec(), o, shared=shared)
    assert np.abs(at_readings['shape']).max() < 1e-6
    assert bent['shape'].min() > 1.
    sv = S.Solver(scene, shared[0], S.seeded(init, moved_state(init, bend=.4)), o)   # a seeded start: bent, prior unmoved
    np.testing.assert_allclose(sv.q0.numpy(), init['rows'], atol=1e-6)
    np.testing.assert_allclose(sv.result()['rows'], moved_state(init, bend=.4)['rows'], atol=1e-5)


def test_a_replay_takes_no_step_and_leaves_the_hand_where_it_was_put(scene):
    o = options()
    init = S.problem(scene, o)[2]
    x = moved_state(init)
    solver, sp, record = S.solve(scene, spec=spec(), o=o, start=x, mode='replay')
    assert still(record['replay_moved'])
    r = solver.result()
    np.testing.assert_allclose(r['p'], x['p'], atol=1e-6)
    np.testing.assert_allclose(r['rows'], x['rows'], atol=1e-5)
    e, _ = S.energies(scene, x, sp, o)
    for k, v in record['replay'].items():                    # the replay is the energies' own ruler
        np.testing.assert_allclose(v, e[k], rtol=1e-3, atol=1e-4, err_msg=k)
    with torch.no_grad():                                    # the returned solver can be measured as it is (run.health)
        assert 'contact' in solver.terms('close')


def test_replays_of_far_starts_share_one_ruler(scene):
    """A seeded solver samples its grid and flesh points about its own start; a replay measures on the readings' (one
    ruler), so a start 20 cm off is judged as the same hand put there by any other route."""
    o = options()
    shared = S.problem(scene, o)
    far = moved_state(shared[2], mm=200.)
    _, sp, record = S.solve(scene, spec=spec(), o=o, start=far, mode='replay')
    assert still(record['replay_moved'])
    e, _ = S.energies(scene, far, sp, o, shared=shared)
    for k, v in record['replay'].items():
        np.testing.assert_allclose(v, e[k], rtol=1e-3, atol=1e-4, err_msg=k)


def test_every_stage_is_kept_and_a_refine_skips_the_placing(scene):
    o = dict(options(), keep_stages=True)
    init = S.problem(scene, o)[2]
    _, _, full = S.solve(scene, spans=[[2, 5]], o=o)
    assert {'start', 'depth_front', 'depth_behind', 'place', 'open', 'close'} <= set(full['_stages'])
    _, _, refine = S.solve(scene, spans=[[2, 5]], o=o, start=moved_state(init), mode='refine')
    assert set(refine['_stages']) == {'start', 'close'}
    np.testing.assert_allclose(refine['_stages']['start']['p'], moved_state(init)['p'])
    with pytest.raises(ValueError):
        S.solve(scene, spans=[[2, 5]], o=o, mode='refine')


def test_a_failing_candidate_never_wins_on_its_image_alone(scene):
    o = dict(options(), after_close=True, after_close_rules=['all', 'evidence'])
    _, _, plain = S.solve(scene, spans=[[2, 5]], o=o)
    labels = [c['candidate'] for c in plain['after_close']]
    assert len(labels) == 2

    def failing(label):
        seen = []

        def verdict(sv, sp):
            seen.append(1)
            return dict(verdict='fail' if len(seen) == labels.index(label) + 1 else 'pass')
        return verdict
    _, _, rec = S.solve(scene, spans=[[2, 5]], o=o, feasible=failing(plain['chosen']))
    assert rec['chosen'] != plain['chosen'] and 'no_feasible' not in rec
    _, _, rec = S.solve(scene, spans=[[2, 5]], o=o, feasible=lambda sv, sp: dict(verdict='fail'))
    assert rec['no_feasible'] and rec['chosen'] == plain['chosen'] and rec['feasible']['verdict'] == 'fail'
    _, _, rec = S.solve(scene, spans=[[2, 5]], o=dict(o, feasible_first=False), feasible=failing(plain['chosen']))
    assert rec['chosen'] == plain['chosen'] and rec['after_close'][labels.index(plain['chosen'])]['feasible']['verdict'] == 'fail'


def test_refinement_that_loses_a_verified_frame_restores_its_start(scene):
    o = dict(options(), keep_candidates=True)
    initial = S.problem(scene, o)[2]
    start = dict(R=initial['R'], p=initial['p'], rows=initial['rows'])
    calls = []

    def feasible(solver, spec):
        failed = len(calls) == 1
        calls.append(1)
        status = ['fail' if failed else 'pass'] * scene.T
        return dict(verdict='fail' if failed else 'pass',
                    assessment=dict(frames=list(range(scene.T)), checks={
                        'geometry': dict(status=status, conflicts=[])}, solved=not failed))

    solver, _, record = S.solve(scene, spec=spec(), o=o, start=start, mode='refine', feasible=feasible)
    assert record['kept_start'] and record['rejected_feasible']['verdict'] == 'fail'
    assert record['feasible']['verdict'] == 'pass' and 'rejected_refine' in record['_cands']
    actual = solver.result()
    for key in ('R', 'p', 'rows'):
        np.testing.assert_allclose(actual[key], start[key], atol=1e-5)
    with torch.no_grad():
        assert torch.isfinite(solver.terms('close')['contact']).all()


def test_wrist_acceptance_uses_the_solved_arm_not_the_body_only_elbow(hand):
    from obj_retarget.humanfit.handseq.measure import wrist_evidence
    from obj_retarget.humanfit.body import ELBOWS
    direction = hand.wrist_axes[2].numpy()
    bench = SimpleNamespace(body=SimpleNamespace(hands={'right': hand}),
                            poses=np.eye(4)[None], arm_joints=np.zeros((1, 55, 3)))
    bench.arm_joints[0, ELBOWS['right']] = .2 * direction
    data = dict(frame_ids=np.array([0]), rotation=np.eye(3)[None], position=np.zeros((1, 3)))
    tensor = lambda x: torch.tensor(x, dtype=torch.float32)
    arm = dict(shoulder=tensor(-.4 * direction)[None], elbow=tensor(-.2 * direction)[None],
               upper=tensor(.2), lower=tensor(.2))
    solver = SimpleNamespace(arm=arm, o={'arm_ik': True})
    assert wrist_evidence(bench, 'right', data, solver)['value'].max() < 1e-4
    assert wrist_evidence(bench, 'right', data)['value'].max() > 100


def test_the_verdict_reads_the_audit_tolerances():
    from obj_retarget.humanfit.handseq.run import judge
    n = 20
    m = dict(frames=np.arange(n), gap_mm=np.full((n, 2), 1.), skin_mm=np.zeros(n), flesh_mm=np.full(n, np.nan), crossing=np.zeros(n))
    assert judge(m, np.arange(n))['verdict'] == 'pass'
    m['gap_mm'][3, 1] = np.nan                                  # a contact not active there is no conflict
    assert judge(m, np.arange(n))['verdict'] == 'pass'
    m['skin_mm'][4:7] = 7.                                      # soft contact (past penetration_mm, within deep_mm)
    assert judge(m, np.arange(n))['verdict'] == 'border'
    m['gap_mm'][10:14, 0] = 25.                                 # a contact 25 mm off its region for four frames
    v = judge(m, np.arange(n))
    assert v['verdict'] == 'fail' and v['conflicts'] == [[10, 13, 'gap']]
    assert judge(m, np.arange(9))['verdict'] == 'border'        # outside the judged frames it does not count


def test_a_required_contact_off_its_region_weighs_more_until_met_or_reported(scene):
    """hold_contacts: a declared contact left off after the close stage gains weight where it is off and the close
    stage runs on; what stays off is reported, not hidden."""
    o = dict(options(), close_steps=0, contact_rounds=3, contact_steps=40, contact_ok_mm=3.)   # left where it was read
    one = S.Spec([dict(span=[2, 5], contacts=[dict(part='palm', region='*', mode='surface')], oppose=[])])
    plain, _, _ = S.solve(scene, spec=one, o=dict(o, contact_rounds=0))
    before = S.contact_gaps(plain)['c0']
    held, _, record = S.solve(scene, spec=one, o=o)
    after = S.contact_gaps(held)['c0']
    on = torch.isfinite(before)
    assert float(before[on].median()) > 3.                                     # the palm starts off the box
    assert record['contact_rounds'] >= 1 and float(held.contacts[0]['gain'][on].max()) > 1.
    assert float(after[on].median()) < float(before[on].median())
    assert set(record['contacts_off']) <= {'palm@*#0'}
    if record['contacts_off']:
        assert record['contacts_off']['palm@*#0']['median_mm'] > 3.


def test_a_hold_template_keeps_one_grip_through_flipped_readings(scene):
    """Two readings of a held hand turned 160 deg (a reader's palm/back flip): with the hold's shared template the hand
    stays one grip on the object (little turn travelled); every frame's distance from the template is a term."""
    import copy
    flipped = copy.copy(scene)
    flipped.readings = [list(r) for r in scene.readings]
    turn = Rotation.from_euler('y', 160, degrees=True).as_matrix()
    for t in (3, 4):
        flipped.readings[t] = [dict(r, R_cam=r['R_cam'] @ turn) for r in scene.readings[t]]
    hold = S.Spec([dict(span=[1, 6], contacts=[dict(part='palm', region='*', mode='surface')], oppose=[], still=True)])
    o = dict(options(), close_steps=80)
    _, _, loose = S.solve(flipped, spec=hold, o=dict(o, w_template=0.))
    solver, _, held = S.solve(flipped, spec=hold, o=dict(o, w_template=1., template_deg=3., template_mm=3.))
    with torch.no_grad():
        assert 'template' in solver.terms('close')
    a, b = loose['holds'][0], held['holds'][0]
    assert b['turn_travel_deg'] < a['turn_travel_deg'] and b['turn_off_mean_max_deg'] < 10., (a, b)


def test_a_hold_the_image_moves_off_its_grip_is_reported_strained(scene):
    """The readings carry the hand 4 cm along the box over a 'hold' (a slide declared as a hold): the hold keeps one
    grip, and the stretches the image holds the hand away from it are reported (strained), not hidden; a hand that
    really keeps still reports none."""
    import copy
    hold = S.Spec([dict(span=[1, 6], contacts=[dict(part='palm', region='*', mode='surface')], oppose=[], still=True)])
    o = dict(options(), close_steps=80, w_template=1., template_deg=3., template_mm=3.)
    solver, _, _ = S.solve(scene, spec=hold, o=o)
    report = solver.template_report(run=2, cost_hands=.05)[0]
    assert report['place_off_mean_max_mm'] < 3. and report['strained'], report             # pulled flat, yet reported
    steady = copy.copy(scene)
    steady.readings = [list(scene.readings[3]) for _ in scene.readings]
    solver, _, record = S.solve(steady, spec=hold, o=o)
    report = solver.template_report(run=2, cost_hands=.05)[0]
    assert record['holds'][0]['grip'] == 'template' and not report['strained'], report


def test_strained_hold_without_image_readings_has_a_json_report():
    import json

    hidden = np.full(T, np.nan)
    rotation = torch.eye(3)
    position = torch.tensor([.02, 0, 0])
    solver = SimpleNamespace(o=dict(template_deg=3., template_mm=3.), mm=.001,
                             scene=SimpleNamespace(frames=np.arange(T)),
                             template_segments=[torch.ones(T, dtype=torch.bool)],
                             templates=[dict(seg=0, omega=torch.zeros(3), R0=rotation, p=torch.zeros(3))],
                             free_offsets=hidden, image_offsets=lambda: hidden,
                             posed=lambda: (rotation.repeat(T, 1, 1), position.repeat(T, 1)))
    rows = S.Solver.template_report(solver)
    assert rows[0]['strained'] == [[0, T - 1, 0., 20., None]]
    json.dumps(rows, allow_nan=False)


def test_held_contacts_stop_where_they_would_carry_the_hand_off_the_image(hand):
    """The readings show the hand 8 cm off a 6 cm box while its line says the palm touches it: the required contact's
    extra weight drags the hand onto the box only as far as the image allows (contact_image_hands); past that the
    contact stays off and is reported as refused by the image (the line and the image disagree)."""
    from obj_retarget.humanfit.objects import Geometry
    box = trimesh.creation.box(extents=[.06, .06, .06])
    pose = np.repeat(np.c_[np.eye(3), [0., 0., .5]][None], T, 0)
    K = np.repeat(np.array([[500., 0, 320], [0, 500, 240], [0, 0, 1.]])[None], T, 0)
    R = np.repeat(Rotation.from_euler('x', 90, degrees=True).as_matrix()[None], T, 0)
    p = np.c_[np.zeros(T), np.full(T, -.11), np.zeros(T)]
    rows = np.zeros((T, 15, 3))
    with torch.no_grad():
        _, j = hand.place(*(torch.as_tensor(a, dtype=torch.float32) for a in (rows, R, p)), 1.)
    uv = (j.numpy()[:, S.OPENPOSE] + pose[:, None, :, 3]) @ K[0].T
    readings = [[dict(rows=rows[t], R_cam=R[t], uv=uv[t, :, :2] / uv[t, :, 2:], model='exact')] for t in range(T)]
    far = S.Scene(hand, 1., Geometry(box.vertices, box.faces), pose, K, readings, name='far')
    line = S.Spec([dict(span=[1, 6], contacts=[dict(part='palm', region='*', mode='surface')], oppose=[])])
    o = dict(options(), close_steps=40, contact_rounds=3, contact_steps=40, contact_ok_mm=1., gap_mm=20.)   # a soft contact:
    free, _, loose = S.solve(far, spec=line, o=o)                                             # met by the extra weight
    held, _, braked = S.solve(far, spec=line, o=dict(o, contact_image_hands=.02))
    off = lambda sv: float(np.nanmedian(sv.image_offsets()[1:7]))
    assert off(held) < off(free), (off(held), off(free))
    assert any(v['image_refused'] > 0 for v in braked['contacts_off'].values()), braked['contacts_off']
    assert all(v['image_refused'] == 0 for v in loose.get('contacts_off', {}).values()), loose.get('contacts_off')


def test_a_line_that_pulls_the_hand_off_the_image_is_reported(scene):
    """A line whose contact the readings' hand does not make (the palm on a box the image shows it 2 cm off, met by the
    close stage moving the hand) shows in the record's line_cost; the same hand with its contact already where the image
    puts it costs nothing."""
    line = S.Spec([dict(span=[1, 6], contacts=[dict(part='palm', region='*', mode='surface')], oppose=[])])
    solver, spec, record = S.solve(scene, spec=line, o=dict(options(), close_steps=80))
    cost = solver.line_cost(spec, hands=.05, run=2)
    assert cost and cost[0]['segment'] == 0 and record['line_cost'] == solver.line_cost(spec), (cost, record['line_cost'])
    free = S.Spec([dict(span=[1, 6], contacts=[], oppose=[])])
    solver, spec, _ = S.solve(scene, spec=free, o=dict(options(), close_steps=80))
    assert not solver.line_cost(spec, hands=.05, run=2)


def test_a_hold_on_control_points_is_one_grip_through_shaky_and_flipped_readings(scene):
    """Readings that shiver a few degrees frame to frame over a hold, one of them flipped: with control points
    (template_ctrl_frames) the hold has no frame of its own, so it stays one grip that turns little."""
    import copy
    rng = np.random.default_rng(0)
    shaky = copy.copy(scene)
    shaky.readings = [[dict(r, R_cam=r['R_cam'] @ Rotation.from_rotvec(rng.normal(0, np.radians(4), 3)).as_matrix())
                       for r in rs] for rs in scene.readings]
    shaky.readings[4] = [dict(r, R_cam=r['R_cam'] @ Rotation.from_euler('y', 160, degrees=True).as_matrix())
                         for r in shaky.readings[4]]
    hold = S.Spec([dict(span=[1, 6], contacts=[dict(part='palm', region='*', mode='surface')], oppose=[], still=True)])
    solver, _, record = S.solve(shaky, spec=hold, o=dict(options(), close_steps=80, w_template=1., template_ctrl_frames=3))
    assert any('ctrl' in t for t in solver.templates)
    assert record['holds'][0]['turn_travel_deg'] < 5. and record['holds'][0]['turn_off_mean_max_deg'] < 5., record['holds']


def test_candidates_are_scored_on_one_reading_set(scene):
    """A candidate's own re-seated flips do not lower its evidence score: every candidate counts the same turn
    readings (all, less the frames any compared candidate re-seated)."""
    solver, _, _ = S.solve(scene, spec=spec(), o=dict(options(), close_steps=5))
    plain = S.evidence_score(solver).sum()
    solver.turned = torch.zeros(scene.T, dtype=torch.bool, device=solver.omega.device)
    solver.turned[2:5] = True
    assert abs(S.evidence_score(solver).sum() - plain) < 1e-6                 # its own mask is not used for the score
    assert S.evidence_score(solver, S.common_skip([solver])).sum() <= plain + 1e-6


def test_a_hold_whose_palm_the_image_slides_is_reported_incompatible(hand):
    """Readings that carry the hand 6 cm along a box over 1.3 s, declared one hold: whatever the solver makes of it,
    the hold check (one fixed palm against the image over time) finds it incompatible and the agent gets the flag;
    readings that stay put do not."""
    from obj_retarget.humanfit.objects import Geometry
    from obj_retarget.humanfit.handseq import checks as CH
    from obj_retarget.humanfit.handseq import run as RUN
    n = 40
    box = trimesh.creation.box(extents=[.06, .06, .06])
    pose = np.repeat(np.c_[np.eye(3), [0., 0., .5]][None], n, 0)
    K = np.repeat(np.array([[500., 0, 320], [0, 500, 240], [0, 0, 1.]])[None], n, 0)
    R = np.repeat(Rotation.from_euler('x', 90, degrees=True).as_matrix()[None], n, 0)
    rows = np.zeros((n, 15, 3))
    hold = S.Spec([dict(span=[2, 37], contacts=[dict(part='palm', region='*', mode='surface')], oppose=[], still=True)])
    states = {}
    for name, x in (('slide', np.linspace(-.03, .03, n)), ('steady', np.zeros(n))):
        p = np.c_[x, np.full(n, -.05), np.zeros(n)]
        with torch.no_grad():
            _, j = hand.place(*(torch.as_tensor(a, dtype=torch.float32) for a in (rows, R, p)), 1.)
        uv = (j.numpy()[:, S.OPENPOSE] + pose[:, None, :, 3]) @ K[0].T
        readings = [[dict(rows=rows[t], R_cam=R[t], uv=uv[t, :, :2] / uv[t, :, 2:], model='exact')] for t in range(n)]
        sc = S.Scene(hand, 1., Geometry(box.vertices, box.faces), pose, K, readings, name=name)
        solver, spec, record = S.solve(sc, spec=hold, o=dict(options(), close_steps=60, w_template=1., template_ctrl_frames=15))
        report = RUN.hold_consistency(sc, solver, spec, 30.)
        states[name] = report['events'][0]['state']
        record['hold_consistency'] = report
        flags = CH.record_flags(record, dict(span=[2, 37], contact='palm @ *'), 0, np.arange(n))
        states[name + '_flag'] = any(f['what'] == 'hold_incompatible' for f in flags)
    assert states['slide'] == 'incompatible' and states['slide_flag'], states
    assert states['steady'] != 'incompatible' and not states['steady_flag'], states


def test_turn_spins_a_hand_about_its_palm_on_the_face_under_it_and_nowhere_else(tmp_path, monkeypatch):
    """handseq turn: a hand whose turn on the object is wrong where the readings cannot set it, turned by the agent
    about its palm: round the face's normal under the palm (one axis on the object), + clockwise as the camera sees it;
    the frames outside the range and the other hand stay."""
    from types import SimpleNamespace
    from obj_retarget.humanfit import keys
    from obj_retarget.humanfit.handseq import run, solver as S
    local = np.random.default_rng(0).normal(0, .03, (21, 3))           # a rigid stand-in for the hand's joints

    class Hand:
        def place(self, rows, R, p, s):
            j = torch.einsum('bij,kj->bki', R, torch.as_tensor(local, dtype=R.dtype)) + p[:, None]
            return None, j

    class Geo:                                                          # the object's face z = 0, normal +z
        def surface(self, n):
            g = np.linspace(-.5, .5, int(np.sqrt(n)))
            x, y = np.meshgrid(g, g)
            return np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]

        def normal(self, points):
            return np.tile([0., 0., 1.], (len(points), 1))

    n = 10
    poses = np.tile(np.eye(4), (n, 1, 1)); poses[:, 2, 3] = 2.         # the object 2 ahead: the camera's ray is +z
    bench = SimpleNamespace(body=SimpleNamespace(hands=dict(left=Hand())), s=1., poses=poses, geo=Geo())
    monkeypatch.setattr(keys, 'open_bench', lambda path, device: ({}, bench))
    solve = tmp_path / 'solve'; solve.mkdir()
    R = np.tile(np.eye(3), (n, 1, 1)); p = np.tile([.1, .0, .05], (n, 1))
    np.savez(solve / 'left.npz', frame_ids=np.arange(n), rotation=R, position=p, rows=np.zeros((n, 15, 3)), valid=np.ones(n, bool))
    np.savez(solve / 'right.npz', frame_ids=np.arange(n), rotation=R, position=p, rows=np.zeros((n, 15, 3)), valid=np.ones(n, bool))
    with pytest.raises(ValueError, match='new folder'):
        run.turn(tmp_path, solve, solve, 'left', 3, 6, 90., device='cpu')
    record = run.turn(tmp_path, solve, tmp_path / 'out', 'left', 3, 6, 90., device='cpu')
    z = np.load(tmp_path / 'out' / 'left.npz')
    assert record['turned'] == 4 and record['axis_spread_deg'] == 0.
    assert np.allclose(z['rotation'][[0, 1, 2, 7, 8, 9]], R[[0, 1, 2, 7, 8, 9]]) and np.allclose(z['position'][:3], p[:3])
    spin = Rotation.from_rotvec([0, 0, np.pi / 2]).as_matrix()          # +z: the face's normal, toward the camera's ray
    assert np.allclose(z['rotation'][3:7], spin, atol=1e-6)
    centre = (local[S.OPENPOSE][[0, 1, 5, 9, 13, 17]].mean(0) + p[0])
    assert np.allclose(z['position'][3:7], spin @ (p[0] - centre) + centre, atol=1e-6)   # about the palm's centre
    assert (tmp_path / 'out' / 'right.npz').is_file() and (tmp_path / 'out' / 'turn.json').is_file()


def test_solve_options_override_the_video_preset(tmp_path, monkeypatch):
    """--options over run.VIDEO: a key the preset sets (touch_share) is overridden; it used to fail as a duplicate
    keyword before the bench was even opened."""
    from obj_retarget.humanfit.handseq import run
    from obj_retarget.humanfit import keys

    def opened(*a, **k):
        raise RuntimeError('the bench is opened: the options merged')
    monkeypatch.setattr(keys, 'open_bench', opened)
    with pytest.raises(RuntimeError, match='options merged'):
        run.solve(tmp_path, tmp_path / 'lines.json', tmp_path / 'out', options={'touch_share': .5})
