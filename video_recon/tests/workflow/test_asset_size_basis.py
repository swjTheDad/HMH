"""What the asset's size rests on, the proportions a fit could not verify, and vertex ids bound to their mesh: the
judgments of the automatic asset stage as functions that render nothing, on the CPU."""
import json
from pathlib import Path

import numpy as np
import pytest

from obj_retarget.asset_fit import correct, scene_fit, size_basis, vertex_ids
from obj_retarget.asset_fit.calibrate import GATES

SETTINGS = dict(correct.SETTINGS)


def rest(**change):
    """A fitted rest's contact report: it ends on its support and its view sizes it."""
    return dict(dict(kind='static', mode='rest', support='floor', lean=None, implied=1., gap=0., gap_sigma=0., penetration=0.,
                     sigma=.01), **change)


def held():
    return dict(kind='frame', mode=None, support=None, lean=None, implied=None, penetration=0., sigma=.01)


def size(**change):
    return dict(dict(start=.05, shared=.05, per_video={}, disagree=[], no_consensus=False, fitted=False), **change)


# ------------------------------------------------------------------------------------------ the size a contact implies
def test_a_rest_implies_the_size_at_which_it_touches_its_support_along_its_own_rays():
    """The camera is 2 above the floor; the object's lowest points hover 0.5 above it at the depth map's size. Slid
    along their rays until the first touches, they are 2 / 1.5 as far: the object is that much bigger."""
    eye, top, up = np.array([0., 2., 0.]), np.zeros(3), np.array([0., 1., 0.])
    points = np.array([[0., .5, 3.], [.4, .5, 3.2], [0., 1.2, 3.]])
    assert size_basis.implied(points, eye, top, up) == pytest.approx(2 / 1.5)
    # a camera in the support's plane (or below it) sees no ray descend to it: the size and the distance trade off
    assert size_basis.implied(points, np.array([0., 0., 0.]), top, up) is None
    torch = pytest.importorskip('torch')
    as_t = lambda x: torch.as_tensor(x, dtype=torch.float64)
    assert size_basis.implied(as_t(points), as_t(eye), as_t(top), as_t(up)) == pytest.approx(2 / 1.5)


def test_the_size_starts_from_the_videos_that_agree_and_says_when_none_do():
    one = size_basis.start(dict(a=[1.02, 1.04]), GATES['max_spread'])
    assert one['factor'] == pytest.approx(1.03) and one['basis'] and not one['disagree'] and not one['no_consensus']
    none = size_basis.start({}, GATES['max_spread'])                         # no fitted rest implies a size
    assert none['factor'] == 1. and not none['basis'] and none['sizes'] == {}
    three = size_basis.start(dict(a=[1.], b=[1.02], c=[1.3]), GATES['max_spread'])
    assert three['disagree'] == ['c'] and three['factor'] == pytest.approx(1.01) and three['sizes']['c']['disagrees']
    two = size_basis.start(dict(a=[.8], b=[1.2]), GATES['max_spread'])      # two videos far apart: no majority
    assert two['no_consensus'] and two['disagree'] == [] and two['factor'] == pytest.approx(1.)
    assert all(r['no_consensus'] for r in two['sizes'].values())


# ------------------------------------------------------------------------------------------------------ the verdict
def test_no_still_frame_leaves_the_size_unverified_and_the_audit_says_what_to_do():
    """The object is in a hand all along: every fitted frame moves, nothing touches a surface. The size is the depth
    map's, never verified, and the finding routes to a contact frame or a recorded limitation."""
    contacts = {f'v_m{i}': held() for i in range(5)}
    basis = size_basis.build(contacts, set(contacts), {}, SETTINGS, size())
    assert (basis['verdict'], basis['source'], basis['basis'], basis['fitted']) == ('unverified', 'depth', [], False)
    assert 'not fitted' in basis['reason']
    found = size_basis.findings(basis)
    assert [f['id'] for f in found] == ['size-basis'] and found[0]['severity'] == 'high'
    assert 'calibration edit' in found[0]['route'] and 'limitation' in found[0]['route']
    # an earlier record, fitted without a basis: the same verdict, and the finding carries how far the size drifted
    drifted = size_basis.build(contacts, set(contacts), {}, SETTINGS, size(shared=.0597, fitted=None))
    assert drifted['verdict'] == 'unverified' and drifted['fitted'] and 'x1.194' in drifted['reason']


def test_a_fitted_rest_on_its_support_verifies_the_size_and_a_held_out_or_floating_one_does_not():
    contacts = dict(v_s1=rest(), v_s2=rest(gap=.2, gap_sigma=20.), v_s3=rest(), v_m1=held())
    basis = size_basis.build(contacts, {'v_s1', 'v_s2', 'v_m1'}, {}, SETTINGS, size(shared=.052, fitted=True),
                             agreement=dict(v_s1=.9, v_s2=.9, v_s3=.9), sources=dict(v_s1='v', v_s2='v', v_s3='v', v_m1='v'))
    assert basis['verdict'] == 'verified' and basis['source'] == 'contact' and basis['basis'] == ['v_s1']
    assert any('v_s2' in r and 'does not end on its support' in r for r in basis['refused'])
    assert 'v_s3' not in [s['set'] for s in basis['samples']]               # held out: the size was not fitted on it
    assert size_basis.findings(basis) == []
    # a request that says the segment is held by a hand: its support gives no basis
    assert size_basis.build(dict(v_s1=rest()), {'v_s1'}, dict(v_s1='held'), SETTINGS, size())['verdict'] == 'unverified'


def test_a_contact_measured_in_a_pose_the_image_does_not_confirm_is_no_basis():
    """The size-only fallback fits the size on a frame that failed the outline gate; a rest posed on its side still
    'ends on its support'. Under the IoU floor and with its outline off, its contact sizes nothing."""
    contacts = dict(v_s1=rest())
    off = size_basis.build(contacts, {'v_s1'}, {}, SETTINGS, size(shared=.07, fitted=True), dict(v_s1=.6), dict(v_s1=.068))
    assert off['verdict'] == 'unverified' and off['source'] == 'contact' and off['unconfirmed'] == ['v_s1']
    found = size_basis.findings(off)
    assert [f['id'] for f in found] == ['size-basis-image'] and found[0]['sets'] == ['v_s1']
    # a thin object: a low IoU at a right pose, its outline close: the pose is confirmed
    thin = size_basis.build(contacts, {'v_s1'}, {}, SETTINGS, size(), dict(v_s1=.55), dict(v_s1=.03))
    assert thin['verdict'] == 'verified'
    # a reviewed solution chose this pose from the object's structure: the silhouette's numbers are recorded, not a veto
    reviewed = size_basis.build(contacts, {'v_s1'}, {}, SETTINGS, size(given=True), dict(v_s1=.24), dict(v_s1=.24))
    assert reviewed['verdict'] == 'verified' and reviewed['source'] == 'reviewed' and reviewed['samples'][0]['iou'] == .24
    # one confirmed rest is enough; the other is named
    two = size_basis.build(dict(v_s1=rest(), v_s2=rest()), {'v_s1', 'v_s2'}, {}, SETTINGS, size(),
                           dict(v_s1=.6, v_s2=.8), dict(v_s1=.07, v_s2=.07))
    assert two['verdict'] == 'verified' and two['basis'] == ['v_s2'] and two['unconfirmed'] == ['v_s1']


def test_two_videos_whose_rests_imply_different_sizes_are_a_conflict_not_an_average():
    first = size_basis.start(dict(a=[.8], b=[1.2]), GATES['max_spread'])
    contacts = dict(a_s1=rest(), b_s1=rest())
    basis = size_basis.build(contacts, set(contacts), {}, SETTINGS,
                             size(per_video=first['sizes'], no_consensus=first['no_consensus'], fitted=True))
    assert basis['verdict'] == 'conflict' and basis['no_consensus']
    found = size_basis.findings(basis)
    assert [f['id'] for f in found] == ['size-no-consensus'] and found[0]['severity'] == 'high'
    assert 'registration' in found[0]['route'] and 'average' in found[0]['route']


def record(tmp_path, contacts, sets, **more):
    """A scene-fit calibration record as the judgments read it (no mesh, no scene: nothing is rendered)."""
    (tmp_path / 'task.json').write_text(json.dumps(dict(sources=[dict(id='v')])))
    value = dict(dict(schema='asset-fit-scene-fit/v1', task=str(tmp_path / 'task.json'), sets=sets, contacts=contacts,
                      size=dict(start=.05, shared=.0597, per_video={}, disagree=[]), misfaced=[], decisions={},
                      plan_content={}, options={}, boards=[],
                      set_agreement={s['id']: dict(role=s.get('role', 'fit'), generated=dict(iou=.9), calibrated=dict(iou=.9))
                                     for s in sets}), **more)
    path = tmp_path / 'calibration.json'
    path.write_text(json.dumps(value))
    return path


def test_an_acceptance_carries_the_size_verdict_and_the_shape_decision_stays_what_it_was(tmp_path):
    """No still frame: the correction is still judged on its held-out frame (accept), and the acceptance says the
    size is unverified, so no reader takes the published number for a measurement."""
    sets = [dict(id=f'v_m{i}', source='v', kind='frame', role='holdout' if i == 3 else 'fit') for i in range(4)]
    path = record(tmp_path, {s['id']: held() for s in sets}, sets)
    out = correct.accept(str(path), [s for s in sets if s['role'] == 'fit'], {}, tmp_path / 'acceptance.json', SETTINGS)
    got = json.loads(Path(out).read_text())
    assert got['decision'] == 'accept' and got['size'] == 'unverified'
    assert got['size_basis']['source'] == 'depth' and got['size_basis']['fitted']        # an older record: it drifted
    assert set(got['checks']['image']) == {s['id'] for s in sets}
    # the same record of a newer fit that carries its own basis is read, not derived again
    carried = dict(size_basis.build({}, set(), {}, SETTINGS, size()), reason='as the fit wrote it')
    path = record(tmp_path, {s['id']: held() for s in sets}, sets, size_basis=carried)
    assert size_basis.of(json.loads(path.read_text()))['reason'] == 'as the fit wrote it'


def test_an_older_record_without_a_contact_report_is_not_read_as_having_no_contact(tmp_path):
    sets = [dict(id='v_s1', source='v', kind='static', role='fit')]
    contacts = dict(v_s1=dict(kind='static', support='floor', lean=None))            # the support's name only
    per_video = dict(v=dict(factor=1., sets=[1.], disagrees=False, no_consensus=False))
    path = record(tmp_path, contacts, sets, size=dict(start=.05, shared=.055, per_video=per_video, disagree=[]))
    basis = size_basis.of(json.loads(path.read_text()))
    assert basis['verdict'] == 'verified' and basis['source'] == 'contact' and basis['basis'] == ['v_s1']


def test_a_finite_support_must_reach_the_bearing_surface_before_its_pose_sizes_the_asset(tmp_path):
    key = 'v_s1'
    sets = [dict(id=key, source='v', kind='static', role='fit')]
    legacy = dict(inference='named_bearing', components=[dict(over_support=False)])
    path = record(tmp_path, {key:rest(stability=legacy)}, sets,
                  size_basis=dict(basis=[key], verdict='verified'))
    calibration = json.loads(path.read_text())
    unknown = size_basis.of(calibration)
    assert unknown['verdict'] == 'unverified' and 'not measured' in unknown['refused'][0]
    new = calibration['contacts'][key]['stability']
    new['bearing_over_support'] = False
    missed = size_basis.of(calibration)
    assert missed['verdict'] == 'unverified' and 'outside the finite support' in missed['refused'][0]
    new['bearing_over_support'] = True
    crossing = size_basis.of(calibration, refresh=True)
    assert crossing['verdict'] == 'verified' and crossing['basis'] == [key]


# -------------------------------------------------------------------------------- proportions nobody could verify
def test_a_single_video_reports_the_change_its_fit_asked_for_instead_of_dropping_it():
    """One video, one fit, nothing to fit without: the section keeps its generated size, and the factor the images
    asked for is reported with the verdict, not thrown away."""
    plan = dict(parts=[dict(name='body', range=[0, 1], measure='chords', directions=[0, 1])])
    value, verdict, reason = scene_fit.decide([1.254], plan['parts'][0], GATES, .1)
    assert (value, verdict) == (None, 'insufficient')
    decisions = {'body.y': dict(fits=[1.254], verdict=verdict, reason=reason, value=value),
                 'body.x': dict(fits=[1.008], verdict='insufficient', reason=reason, value=None),
                 'body.z': dict(fits=[1.2, .9, 1.3], verdict='not_significant', reason='', value=None)}
    wanted = scene_fit.unverified_changes(decisions, plan, GATES)
    assert [(w['name'], w['verdict']) for w in wanted] == [('body.y', 'insufficient')]
    assert wanted[0]['value'] == pytest.approx(1.254) and wanted[0]['fits'] == 1
    from obj_retarget.asset_fit import audit
    found = audit.scene_findings(dict(decisions=decisions, size=dict(disagree=[]), boards=['/x/decisions.jpg']), plan)
    assert [f['id'] for f in found] == ['proportion-unverified:body.y']
    assert 'x1.254' in found[0]['message'] and found[0]['boards'] == ['/x/decisions.jpg'] and 'limitation' in found[0]['route']


def test_views_not_poses_are_what_a_fit_of_few_videos_goes_without():
    """Three rests of one pose seen by one camera show one side: leaving one out removes no evidence. Poses whose
    viewing directions (in the object's frame) differ by more than distinct_deg are different views."""
    turn = lambda deg: np.array([np.sin(np.radians(deg)), 0., np.cos(np.radians(deg))])
    same = scene_fit.views({0: turn(0), 1: turn(3), 2: turn(8)}, [0, 1, 2], 15.)
    assert len(set(same.values())) == 1 and scene_fit.subsets(sorted(set(same.values())), 8, 1 / 3) == []
    round_it = scene_fit.views({k: turn(40 * k) for k in range(4)}, [0, 1, 2, 3], 15.)
    assert len(set(round_it.values())) == 4
    assert len(scene_fit.subsets(sorted(set(round_it.values())), 8, 1 / 3)) == 4        # each view left out once
    value, verdict, reason = scene_fit.decide([1.12, 1.11, 1.13, 1.12, 1.10], dict(name='body'), GATES, .1, by='view')
    assert verdict == 'change' and 'every view' in reason
    # the fit reports such a change as unverified and keeps the generated size: views of one video share their bias
    plan = dict(parts=[dict(name='body', range=[0, 1], measure='chords', directions=[0, 1])])
    row = dict(fits=[1.213, 1.258, 1.24, 1.087, 1.185], verdict='unverified', reason=reason, value=None, by='view')
    wanted = scene_fit.unverified_changes({'body.y': row}, plan, GATES)
    assert wanted[0]['verdict'] == 'unverified' and wanted[0]['lo'] == 1.087 and wanted[0]['hi'] == 1.258


# ---------------------------------------------------------------------------------- vertex ids bound to their mesh
def boxes(tmp_path):
    """A box and the same box 'edited': its vertices in another order, with a vertex added on its bottom face."""
    import trimesh
    old = trimesh.creation.box(extents=[.4, .3, .25]).subdivide()
    V0, F0 = np.asarray(old.vertices, float), np.asarray(old.faces, int)
    order = np.random.default_rng(0).permutation(len(V0))
    V1 = np.vstack([V0[order], [[0.013, 0.021, V0[:, 2].min()]]])            # one new vertex in the bottom face
    back = np.argsort(order)
    F1 = back[F0]
    a, b = tmp_path / 'old.obj', tmp_path / 'new.obj'
    trimesh.Trimesh(V0, F0, process=False).export(a)
    trimesh.Trimesh(V1, F1, process=False).export(b)
    return V0, F0, V1, F1, a, b


def test_vertex_ids_are_refused_on_another_mesh_and_mapped_by_coordinates_onto_an_edited_one(tmp_path):
    from obj_retarget.object_refinement.storage import sha
    V0, F0, V1, F1, old, new = boxes(tmp_path)
    bottom = np.flatnonzero(V0[:, 2] <= V0[:, 2].min() + 1e-9)
    rec = dict(vertex_ids=vertex_ids.bind(old, bottom.tolist(), [], len(V0)))
    assert vertex_ids.of(rec, sha(old), len(V0))[0] == bottom.tolist()
    with pytest.raises(ValueError, match='index mesh .* would name other points'):
        vertex_ids.of(rec, sha(new), len(V1))
    # the old numbers on the new mesh are other points: hardly any of them is on the bottom
    assert np.mean(np.isclose(V1[bottom, 2], V0[:, 2].min())) < .6
    # an older record keeps its ids in the fit's options: they index the mesh it published
    older = dict(options=dict(bearing=bottom.tolist(), exclude=[]), published_sha256=sha(old))
    assert vertex_ids.of(older, sha(old))[0] == bottom.tolist()
    with pytest.raises(ValueError, match='would name other points'):
        vertex_ids.of(older, sha(new))
    assert vertex_ids.of(dict(options=dict(bearing=None, exclude=[])), sha(new)) == (None, [])     # nothing stored
    # the edit maps them: every old vertex kept by its coordinates (parent: each new triangle's old one)
    moved = vertex_ids.moved(rec, sha(old), V0, F0, V1, F1, np.arange(len(F1)), 1e-9)
    assert np.allclose(V1[moved['bearing'], 2], V0[:, 2].min()) and len(moved['bearing']) == len(bottom)
    assert moved['counts']['bearing'] == dict(before=len(bottom), after=len(bottom), cut_away=0)
    bound = vertex_ids.carried(moved, new, len(V1), sha(old), 'an edit')
    assert vertex_ids.of(dict(vertex_ids=bound), sha(new), len(V1))[0] == moved['bearing']
    # an edit that removes what the object stands on is refused
    top_only = np.flatnonzero(V0[:, 2] > 0)
    with pytest.raises(ValueError, match='cuts away what the object stands on'):
        vertex_ids.moved(rec, sha(old), V0, F0, V0[top_only], np.zeros((0, 3), int), np.zeros(0, int), 1e-9)


def test_the_rim_a_cut_leaves_inside_a_region_belongs_to_it():
    """A triangle of the old surface split by the cut keeps its old triangle as parent: when that lay wholly in the
    region, its new corners do too."""
    old_faces = np.array([[0, 1, 2], [2, 1, 3]])
    index = np.array([0, 1, 2, 3, -1, -1])                                   # two new vertices
    faces = np.array([[0, 1, 4], [4, 1, 2], [2, 1, 5], [5, 1, 3]])
    parent = np.array([0, 0, 1, 1])
    assert vertex_ids.remap([0, 1, 2], index, faces, parent, old_faces, 4).tolist() == [0, 1, 2, 4]
    assert vertex_ids.remap([0, 1, 2, 3], index, faces, parent, old_faces, 4).tolist() == [0, 1, 2, 3, 4, 5]


# -------------------------------------------------------------------------------- one rest, one finding; the gate
def test_a_rest_sampled_several_times_is_one_finding():
    from obj_retarget.asset_fit.static_audit import rest_findings
    V = np.random.default_rng(0).normal(size=(50, 3))
    row = lambda k, **more: dict(dict(set=k, source='v', extent=1., problems=[], stability=dict(review_required=True)), **more)
    rows = [(row('v_s1'), V, None), (row('v_s2'), V + 1e-4, None), (row('v_s3'), V + .2, None),      # s3: another pose
            (row('v_s4', problems=['penetration']), V + .2, 'g1'), (row('v_s5'), V + .5, 'g1'),       # one verified group
            (row('w_s1', source='w'), V, None)]                                                        # another video
    found = rest_findings(rows)
    by_id = {f['id']: f['sets'] for f in found}
    assert by_id == {'static-support_stability:v_s1': ['v_s1', 'v_s2'], 'static-support_stability:v_s3': ['v_s3', 'v_s4', 'v_s5'],
                     'static-penetration:v_s4': ['v_s4'], 'static-support_stability:w_s1': ['w_s1']}
    assert 'sampled 2 times' in found[0]['message'] and all(f['severity'] == 'high' and 'P9' in f['route'] for f in found)


def test_the_outline_gate_is_a_share_of_the_objects_size_in_the_image():
    """The same share of a large object and of a small one, over the half pixel a mask's outline is traced to: 3 px
    on an object 200 px across (what the fixed gate was), 1.5 px on one 80 px across, and never under the half pixel
    however small the object. A request's number of pixels still takes its place where given."""
    assert correct.outline_limit(200., SETTINGS) == pytest.approx(3.)
    assert correct.outline_limit(80., SETTINGS) == pytest.approx(1.5)
    assert correct.outline_limit(400., SETTINGS) == pytest.approx(5.5)
    assert correct.outline_limit(8., SETTINGS) > .5
    assert correct.outline_limit(80., dict(SETTINGS, max_contour_px=6)) == 6.
    masks = np.zeros((2, 60, 80), np.uint8)
    masks[0, 10:40, 10:50] = 1
    masks[1, 20:26, 30:38] = 1
    slices = dict(v=(dict(masks=masks), {7: 0, 9: 1}))
    sets = [dict(id='big', source='v', representative=7), dict(id='small', source='v', representative=9)]
    diagonal = correct.diagonals(slices, sets)
    assert diagonal['big'] == pytest.approx(np.hypot(39, 29)) and diagonal['small'] == pytest.approx(np.hypot(7, 5))
    # the size-only fallback takes the frame whose outline is closest against its own limit, a rest first
    fits = dict(v=dict(rows=dict(big=dict(contour_px=2.), small=dict(contour_px=1.5))))
    dropped = dict(big='outline off', small='outline off')
    best, fallback = correct.size_only([dict(s, kind='static') for s in sets], fits, dropped, SETTINGS, diagonal)
    assert best['id'] == 'big'
    assert fallback['contour_over_limit'] == pytest.approx(2. / correct.outline_limit(diagonal['big'], SETTINGS))


# ------------------------------------------------------------------------------------------- seconds, not frames
def survey_clip(fps=30., stride=1, n=40):
    rgb = np.random.default_rng(0).integers(0, 255, (n, 48, 64, 3), dtype=np.uint8)
    masks = np.zeros((n, 48, 64), np.uint8)
    masks[:, 14:34, 20:44] = 1
    return dict(rgb=rgb, masks=masks, people=np.zeros_like(masks), frame_ids=np.arange(n) * stride,
                depth=np.full((n, 48, 64), 2., np.float32), reliable=masks.copy(), fps=np.array(fps))


def test_durations_follow_the_videos_frame_rate_and_the_observations_stride():
    from obj_retarget.asset_fit import survey, timing
    base = dict(survey.SETTINGS, min_area_px=100)
    same = survey.at_clock(base, survey_clip())
    assert (same['min_static_frames'], same['moving_gap']) == (5, 8)             # 30 fps, every frame: as they were
    fast = survey.at_clock(base, survey_clip(fps=60.))
    assert (fast['min_static_frames'], fast['moving_gap']) == (10, 16)           # the same sixth and quarter of a second
    sparse = survey.at_clock(base, survey_clip(stride=3))
    assert (sparse['min_static_frames'], sparse['moving_gap']) == (2, 8)         # rows 3 frames apart; gaps in source frames
    assert timing.rows(4, 30., 3) == 1 and timing.source_frames(10, 60.) == 20
    # a held-out frame's neighbours are those within a third of a second, at any frame rate
    cands = [dict(id='s', kind='static', area=9, representative=0, fps=60.)] + [
        dict(id=f'm{f}', kind='frame', area=5 + (f == 30), representative=f, fps=60.) for f in (15, 30, 45, 200, 300)]
    held_out, near = correct.held_frames(cands, SETTINGS)
    assert [c['id'] for c in held_out] == ['m30'] and sorted(c['id'] for c in near) == ['m15', 'm45']     # within 20 frames
    slow = [dict(c, fps=30.) for c in cands]
    assert correct.held_frames(slow, SETTINGS)[1] == []                                                    # 15 frames is far


def test_sparse_observations_still_link_neighbouring_samples_of_a_still_group():
    """Rows three source frames apart: the step between samples is one row, and a link between neighbours (3 frames)
    counts, where the fixed 4 rows and 8 frames left every group unknown."""
    from obj_retarget.asset_fit import static_groups, timing
    fps, stride = timing.clock(dict(frame_ids=np.arange(0, 60, 3)))
    step = timing.rows(static_groups.SETTINGS['step'], fps, stride)
    assert (fps, stride, step) == (30., 3, 1)
    assert max(timing.source_frames(static_groups.SETTINGS['max_gap'], fps), step * stride) == 8
    assert timing.rows(static_groups.SETTINGS['step'], 30., 12) == 1          # never less than one row


# ------------------------------------------------------------------------------------- frames that cannot be posed
def test_a_frame_without_reliable_depth_on_the_object_is_never_offered_and_the_search_says_where_to_look():
    from obj_retarget.asset_fit import survey
    obs = survey_clip()
    obs['reliable'][10:20] = 0                                               # the depth model marked nothing reliable
    obs['rgb'][12, 14:34, 20:44] = np.random.default_rng(1).integers(0, 255, (20, 24, 3))     # and frame 12 is the sharpest
    settings = survey.at_clock(dict(survey.SETTINGS, min_area_px=100), obs)
    rows = survey.frame_stats(obs, settings)
    assert rows[12]['depth_px'] == 0 and not survey.posable(rows[12], settings) and survey.posable(rows[0], settings)
    sets = survey.static_sets(rows, obs['masks'], 'v', settings)
    assert len(sets) == 1 and not 10 <= sets[0]['representative'] < 20
    # observations without a depth map refuse nothing (a programmatic clip)
    bare = {k: v for k, v in obs.items() if k not in ('depth', 'reliable')}
    assert all(survey.posable(r, settings) for r in survey.frame_stats(bare, settings))
    from obj_retarget.asset_fit.fit import ContourObjective, observed_depth
    objective = ContourObjective(dict(obs, K=np.repeat(np.eye(3)[None], len(obs['masks']), 0)), 12., 4.)
    assert observed_depth(objective, 0) == pytest.approx(2.)
    with pytest.raises(ValueError, match='no reliable pixel on the object.*Leave this frame out'):
        observed_depth(objective, 12)


# -------------------------------------------------------------------------------------------- the staged pipeline
def test_the_pipeline_passes_a_finer_body_grid_to_the_opening_and_the_person_scale_to_the_task(tmp_path):
    from obj_retarget.pipeline import compute, decisions
    assert compute.opening_args(dict(kind='opening', request='r.json')) == []
    assert compute.opening_args(dict(kind='opening', request='r.json', settings=dict(grid_step_mm=1.5))) == [
        '--settings', '{"grid_step_mm": 1.5}']
    human = tmp_path / 'episodes' / 'v' / 'human'
    human.mkdir(parents=True)
    np.savez(human / 'human_motion.npz', global_scale=np.array(.207))
    (human / 'result.json').write_text(json.dumps(dict(path=str(human / 'human_motion.npz'))))
    (tmp_path / 'episodes' / 'v' / 'state.json').write_text(json.dumps(dict(stages=dict(human=dict(result=str(human / 'result.json'))))))
    assert compute.person_scale(tmp_path, 'v') == dict(person_scale=pytest.approx(.207))
    assert compute.person_scale(tmp_path, 'w') == {}                         # no body registered: nothing is claimed
    request = tmp_path / 'request.json'
    request.write_text(json.dumps(dict(schema='asset-opening-request/v1')))
    reopen = lambda **edit: dict(id='r', target=dict(stage='asset'), edits=[dict(kind='opening', request=str(request), **edit)])
    assert decisions.edit_problems(reopen(settings=dict(grid_step_mm=1.5))) == []
    assert any('grid_step_mm' in p for p in decisions.edit_problems(reopen(settings=dict(grid_step_mm=-1))))
    assert any('may set only' in p for p in decisions.edit_problems(reopen(settings=dict(outside=.1))))


def test_the_openings_body_grid_is_humanfits_own():
    from obj_retarget.asset_fit import opening
    from obj_retarget.humanfit.pipeline import DEFAULTS
    assert opening.SETTINGS['grid_step_mm'] == DEFAULTS['grid_step_mm']
    assert opening.SETTINGS['grid_margin_mm'] == DEFAULTS['grid_margin_mm']
    assert opening.SETTINGS['grid_max_cells'] == DEFAULTS['grid_cells']


# ------------------------------------------------------------------------------- a contact frame a review asked for
def test_a_segment_the_request_names_gets_a_contact_frame_where_the_survey_found_no_rest():
    """The object is held all along, but the review saw it stand on the floor in frames 12-20 (a hand on it, the run
    too short for the survey): the request's rests entry adds the sharpest posable frame of that range as a still set;
    a range the survey already sampled adds nothing, and a range in which the object cannot be posed is refused."""
    from obj_retarget.asset_fit import survey
    obs = survey_clip()
    obs['people'][:, 14:34, 40:50] = 1                                       # a hand on the object in every frame
    obs['rgb'][:] = 128
    obs['rgb'][15, 14:34, 20:44] = np.random.default_rng(1).integers(0, 255, (20, 24, 3))        # frame 15 is sharpest
    obs['reliable'][18] = 0
    settings = survey.at_clock(dict(survey.SETTINGS, min_area_px=100), obs)
    rows = survey.frame_stats(obs, settings)
    assert survey.static_sets(rows, obs['masks'], 'v', settings) == []       # touched everywhere: the survey has no rest
    request = dict(rests=[dict(video='v', frames=[12, 20], mode='rest', support='floor'),
                          dict(video='v', frames=[30, 35], mode='held'), dict(video='w', frames=[0, 5], mode='rest')])
    found = correct.contact_frames(rows, [], 'v', settings, request)
    assert [(c['id'], c['kind'], c['representative'], c['touched']) for c in found] == [('v_r1', 'static', 15, True)]
    assert found[0]['requested'] == dict(frames=[12, 20], mode='rest', support='floor')
    from obj_retarget.asset_fit.support_roles import mode_of, support_of
    assert mode_of(request, found[0]) == 'rest' and support_of(request, found[0]) == 'floor'     # the entry holds it
    sampled = [dict(id='v_s1', representative=14)]
    assert correct.contact_frames(rows, sampled, 'v', settings, request) == []
    obs['reliable'][12:21] = 0
    with pytest.raises(ValueError, match='no frame there can be posed'):
        correct.contact_frames(survey.frame_stats(obs, settings), [], 'v', settings, request)
    assert correct.contact_frames(rows, [], 'v', settings, None) == []


def test_part_colours_never_stop_an_asset_too_thin_to_show_its_faces():
    """An object a few pixels wide shows hardly any face often enough to sample: one part with the colour of what
    was seen, instead of an error that stops the asset stage."""
    from obj_retarget.asset_fit import colors
    lab = np.full((40, 3), np.nan)
    lab[:4] = [[60., 5., -3.]] * 4
    counts = np.r_[np.full(4, 9), np.zeros(36, int)]
    adjacency = np.c_[np.arange(39), np.arange(1, 40)]
    centres, label, seen = colors.assign(lab, counts, adjacency, 'auto', colors.SETTINGS)
    assert centres.shape == (1, 3) and (label == 0).all() and seen.sum() == 4
    assert np.allclose(centres[0], [60. * colors.SETTINGS['lightness_weight'], 5., -3.])
    centres, label, seen = colors.assign(lab, np.zeros(40, int), adjacency, 'auto', colors.SETTINGS)
    assert centres.shape == (1, 3) and not seen.any() and np.isfinite(centres).all()
