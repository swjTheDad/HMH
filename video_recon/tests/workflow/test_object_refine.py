"""The outer passes of the object solve, judged variable by variable (session.refine), on synthetic clips.

Each clip is one that cost a real session a whole round before anyone saw why, written without its video: a static
interval that cannot be made physical, an object dragged along the floor, an object standing on a base too small to count
as a face. A stand-in source gives every vertex's true image and an IoU that falls with the mean pixel error, so the
solve runs on the CPU.
"""
import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

from obj_retarget.object_refinement import session as S, support
from obj_retarget.object_refinement.solver import DEFAULTS, score, support_cost, timeline
from obj_retarget.workflow import object_environment as env

K1 = np.array([[500., 0, 320], [0, 500, 240], [0, 0, 1]])
FLOOR = .3                                                       # the floor is the plane y = FLOOR (camera y down)


def project(V, pose, K):
    X = V @ pose[:3, :3].T + pose[:3, 3]
    return X[:, :2] / X[:, 2:] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]


class Shown:
    """A stand-in for source.Source: each vertex's image at the true pose, and an IoU that falls with the mean pixel
    distance of the vertices from there (zero at `px` pixels)."""

    def __init__(self, V, truth, K, px=25.):
        self.V, self.truth, self.K, self.px = V, truth, K, px
        self.confidence = np.ones(len(truth))

    def evaluate(self, poses, frames=None):
        rows = []
        for f in (range(len(poses)) if frames is None else frames):
            target = project(self.V, self.truth[f], self.K[f])
            error = float(np.linalg.norm(project(self.V, poses[f], self.K[f]) - target, axis=1).mean())
            rows.append(dict(local=self.V, pixels=target, weight=np.ones(len(self.V)), iou=np.array(max(0., 1 - error / self.px))))
        return rows

    def error(self, poses):
        return np.array([np.linalg.norm(project(self.V, poses[f], self.K[f]) - project(self.V, self.truth[f], self.K[f]), axis=1).mean()
                         for f in range(len(poses))])


def priors(tmp_path, monkeypatch, mesh, n, relations, groups=None, fps=30., **spec):
    """Real environment priors over an empty scene whose up is -y, with a floor barrier and the given relations."""
    evidence = tmp_path / 'source.png'; evidence.write_bytes(b'synthetic source evidence')
    scene = tmp_path / 'scene.json'; scene.write_text('{}')
    empty = {'objects': [], 'coordinates': {'up_axis': [0., -1., 0.]}}
    monkeypatch.setattr(env, 'load_scene', lambda _: empty)
    monkeypatch.setattr('obj_retarget.scene.load_scene', lambda _: empty)
    floor = dict(normal=[0, -1, 0], point=[0, FLOOR, 0])
    rows = [dict(name='floor_barrier', kind='barrier', basis='synthetic', intervals=[[0, n - 1]], group='all', surface=floor)]
    rows += [dict(dict(basis='synthetic', surface=floor), **r) for r in relations]
    value = dict(schema='object-environment-priors/v1', units='motion_world', actually_viewed=True, reviewer='synthetic-test',
                 evidence=[dict(path=str(evidence), sha256=env.sha256(evidence))], scene=str(scene), scene_sha256=env.sha256(scene),
                 groups=groups or {}, relations=rows, **spec)
    cameras = np.repeat(np.eye(4)[None], n, 0)
    return env.EnvironmentPriors(value, mesh, 1., cameras, fps=fps), cameras


def refine(physics, cameras, source, world, static, fps=30., **options):
    n = len(world); inv = np.linalg.inv(cameras)
    mapping, second, third = timeline(n, static)
    active = mapping >= 0
    world = S.exact_project(world, physics, active, static)
    failed = set(physics.audit(inv @ world)['failed_frames'])
    return world, S.refine(world, np.array([f not in failed for f in range(n)]), original=world, cameras=cameras,
                           mapping=mapping, second=second, third=third, active=active, static=static, source=source,
                           auditor=physics, physics=physics, confidence=source.confidence, extent=physics.length, fps=fps,
                           options={**DEFAULTS, **options}, K=source.K,
                           stands=lambda w: support.plan(physics, w, static, active))


def box(extents=(.2, .1, .1)):
    mesh = trimesh.creation.box(extents=extents)
    for _ in range(2):
        mesh = mesh.subdivide()
    return mesh


def test_one_static_interval_that_cannot_be_physical_does_not_hold_back_the_other_frames(tmp_path, monkeypatch):
    """A carried box whose one rest was declared against a surface it cannot be on (its top within a band of the floor
    while no part may pass below it): no step makes those frames physical. They keep the poses they started from and
    are reported with the relation that fails; every other frame is solved as if they were not there."""
    mesh = box(); V = np.asarray(mesh.vertices); n = 50; rest = [20, 29]
    top = np.flatnonzero(V[:, 1] < -.04).tolist()                                    # its upper face (y down)
    physics, cameras = priors(tmp_path, monkeypatch, mesh, n, groups=dict(top=top), relations=[
        dict(name='impossible_rest', kind='gap', group='top', intervals=[rest], minimum=0., maximum=.004)])
    truth = np.repeat(np.eye(4)[None], n, 0)
    truth[:, 0, 3] = np.r_[np.linspace(-.3, 0, 20), np.zeros(10), np.linspace(0, .3, 20)]
    truth[:, 1, 3] = FLOOR - .05 - np.r_[np.linspace(.2, 0, 20), np.zeros(10), np.linspace(0, .2, 20)]   # lifted, down, lifted
    truth[:, 2, 3] = 2.
    source = Shown(V, truth, np.repeat(K1[None], n, 0))
    start = truth.copy(); start[:, 0, 3] += .02; start[:, 1, 3] -= .015                                  # the tracker: off by a tenth
    start[rest[0]:rest[1] + 1, :3, :3] = Rotation.from_euler('z', 25, degrees=True).as_matrix()        # and the rest given crooked
    start, out = refine(physics, cameras, source, start, [rest])
    world = out['world']; inside = np.zeros(n, bool); inside[rest[0]:rest[1] + 1] = True
    assert not out['valid'][inside].any() and out['valid'][~inside].all()
    assert np.array_equal(world[inside], start[inside])                               # kept exactly as they started
    assert any(t['accepted'] for row in out['history'] for t in row['trials'])       # the clip was solved, not refused
    before, after = source.error(start), source.error(world)
    assert after[~inside].mean() < .25 * before[~inside].mean()                       # the other 40 frames found the source
    assert out['history'][-1]['held_fixed'] == [rest]                                 # held fixed from then on, and
    beside = [16, 17, 18, 19, 30, 31, 32, 33]                                         # the frames beside them are not drawn to
    assert after[beside].max() < .25 * before[beside].mean()                          # their pose: they follow the source
    final = physics.audit(np.linalg.inv(cameras) @ world)
    (failure,) = S.physical_failures(final, physics.length, physics.tolerance)
    assert failure['interval'] == rest and failure['frames'] == 10
    assert [r['name'] for r in failure['relations']] == ['impossible_rest'] and failure['relations'][0]['worst_pct'] > 10
    assert 'frames 20-29' in failure['message'] and 'keep the poses they started from' in failure['message']


def test_a_step_that_one_frame_cannot_take_is_taken_by_the_others():
    world = np.repeat(np.eye(4)[None], 8, 0); candidate = world.copy(); candidate[:, 0, 3] = 1.
    out, kept = S.gate(world, candidate, [2, 6], groups=[np.arange(5, 8)])
    assert kept.tolist() == [False, False, True, False, False, True, True, True]     # frame 2, and the static interval of 6
    assert np.array_equal(out[kept], world[kept]) and np.array_equal(out[~kept], candidate[~kept])
    assert S.spans([0, 1, 2, 7, 9, 10]) == [[0, 2], [7, 7], [9, 10]]


def test_with_nothing_accepted_the_trajectory_with_fewer_unphysical_frames_is_kept():
    """A smooth-looking score must not bring back a parent with hundreds of frames under the floor."""
    assert not S.parent_preferred(parent=(254, 21.6), here=(15, 182.0))               # the initialized one, 15 reported
    assert S.parent_preferred(parent=(0, 3.), here=(0, 3.5))                          # as physical: the lower score
    assert S.parent_preferred(parent=(2, 9.), here=(5, 1.))


@pytest.mark.parametrize('fps', [15., 30., 60.])
def test_a_dragged_object_keeps_its_motion_unless_its_contact_is_declared_not_to_slip(tmp_path, monkeypatch, fps):
    """A box at rest, pushed 1.5 of its lengths along the floor in a second, at rest again; the solve starts at the truth
    with exact evidence. Nothing declared about the contact, or declared sliding: it stays there, at every frame rate.
    Declared pinned (which this motion is not), the solver's step holds the point and pulls the box off its true path:
    the declaration decides, not a guess."""
    from obj_retarget.object_refinement.solver import Constraints, solve_step
    from obj_retarget.object_refinement.source import pack
    mesh = box(); V = np.asarray(mesh.vertices); n = int(round(2 * fps)); t = np.arange(n) / fps
    truth = np.repeat(np.eye(4)[None], n, 0)
    truth[:, 0, 3] = np.clip(t - .5, 0, 1.) * 1.5 * .2 - .15; truth[:, 1, 3] = FLOOR - .05; truth[:, 2, 3] = 2.
    static = [[0, int(.4 * fps)], [int(1.6 * fps), n - 1]]
    source = Shown(V, truth, np.repeat(K1[None], n, 0))
    solved, stepped = {}, {}
    for motion in ('none', None, 'sliding', 'pinned'):                               # 'none': the support term switched off
        contact = dict(name='floor_contact', kind='gap', group='all', intervals=[[0, n - 1]], minimum=0., maximum=.004)
        physics, cameras = priors(tmp_path, monkeypatch, mesh, n, fps=fps, relations=[
            dict(contact, **({'motion': motion} if motion in ('sliding', 'pinned') else {}))])
        options = dict(support=0.) if motion == 'none' else {}
        start, out = refine(physics, cameras, source, truth.copy(), static, fps=fps, **options)
        solved[motion] = out['world'][:, 0, 3] / physics.length
        mapping, second, third = timeline(n, static)
        plan = support.plan(physics, start, static, np.ones(n, bool))
        proposed, _ = solve_step(start, cameras, pack(source.evaluate(start), source.K, source.confidence), physics.length, fps,
                                 mapping, second, third, Constraints(physics, start), dict(DEFAULTS, inner_evaluations=30, **options),
                                 support=plan)
        stepped[motion] = proposed[:, 0, 3] / physics.length
        assert len(plan['pivot']) == (len(plan['travel']) if motion == 'pinned' else 0) and plan['travel']
        slides = support.report(physics, truth, static)['slides']
        assert max(r['rate_pct'] for r in slides) == pytest.approx(150., rel=.02)     # the same speed at every frame rate
    for motion in (None, 'sliding'):                                                  # exactly the solve without the term:
        assert np.allclose(solved[motion], solved['none'], atol=1e-5)                 # nothing holds an undeclared contact
        assert np.allclose(stepped[motion], stepped['none'], atol=1e-5)
    assert np.abs(solved[None] - truth[:, 0, 3] / .2).max() < .03                     # on its path (the corners of its start
    assert np.abs(stepped['pinned'] - stepped['none']).max() > .01                    # and stop a little rounded); pinned:
                                                                                      # held where it was told to hold


def pedestal():
    """A wide low top on a small foot: its hull has four slanted facets from the foot's rim to the top's, each pointing
    more down than any real side, and the foot is too small to count as a face."""
    top = trimesh.creation.box(extents=[.5, .04, .5]); top.apply_translation([0, -.12, 0])
    foot = trimesh.creation.box(extents=[.06, .1, .06]); foot.apply_translation([0, -.05, 0])
    mesh = trimesh.util.concatenate([top.subdivide(), foot])
    return mesh


def test_an_object_on_a_small_base_is_not_pulled_onto_a_facet_of_its_hull(tmp_path, monkeypatch):
    mesh = pedestal(); V = np.asarray(mesh.vertices); n = 30; static = [[0, n - 1]]
    physics, cameras = priors(tmp_path, monkeypatch, mesh, n, relations=[])
    upright = np.repeat(np.eye(4)[None], n, 0); upright[:, 1, 3] = FLOOR; upright[:, 2, 3] = 2.5
    # Upright, the four facets point down alike: which one it stands on is not the pose's to say, and nothing is pulled.
    plan = support.plan(physics, upright, static, np.ones(n, bool))
    assert not plan['rest'] and plan['unclear'][0]['interval'] == static[0]
    assert support.stands(physics, upright, tuple(static[0])) is None
    rest = support.report(physics, upright, static)['rests'][0]
    assert rest['unclear'] and abs(rest['lowest_pct']) < 1                            # it does touch the floor
    # Tilted so that one facet is the clear choice (a pose error the outline can see): the support asks that facet down,
    # which is the object fallen over. The cost saturates and the outline decides: the solve goes back upright.
    tilt = np.eye(4); tilt[:3, :3] = Rotation.from_euler('z', 12, degrees=True).as_matrix()
    tilted = upright.copy(); tilted[:] = upright[0] @ tilt
    assert support.plan(physics, S.exact_project(tilted, physics, np.ones(n, bool), static), static, np.ones(n, bool))['rest']
    source = Shown(V, upright, np.repeat(K1[None], n, 0))
    start, out = refine(physics, cameras, source, tilted, static)
    angle = lambda P: float(np.degrees(Rotation.from_matrix(P[:3, :3]).magnitude()))
    assert angle(start[0]) == pytest.approx(12, abs=.1)
    assert angle(out['world'][0]) < 4                                                 # toward the source, not onto the facet
    assert source.error(out['world']).mean() < .4 * source.error(start).mean()
    assert out['score']['source'] <= out['start']['source']


def test_the_support_cost_is_bounded_and_does_not_grow_with_the_frames_a_rest_lasts(tmp_path, monkeypatch):
    mesh = box(); costs = {}
    for n in (20, 200):
        physics, cameras = priors(tmp_path, monkeypatch, mesh, n, relations=[])
        for name, deg in (('near', 8), ('far', 35)):                                  # tipped onto a bottom edge: a little, a lot
            world = np.repeat(np.eye(4)[None], n, 0)
            world[:, :3, :3] = Rotation.from_euler('z', deg, degrees=True).as_matrix(); world[:, 2, 3] = 2.
            world[:, 1, 3] = FLOOR - (np.asarray(mesh.vertices) @ world[0, :3, :3].T)[:, 1].max()
            plan = support.plan(physics, world, [[0, n - 1]], np.ones(n, bool))
            assert plan['rest']
            costs[n, name] = support_cost(world, plan)
            rows = [dict(iou=np.array(.8))] * n; mapping, second, third = timeline(n, [[0, n - 1]])
            total = score(world, rows, np.ones(n), physics.length, 30., second, third, DEFAULTS, support=plan)
            assert total['support'] == pytest.approx(DEFAULTS['support_score'] * costs[n, name])
            assert total['support'] <= DEFAULTS['support_score'] * DEFAULTS['support_rest'] * support.SUPPORT['cap'] ** 2
    assert costs[20, 'near'] == pytest.approx(costs[200, 'near']) and costs[20, 'far'] == pytest.approx(costs[200, 'far'])
    assert costs[200, 'far'] < 2 * costs[200, 'near']                                 # far off costs no more than the cap


def test_lengths_written_as_shares_of_the_object_mean_the_same_at_every_scene_scale(tmp_path, monkeypatch):
    """The same clip in a scene four times as large: bands, sigmas and the tolerance follow the object, so the same
    poses are physical or not and cost the same. Priors without the field read as they always did, in scene units."""
    verdicts = []
    for scale in (1., 4.):
        mesh = box(tuple(scale * e for e in (.2, .1, .1))); n = 4
        monkeypatch.setattr('tests.workflow.test_object_refine.FLOOR', .3 * scale)
        physics, cameras = priors(tmp_path, monkeypatch, mesh, n, lengths='object_length', relations=[
            dict(name='floor_contact', kind='gap', group='all', intervals=[[0, n - 1]], minimum=0., maximum=.02, surface=dict(
                normal=[0, -1, 0], point=[0, .3 * scale, 0]))])
        physics.relations[0]['offset'] = .3 * scale                                   # the barrier's floor at this scale too
        assert physics.tolerance == pytest.approx(.005 * .2 * scale) and physics.length == pytest.approx(.2 * scale)
        band = physics.relations[1]
        assert band['maximum'] == pytest.approx(.02 * .2 * scale) and band['sigma'] == pytest.approx(.015 * .2 * scale)
        assert physics.relations[0]['minimum'] == pytest.approx(-physics.tolerance)
        row = []
        for lift in (-.02, .004, .01, .03):                                           # of its length: through, on, in the band, off
            pose = np.eye(4); pose[1, 3] = (.3 - .05 - lift * .2) * scale; pose[2, 3] = 2. * scale
            m = physics.measure(0, pose, full=True)
            row.append((m['physical_valid'], round(m['environment_loss'], 6)))
        verdicts.append(row)
    assert verdicts[0] == verdicts[1] and [v for v, _ in verdicts[0]] == [False, True, True, False]
    mesh = box(); legacy, _ = priors(tmp_path, monkeypatch, mesh, 4, relations=[
        dict(name='floor_contact', kind='gap', group='all', intervals=[[0, 3]], minimum=0., maximum=.004)])
    assert legacy.tolerance == .001 and legacy.relations[1]['maximum'] == .004 and legacy.relations[1]['sigma'] == .003
    assert legacy.collision_sigma == .003 and legacy.collision_step == .001
    with pytest.raises(ValueError, match='lengths'):
        priors(tmp_path, monkeypatch, mesh, 4, relations=[], lengths='metres')
    with pytest.raises(ValueError, match='pinned, rolling or sliding'):
        priors(tmp_path, monkeypatch, mesh, 4, relations=[dict(name='c', kind='gap', group='all', intervals=[[0, 3]],
                                                             minimum=0., maximum=.004, motion='stuck')])


def test_static_contacts_join_priors_in_the_priors_own_lengths():
    statics = [dict(interval=[3, 9], frame=5, sample='s', contacts=[dict(scene_box='floor', vertices=[0, 1, 2], band=.004,
                                                                        surface=dict(normal=[0, -1, 0], point=[0, 0, 0]))])]
    scene = S.with_static_contacts(dict(schema='object-environment-priors/v1'), statics)
    shares = S.with_static_contacts(dict(schema='object-environment-priors/v1', lengths='object_length'), statics, length=.4)
    assert scene['relations'][0]['maximum'] == .004 and shares['relations'][0]['maximum'] == pytest.approx(.01)
    with pytest.raises(ValueError, match='object length'):
        S.with_static_contacts(dict(lengths='object_length'), statics)


def test_the_scene_hides_the_model_behind_it_only_where_the_mask_does_not_show_the_object(tmp_path):
    """A model half behind a scene box: the hidden half is no error when the mask does not show it, the model in front
    of the box is not hidden at all, and a hidden pixel the mask does show stays in the comparison."""
    from obj_retarget.object_refinement.source import Source, scene_hidden

    class Renderer:                                                   # a square of the model at depth 2 (or what is asked)
        w = h = 40
        depth = 2.
        def render(self, pose, K):
            mask = np.zeros((40, 40), np.uint8); mask[10:30, 10:30] = 1
            return mask, np.where(mask > 0, self.depth, 0.), None
    K = np.array([[40., 0, 20], [0, 40., 20], [0, 0, 1]])
    box_ = [(np.array([.5, 0, 1.5]), np.eye(3), np.array([.5, 1., .1]))]              # in front of the image's right half
    mask, depth, _ = Renderer().render(None, K)
    hidden = scene_hidden(box_, K, np.eye(4), mask, depth, .01)
    assert hidden[10:30, 21:30].all() and not hidden[10:30, 10:19].any() and not hidden[mask == 0].any()
    near = np.where(mask > 0, 1.2, 0.)                                                # the model in front of the box
    assert not scene_hidden(box_, K, np.eye(4), mask, near, .01).any()
    for inside in (1.405, 1.5, 1.605):                                                # in the box, or on its far face:
        assert not scene_hidden(box_, K, np.eye(4), mask, np.where(mask > 0, inside, 0.), .01).any()   # not behind it
    scene = dict(objects=[dict(name='panel', position=[.5, 0, 1.5], quaternion_wxyz=[1, 0, 0, 0],
                               geometry=dict(type='box', half_size=[.5, 1., .1]))])
    seen = np.zeros((1, 40, 40), np.uint8); seen[0, 10:30, 10:20] = 1                 # the mask: only the visible half
    obs = dict(masks=seen, people=np.zeros_like(seen), depth=np.full((1, 40, 40), 2.), reliable=np.ones_like(seen),
               K=K[None], c2w=np.eye(4)[None])
    vertices = np.array([[-.5, -.5, 0], [.5, .5, 0.]]); pose = np.eye(4); pose[2, 3] = 2.
    import obj_retarget.scene_depth as scene_depth
    boxes = scene_depth.scene_boxes
    try:
        scene_depth.scene_boxes = lambda _: box_
        occluded = Source(obs, Renderer(), tmp_path, 'with', vertices=vertices, scene=scene)
        plain = Source(obs, Renderer(), tmp_path, 'without', vertices=vertices)
    finally:
        scene_depth.scene_boxes = boxes
    row = occluded.evaluate(pose[None])[0]
    assert float(row['iou']) > .9 and int(row['scene_hidden']) > 150                  # the hidden half is no error
    assert float(plain.evaluate(pose[None])[0]['iou']) < .6                           # without the scene it was
    shown = dict(obs, masks=np.where(np.arange(40)[None, None, :] < 30, 1, 0).astype(np.uint8) * (seen * 0 + 1))
    shown['masks'][0] = 0; shown['masks'][0, 10:30, 10:30] = 1                        # the mask shows the whole square
    try:
        scene_depth.scene_boxes = lambda _: box_
        both = Source(shown, Renderer(), tmp_path, 'shown', vertices=vertices, scene=scene)
    finally:
        scene_depth.scene_boxes = boxes
    assert float(both.evaluate(pose[None])[0]['iou']) > .95                           # what the mask shows still counts


def test_an_edit_answers_for_the_frames_it_breaks_not_for_those_its_parent_had_wrong():
    """A run can carry a stretch no step made physical (reported): an edit elsewhere, or one that mends part of it, is
    not refused for what is still to do, only for a frame it newly breaks."""
    from obj_retarget.object_refinement.polish import newly_unphysical
    assert newly_unphysical([1, 2], [1]) == []                            # mended one of the parent's two
    assert newly_unphysical([1, 2], [1, 2]) == []                         # touched neither
    assert newly_unphysical([1, 2], [3]) == [3]                           # mended both and broke another
