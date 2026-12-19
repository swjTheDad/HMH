"""The object's print in the solve and the repair: a mark seen in the image pulls its feature there and turns its face
toward the camera; the repair's windows run from where the print agrees to where it agrees again (or a static
interval's end); its sequences of keys turn the object least between them."""
import numpy as np
from scipy.spatial.transform import Rotation


def marks_for(frame, local, normal, pixels, size=10., n=3, K=None):
    K = np.array([[100., 0, 50], [0, 100, 50], [0, 0, 1]]) if K is None else K
    return dict(frame=np.array([frame]), local=np.array([local], float), normal=np.array([normal], float),
                pixels=np.array([pixels], float), size=np.array([size]), weight=np.ones(1), name=np.array(['label']),
                K=np.repeat(K[None], n, 0), world_to_camera=np.repeat(np.eye(4)[None], n, 0))


def test_a_mark_pulls_its_feature_where_it_shows_and_its_face_toward_the_camera():
    from obj_retarget.object_refinement.solver import mark_residual
    pose = np.eye(4); pose[2, 3] = 2.                               # the object 2 in front of the camera
    marks = marks_for(1, [0, 0, -.1], [0, 0, -1], [50, 50])         # its feature faces the camera, seen at the centre
    camera = np.repeat(pose[None], 3, 0)
    assert np.allclose(mark_residual(camera, marks, .25, .2), 0)
    shifted = camera.copy(); shifted[:, 0, 3] = .05                 # 2.6 px right: about a size's quarter
    assert abs(mark_residual(shifted, marks, .25, .2)[0, 0]) > .5
    turned = camera.copy(); turned[:, :3, :3] = Rotation.from_euler('y', 180, degrees=True).as_matrix()
    r = mark_residual(turned, marks, .25, .2)                       # half turned: the feature on the far face, same pixel
    assert np.allclose(r[0, :2], 0, atol=1e-6) and r[0, 2] > 4      # only the face tells


def test_score_counts_marks_only_when_given():
    from obj_retarget.object_refinement.solver import DEFAULTS, score
    world = np.repeat(np.eye(4)[None], 3, 0); world[:, 2, 3] = 2.
    world[:, :3, :3] = Rotation.from_euler('y', 180, degrees=True).as_matrix()
    rows = [dict(iou=.8)] * 3; none3 = np.zeros((0, 3), int); none4 = np.zeros((0, 4), int)
    plain = score(world, rows, np.ones(3), 1., 30., none3, none4, DEFAULTS)
    marked = score(world, rows, np.ones(3), 1., 30., none3, none4, DEFAULTS, marks=marks_for(1, [0, 0, -.1], [0, 0, -1], [50, 50]))
    assert plain['marks'] == 0. and marked['marks'] > 0. and marked['total'] > plain['total']


def test_repair_windows_run_from_agreement_to_agreement_or_a_rest():
    from obj_retarget.object_refinement.repair import windows
    present = list(range(76, 105))
    record = dict(features=dict(label=[dict(frame=f, state='present' if f in present else 'not_detected') for f in range(154)]))
    check = dict(label=dict(elsewhere=list(range(76, 84)) + [97, 98, 99, 100, 101, 102, 103, 104], away=[], unseen=list(range(58, 66))))
    static = [[0, 53], [130, 153]]
    # the first stretch starts after the rest it follows, ends where the label agrees again (84); the second starts
    # where it last agrees (96) and takes the closing rest whole
    assert windows(check, record, 154, static, [], 6) == [[54, 84], [96, 153]]
    assert windows(dict(label=dict(elsewhere=[], away=[], unseen=[])), record, 154, static, [], 6) == []
    inside = dict(features=dict(label=[dict(frame=f, state='present' if f == 135 else 'not_detected') for f in range(154)]))
    assert windows(dict(label=dict(elsewhere=list(range(140, 146)), away=[], unseen=[])), inside, 154, static, [], 6) == [[130, 153]]
    # contradicted inside the closing rest, last agreeing at 135 in it: the window takes the rest whole


def test_cube_turns_are_the_24_rotations():
    from obj_retarget.object_refinement.repair import cube
    turns = cube()
    assert len(turns) == 24 and all(np.isclose(np.linalg.det(T), 1) for T in turns)
    assert len({tuple(np.round(T, 6).ravel()) for T in turns}) == 24


def test_sequences_turn_least_between_keys_and_rank_each_end():
    from obj_retarget.object_refinement.repair import sequences
    n = 30; poses = np.repeat(np.eye(4)[None], n, 0)
    z = dict(camera_to_world=np.repeat(np.eye(4)[None], n, 0), poses_camera=poses)
    yaw = lambda d: np.r_[np.c_[Rotation.from_euler('y', d, degrees=True).as_matrix(), np.zeros(3)], [[0, 0, 0, 1]]]
    keyed = {10: [(0., yaw(40)), (0., yaw(40 - 180))], 20: [(.05, yaw(80)), (0., yaw(80 - 180))]}
    ends = [(25, yaw(90)), (25, yaw(-90))]
    ranked = sequences(z, 0, 29, keyed, ends, 1.)
    cost, best = ranked[0]
    # the start (0 deg) turns to 40 and 80 and ends at 90: the keys' alike poses would turn 140 deg at once
    assert np.allclose(best[10], yaw(40)) and np.allclose(best[20], yaw(80)) and np.allclose(best[25], yaw(90))
    assert len(ranked) == 2 and ranked[1][0] > cost


def test_line_art_strokes_join_into_one_patch_with_the_strokes_colour():
    import cv2
    from obj_retarget.object_refinement.identity import distinct_patches
    image = np.full((120, 120, 3), (140, 160, 180), np.uint8)                 # cardboard
    for a, b in (((40, 40), (80, 80)), ((80, 40), (40, 80)), ((40, 90), (80, 90))):  # an X and a stroke under it
        cv2.line(image, a, b, (60, 70, 80), 2)
    region = np.ones((120, 120), bool)
    apart = distinct_patches(image, region, 15., 120)                        # the X and the stroke under it apart
    joined, = distinct_patches(image, region, 15., 120, close=6)             # one patch: the whole logo
    assert len(apart) == 2 and np.ptp(joined['corners'][:, 1]) > 50
    assert np.linalg.norm(joined['lab'] - cv2.cvtColor(np.uint8([[[60, 70, 80]]]), cv2.COLOR_BGR2LAB)[0, 0]) < 20


def test_a_key_turns_about_a_mesh_axis_through_the_object_centre():
    from obj_retarget.object_refinement.repair import turned
    pose = np.eye(4); pose[:3, :3] = Rotation.from_euler('x', 30, degrees=True).as_matrix(); pose[:3, 3] = [.1, .2, 2.]
    centre = np.array([.05, -.02, .3])
    out = turned(pose, centre, 2, 90.)
    assert np.allclose(out[:3, :3] @ centre + out[:3, 3], pose[:3, :3] @ centre + pose[:3, 3])     # the centre stays
    assert np.isclose(np.degrees(Rotation.from_matrix(pose[:3, :3].T @ out[:3, :3]).magnitude()), 90.)
    assert np.allclose(pose[:3, :3].T @ out[:3, :3] @ [0, 0, 1], [0, 0, 1])                       # about the mesh's own z


def test_flow_puts_a_cast_corner_where_the_texture_went_and_back():
    from obj_retarget.object_refinement import flow as F
    K = np.repeat(np.array([[100., 0, 50], [0, 100, 50], [0, 0, 1]])[None], 2, 0)
    poses = np.repeat(np.eye(4)[None], 2, 0); poses[:, 2, 3] = 2.
    poses[1, 0, 3] = .02                                                     # the object moves 1 px right
    local = np.array([[0., 0., 0.]])
    start = np.array([[50., 50.]]); end = np.array([[51., 50.]])
    flow = dict(frame=np.array([0]), start=start, end=end, points={0: start, 1: end}, forward=np.array([0]),
                backward=np.array([0]), sigma=3.)
    rows = [dict(flow_local=local), dict(flow_local=local)]                 # the start and the end cast: one surface point
    c = F.correspondences(rows, flow, poses, K)
    assert sorted(c['frame'].tolist()) == [0, 1] and np.allclose(F.residuals(rows, flow, poses, K), 0, atol=1e-9)
    still = poses.copy(); still[1] = still[0]                                # a model that does not move: the point stays
    assert np.allclose(sorted(F.residuals(rows, flow, still, K)), [0., 1.], atol=1e-6)   # a pixel short of where it went


def priors_for(vertices, relations, n):
    """A stand-in for EnvironmentPriors: vertices and relations (normal, offset, active, kind, maximum, ids, name, and the
    declared motion of a contact)."""
    from types import SimpleNamespace
    rows = []
    for r in relations:
        active = np.zeros(n, bool); active[r['frames'][0]:r['frames'][1] + 1] = True
        rows.append(dict(name=r['name'], kind=r['kind'], normal=np.asarray(r['normal'], float), offset=float(r.get('offset', 0.)),
                         active=active, maximum=r.get('maximum'), ids=np.arange(len(vertices)), motion=r.get('motion')))
    return SimpleNamespace(vertices=np.asarray(vertices, float), relations=rows)


def box_vertices():
    import trimesh
    v = trimesh.creation.box(extents=[.4, .3, 1.]).vertices
    return v - [0, v[:, 1].max(), 0]                       # bottom face at y = 0, the box above it (y down)


def test_a_rest_needs_a_face_down_or_an_edge_against_a_wall_not_a_corner():
    from obj_retarget.object_refinement import support
    V = box_vertices(); n = 3
    floor = dict(name='floor', kind='barrier', normal=[0, -1, 0], frames=[0, n - 1])
    wall = dict(name='wall', kind='gap', normal=[-1, 0, 0], offset=.28, maximum=.004, frames=[0, n - 1])   # on its +x side
    behind = dict(name='behind', kind='gap', normal=[1, 0, 0], offset=.5, maximum=.004, frames=[0, n - 1])   # on its -x side
    flat = np.repeat(np.eye(4)[None], n, 0)
    edge = flat.copy(); edge[:, :3, :3] = Rotation.from_euler('z', 15, degrees=True).as_matrix()   # rolled onto a bottom edge
    edge[:, :3, 3] = [0, -(V @ edge[0, :3, :3].T)[:, 1].min() * -1, 0]      # seated: lowest point on the floor
    edge[:, 1, 3] = -(V @ edge[0, :3, :3].T)[:, 1].max()
    corner = flat.copy(); corner[:, :3, :3] = Rotation.from_euler('xz', [12, 15], degrees=True).as_matrix()
    corner[:, 1, 3] = -(V @ corner[0, :3, :3].T)[:, 1].max()
    lean = flat.copy(); lean[:, :3, :3] = Rotation.from_euler('z', 60, degrees=True).as_matrix()  # past its centre: it leans
    lean[:, 1, 3] = -(V @ lean[0, :3, :3].T)[:, 1].max()
    against = dict(wall, offset=float((V @ lean[0, :3, :3].T)[:, 0].max()))                  # the wall at its top edge
    stands = lambda poses, rel: support.residual(poses, support.plan(priors_for(V, rel, n), poses, [[0, n - 1]], np.ones(n, bool)))[0]
    assert np.allclose(stands(flat, [floor]), 0)                            # a face down
    assert stands(edge, [floor]).max() > 1                                  # free, on an edge: it would fall
    assert stands(edge, [floor, wall]).max() > 1                            # its centre inside the edge: it falls back flat
    assert np.allclose(stands(lean, [floor, against]), 0)                   # an edge down, leaning on the wall
    assert stands(lean, [floor, behind]).max() > 1                          # leaning away from a wall: on nothing
    assert stands(corner, [floor, wall]).max() > 1                          # a corner, even leaning


def test_a_long_box_leaning_like_a_ladder_stands_on_its_bottom_end():
    """Past 45 deg a long side points most down, and that side's edge nearest the wall is the top one, against the wall:
    asked down, it laid the box flat. The foot is the lowest edge, the bottom end's edge toward the wall."""
    import trimesh
    from obj_retarget.object_refinement import support
    V = trimesh.creation.box(extents=[.12, .6, .12]).vertices
    V = V - [0, V[:, 1].max(), 0]; n = 2                                    # standing on its end, the end at y = 0 (y down)
    poses = np.repeat(np.eye(4)[None], n, 0); poses[:, :3, :3] = Rotation.from_euler('z', 50, degrees=True).as_matrix()
    poses[:, 1, 3] = -(V @ poses[0, :3, :3].T)[:, 1].max()
    floor = dict(name='floor', kind='barrier', normal=[0, -1, 0], frames=[0, n - 1])
    wall = dict(name='wall', kind='gap', normal=[-1, 0, 0], offset=float((V @ poses[0, :3, :3].T)[:, 0].max()), maximum=.004,
                frames=[0, n - 1])
    plan = support.plan(priors_for(V, [floor, wall], n), poses, [[0, n - 1]], np.ones(n, bool))
    row = plan['rest'][0]
    assert row['shape'] == 'edge' and row['lean'] == ['wall']
    assert np.allclose((row['local'] @ poses[0, :3, :3].T + poses[0, :3, 3])[:, 1], 0, atol=1e-9)   # its two corners on the floor
    assert np.allclose(support.residual(poses, plan)[0], 0)


def test_a_box_tipped_onto_one_bottom_edge_or_its_bevel_is_not_on_a_face():
    from obj_retarget.object_refinement import support
    V = box_vertices(); n = 2
    bevel = V.copy(); edge = (np.isclose(V[:, 0], .2)) & (np.isclose(V[:, 1], 0))   # its +x bottom edge bevelled 3 cm
    bevel[edge] = [.2, -.03, 0] * np.array([1, 1, 0]) + V[edge] * [0, 0, 1]
    bevel = np.r_[bevel, V[edge] - [.03, 0, 0]]
    floor = dict(name='floor', kind='barrier', normal=[0, -1, 0], frames=[0, n - 1])
    def tipped(shape, deg):
        poses = np.repeat(np.eye(4)[None], n, 0); poses[:, :3, :3] = Rotation.from_euler('z', deg, degrees=True).as_matrix()
        poses[:, 1, 3] = -(shape @ poses[0, :3, :3].T)[:, 1].max()
        return poses, support.plan(priors_for(shape, [floor], n), poses, [[0, n - 1]], np.ones(n, bool))
    poses, plan = tipped(V, 25)                                            # clearly its bottom: the far corners cost,
    values = support.residual(poses, plan)[0]                              # but never more than the cap however far up
    assert 4 < values.max() <= support.SUPPORT['cap'] and plan['rest'][0]['shape'] == 'face'
    for shape, deg in ((V, 43), (bevel, 45)):                              # on one bottom edge; with the bevel face down:
        poses, plan = tipped(shape, deg)                                   # the bottom and a side point down alike, so
        assert not plan['rest'] and plan['unclear'][0]['interval'] == [0, n - 1]   # which it stands on is not the pose's to say
        assert not len(support.residual(poses, plan)[0])                   # reported, not pulled
        rest = support.report(priors_for(shape, [floor], n), poses, [[0, n - 1]])['rests'][0]
        assert rest['unclear'] and not rest['down'] and rest['next_deg'] - rest['face_deg'] < support.SUPPORT['margin']


def test_a_rest_is_judged_at_its_far_corners_not_beside_its_lowest_point():
    from obj_retarget.object_refinement import support
    z = np.linspace(-.5, .5, 21)                        # long bottom edges sagging 2 mm in the middle: hull points all along
    sag = np.stack([np.r_[np.full(21, -.2), np.full(21, .2)], np.tile(.002 * (1 - (2 * z) ** 2), 2), np.tile(z, 2)], 1)
    V = np.r_[box_vertices(), sag]; n = 2
    floor = dict(name='floor', kind='barrier', normal=[0, -1, 0], frames=[0, n - 1])
    tilted = np.repeat(np.eye(4)[None], n, 0)
    tilted[:, :3, :3] = Rotation.from_euler('x', np.degrees(np.arctan(.04)), degrees=True).as_matrix()   # far end 4 % up
    tilted[:, 1, 3] = -(V @ tilted[0, :3, :3].T)[:, 1].max()
    plan = support.plan(priors_for(V, [floor], n), tilted, [[0, n - 1]], np.ones(n, bool))
    heights = -(plan['rest'][0]['local'] @ tilted[0, :3, :3].T + tilted[0, :3, 3])[:, 1]
    assert heights.max() > .035                                             # the far corners are measured, not a point 18 cm on
    assert support.residual(tilted, plan)[0].max() > 1
    flat = np.repeat(np.eye(4)[None], n, 0); flat[:, 1, 3] = -V[:, 1].max()
    stands = lambda poses: support.residual(poses, support.plan(priors_for(V, [floor], n), poses, [[0, n - 1]], np.ones(n, bool)))[0]
    assert np.allclose(stands(flat), 0)
    afloat = flat.copy(); afloat[:, 1, 3] -= .05                            # flat, 5 % of its length above the floor
    assert stands(afloat).min() > 1                                          # every support point costs, the lowest too
    hover = flat.copy(); hover[:, 1, 3] -= .02                              # every corner within slack, but not touching
    assert np.isclose(stands(hover).max(), support.bounded((.02 - .01) / .01, support.SUPPORT['cap']))   # its lowest point costs
    sunk = flat.copy(); sunk[:, 1, 3] += .03                                 # 3 % of its length into the floor
    assert stands(sunk).max() > 1                                            # as wrong as afloat
    rest = support.report(priors_for(V, [floor], n), sunk, [[0, n - 1]])['rests'][0]
    assert rest['sunk'] and not rest['down'] and rest['lowest_pct'] < -2
    held = flat.copy(); held[:, 1, 3] -= .5                                   # far above: held, or on what the scene lacks
    plan = support.plan(priors_for(V, [floor], n), held, [[0, n - 1]], np.ones(n, bool))
    assert not plan['rest'] and plan['floating'][0]['interval'] == [0, n - 1]
    assert support.report(priors_for(V, [floor], n), held, [[0, n - 1]])['rests'][0]['floating']


def test_a_settled_rest_carries_its_turn_into_the_frames_beside_it():
    from obj_retarget.object_refinement import support
    n = 20; world = np.repeat(np.eye(4)[None], n, 0); world[:, 0, 3] = np.arange(n) * .01      # moving along x
    world[10:13] = world[10]                                                                  # at rest 10-12
    pose = world[10].copy(); pose[:3, :3] = Rotation.from_euler('x', 10, degrees=True).as_matrix()
    free = np.ones(n, bool); free[10:13] = False                                              # the rest 10-12
    out = support.carried(world, (10, 12), pose, np.zeros(3), 4, free, cuts=[15])
    turns = [np.degrees(Rotation.from_matrix(P[:3, :3]).magnitude()) for P in out]
    assert np.allclose(turns[10:13], 10) and turns[9] > turns[8] > turns[7] > turns[6] > 0 and turns[5] == 0
    assert turns[13] > turns[14] > 0 and turns[15] == 0                                       # not across the cut at 15
    assert np.allclose(out[:, :3, 3], world[:, :3, 3])                                        # turned about its centre


def test_a_carried_turn_never_fails_a_frame_that_passed():
    from obj_retarget.object_refinement import support
    n = 20; world = np.repeat(np.eye(4)[None], n, 0); world[10:13] = world[10]
    pose = world[10].copy(); pose[:3, :3] = Rotation.from_euler('x', 10, degrees=True).as_matrix()
    free = np.ones(n, bool); free[10:13] = False
    angle = lambda P: np.degrees(Rotation.from_matrix(P[:3, :3]).magnitude())
    valid = lambda f, P: angle(P) <= 3.                                     # stand-in: more than 3 deg goes through a wall
    out = support.carried(world, (10, 12), pose, np.zeros(3), 4, free, valid=valid)
    assert all(angle(out[f]) <= 3. for f in range(n) if free[f])            # every moving frame still passes
    assert np.isclose(angle(out[9]), 10 * .896 / 4, atol=1e-3)              # the nearest takes a quarter of its share


def test_joined_correspondences_keep_the_image_regions_of_the_set_that_has_them():
    from obj_retarget.object_refinement.source import join
    guided = dict(frame=np.array([0, 1]), local=np.zeros((2, 3)), pixels=np.array([[1., 2], [3, 4]]), weight=np.ones(2),
                  depth=np.zeros(2), K=np.eye(3), segments=np.array([[[1., 2], [1, 2]], [[0, 0], [9, 9]]]),
                  lines=np.array([False, True]), boxes=np.zeros((2, 4)))
    flow = dict(frame=np.array([2]), local=np.ones((1, 3)), pixels=np.array([[5., 6]]), weight=np.ones(1))
    out = join(guided, flow)
    assert len(out['segments']) == len(out['lines']) == len(out['boxes']) == len(out['frame']) == 3
    assert np.allclose(out['segments'][2], [[5, 6], [5, 6]]) and not out['lines'][2] and not out['boxes'][2].any()
    assert 'segments' not in join(flow, flow)                               # nothing to keep where no set has them


def test_a_pivot_is_held_only_where_the_agent_declared_no_slip():
    from obj_retarget.object_refinement import support
    V = box_vertices(); n = 2
    contact = dict(name='floor_contact', kind='gap', normal=[0, -1, 0], maximum=.004, frames=[0, 1])
    poses = np.repeat(np.eye(4)[None], n, 0); poses[1, 0, 3] = .05        # slid 5 cm along the floor
    still = poses.copy(); still[1] = still[0]
    for motion in ('pinned', 'rolling'):                                  # declared not to slip: the solve holds it
        plan = support.plan(priors_for(V, [dict(contact, motion=motion)], n), poses, [], np.ones(n, bool))
        values, frames = support.residual(poses, plan)
        assert len(plan['pivot']) == 1 and frames.tolist()[0] == [0, 1]
        assert np.isclose(np.abs(values).max(), support.bounded(.05 / plan['slide'], plan['cap']))
        assert np.allclose(support.residual(still, plan)[0], 0)
    for motion in (None, 'sliding'):                                      # a drag, or nothing said: measured, not held
        priors = priors_for(V, [dict(contact, motion=motion)], n)
        plan = support.plan(priors, poses, [], np.ones(n, bool))
        assert not plan['pivot'] and not len(support.residual(poses, plan)[0])
        slide = support.report(priors, poses, [])['slides'][0]
        assert slide['motion'] == motion and np.isclose(slide['rate_pct'], 100 * .05 * 30 / 1.)   # 5 cm a frame of a 1 m box


def test_the_slide_scale_is_a_speed_not_a_distance_per_frame():
    """The same motion filmed at another frame rate costs the same: travel is measured against a rate per second."""
    from obj_retarget.object_refinement import support
    V = box_vertices(); contact = dict(name='floor_contact', kind='gap', normal=[0, -1, 0], maximum=.004, motion='pinned')
    costs = {}
    for fps in (15., 30., 60.):
        n = 2; poses = np.repeat(np.eye(4)[None], n, 0); poses[1, 0, 3] = .6 / fps        # 0.6 lengths a second
        priors = priors_for(V, [dict(contact, frames=[0, 1])], n); priors.fps = fps
        plan = support.plan(priors, poses, [], np.ones(n, bool))
        costs[fps] = np.abs(support.residual(poses, plan)[0]).max()
        assert np.isclose(support.report(priors, poses, [])['slides'][0]['rate_pct'], 60.)
    assert np.isclose(costs[15.], costs[30.]) and np.isclose(costs[30.], costs[60.])


def test_a_registered_patch_is_found_again_by_its_look_even_at_the_image_edge():
    import cv2
    from obj_retarget.object_refinement.observations import match, OBSERVE
    rng = np.random.default_rng(0)
    image = np.full((120, 160), 140, np.float32)
    patch = np.full((40, 36), 140, np.float32)                              # print (smooth, as print is) with a margin
    patch[10:30, 9:27] = cv2.GaussianBlur(rng.uniform(40, 240, (20, 18)).astype(np.float32), (5, 5), 0)
    feature = dict(patch_gray=patch, patch_corners=np.float32([[9, 10], [27, 10], [27, 30], [9, 30]]))
    for x, y in ((50, 40), (60, 94)):                                       # the second runs off the bottom edge's search
        frame = image.copy(); frame[y:y + 20, x:x + 18] = patch[10:30, 9:27]
        guess = np.float32([[x - 4, y + 3], [x + 14, y + 3], [x + 14, y + 23], [x - 4, y + 23]])   # where the flow put it
        found = match(cv2.GaussianBlur(frame, (3, 3), 0), guess, feature, OBSERVE)
        assert found is not None and found['correlation'] > .8
        assert np.allclose(found['centre'], [x + 9, y + 10], atol=1.5)


def test_observing_after_the_last_feature_was_removed_binds_an_empty_record(tmp_path, monkeypatch):
    """identity remove of the last feature says "observe again": that must give a valid record with no marks, bound
    to the identity, so the solves and repair keys read no marks instead of a stale identity."""
    import json
    import cv2
    import pytest
    from obj_retarget.object_refinement import identity, observations, session
    video = tmp_path / 'clip.mp4'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'), 30, (128, 96))
    for _ in range(3):
        writer.write(np.zeros((96, 128, 3), np.uint8))
    writer.release()
    np.savez(tmp_path / 'observations.npz', K=np.tile(np.eye(3), (3, 1, 1)), masks=np.zeros((3, 48, 64), np.uint8),
             people=np.zeros((3, 48, 64), np.uint8))
    record = tmp_path / 'surface_identity' / 'identity.json'
    record.parent.mkdir()
    record.write_text(json.dumps(dict(schema='object-surface-identity/v1', features=[])))
    (tmp_path / 'surface_observations.json').write_text(json.dumps(dict(
        features={'gone': []}, source_scale=2., inputs=dict(identity=dict(sha256='stale')))))
    monkeypatch.setattr(session, 'inputs', lambda root: ({}, dict(video=str(video), observations=str(tmp_path / 'observations.npz'))))
    monkeypatch.setattr(identity, 'features', lambda root, scale: [])
    monkeypatch.setattr(identity, 'path', lambda root: record)
    with pytest.raises(ValueError, match='The surface identity changed'):
        observations.evidence(tmp_path)                  # the stale record, as repair keys met it
    out = observations.observe(tmp_path)
    assert out['states'] == {} and 'no registered feature' in out['note']
    kept, binding = observations.evidence(tmp_path)
    assert kept['features'] == {} and kept['source_scale'] == pytest.approx(2.) and binding['identity']
    assert observations.marks(tmp_path, 1., np.tile(np.eye(3), (3, 1, 1)), np.tile(np.eye(4), (3, 1, 1))) in (None, [])
    with pytest.raises(ValueError, match='by those names'):
        observations.observe(tmp_path, dict(features=['gone']))
