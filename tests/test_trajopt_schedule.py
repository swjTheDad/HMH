"""Support schedule clean-up."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from human2robot.trajopt.schedule import (
    blend_grasp_transitions,
    blend_into_grasp,
    carry_grasp,
    intervals,
    merge_small_steps,
    swing_clearance,
    unattainable_targets,
)


def schedule():
    stance = np.ones((40, 2), bool)
    stance[10:14, 0] = False  # left: a shuffle that lands 1 cm away
    stance[20:30, 1] = False  # right: a real 20 cm step
    pos = np.zeros((40, 2, 3))
    pos[14:, 0, 0] = 0.01
    pos[20:30, 1, 0] = np.linspace(0, 0.2, 10)
    pos[30:, 1, 0] = 0.2
    return stance, pos, np.zeros((40, 2))


def test_intervals():
    assert intervals(np.array([0, 1, 1, 0, 1], bool)) == [(1, 3), (4, 5)]
    assert intervals(np.zeros(3, bool)) == []


def test_shuffle_is_merged_and_real_step_is_kept():
    stance, pos, yaw = schedule()
    merged, new_pos, _ = merge_small_steps(stance, pos, yaw, min_travel_m=0.05, min_yaw_rad=0.15)
    assert merged[:, 0].all()
    assert not merged[20:30, 1].any() and merged[:20, 1].all() and merged[30:, 1].all()
    assert np.all(np.diff(new_pos[9:15, 0, 0]) >= 0) and new_pos[14, 0, 0] == 0.01
    assert stance[10:14, 0].sum() == 0  # inputs are not modified


def test_a_turn_on_the_spot_is_a_step():
    stance, pos, yaw = schedule()
    yaw[14:, 0] = 0.4
    merged, _, _ = merge_small_steps(stance, pos, yaw, min_travel_m=0.05, min_yaw_rad=0.15)
    assert not merged[10:14, 0].any()


def test_swing_clearance_is_an_arc_and_zero_in_stance():
    stance, _, _ = schedule()
    c = swing_clearance(stance, apex_m=0.03)
    assert np.all(c[stance] == 0.0)
    arc = c[20:30, 1]
    assert arc.max() <= 0.03 and arc.max() > 0.029 and arc[0] > 0.005 and np.allclose(arc, arc[::-1])


def test_swing_cut_by_the_clip_start_keeps_the_observed_half_arc():
    stance = np.ones((20, 2), bool)
    stance[:6, 0] = False
    c = swing_clearance(stance, apex_m=0.03)[:6, 0]
    assert np.all(np.diff(c) < 0) and c[0] < 0.03


def smooth_hand(frames=60, fps=50.0):
    t = np.arange(frames) / fps
    position = np.c_[0.3 * np.sin(2 * t), 0.2 * t, 0.9 + 0.1 * np.cos(3 * t)]  # a brisk but human reach
    rotation = Rotation.from_euler("z", 1.5 * np.sin(2 * t)[:, None]).as_matrix()
    return position, rotation, fps


def test_a_smooth_reach_is_attainable():
    position, rotation, fps = smooth_hand()
    assert not unattainable_targets(position, rotation, fps, 100.0, 600.0, 5).any()


def test_a_position_jump_between_grasps_is_flagged_with_its_neighbourhood():
    position, rotation, fps = smooth_hand()
    position[30:] += [0.08, 0.0, 0.0]  # 8 cm from one frame to the next
    bad = unattainable_targets(position, rotation, fps, 100.0, 600.0, 5)
    assert bad[24:36].all() and not bad[:20].any() and not bad[40:].any()


def test_an_orientation_flip_is_flagged():
    position, rotation, fps = smooth_hand()
    rotation[40:] = rotation[40:] @ Rotation.from_euler("x", 2.4).as_matrix()
    bad = unattainable_targets(position, rotation, fps, 100.0, 600.0, 0)
    assert bad[39:41].any() and not bad[:35].any() and not bad[45:].any()


def test_carry_grasp_keeps_the_hand_where_it_is_on_the_object():
    frames = 20
    t = np.arange(frames) / 50.0
    object_position = np.c_[0.5 * t, np.zeros(frames), 0.8 + 0.2 * t]
    object_rotation = Rotation.from_euler("z", 2.0 * t[:, None]).as_matrix()
    grasp_position, grasp_rotation = np.array([0.05, 0.02, 0.0]), Rotation.from_euler("x", 0.3).as_matrix()
    position = object_position + object_rotation @ grasp_position
    rotation = object_rotation @ grasp_rotation
    truth_position, truth_rotation = position.copy(), rotation.copy()
    holding = np.zeros(frames, bool)
    holding[5:18] = True
    unattainable = np.zeros(frames, bool)
    unattainable[5:9] = True  # the hand solution is still hopping when the label says "holding"
    position[5:9] += [0.07, -0.03, 0.02]
    fixed_position, fixed_rotation, source = carry_grasp(
        position, rotation, object_position, object_rotation, holding, unattainable
    )
    assert fixed_position == pytest.approx(truth_position, abs=1e-12)
    assert fixed_rotation == pytest.approx(truth_rotation, abs=1e-12)
    assert source[5:9].tolist() == [9, 9, 9, 9] and source[9:].tolist() == list(range(9, frames))
    # Outside holding intervals, and in an interval with nothing attainable, nothing is touched.
    unattainable[:] = False
    unattainable[2] = True
    untouched, _, source = carry_grasp(position, rotation, object_position, object_rotation, holding, unattainable)
    assert untouched == pytest.approx(position) and source.tolist() == list(range(frames))
    everything = holding.copy()
    untouched, _, source = carry_grasp(position, rotation, object_position, object_rotation, holding, everything)
    assert untouched == pytest.approx(position) and source.tolist() == list(range(frames))


def test_an_unreliable_approach_is_led_into_the_grasp():
    frames, start = 30, 20
    object_position = np.tile([0.6, 0.0, 0.8], (frames, 1))
    object_rotation = np.tile(np.eye(3), (frames, 1, 1))
    grasp = np.array([0.6, 0.05, 0.8])
    position = np.linspace([0.2, 0.3, 1.0], grasp, start + 1)[: start + 1]
    position = np.vstack([position, np.tile(grasp, (frames - start - 1, 1))])
    rotation = Rotation.from_euler("z", np.linspace(1.0, 0.0, frames)[:, None]).as_matrix()
    clean_position = position.copy()
    position[15:20] += [0.0, -0.08, 0.05]  # the last approach frames head for another grasp
    holding = np.zeros(frames, bool)
    holding[start:] = True
    unreliable = np.zeros(frames, bool)
    unreliable[14:20] = True
    fixed, turned, replaced = blend_into_grasp(
        position, rotation, object_position, object_rotation, holding, unreliable, window=10
    )
    assert np.flatnonzero(replaced).tolist() == list(range(11, 20))
    steps = np.linalg.norm(np.diff(fixed[8:22], axis=0), axis=1)
    assert steps.max() < 2.5 * np.linalg.norm(np.diff(clean_position[:5], axis=0), axis=1).max()  # no jump left
    assert fixed[start] == pytest.approx(grasp) and fixed[10] == pytest.approx(position[10])
    assert turned[start] == pytest.approx(rotation[start]) and turned[10] == pytest.approx(rotation[10])
    # A clean approach is left alone.
    untouched, _, replaced = blend_into_grasp(
        clean_position, rotation, object_position, object_rotation, holding, np.zeros(frames, bool), window=10
    )
    assert not replaced.any() and untouched == pytest.approx(clean_position)


def test_blend_grasp_transitions_smooths_release_intergrasp_and_tail_cliffs():
    frames = 60
    object_position = np.tile([0.6, 0.0, 0.8], (frames, 1))
    object_rotation = np.tile(np.eye(3), (frames, 1, 1))
    grasp_p = np.array([0.6, 0.05, 0.8])
    grasp_r = np.eye(3)

    # Case 1: Release cliff after carried final holding frame (exact mirror of approach blend).
    pos = np.tile(grasp_p, (frames, 1))
    rot = np.tile(grasp_r, (frames, 1, 1))
    holding = np.zeros(frames, bool)
    holding[5:25] = True
    unrel = np.zeros(frames, bool)
    unrel[22:28] = True
    moved = np.zeros(frames, bool)
    moved[22:25] = True  # carry_grasp moved L=24
    # Post-release raw pose sits 20 cm & 90 deg away from held grasp:
    pos[25:] = np.array([0.8, 0.05, 0.8])
    rot[25:] = Rotation.from_euler("z", np.pi / 2).as_matrix()
    out_p, out_r, repl = blend_grasp_transitions(pos, rot, object_position, object_rotation, holding, unrel, window=10, moved=moved)
    assert np.flatnonzero(repl).tolist() == list(range(25, 34))
    assert np.allclose(out_p[24], grasp_p) and np.allclose(out_p[34], pos[34])
    assert np.linalg.norm(np.diff(out_p[23:36], axis=0), axis=1).max() < 0.035  # smooth (<1.75 m/s vs 10 m/s cliff!)

    # Case 2: Short inter-grasp unreliable gap [25, 34) merges out+in into a single bridge anchored at 24 and 34.
    holding2 = np.zeros(frames, bool)
    holding2[5:25] = True
    holding2[34:55] = True
    unrel2 = np.zeros(frames, bool)
    unrel2[22:36] = True
    pos2 = np.tile(grasp_p, (frames, 1))
    pos2[25:34] = np.array([0.9, -0.2, 1.0])  # wild unreliable spike during gap
    rot2 = np.tile(grasp_r, (frames, 1, 1))
    rot2[25:34] = Rotation.from_euler("x", 2.0).as_matrix()
    out_p2, out_r2, repl2 = blend_grasp_transitions(pos2, rot2, object_position, object_rotation, holding2, unrel2, window=10, moved=moved)
    assert np.flatnonzero(repl2).tolist() == list(range(25, 34))
    assert np.allclose(out_p2[24:35], grasp_p, atol=1e-12)
    assert np.allclose(out_r2[24:35], grasp_r, atol=1e-12)

    # Case 3: Short tail after final release (frames 56..59) with reliable tail inside window blends gently without cliff.
    holding3 = np.zeros(frames, bool)
    holding3[5:56] = True
    unrel3 = np.zeros(frames, bool)
    unrel3[53:57] = True
    moved3 = np.zeros(frames, bool)
    moved3[53:56] = True
    pos3 = np.tile(grasp_p, (frames, 1))
    pos3[56:] = np.array([0.85, 0.05, 0.8])
    rot3 = np.tile(grasp_r, (frames, 1, 1))
    out_p3, _, repl3 = blend_grasp_transitions(pos3, rot3, object_position, object_rotation, holding3, unrel3, window=10, moved=moved3)
    assert np.flatnonzero(repl3).tolist() == [56, 57, 58, 59]
    assert np.linalg.norm(np.diff(out_p3[55:], axis=0), axis=1).max() < 0.04  # gentle steps instead of 25 cm jump!


def test_wrist_tracking_recovers_180_degree_impulse_on_a_sliding_grasp():
    from tasks.agibot_a3.trajopt_adapter import hand_targets

    count = 40
    hand = np.zeros((count, 23))
    hand[:, 0] = np.linspace(0, .06, count)
    hand[:, 3] = 1
    clean = hand.copy()
    hand[20, 1] = .18
    hand[20, 3:7] = [0, 1, 0, 0]
    obj = np.zeros((count, 7))
    obj[:, 3] = 1
    obj[:, 2] = np.linspace(0., .3, count)
    hand[:, 2] = clean[:, 2] = obj[:, 2]
    d = {"object_qpos": obj.copy(), "left_qpos": hand, "right_qpos": clean,
         "left_active": np.ones(count, bool), "right_active": np.zeros(count, bool)}
    targets = hand_targets(d, 50)
    np.testing.assert_allclose(targets.wrist_pos[:, 0], clean[:, :3], atol=1e-12)
    np.testing.assert_allclose(targets.wrist_rot[:, 0], np.broadcast_to(np.eye(3), (count, 3, 3)), atol=1e-12)
    assert targets.active[:, 0].all() and targets.unreliable[20, 0]
    np.testing.assert_array_equal(d["object_qpos"], obj)


def test_landmark_spike_during_forward_motion_does_not_move_the_feet():
    from human2robot.trajopt.schedule import clean_landmarks

    clean = np.zeros((40, 4, 3))
    clean[:, 0, 0] = np.arange(40) * .012
    dirty = clean.copy()
    dirty[15:18, 0, :] += [.11, .15, -.22]
    np.testing.assert_allclose(clean_landmarks(dirty, 50), clean, atol=1e-12)


def test_two_bad_frames_in_fast_motion_and_partial_hand_dropout():
    from human2robot.trajopt.schedule import clean_landmarks

    t = np.arange(60) / 30.
    wrist = np.c_[1.5 * t, .45 * t, .08 * t]
    points = wrist[:, None, :] + np.array([[0., 0., 0.], [.05, 0., .08], [-.02, .04, .06]])
    observed = points.copy()
    observed[23:25, 0] += [.18, -.04, .02]
    observed[23:25, 1:] += [-.03, .02, .01]
    observed[38:41, 2] = np.nan
    np.testing.assert_allclose(clean_landmarks(observed, 30, coherent_root=0), points, atol=1e-10)
    observed[:, 2] = np.nan
    with pytest.raises(ValueError, match="No finite observation"):
        clean_landmarks(observed, 30)


def test_sustained_palm_drift_requires_agreement_with_the_recorded_surface():
    from tasks.agibot_a3.hand_retarget.observations import native_hand_points

    rng = np.random.default_rng(13)
    j = np.repeat(rng.normal(0, .04, size=(1, 16, 3)), 60, axis=0)
    tips = j[:, [3, 6, 9, 12, 15]] + .02
    drift = np.array([.08, .03, -.02])
    bad = j.copy()
    bad_tips = tips.copy()
    bad[20:33] += drift
    bad_tips[20:33] += drift
    mesh = np.concatenate([j, tips], axis=1)
    clean, repaired = native_hand_points(bad, bad_tips, j, mesh, 30)
    assert repaired["registered"] == list(range(20, 33))
    np.testing.assert_allclose(clean[:, :16], j, atol=5.1e-7)
    trusted, repaired = native_hand_points(bad, bad_tips, j, np.concatenate([bad, bad_tips], axis=1), 30)
    assert not repaired["registered"]
    np.testing.assert_allclose(trusted[26, :16], bad[26], atol=5.1e-7)


def test_correlated_wrist_drift_uses_immutable_object_contact_offsets():
    from tasks.agibot_a3.hand_retarget.observations import native_hand_points

    j = np.zeros((60, 16, 3))
    tips = np.tile(np.arange(5)[None, :, None]*np.array([.01, .02, .005]), (60, 1, 1))
    anchors, confidence = tips.copy()-.008, np.ones((60, 5))
    mesh = np.concatenate((j, tips), axis=1)
    dirty = mesh.copy()
    dirty[15:32] += [.08, .03, -.02]
    result, record = native_hand_points(dirty[:, :16], dirty[:, 16:], dirty[:, :16], dirty, 30,
                                        anchors=anchors, weights=confidence)
    np.testing.assert_allclose(result, mesh, atol=1e-12)
    assert record["contact"] == list(range(15, 32))
    np.testing.assert_array_equal(anchors, tips-.008)


def test_surface_transport_recovers_fast_joint_translation_through_dropout():
    from human2robot.retarget.observation_geometry import condition_skeleton

    time = np.arange(51) / 30.
    translation = np.c_[.4*np.sin(2.2*time), .1*time, .02*np.cos(3*time)]
    joint = translation[:, None] + np.array([[[.012, -.023, .057]]])
    skin = translation[:, None] + np.random.default_rng(41).normal(0, .02, (1, 48, 3))
    bad = joint.copy()
    bad[17:19] += [.16, -.05, .10]
    bad[31] = np.nan
    clean, edits = condition_skeleton(bad, skin, 30)
    np.testing.assert_allclose(clean, joint, atol=1e-11)
    assert edits == [(17, 0), (18, 0), (31, 0)]


def test_mesh_pelvis_verifies_topology_and_robust_clip_alignment(tmp_path):
    from human2robot.retarget.observation_geometry import mesh_pelvis

    faces = np.array([[0, 1, 2], [1, 3, 2]])
    matrix = np.eye(55, 8)
    path = tmp_path / 'body.npz'
    np.savez(path, f=faces, J_regressor=matrix)
    skin = np.random.default_rng(103).normal(0, .1, (20, 8, 3))
    skeleton = np.einsum('jv,tvc->tjc', matrix, skin)
    skeleton[4:6, :3] += .2
    np.testing.assert_array_equal(mesh_pelvis(skeleton, skin, faces, path), skin[:, :3])
    assert mesh_pelvis(skeleton, skin, faces[:, ::-1], path) is None
    assert mesh_pelvis(skeleton + .2, skin, faces, path) is None


def test_missing_stance_retains_observed_steps_and_anchors_the_planned_foot():
    from human2robot.trajopt.schedule import complete_grounded_stance

    n = 10
    contacts = np.zeros((n, 2), bool)
    contacts[:2, 0] = True
    contacts[-2:, 1] = True
    pos = np.zeros((n, 2, 3))
    pos[:, 1, 1] = .22
    pos[3:, 0, 0] = np.linspace(0., .6, n-3)
    pos[:7, 1, 0] = np.linspace(-.6, 0., 7)
    stance, feet, _, gaps = complete_grounded_stance(contacts, pos, np.zeros((n, 2)), 50.)
    assert gaps == ((2, 8),)
    assert stance.any(axis=1).all()
    np.testing.assert_array_equal(stance[contacts.any(axis=1)], contacts[contacts.any(axis=1)])
    np.testing.assert_allclose(feet[2:8][stance[2:8], 0], 0., atol=1e-9)


def test_blend_grasp_transitions_zero_window_is_noop():
    n = 40
    obj_pos = np.zeros((n, 3))
    obj_rot = np.repeat(np.eye(3)[None], n, axis=0)
    pos = np.zeros((n, 3))
    pos[25:, 0] = 0.25
    rot = obj_rot.copy()
    holding = np.zeros(n, dtype=bool)
    holding[5:25] = True
    unrel = np.zeros(n, dtype=bool)
    moved = np.zeros(n, dtype=bool)
    moved[24] = True
    out_p, out_r, repl = blend_grasp_transitions(pos, rot, obj_pos, obj_rot, holding, unrel, 0, moved=moved)
    assert not repl.any()
    np.testing.assert_array_equal(out_p, pos)
    np.testing.assert_array_equal(out_r, rot)
