"""Image evidence abstains under occlusion; geometric priors retain their scope."""
import numpy as np
import pytest

from obj_retarget.humanfit.handseq.forearm import Config, evaluate, observe, ray_shell_intervals


def observations(hidden=False):
    kp = np.zeros((1, 17, 2)); score = np.zeros((1, 17))
    kp[0, 7], kp[0, 9] = [20, 30], [70, 30]
    score[0, [7, 9]] = .95
    people = np.zeros((1, 80, 100), bool); people[:, 26:35, 15:76] = True
    obj = np.zeros_like(people)
    if hidden:
        obj[:, :, 45:] = True
    return kp, score, people, obj


def state(observation, uv=(70., 30.), **kwargs):
    K = np.array([[100., 0, 0], [0, 100., 0], [0, 0, 1.]])
    return evaluate(observation, np.array([[uv[0] / 100, uv[1] / 100, 1.]]),
                    np.eye(3)[None], np.eye(4)[None], K, **kwargs)


def test_visible_wrist_and_exposed_line_reject_lateral_and_proximal_states():
    obs = observe(*observations(), 'left')
    assert obs['wrist_visible'][0] and obs['line_visible'][0]
    assert state(obs)['status'][0] == 'compatible'
    assert state(obs, (70, 50))['status'][0] == 'conflict'
    assert state(obs, (30, 30))['status'][0] == 'conflict'


def test_hidden_wrist_uses_only_visible_prefix_with_growing_uncertainty():
    obs = observe(*observations(hidden=True), 'left')
    assert not obs['wrist_visible'][0] and obs['line_visible'][0]
    assert obs['line_source'][0] == 'visible_mask_prefix'
    assert obs['line_end'][0, 0] < 45
    a, b = state(obs, (65, 30)), state(obs, (90, 30))
    assert a['status'][0] == 'compatible'
    assert b['line_allowance_px'][0] > a['line_allowance_px'][0]
    assert state(obs, (65, 65))['status'][0] == 'conflict'


def test_high_detector_score_is_not_visibility_and_prior_cannot_override_unknown():
    kp, score, people, obj = observations()
    obj[:] = True
    obs = observe(kp, score, people, obj, 'left')
    out = state(obs, shoulder=np.array([[0., 0., 1.]]), upper=.1, lower=.1)
    assert out['status'][0] == 'unknown' and out['prior_status'][0] == 'conflict'
    assert np.isnan(out['depth_intervals']).all()


def test_duplicate_limb_detection_abstains():
    kp, score, people, obj = observations()
    kp[:, [8, 10]] = kp[:, [7, 9]]; score[:, [8, 10]] = .95
    obs = observe(kp, score, people, obj, 'left')
    assert obs['identity_ambiguous'][0]
    assert state(obs)['status'][0] == 'unknown'


def test_other_forearm_covering_a_wrist_is_not_evidence_of_this_wrist():
    kp, score, people, obj = observations()
    kp[0, 8], kp[0, 10] = [60, 10], [70, 40]
    score[0, [8, 10]] = .95
    obs = observe(kp, score, people, obj, 'left')
    assert obs['wrist_ambiguous'][0] and not obs['wrist_visible'][0]


def test_ray_shell_has_two_branches_and_rejects_missed_and_backward_spheres():
    np.testing.assert_allclose(ray_shell_intervals([0, 0, 1], [0, 0, 3], .5, 1.), [[2, 2.5], [3.5, 4]])
    assert ray_shell_intervals([0, 0, 1], [3, 0, 3], 0, 1) == []
    assert ray_shell_intervals([0, 0, 1], [0, 0, -3], 0, 1) == []
    assert ray_shell_intervals([0, 0, 1], [1, 0, 3], 0, 1) == [(3, 3)]
    with pytest.raises(ValueError):
        ray_shell_intervals([0, 0, 2], [0, 0, 3], 0, 1)


@pytest.mark.parametrize('view,good,bad', [
    ('visible', [70., 30.], [70., 57.]), ('hidden', [70., 30.], [60., 57.]),
    ('hidden', [65., 30.], [20., 30.]), ('ambiguous', [70., 30.], [70., 57.])])
def test_projected_wrist_respects_source_visibility_and_has_a_descent_direction(view, good, bad):
    import torch
    from obj_retarget.humanfit.handseq.forearm import WristProjection
    kp, score, person, obj = observations(hidden=view == 'hidden')
    if view == 'ambiguous':
        kp[:, [8, 10]], score[:, [8, 10]] = kp[:, [7, 9]], .95
    obs = observe(kp, score, person, obj, 'left')
    projection = WristProjection(obs, 'cpu')
    target = torch.tensor([good])
    assert projection.loss(target).item() == 0.
    proposal = torch.tensor([bad], requires_grad=True)
    loss = projection.loss(proposal)
    loss.backward()
    if view == 'ambiguous':
        assert loss.item() == 0 and not proposal.grad.any()
    else:
        assert loss.item() > 0 and (proposal.grad * (proposal - target)).sum().item() > 0


def test_scene_scale_and_object_transform_preserve_image_and_physical_residuals():
    obs = observe(*observations(), 'left'); K = np.diag([100., 100., 1.])
    pos = np.array([[.7, .3, 1.]])
    common = dict(upper=.2, lower=.2, elbow=np.array([[.3, .3, 1.]]), shoulder=np.array([[.1, .3, 1.]]))
    a = evaluate(obs, pos, np.eye(3)[None], np.eye(4)[None], K, **common)
    scale = .4; pose = np.eye(4)[None]; pose[0, :3, 3] = [.1, .2, .3]
    b = evaluate(obs, pos * scale - pose[:, :3, 3], np.eye(3)[None], pose, K,
                 **{k: v * scale for k, v in common.items()}, scale_s=scale)
    for key in ['wrist_uv', 'reach_excess_mm', 'forearm_length_error_mm']:
        np.testing.assert_allclose(a[key], b[key], atol=1e-10)
    np.testing.assert_allclose(a['depth_intervals'] * scale, b['depth_intervals'], equal_nan=True)


def test_orientation_is_a_two_axis_prior_and_invalid_state_abstains():
    obs = observe(*observations(), 'left')
    axes = np.eye(3); limits = np.deg2rad([[-70, 75], [-30, 30], [-30, 30]])
    a = state(obs, elbow=np.array([[.7, .3, .7]]), wrist_axes=axes, wrist_limits=limits)
    np.testing.assert_allclose(a['wrist_bend_deg'], 0, atol=1e-5)
    assert a['prior_status'][0] == 'compatible'
    b = state(obs, elbow=np.array([[.7, .3, 1.3]]), wrist_axes=axes, wrist_limits=limits)
    assert b['wrist_direction_singular'][0] and b['prior_status'][0] == 'conflict'
    # Exact antiparallel direction is singular: a tiny off-axis displacement resolves the swing.
    c = state(obs, elbow=np.array([[.7, .30001, 1.3]]), wrist_axes=axes, wrist_limits=limits)
    assert c['prior_status'][0] == 'conflict'
    assert state(obs, valid=[False])['status'][0] == 'unknown'


def test_late_forearm_conflicts_are_available_to_every_contact_line():
    from types import SimpleNamespace
    import torch
    from obj_retarget.humanfit.handseq.run import forearm_judge
    n = 64
    obs = {k: np.repeat(v, n, axis=0) for k, v in observe(*observations(), 'left').items()}
    hand = SimpleNamespace(wrist_axes=torch.eye(3), wrist_limits=torch.tensor([[-1., 1.]] * 3))
    scene = SimpleNamespace(arm=None, hand=hand, frames=np.arange(n), T=n, s=1.,
                            pose=np.tile(np.eye(4)[:3], (n,1,1)), K=np.diag([100.,100.,1.]))
    state = dict(p=np.tile([.7,.7,1.], (n,1)), R=np.tile(np.eye(3), (n,1,1)))
    verdict = forearm_judge(scene, obs)(SimpleNamespace(result=lambda:state), SimpleNamespace(contact_frames=lambda t:np.ones(t,bool)))
    assert verdict['conflict'] == n and verdict['conflict_frames'] == list(range(n))
