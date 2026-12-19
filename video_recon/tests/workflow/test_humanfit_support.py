"""humanfit support pieces: foot planting from states and image motion, view geometry."""
import numpy as np


def test_a_fixed_interval_with_a_step_plants_only_the_still_frames():
    from obj_retarget.humanfit.feet import plan
    n = 60
    states = {'left': np.array(['fixed'] * n, dtype=object), 'right': np.array(['unknown'] * n, dtype=object)}
    keypoints = np.zeros((n, 17, 2)); keypoints[:, :, 1] = 150.                    # ankles inside the image
    keypoints[30:38, 15, 0] = np.linspace(5, 40, 8); keypoints[38:, 15, 0] = 40.   # the left ankle steps once
    keypoints[:, 16, 0] = np.r_[np.zeros(20), np.linspace(0, 200, 40)]   # right ankle: still, then walks
    scores = np.ones((n, 17))
    people = np.zeros((n, 200, 100), bool); people[:, 20:180, 30:70] = True   # person 160 px tall
    out = plan(states, keypoints, scores, people, np.ones(n, bool))
    left = out['left']
    assert left['near'][31:37].all() and not left['planted'][31:37].any()   # the step is not planted
    assert len(left['runs']) == 2 and left['runs'][0][1] < 31 and left['runs'][1][0] > 36
    assert out['right']['planted'][:15].all() and not out['right']['planted'][30:].any()


def test_look_at_puts_the_target_in_front_with_image_up():
    from obj_retarget.humanfit.render import look_at
    up = np.array([0, -1., 0])                               # camera-like world: y down
    R, t = look_at(np.zeros(3), np.array([1., 0, 0]), 2., up)
    assert np.allclose(R @ R.T, np.eye(3)) and np.isclose(np.linalg.det(R), 1)
    assert np.allclose(R @ np.zeros(3) + t, [0, 0, 2])       # target straight ahead
    above = R @ (up * .5) + t
    assert above[1] < 0                                      # world up is image up


def test_render_without_meshes_returns_the_background():
    """A frame without the person and without an object draws nothing (the result video's empty-room frames)."""
    from obj_retarget.humanfit.render import render
    background = np.full((4, 6, 3), 7, np.uint8)
    assert (render([], np.eye(3), np.eye(3), np.zeros(3), (6, 4), device='cpu', background=background) == background).all()
    assert render([], np.eye(3), np.eye(3), np.zeros(3), (6, 4), device='cpu').shape == (4, 6, 3)
