"""DA3 in overlapping windows: the windows cover every frame, and a window joined to the one before lands in its
world and depth scale (a known similarity between two runs of the same cameras is undone)."""
import numpy as np
from scipy.spatial.transform import Rotation

from obj_retarget.adapters import da3


def test_windows_cover_every_frame_with_their_overlap():
    assert da3.windows(100, 200) == [(0, 100)]
    w = da3.windows(500, 200, 40)
    assert w[0][0] == 0 and w[-1][1] == 500
    assert all(b[0] == a[1] - 40 for a, b in zip(w[:-1], w[1:]))


def test_a_window_is_joined_into_the_previous_world_and_scale():
    rng = np.random.default_rng(0)
    n, h, w = 6, 8, 10
    R = Rotation.from_rotvec(rng.normal(0, .05, (n, 3))).as_matrix()
    t = rng.normal(0, .1, (n, 3))
    depth = rng.uniform(1, 3, (n, h, w)).astype(np.float32)
    conf = np.ones_like(depth)
    K = np.repeat(np.array([[300., 0, 5], [0, 300., 4], [0, 0, 1]])[None], n, 0)
    prev = (depth, conf, K, np.concatenate([R, t[:, :, None]], 2))
    s, A, b = .5, Rotation.from_rotvec([.2, -.1, .3]).as_matrix(), np.array([.3, -.2, .1])
    # the same cameras seen by another run: its world X_n = A X_p / s + b, its depths 1/s of prev's
    Rn = np.einsum('fij,kj->fik', R, A)                         # R_p A^T
    tn = t / s - np.einsum('fij,j->fi', Rn, b)
    new = (depth / s, conf, K, np.concatenate([Rn, tn[:, :, None]], 2))
    shared = (np.arange(n), np.arange(n))
    d, _, _, E, scale = da3.join(prev, new, shared)
    assert abs(scale - s) < 1e-4 and np.allclose(d, depth, rtol=1e-4)
    assert np.allclose(E, prev[3], atol=1e-5)
