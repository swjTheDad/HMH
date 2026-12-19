"""Physical adapter invariants; uses the pinned local official asset fixture."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from .assets import OUTPUT
from .hand_model import HandModel

pytestmark = pytest.mark.skipif(not (OUTPUT / "manifest.json").exists(), reason="A3 assets not installed")


@pytest.mark.parametrize("side", ["left", "right"])
def test_linked_hand_jacobian_and_limits(side):
    h = HandModel(side)
    assert len(h.active) == 10 and len(h.names) == 16
    assert np.all(h.high > h.low) and np.all(h.speed > 0)
    basis = Rotation.from_euler("xyz", [0.3, -0.6, 0.2]).as_matrix()
    x = np.r_[[0.1, -0.2, 0.3, 0.2, -0.1, 0.4], 0.4 * h.low + 0.6 * h.high]
    h.forward(x, basis)
    p, jac = h.points(h.tips + h.mcps)
    for k in range(len(x)):
        plus, minus = x.copy(), x.copy()
        plus[k] += 1e-6
        minus[k] -= 1e-6
        h.forward(plus, basis)
        pa, _ = h.points(h.tips + h.mcps)
        h.forward(minus, basis)
        pb, _ = h.points(h.tips + h.mcps)
        np.testing.assert_allclose((pa - pb) / 2e-6, jac[:, :, k], atol=1e-8, rtol=1e-6)
    for active in (h.low, h.high):
        physical = h.coupling @ active
        limits = np.array([h.model.joint(n).range for n in h.names])
        assert np.all(physical >= limits[:, 0] - 1e-12)
        assert np.all(physical <= limits[:, 1] + 1e-12)
    physical_speed = abs(h.coupling) @ h.speed
    assert all(
        v <= h.manifest["joint_limits"][n]["velocity"] + 1e-12 for n, v in zip(h.names, physical_speed)
    )


@pytest.mark.parametrize("side", ["left", "right"])
def test_native_hand_self_collision_jacobian(side):
    h = HandModel(side)
    rng = np.random.default_rng(41)
    x = np.r_[np.zeros(6), h.low + rng.uniform(0.1, 0.9, len(h.low)) * (h.high - h.low)]
    h.forward(x, np.eye(3))
    depth, jac = h.self_collision.depths(h)
    row = int(depth.argmax())
    assert depth[row] > 0.0005  # Real native collision, not a zero residual check.
    np.testing.assert_allclose(jac[:, :6], 0, atol=1e-12)
    a, b = h.self_collision.pairs[row]
    fallback = h.self_collision._difference(h, a, b)
    np.testing.assert_allclose(fallback[6:], jac[row, 6:], atol=2e-4, rtol=0.02)
    for k in range(6, len(x)):
        plus, minus = x.copy(), x.copy()
        plus[k] += 1e-4
        minus[k] -= 1e-4
        h.forward(plus, np.eye(3))
        a = h.self_collision.depths(h)[0][row]
        h.forward(minus, np.eye(3))
        b = h.self_collision.depths(h)[0][row]
        # Convex EPA witness noise needs a larger probe than smooth FK.
        np.testing.assert_allclose((a - b) / 2e-4, jac[row, k], atol=2e-4, rtol=0.02)
