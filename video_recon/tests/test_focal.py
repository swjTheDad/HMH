import json

import numpy as np
import pytest

from obj_retarget.batch_environment.focal import choose, evidence, moge_focal, rescaled


def moge_run(tmp_path, fx_norm, n=5, normalized=True, width=1000):
    rows = []
    for i in range(n):
        k = np.array([[fx_norm, 0, .5], [0, fx_norm, .5], [0, 0, 1.]])
        if not normalized:
            k = k * [[width], [width], [1]]
        p = tmp_path / f'{i:06d}.npz'
        np.savez(p, intrinsics=k, intrinsics_normalized=np.asarray(normalized), image_size=np.asarray([width, width * 3 // 4]))
        rows.append(dict(frame=i, path=str(p)))
    index = tmp_path / 'index.json'
    index.write_text(json.dumps(dict(frames=rows)))
    return index


def cameras(fx, n=4):
    K = np.tile(np.array([[fx, 0, 252.], [0, fx * .99, 189.], [0, 0, 1.]]), (n, 1, 1))
    return K


def test_geometric_mean_of_the_two_medians(tmp_path):
    index = moge_run(tmp_path, .5)                                  # 252 px at 504 wide
    e = evidence(cameras(300.), [504, 378], index)
    assert e['moge'] == pytest.approx(252.)
    assert e['geo'] == pytest.approx(np.sqrt(300. * 252.))
    assert e['da3_over_moge'] == pytest.approx(300. / 252.)
    f, how = choose(e)
    assert how == 'geo' and f == pytest.approx(e['geo'])


def test_pixel_intrinsics_scale_to_the_camera_width(tmp_path):
    index = moge_run(tmp_path, .5, normalized=False, width=2000)
    assert moge_focal(index, 504) == pytest.approx(np.full(5, 252.))


def test_choices_and_fallback(tmp_path):
    e = evidence(cameras(300.), [504, 378])
    assert choose(e, 'geo') == (300., 'da3 (no MoGe run)')
    with pytest.raises(ValueError):
        choose(e, 'moge')
    assert choose(e, 240.) == (240., 'given')
    with pytest.raises(ValueError):
        choose(e, 'median')
    with pytest.raises(ValueError):
        choose(e, -1.)


def test_rescaled_keeps_centre_and_aspect():
    K, factor = rescaled(cameras(300.), 240.)
    assert factor == pytest.approx(.8)
    assert K[0, 0, 0] == pytest.approx(240.) and K[0, 1, 1] == pytest.approx(240. * .99)
    assert K[0, 0, 2] == 252. and K[0, 1, 2] == 189.


def test_camera_turn_is_recorded():
    from scipy.spatial.transform import Rotation
    C = np.tile(np.eye(4), (3, 1, 1))
    C[2, :3, :3] = Rotation.from_euler('y', 5, degrees=True).as_matrix()
    e = evidence(cameras(300., 3), [504, 378], c2w=C)
    assert e['camera_turn_deg'] == pytest.approx(5., abs=1e-6)


def test_bad_inputs():
    with pytest.raises(ValueError):
        evidence(np.zeros((2, 3, 3)), [504, 378])
