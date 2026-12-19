"""A declared contact spread: where on a patch it must touch (point / strip / flat), separate from how much (touch_k)."""
import numpy as np
import pytest
import torch

from obj_retarget.humanfit import handtrack as HT
from obj_retarget.humanfit.handseq import spec as SP


def grid_patch():
    """32 samples on an 8 x 4 rest grid (x long, y wide): stands in for a palm."""
    xs, ys = np.meshgrid(np.linspace(-4, 4, 8), np.linspace(-1.5, 1.5, 4), indexing='ij')
    rest = np.stack([xs.ravel(), ys.ravel(), np.zeros(32)], 1)
    return HT.Patch(np.zeros((32, 3), np.int64), np.full((32, 3), 1 / 3), 30., rest)


def test_lines_declare_spreads_per_part():
    seg = SP.compile_line(dict(span=[0, 9], contact='palm:flat @ F6; fingers.pad.1-2:strip @ B10; thumb.pad @ F6'))
    by = {c['part']: c.get('spread') for c in seg['contacts']}
    assert by['palm'] == 'flat' and by['index.pad.1-2'] == 'strip' and by['pinky.pad.1-2'] == 'strip'
    assert by['thumb.pad.1-2'] is None                              # nothing said: point, as before
    assert '(flat)' in SP.describe(seg) and '(strip)' in SP.describe(seg)
    plain = SP.compile_line(dict(span=[0, 9], contact='palm <-> fingers.pad @ B3'))
    assert all('spread' not in c for c in plain['contacts']) and plain['oppose']
    with pytest.raises(ValueError, match='spread'):
        SP.compile_line(dict(span=[0, 9], contact='palm:wide @ F6'))
    with pytest.raises(ValueError, match='both sides'):                # a side patch is two-sided skin
        SP.compile_line(dict(span=[0, 9], contact='index.side.0:flat @ F6'))
    SP.compile_line(dict(span=[0, 9], contact='index.side.0 @ F6'))    # without a spread it is fine


def test_spread_bins_split_the_patch_by_its_rest_layout_at_several_turns():
    patch = grid_patch()
    assert HT.spread_bins(patch, 'point') is None and HT.spread_bins(patch, None) is None
    flat = HT.spread_bins(patch, 'flat')
    strip = HT.spread_bins(patch, 'strip')
    assert len(flat) == 2 and all(len(b) == 4 for b in flat)       # quarters at two turns
    assert sorted(map(len, flat[0])) == [8, 8, 8, 8]
    assert len(strip) == 4 and all(len(b) == 3 and sum(map(len, b)) == 32 for b in strip)   # thirds along four directions
    xs = patch.rest[:, 0]
    assert xs[strip[0][0]].max() < xs[strip[0][2]].min()           # the first: thirds along the long axis
    with pytest.raises(ValueError):
        HT.spread_bins(patch, 'wide')


def test_a_strip_across_the_patch_is_met_whichever_way_it_runs():
    patch = grid_patch()
    strip = HT.spread_bins(patch, 'strip')
    x, y = patch.rest[:, 0], patch.rest[:, 1]
    nearest = torch.zeros(1, 32, 3)
    for line in (np.abs(y - y.min()) < 1e-6, np.abs(x - x[np.argmin(np.abs(x))]) < 1e-6):   # along, then across
        d = np.where(line, 0., 10.)
        points = torch.tensor(np.stack([np.zeros(32), np.zeros(32), d], 1), dtype=torch.float32)[None]
        assert float(HT.patch_gap(points, nearest, k=1, bins=strip)) == 0.
    one = np.full(32, 10.); one[0] = 0.
    points = torch.tensor(np.stack([np.zeros(32), np.zeros(32), one], 1), dtype=torch.float32)[None]
    assert float(HT.patch_gap(points, nearest, k=1, bins=strip)) == 10.                     # one spot is no strip


def test_one_corner_touching_meets_point_but_not_flat():
    patch = grid_patch()
    d = np.full(32, 10.)
    d[0] = 0.                                                       # only one corner sample on the surface
    points = torch.tensor(np.stack([np.zeros(32), np.zeros(32), d], 1), dtype=torch.float32)[None]
    nearest = torch.zeros_like(points)
    k = HT.touch_k(patch, 32)
    assert k == 1
    assert float(HT.patch_gap(points, nearest, k=k)) == 0.
    flat = HT.spread_bins(patch, 'flat')
    assert float(HT.patch_gap(points, nearest, k=k, bins=flat)) == 10.
    r = (points - nearest).norm(dim=-1).square()
    assert float(HT.nearest_share(r, .25, k)) == 0.
    assert float(HT.nearest_share(r, .25, k, flat)) == pytest.approx(75.)          # three of four quarters off at either turn
    d[[0, 7, 24, 31]] = 0.                                          # a touch in every quadrant (four corners)
    points = torch.tensor(np.stack([np.zeros(32), np.zeros(32), d], 1), dtype=torch.float32)[None]
    assert float(HT.patch_gap(points, nearest, k=k, bins=flat)) == 0.
    ids = HT.touching(points, nearest, k=k, bins=flat)
    assert sorted(ids[0].tolist()) == [0, 7, 24, 31]


def test_contacts_validate_their_spread():
    ok = [dict(id='c0', part='palm', region='F2', mode='surface', spread='flat')]
    HT.validate_contacts(ok, {})
    with pytest.raises(ValueError, match='spread'):
        HT.validate_contacts([dict(ok[0], spread='wide')], {})
    with pytest.raises(ValueError, match='both sides'):
        HT.validate_contacts([dict(ok[0], part='index.side.0')], {})
