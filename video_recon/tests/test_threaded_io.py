"""Files read ahead by a few threads and npz members deflated at once give exactly what one thread gives."""
import io
import hashlib
import json
import threading
import time

import numpy as np
import pytest

from obj_retarget import threaded_io


def arrays():
    rng = np.random.default_rng(7)
    image = rng.integers(0, 256, (5, 120, 160, 3), dtype=np.uint8)
    depth = rng.random((5, 120, 160), dtype=np.float32)
    depth[:, :10] = np.nan
    return dict(rgb=image, masks=image[..., 0] > 128, depth=depth, conf=np.where(depth > .5, 10., 0.).astype(np.float32),
                K=np.tile(np.eye(3), (5, 1, 1)), frame_ids=np.arange(5), fps=np.array(30.), name=np.array('a box'),
                empty=np.zeros((0, 3)), fortran=np.asfortranarray(rng.random((40, 30))), strided=image[:, ::2, 1::3, 0],
                # larger than numpy's 16 MiB write pieces: deflated across several of them
                large=np.repeat(rng.integers(0, 9, (1, 1 << 22), dtype=np.int32), 2, axis=0))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def test_savez_compressed_writes_numpys_file_byte_for_byte(tmp_path):
    a, b = io.BytesIO(), io.BytesIO()
    np.savez_compressed(a, **arrays())
    threaded_io.savez_compressed(b, **arrays())
    assert digest(a.getvalue()) == digest(b.getvalue())
    threaded_io.savez_compressed(tmp_path / 'one', workers=1, **arrays())      # '.npz' appended, as numpy does
    np.savez_compressed(tmp_path / 'two', **arrays())
    assert digest((tmp_path / 'one.npz').read_bytes()) == digest((tmp_path / 'two.npz').read_bytes())
    with np.load(tmp_path / 'one.npz', allow_pickle=False) as z:
        assert list(z.files) == list(arrays()) and all(np.array_equal(z[k], v, equal_nan=v.dtype.kind == 'f')
                                                       for k, v in arrays().items())


def test_savez_compressed_deflates_the_members_at_once(monkeypatch):
    running, most = [0], [0]
    lock = threading.Lock()
    deflated = threaded_io.deflated

    def slow(array):
        with lock:
            running[0] += 1
            most[0] = max(most[0], running[0])
        time.sleep(.2)
        with lock:
            running[0] -= 1
        return deflated(array)
    monkeypatch.setattr(threaded_io, 'deflated', slow)
    threaded_io.savez_compressed(io.BytesIO(), workers=4, **arrays())
    assert most[0] == 4


def test_ordered_hands_out_every_result_in_order_and_raises_where_the_item_is_taken():
    seen = []

    def square(x):
        time.sleep(.01 * (x % 3))
        if x == 7:
            raise ValueError('item 7')
        return x * x
    with pytest.raises(ValueError, match='item 7'):
        for value in threaded_io.ordered(square, range(20), workers=4):
            seen.append(value)
    assert seen == [x * x for x in range(7)]
    assert list(threaded_io.ordered(lambda x: -x, iter(range(50)), workers=3, ahead=2)) == [-x for x in range(50)]
    assert list(threaded_io.ordered(lambda x: x, [])) == []


def test_the_alignment_check_of_two_frames_is_the_float_mean_it_was():
    from obj_retarget.observations import mean_absolute_difference
    rng = np.random.default_rng(11)
    for shape in [(1536, 2048, 3), (37, 53, 3), (40, 30), (1, 1, 3)]:
        a = rng.integers(0, 256, shape, dtype=np.uint8)
        b = np.clip(a.astype(int) + rng.integers(-4, 5, shape), 0, 255).astype(np.uint8)
        for x, y in ((a, b), (b, a), (a, a), (np.zeros_like(a), np.full_like(a, 255))):
            assert mean_absolute_difference(x, y) == float(np.mean(np.abs(x.astype(float) - y)))
    a = rng.random((8, 9, 3))                                     # anything else: the float mean itself
    assert mean_absolute_difference(a, a * .5) == float(np.mean(np.abs(a - a * .5)))


def test_moge_depth_read_ahead_aligns_exactly_as_read_one_after_the_other(tmp_path, monkeypatch):
    from obj_retarget import scene_depth
    boxes = [(np.array([0., 1.05, 3.]), np.eye(3), np.array([5., .05, 5.])),
             (np.array([0., -1., 4.05]), np.eye(3), np.array([5., 3., .05]))]
    n, w, h = 9, 64, 48
    rng = np.random.default_rng(5)
    K = np.tile(np.array([[40., 0, 32], [0, 40., 24], [0, 0, 1]]), (n, 1, 1))
    c2w = np.tile(np.eye(4), (n, 1, 1))
    masks = np.zeros((n, h, w), bool); masks[:, 20:30, 25:40] = True
    people = np.zeros_like(masks); people[:, 5:15, 5:12] = True
    prediction = tmp_path / 'prediction'; prediction.mkdir()
    for f in range(n):
        depth = (rng.random((96, 128)) * 3 + 1).astype(np.float32)
        mask = rng.random((96, 128)) > (.98 if f == 4 else .1)            # one frame shows too little of the scene
        np.savez_compressed(prediction / f'{f:06d}.npz', depth=depth, mask=mask)
    threaded = scene_depth.align(masks, people, K, c2w, np.arange(n), prediction, boxes, min_pixels=30)
    monkeypatch.setattr(threaded_io, 'ordered', lambda function, items, **kw: (function(x) for x in items))
    serial = scene_depth.align(masks, people, K, c2w, np.arange(n), prediction, boxes, min_pixels=30)
    assert np.array_equal(threaded[0], serial[0]) and np.array_equal(threaded[1], serial[1])
    for key in ('scales', 'spreads', 'counts', 'missing'):
        assert np.array_equal(threaded[2][key], serial[2][key], equal_nan=True)
    assert threaded[2]['dropped'] == serial[2]['dropped'] and threaded[2]['missing'][4]


def test_human3r_frames_read_ahead_select_and_write_what_one_thread_did(tmp_path, monkeypatch):
    from obj_retarget.workflow import human_input
    raw = tmp_path / 'raw'; (raw / 'smpl').mkdir(parents=True); (raw / 'camera').mkdir()
    rng = np.random.default_rng(2)
    for f in range(14):
        if f != 5:                                                     # no camera: a missing frame
            pose = np.eye(4) if f != 8 else np.full((4, 4), np.nan)     # a camera that is not finite: missing too
            np.savez(raw / 'camera' / f'{f:06d}.npz', pose=pose, intrinsics=np.eye(3) * (1 + f))
        if f != 11:                                                    # no people
            np.savez(raw / 'smpl' / f'{f:06d}.npz', rotvec=rng.normal(size=(1, 53, 3)) * .1, shape=rng.normal(size=(1, 10)),
                     expression=np.zeros((1, 10)), transl=np.array([[.1 * f, 0, 2]]), scores=rng.random((12, 16)))
    obs = dict(frame_ids=np.arange(14), people=np.ones((14, 12, 16), np.uint8))
    threaded = human_input.prepare(raw, obs, tmp_path / 'a', {})
    monkeypatch.setattr(human_input, 'ordered', lambda function, items, **kw: (function(x) for x in items))
    serial = human_input.prepare(raw, obs, tmp_path / 'b', {})
    same = lambda r, root: json.loads(json.dumps(r).replace(str(root), 'OUT'))
    assert same(threaded, tmp_path / 'a') == same(serial, tmp_path / 'b')
    assert sorted(r['frame'] for r in threaded['recovered_frames']) == [5, 8, 11]
    for name in [p.relative_to(tmp_path / 'b') for p in sorted((tmp_path / 'b').rglob('*.npz'))]:
        assert digest((tmp_path / 'a' / name).read_bytes()) == digest((tmp_path / 'b' / name).read_bytes())
    assert len(list((tmp_path / 'a').rglob('*.npz'))) == 28


def test_load_reads_the_arrays_np_load_reads_in_the_order_asked(tmp_path):
    np.savez_compressed(tmp_path / 'obs.npz', **arrays())
    with np.load(tmp_path / 'obs.npz', allow_pickle=False) as z:
        whole = dict(z)
        wanted = {k: z[k] for k in ('depth', 'K', 'missing', 'rgb') if k in z.files}
    same = lambda a, b: list(a) == list(b) and all(np.array_equal(a[k], b[k], equal_nan=b[k].dtype.kind == 'f')
                                                   and a[k].dtype == b[k].dtype for k in b)
    assert same(threaded_io.load(tmp_path / 'obs.npz'), whole)
    some = threaded_io.load(tmp_path / 'obs.npz', ('depth', 'K', 'missing', 'rgb'))
    assert same(some, wanted) and list(some) == ['depth', 'K', 'rgb']
