"""scene_depth: per-frame monocular depth is scaled back onto the fixed scene."""
import numpy as np

from obj_retarget.scene_depth import align, box_depth, scene_boxes


def room():
    """A floor box (top face at y = 1, y down) and a rear wall (front face at z = 4)."""
    return dict(objects=[
        dict(name='floor', role='support', kind='box', position=[0, 1.05, 3], quaternion_wxyz=[1, 0, 0, 0],
             geometry=dict(half_size=[5, .05, 5])),
        dict(name='rear_wall', role='obstacle', kind='box', position=[0, -1, 4.05], quaternion_wxyz=[1, 0, 0, 0],
             geometry=dict(half_size=[5, 3, .05]))])


def test_each_frame_is_scaled_back_onto_the_scene(tmp_path):
    boxes = scene_boxes(room())
    n, w, h = 4, 160, 120
    K = np.tile(np.array([[100., 0, 80], [0, 100., 60], [0, 0, 1]]), (n, 1, 1))
    c2w = np.tile(np.eye(4), (n, 1, 1))
    masks = np.zeros((n, h, w), bool); masks[:, 50:70, 70:90] = True
    people = np.zeros_like(masks)
    truth = np.zeros((n, h, w))
    iy, ix, depth = box_depth(boxes, K[0], c2w[0], (w, h), stride=1)
    truth[:] = depth.reshape(h, w)
    truth[:, 50:70, 70:90] = 2.                                      # an object 2 units away
    factors = np.array([.5, 1.3, 2., .8])                            # MoGe's own scale in every frame
    prediction = tmp_path / 'prediction'; prediction.mkdir()
    for f in range(n):
        np.savez(prediction / f'{f:06d}.npz', depth=(truth[f] / factors[f]).astype(np.float32), mask=np.ones((h, w), bool))
    aligned, valid, fit = align(masks, people, K, c2w, np.arange(n), prediction, boxes)
    assert np.allclose(fit['scales'], factors, rtol=1e-3) and not fit['missing'].any()
    assert np.allclose(aligned[:, 55:65, 75:85], 2., rtol=1e-3)


def test_a_field_of_view_error_is_taken_out_across_the_image(tmp_path):
    """MoGe with another focal length: its depth ratio to the scene varies over the image."""
    boxes = scene_boxes(room())
    w, h = 160, 120
    K = np.array([[100., 0, 80], [0, 100., 60], [0, 0, 1]])[None]
    c2w = np.eye(4)[None]
    iy, ix, depth = box_depth(boxes, K[0], c2w[0], (w, h), stride=1)
    truth = depth.reshape(h, w)
    gy, gx = np.mgrid[0:h, 0:w]
    r2 = ((gx + .5) / w - .5) ** 2 + ((gy + .5) / h - .5) ** 2
    seen = truth / (.7 * (1 + .3 * r2))                           # a smooth radial error and a scale
    prediction = tmp_path / 'prediction'; prediction.mkdir()
    np.savez(prediction / '000000.npz', depth=seen.astype(np.float32), mask=np.ones((h, w), bool))
    masks = np.zeros((1, h, w), bool); masks[0, 50:70, 70:90] = True
    aligned, valid, fit = align(masks, np.zeros_like(masks), K, c2w, np.arange(1), prediction, boxes)
    assert np.median(np.abs(aligned[0] / truth - 1)) < .005


def test_a_scene_depth_version_counts_as_the_same_observations(tmp_path):
    import json
    from obj_retarget.asset_fit.rebase import same_observations
    from obj_retarget.object_refinement.storage import sha
    original, other = tmp_path / 'observations.npz', tmp_path / 'other.npz'
    np.savez(original, K=np.eye(3)[None], frame_ids=np.arange(1), c2w=np.eye(4)[None], depth=np.ones((1, 2, 2)),
             masks=np.zeros((1, 2, 2)))
    np.savez(other, K=np.eye(3)[None], frame_ids=np.arange(1), c2w=np.eye(4)[None], depth=2 * np.ones((1, 2, 2)),
             masks=np.zeros((1, 2, 2)))
    version = tmp_path / 'moge' / 'observations.npz'
    version.parent.mkdir()
    np.savez(version, K=np.eye(3)[None], frame_ids=np.arange(1), c2w=np.eye(4)[None], depth=3 * np.ones((1, 2, 2)),
             masks=np.zeros((1, 2, 2)))
    (version.parent / 'manifest.json').write_text(json.dumps(dict(schema='scene-depth-observations/v1',
                                                                  observations=dict(sha256=sha(original)))))
    assert same_observations(original, version) and same_observations(version, original)
    assert not same_observations(original, other)


def moge_frames(tmp_path, truth, factors, shards=2):
    """MoGe predictions of truth / factor per frame, spread over shard folders, and their moge3 index."""
    import json
    rows = []
    for f in range(len(truth)):
        folder = tmp_path / f'shard{f % shards}'; folder.mkdir(exist_ok=True)
        path = folder / f'{f:06d}.npz'
        np.savez(path, depth=(truth[f] / factors[f]).astype(np.float32), mask=np.ones(truth[f].shape, bool))
        rows.append(dict(frame=f, path=str(path)))
    index = tmp_path / 'moge3_index.json'
    index.write_text(json.dumps(dict(schema='moge3-index/v1', video_sha256='v', frames=rows)))
    return index


def test_a_moge3_index_reads_each_frame_from_its_shard(tmp_path):
    boxes = scene_boxes(room())
    n, w, h = 3, 160, 120
    K = np.tile(np.array([[100., 0, 80], [0, 100., 60], [0, 0, 1]]), (n, 1, 1))
    c2w = np.tile(np.eye(4), (n, 1, 1))
    masks = np.zeros((n, h, w), bool); masks[:, 50:70, 70:90] = True
    truth = np.tile(box_depth(boxes, K[0], c2w[0], (w, h), stride=1)[2].reshape(h, w), (n, 1, 1))
    factors = np.array([.5, 1.3, 2.])
    index = moge_frames(tmp_path, truth, factors)
    aligned, valid, fit = align(masks, np.zeros_like(masks), K, c2w, np.arange(n), index, boxes)
    assert np.allclose(fit['scales'], factors, rtol=1e-3)
    import pytest
    with pytest.raises(ValueError, match='no frame 5'):
        align(masks[:1], np.zeros_like(masks[:1]), K[:1], c2w[:1], [5], index, boxes)


def test_a_region_whose_depth_jumps_off_both_sides_loses_it_in_that_frame():
    """MoGe puts the object (frame 5) and the person (frame 8) much nearer for a moment: their depth there is
    dropped. The box moving steadily away, and a stretch of three wrong frames (person 1-3), stay as they are."""
    from obj_retarget.scene_depth import jumps
    n, h, w = 12, 20, 30
    depth = np.full((n, h, w), 4.); valid = np.ones_like(depth, bool)
    obj = np.zeros((n, h, w), bool); obj[:, 5:12, 4:12] = True
    person = np.zeros_like(obj); person[:, 2:18, 16:26] = True
    for f in range(n):
        depth[f][obj[f]] = 1. + .03 * f                               # moving away 3 % a frame
        depth[f][person[f]] = 2. * (.7 if 1 <= f <= 3 else 1.)
    depth[5][obj[5]] *= .55; depth[8][person[8]] *= .6
    before = depth.copy()
    dropped, medians = jumps(depth, valid, dict(person=person, object=obj))
    assert sorted((r['frame'], r['region']) for r in dropped) == [(5, 'object'), (8, 'person')]
    assert not valid[5][obj[5]].any() and (depth[5][obj[5]] == 0).all() and not valid[8][person[8]].any()
    keep = np.ones_like(valid); keep[5][obj[5]] = False; keep[8][person[8]] = False
    assert valid[keep].all() and (depth[keep] == before[keep]).all()
    assert np.isclose(medians['object'][5], 1.15 * .55) and np.isclose([r for r in dropped if r['frame'] == 5][0]['off'], .55, rtol=.05)
    few = np.zeros_like(obj); few[5, 0, 0] = True
    assert jumps(before.copy(), np.ones_like(valid), dict(speck=few))[0] == []
