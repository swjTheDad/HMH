"""A hand is solved once per problem: the same lines for the solver, the same bench and code (handseq/reuse.py)."""
import json

import numpy as np

from obj_retarget.humanfit.handseq import reuse
from obj_retarget.humanfit.handseq import spec as SP


def bench(tmp_path):
    folder = tmp_path / 'bench'
    folder.mkdir()
    motion = tmp_path / 'object_motion.npz'
    np.savez(motion, scale=1.)
    (folder / 'keys.json').write_text(json.dumps(dict(sources=dict(object=str(motion), session='/nowhere/handoff.json'))))
    return folder, dict(object=str(motion), session='/nowhere/handoff.json')


def segments(lines, a=0):
    out = []
    for line in lines:
        seg = SP.compile_line(line)
        seg['span'] = [seg['span'][0] - a, seg['span'][1] - a]
        out.append(seg)
    return out


LINE = dict(span=[40, 95], hand='left', contact='palm <-> fingers.pad @ B8-B9; thumb.pad @ B8-B9', motion='hold', facing='back',
            why='f40-52 四指绕杆', confidence=.8)


def test_the_problem_is_what_the_solver_reads_of_the_lines(tmp_path):
    folder, src = bench(tmp_path)
    o = dict(carry=True, w_facing=1.)
    def k(lines, **kw):
        args = dict(side='left', window=(28, 107), options=o, code_id='c1')
        args.update(kw)
        return reuse.key(folder, src, args.pop('side'), args.pop('window'), segments(lines, 28), args.pop('options'), **args)
    base = k([LINE])
    reworded = dict(LINE, why='复查板上确认拇指在上面', confirmed=['reach'], confidence=.6, alternatives=['拇指在另一侧'])
    assert k([reworded]) == base                                      # a confirmed flag, other words: the same problem
    assert k([dict(LINE, contact='palm<->fingers.pad @ B8-B9;thumb.pad @ B8-B9')]) == base       # the same contacts
    for change in (dict(span=[40, 96]), dict(contact='palm @ B8-B9'), dict(motion='surface'), dict(facing='palm')):
        assert k([dict(LINE, **change)]) != base
    assert k([LINE], side='right') != base and k([LINE], window=(29, 107)) != base
    assert k([LINE], options=dict(o, w_facing=2.)) != base and k([LINE], code_id='c2') != base
    assert k([LINE], mode='refine') != base and k([LINE], object_masks=True) != base
    np.savez(src['object'], scale=2., more=np.zeros(9))               # the object's motion was redone
    assert k([LINE]) != base


def test_a_solved_hand_is_taken_with_the_lines_present_words(tmp_path):
    folder, src = bench(tmp_path)
    first, second = tmp_path / 'hands_v001', tmp_path / 'hands_v002'
    (first / 'candidates').mkdir(parents=True)
    np.savez(first / 'left.npz', rotation=np.eye(3))
    np.savez(first / 'candidates' / 'left@front.npz', rows=np.zeros(3))
    np.savez(first / 'right.npz', rotation=np.eye(3) * 2)             # the other hand's files are not this problem's
    (first / 'left.json').write_text(json.dumps(dict(version='handtrack-v1', spec=json.dumps([dict(span=[40, 95], line='x', note='旧')]))))
    entry = dict(chosen='front', health=dict(ok=True), track=str(first / 'left.npz'), seconds=612.5)
    assert reuse.take(folder, 'k1', second, 'left', [LINE]) is None   # nothing solved yet
    reuse.publish(folder, 'k1', first, 'left', entry)
    line = dict(LINE, why='新的理由', confirmed=['reach'])
    taken = reuse.take(folder, 'k1', second, 'left', [line])
    assert taken['track'] == str(second / 'left.npz') and taken['seconds'] == 0. and taken['reused_from'] == str(first)
    assert taken['chosen'] == 'front' and taken['health'] == dict(ok=True)
    assert (second / 'candidates' / 'left@front.npz').is_file() and not (second / 'right.npz').exists()
    with np.load(second / 'left.npz', allow_pickle=False) as a, np.load(first / 'left.npz', allow_pickle=False) as b:
        assert np.array_equal(a['rotation'], b['rotation'])
    spec = json.loads(json.loads((second / 'left.json').read_text())['spec'])
    assert spec == [dict(span=[40, 95], line=LINE['contact'], note='新的理由')]
    assert json.loads(json.loads((first / 'left.json').read_text())['spec'])[0]['note'] == '旧'       # the earlier record is kept
    assert reuse.take(folder, 'k1', second, 'right', [line]) is None and reuse.take(folder, 'k2', second, 'left', [line]) is None
    np.savez(first / 'left.npz', rotation=np.zeros((3, 3)))           # the indexed solution was changed since: not used
    assert reuse.take(folder, 'k1', tmp_path / 'hands_v003', 'left', [line]) is None


def test_independent_image_evidence_invalidates_an_earlier_hand(tmp_path):
    folder, src = bench(tmp_path)
    body_dir = tmp_path / 'body'
    body_dir.mkdir()
    src['body_only'] = str(body_dir / 'motion.npz')
    observations = tmp_path / 'observations.npz'
    (folder / 'handoff.json').write_text(json.dumps(dict(observations=dict(path=str(observations)))))
    def identity():
        return reuse.key(folder, src, 'left', (0, 2), [], {}, code_id='test')
    empty = identity()
    np.savez(body_dir / 'keypoints.npz', scores=[1.])
    wrist = identity()
    np.savez(observations, masks=[True])
    assert len({empty, wrist, identity()}) == 3


def test_indirect_inputs_and_same_stat_object_replacement_invalidate(tmp_path):
    import os
    folder, src = bench(tmp_path)
    mesh = tmp_path / 'asset.obj'
    mesh.write_text('surface')
    (tmp_path / 'session.json').write_text(json.dumps(dict(frozen=dict(mesh=dict(path=str(mesh))))))
    dense = tmp_path / 'dense.json'
    prediction = tmp_path / 'prediction.npz'
    dense.write_text(json.dumps(dict(items=[dict(prediction=str(prediction))])))
    np.savez(prediction, p=[1, 2, 3])
    def identity():
        return reuse.key(folder, src, 'left', (0, 2), [], {}, readings=dense, code_id='test')
    original = identity()
    mesh.write_text('another surface')
    changed_mesh = identity()
    np.savez(prediction, p=[4, 5, 6, 7])
    changed_reading = identity()
    original_stat = os.stat(src['object'])
    np.savez(src['object'], scale=2.)
    os.utime(src['object'], ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
    assert len({original, changed_mesh, changed_reading, identity()}) == 4


def test_object_edit_only_invalidates_hands_that_read_the_changed_frames(tmp_path):
    folder, src = bench(tmp_path)
    new = tmp_path / 'changed_motion.npz'
    identity = np.repeat(np.eye(4)[None], 9, axis=0)

    def save(path, frame=None):
        poses = identity.copy()
        if frame is not None:
            poses[frame, 0, 3] = 0.1
        np.savez(path, scale=1., fps=30., frame_ids=np.arange(9), poses_camera=poses,
                 intrinsics=identity[:, :3, :3], camera_to_world=identity)

    def key(path, regions=()):
        return reuse.key(folder, dict(src, object=str(path)), 'left', (1, 4),
                         [dict(contacts=[dict(region=region) for region in regions])], {}, code_id='test')

    save(src['object'])
    save(new, frame=7)
    assert key(src['object']) == key(new)
    assert key(src['object'], ['pin(7,12,20,8)']) != key(new, ['pin(7,12,20,8)'])
    save(new, frame=3)
    assert key(src['object']) != key(new)
