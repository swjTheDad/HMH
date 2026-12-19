from pathlib import Path

import pytest

from obj_retarget.humanfit.handseq.frame_review import input_paths, review_comparison
from obj_retarget.video_task.candidate_review import review_status
from obj_retarget.video_task.contract import bound
from obj_retarget.video_task.decision import brief
from obj_retarget.workflow.io import read, stamps, write


def test_frame_review_binds_a_viewed_finding_without_revising_the_comparison(tmp_path):
    source, motion, board = (tmp_path / name for name in ('source.mp4', 'object.npz', 'view.jpg'))
    for path in (source, motion, board):
        path.write_bytes(path.name.encode())
    comparison = tmp_path / 'comparison.json'
    write(comparison, dict(selected='first', object=bound(motion), boards=[str(board)],
                           plans=[dict(id='first', hands={'left': {}}), dict(id='other', hands={'left': {}})]))
    initial = comparison.read_bytes()
    ready = review_comparison(comparison, source, motion, 9, tmp_path / 'prepare')
    request = read(ready['frame_review_request'])
    row = dict(candidate='first', hand='left', span=[2, 5], source_frames=[2, 5],
               visible_part='wrist', object_part='edge', source_motion='wrist moves away from edge',
               candidate_motion='wrist stays near edge', conclusion='visible_conflict')
    visual = dict(source=request['source'], comparison=request['comparison'], actually_viewed=True, reviewer='reviewer',
                  notes='Compared the wrist and edge in the source and overlay.', images=[bound(board)], findings=[row])
    outcome = review_comparison(comparison, source, motion, 9, tmp_path / 'submit', visual)
    receipt = read(outcome['frame_review'])
    assert receipt['mode'] == 'report_only' and receipt['findings'] == [dict(row, label='可见冲突')]
    assert 'selected' not in receipt and comparison.read_bytes() == initial
    assert {Path(path) for path in input_paths(comparison, source, motion, visual)} == {source, motion, board}

    with pytest.raises(ValueError, match='inside the finding span'):
        review_comparison(comparison, source, motion, 9, tmp_path / 'invalid',
                          dict(visual, findings=[dict(row, source_frames=[1])]))
    board.write_bytes(b'changed view')
    with pytest.raises(ValueError, match='Frozen artifact changed'):
        review_comparison(comparison, source, motion, 9, tmp_path / 'stale', visual)


def test_resume_brief_discovers_legacy_comparison_and_accepts_its_report(tmp_path):
    source, motion = tmp_path / 'source.mp4', tmp_path / 'motion.npz'
    source.write_bytes(b'source')
    motion.write_bytes(b'motion')
    write(tmp_path / 'input.json', dict(video=dict(path=str(source))))
    object_stage = tmp_path / 'object.json'
    write(object_stage, dict(result=dict(motion=str(motion))))
    dependencies = dict(object='obj', semantics='sem', baseline='base')
    stages = {name: dict(id=key, status='complete') for name, key in dependencies.items()}
    stages['object']['record'] = str(object_stage)
    manifest = dict(stages=stages)
    solve = tmp_path / 'operations' / 'old_compare'
    comparison = solve / 'plans' / 'comparison.json'
    write(comparison, dict(object=bound(motion), selected=None))
    board = comparison.with_name('view.jpg')
    board.write_bytes(b'view')
    write(solve / 'request.json', dict(op='handseq_solve'))
    write(solve / 'inputs.json', dict(code='legacy', dependencies=dependencies))
    result = solve / 'result.json'
    write(result, dict(candidate_comparison=str(comparison), boards=[str(board)], selected=None))
    write(solve / 'completion.json', dict(files=stamps([result, comparison, board])))
    before = result.read_bytes()

    review = review_status(tmp_path, manifest)
    assert review['status'] == 'pending' and review['mode'] == 'report_only'
    assert review['request'] == dict(op='handseq_review', options=dict(comparison=str(comparison)))
    short = brief(dict(session=str(tmp_path), packet='packet.json', progress=dict(frame_review=review)))
    assert short['progress']['frame_review']['request']['op'] == 'handseq_review'
    assert result.read_bytes() == before

    saved = tmp_path / 'operations' / 'review' / 'frame_review.json'
    write(saved, dict(mode='report_only', comparison=bound(comparison), source=bound(source)))
    write(saved.parent / 'completion.json', dict(files=stamps([saved])))
    assert review_status(tmp_path, manifest)['frame_review'] == str(saved)
    board.write_bytes(b'changed board')
    assert review_status(tmp_path, manifest) is None
