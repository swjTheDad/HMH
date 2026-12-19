"""Looks: images reviewed by a fresh viewer outside the caller's context, bound to the files that were looked at."""
import json
from pathlib import Path

import numpy as np
import pytest

from obj_retarget.look import packet
from obj_retarget.workflow.io import read, write


def image(path, value=0, size=(64, 48)):
    import cv2
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), np.full((size[1], size[0], 3), value, np.uint8))
    return path


def answer(task, verdict='ok', **more):
    rows = [dict(n=n, verdict=verdict, seen=f'board {n}: the outline lies on the source in every tile') for n in task['images']]
    write(task['answer'], dict(viewer='test-viewer', answer='everything matches the source', images=rows, **more))


def test_a_look_lists_every_image_once_with_its_hash_and_one_task_per_viewer(tmp_path):
    boards = [image(tmp_path / 'boards' / f'b{i:02d}.jpg', i) for i in range(7)]
    made = packet.new(tmp_path / 'look', 'does the mesh lie on the source?', packet.collect(boards + boards[:2]), per=3)
    manifest = read(tmp_path / 'look' / 'look.json')
    assert made['images'] == 7 and [r['n'] for r in manifest['images']] == list(range(1, 8))
    assert all(r['sha256'] == packet.sha256(r['path']) for r in manifest['images'])
    # 3 + 3 + 1: a remnant of one image joins the viewer before it rather than starting a viewer of its own
    assert [t['images'] for t in manifest['tasks']] == [[1, 2, 3], [4, 5, 6, 7]]
    assert made['viewers'] == 2 and len(made['prompts']) == 2
    text = Path(manifest['tasks'][1]['task']).read_text()
    assert all(str(boards[i]) in text for i in (3, 4, 5, 6)) and str(boards[0]) not in text
    assert 'does the mesh lie on the source?' in text and manifest['tasks'][1]['answer'] in text


def test_viewers_are_cut_by_how_much_they_would_hold_and_told_their_budget(tmp_path):
    small = [image(tmp_path / f's{i}.jpg', i) for i in range(6)]
    large = [image(tmp_path / f'l{i}.jpg', i, size=(3000, 1500)) for i in range(5)]           # about 2700 tokens each, scaled to 2000 px
    rows = [dict(n=i + 1, tokens=packet.tokens(p)) for i, p in enumerate(large + small)]
    assert rows[0]['tokens'] > 2000 and rows[-1]['tokens'] < 10
    assert [[r['n'] for r in part] for part in packet.split(rows, per=20, per_tokens=6000)] == [[1, 2], [3, 4], [5, 6, 7, 8, 9, 10, 11]]
    assert [len(part) for part in packet.split(rows, per=4, per_tokens=10 ** 9)] == [4, 4, 3]
    packet.new(tmp_path / 'look', 'q', small[:1] + large[:1], video='/clips/source.mp4', extra=2)
    text = (tmp_path / 'look' / 'TASK.md').read_text()
    assert f'`{large[0]}` *' in text and f'`{small[0]}` *' not in text      # only the image the client scales down is worth cropping
    assert '最多 2 次' in text and '/clips/source.mp4' in text
    packet.new(tmp_path / 'none', 'q', small[:1], video='/clips/source.mp4', extra=0)
    assert '/clips/source.mp4' not in (tmp_path / 'none' / 'TASK.md').read_text()


def test_a_look_is_made_once_and_only_of_images(tmp_path):
    board = image(tmp_path / 'a.jpg')
    packet.new(tmp_path / 'look', 'q', [board])
    with pytest.raises(FileExistsError):
        packet.new(tmp_path / 'look', 'q', [board])
    (tmp_path / 'clip.mp4').write_bytes(b'x')
    with pytest.raises(ValueError, match='Not an image'):
        packet.collect([tmp_path / 'clip.mp4'])
    with pytest.raises(ValueError, match='question'):
        packet.new(tmp_path / 'other', ' ', [board])
    with pytest.raises(ValueError, match='Unknown kind'):
        packet.new(tmp_path / 'third', 'q', [board], kinds=['nothing'])


def test_the_boards_of_a_step_packet_and_their_findings_reach_the_viewer(tmp_path):
    a, b = image(tmp_path / 'run' / 'boards' / 'finding_00.jpg', 1), image(tmp_path / 'run' / 'boards' / 'overview.jpg', 2)
    findings = [dict(id='contact:left:3-9', check='contact', tier='contact', side='left', interval=[3, 9], worst=14.5,
                     board=str(a), route='the fingertips left the grasp; inspect the grip'),
                dict(id='slide:1-2', check='slide', tier='body', interval=[1, 2], board=str(tmp_path / 'elsewhere.jpg'), route='x')]
    write(tmp_path / 'packet.json', dict(boards=[packet.bound(a), packet.bound(b)], humanfit=dict(findings=findings)))
    paths = packet.collect(packet=tmp_path / 'packet.json')
    assert paths == [a.resolve(), b.resolve()]
    packet.new(tmp_path / 'look', 'are the findings real?', paths, kinds=['humanfit'], findings=tmp_path / 'packet.json')
    text = (tmp_path / 'look' / 'TASK.md').read_text()
    assert 'contact:left:3-9' in text and 'worst 14.5' in text and 'the fingertips left the grasp' in text
    assert 'slide:1-2' not in text                       # a finding drawn on a board that is not in this look
    assert packet.LEGENDS['humanfit'] in text
    assert packet.collect(packet=tmp_path / 'packet.json', match=['overview']) == [b.resolve()]


def test_check_wants_every_image_answered_and_binds_the_review(tmp_path):
    boards = [image(tmp_path / f'b{i}.jpg', i) for i in range(4)]
    look = tmp_path / 'look'
    packet.new(look, 'q', boards, per=2)
    tasks = read(look / 'look.json')['tasks']
    with pytest.raises(ValueError, match='not written yet'):
        packet.check(look)
    answer(tasks[0])
    write(tasks[1]['answer'], dict(viewer='v', answer='one is off', images=[
        dict(n=3, verdict='wrong', seen='x'), dict(n=9, verdict='ok', seen='a board that is not in this task')]))
    with pytest.raises(ValueError) as err:
        packet.check(look)
    for expected in ('image 3: verdict must be one of', 'image 4 has no entry', 'not in this task: [9]'):
        assert expected in str(err.value)
    with pytest.raises(ValueError):
        packet.check(look, part=Path(tasks[1]['answer']).name)
    assert packet.check(look, part=Path(tasks[0]['answer']).name)['ok']          # the first viewer's own check passes
    write(tasks[1]['answer'], dict(viewer='v', answer='one is off', doubts=['image 4, the last tile'], images=[
        dict(n=3, verdict='problem', seen='tile 2: the mesh stands a hand-width left of the object', frames=[12, 13]),
        dict(n=4, verdict='unclear', seen='motion blur hides the far end in every tile')]))
    review = packet.check(look)
    assert review['counts'] == dict(ok=2, problem=1, unclear=1)
    assert [i['path'] for i in review['images']] == [str(b.resolve()) for b in boards]
    assert review['actually_viewed'] is True and 'look' in review['reviewer']
    said = packet.brief(review)
    assert 'b2.jpg f12,13: tile 2: the mesh stands' in said and 'b3.jpg' in said and 'b0.jpg' not in said
    assert 'b0.jpg' in packet.brief(review, everything=True) and 'doubts: image 4' in said
    assert packet.review_of(look)['review']['path'] == str(look / 'review.json')
    image(boards[0], 200)                                # a board drawn again after the look
    with pytest.raises(ValueError, match='changed after the look'):
        packet.check(look)
    with pytest.raises(ValueError, match='no longer matches'):
        packet.review_of(look)


def test_a_review_that_names_a_look_carries_its_images_and_viewer(tmp_path):
    boards = [image(tmp_path / f'b{i}.jpg', i) for i in range(3)]
    own = image(tmp_path / 'own.jpg', 9)
    look = tmp_path / 'look'
    packet.new(look, 'q', boards)
    answer(read(look / 'look.json')['tasks'][0])
    packet.check(look)
    record = dict(run='r', review=dict(look=str(look), reviewer='this conversation', notes='the grip is right',
                                       images=[packet.bound(own)]))
    out = packet.expand(record)
    review = out['review']
    assert review['actually_viewed'] is True and review['notes'] == 'the grip is right'
    assert review['reviewer'].startswith('this conversation with viewer subagent')
    assert [i['path'] for i in review['images']] == [str(own.resolve())] + [str(b.resolve()) for b in boards]
    assert review['look'] == [packet.bound(look / 'review.json')]
    assert packet.expand(out) == out                     # bound once: expanding again changes nothing
    bare = packet.expand(dict(look=str(look)))           # the viewer's answer stands in for notes the reviewer left out
    assert bare['notes'] == 'everything matches the source' and len(bare['images']) == 3
    from obj_retarget.video_task.step import bind_review
    bound = bind_review(dict(review=dict(look=str(look), images=[str(own)])))['review']
    assert [i['path'] for i in bound['images']][0] == str(own.resolve()) and all('sha256' in i for i in bound['images'])
    with pytest.raises(ValueError, match='look check'):
        packet.expand(dict(look=str(tmp_path / 'never_made')))


def test_an_object_answer_takes_the_members_a_look_bound(tmp_path):
    boards = [image(tmp_path / 'cmp' / f'sequence_{i}.jpg', i) for i in range(3)]
    write(tmp_path / 'cmp' / 'packet.json', dict(run='r', members=[packet.bound(b) for b in boards]))
    look = tmp_path / 'look'
    packet.new(look, 'q', boards[:2])
    answer(read(look / 'look.json')['tasks'][0])
    packet.check(look)
    request = dict(packet=str(tmp_path / 'cmp' / 'packet.json'), look=str(look), viewed_images=[str(boards[2].resolve())],
                   decision='adopt')
    out = packet.answer_with_look(request)
    assert out is request and set(out['viewed_images']) == {str(b.resolve()) for b in boards}     # two looked at, one opened
    assert out['packet_sha256'] == packet.sha256(tmp_path / 'cmp' / 'packet.json') and out['actually_viewed'] is True
    partial = packet.answer_with_look(dict(packet=str(tmp_path / 'cmp' / 'packet.json'), look=str(look)))
    assert len(partial['viewed_images']) == 2            # the third member is neither looked at nor listed: the tool's check fails it
    untouched = dict(packet='p', viewed_images=['a'])
    assert packet.answer_with_look(untouched) == dict(packet='p', viewed_images=['a'])


def test_the_command_line(tmp_path, capsys, monkeypatch):
    from obj_retarget.look.__main__ import main
    board = image(tmp_path / 'b.jpg')
    monkeypatch.setattr('sys.argv', ['look', 'new', str(tmp_path / 'look'), '--ask', 'q', '--images', str(board)])
    main()
    made = json.loads(capsys.readouterr().out)
    assert made['viewers'] == 1 and made['prompts'][0].startswith('读取 ')
    monkeypatch.setattr('sys.argv', ['look', 'check', str(tmp_path / 'look')])
    with pytest.raises(SystemExit):
        main()
    assert 'not written yet' in capsys.readouterr().out
    answer(read(tmp_path / 'look' / 'look.json')['tasks'][0])
    main()
    assert 'look look: 1 images: 1 ok' in capsys.readouterr().out


def test_a_decision_that_names_a_look_rests_on_its_images(tmp_path):
    from obj_retarget.pipeline import decisions
    boards = [image(tmp_path / f'b{i}.jpg', i) for i in range(2)]
    own = image(tmp_path / 'own.jpg', 7)
    look = tmp_path / 'look'
    packet.new(look, 'q', boards)
    answer(read(look / 'look.json')['tasks'][0])
    packet.check(look)
    row = dict(schema='decision/v1', id='d1', stage='scene', scope='batch', point='p', question='q', kind='approve',
               policy='agent', checks=dict(a=True), verdict='accept', reason='seen', viewed=[dict(path=str(own))], look=str(look))
    folder = tmp_path / 'decisions'
    write(folder / 'd1.json', row)
    records, found = decisions.load(folder)
    assert found == [] and [Path(v['path']).name for v in records[0]['viewed']] == ['own.jpg', 'b0.jpg', 'b1.jpg']
    assert all(v.get('sha256') for v in records[0]['viewed']) and records[0]['look'] == [packet.bound(look / 'review.json')]
    write(folder / 'd1.json', dict(row, viewed=[], look=str(look)))            # a look alone is what the decision viewed
    assert decisions.load(folder)[1] == []
    write(folder / 'd1.json', dict(row, look=str(tmp_path / 'nothing')))
    assert any('look check' in text for text in decisions.load(folder)[1])
