import json
from types import SimpleNamespace

from obj_retarget.pipeline.prompts import answered


def test_answered_lists_this_items_resolved_issues_with_their_notes(tmp_path):
    folder = tmp_path / 'issues'
    folder.mkdir()
    rows = [dict(id=1, video='v1', title='tool picks the wrong face', state='resolved', resolution=dict(note='fixed, run X again')),
            dict(id=2, video='v1', title='still open', state='open'),
            dict(id=3, video='v2', title='other video', state='resolved', resolution=dict(note='n')),
            dict(id=4, video='main', title='over budget', state='resolved', resolution=dict(note='ok'))]
    for r in rows:
        (folder / f"{r['id']:04d}.json").write_text(json.dumps(r))
    run = SimpleNamespace(root=tmp_path)
    text = answered(run, 'v1')
    assert '#1 tool picks the wrong face' in text and 'fixed, run X again' in text
    assert '#2' not in text and '#3' not in text and '#4' not in text
    assert '#4 over budget' in answered(run, 'main')
    assert answered(run, 'v9') == ''
