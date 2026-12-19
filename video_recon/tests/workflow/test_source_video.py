"""SourceVideo gives the sequential decode frame for every set/read, in any order."""
import re
from pathlib import Path

import cv2
import numpy as np
import pytest

from obj_retarget.video_frames import SourceVideo, read_frames

ROOT = Path(__file__).resolve().parents[2] / 'obj_retarget'


@pytest.fixture(scope='module')
def video(tmp_path_factory):
    path = tmp_path_factory.mktemp('video') / 'numbered.mp4'
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 30., (64, 48))
    for f in range(40):
        image = np.zeros((48, 64, 3), np.uint8)
        image[:, :f + 1] = 255
        writer.write(image)
    writer.release()
    return path


def test_any_order_matches_sequential_decode(video):
    wanted = [0, 7, 7, 3, 39, 12, 0, 25, 24]
    truth = read_frames(video, wanted)
    cap = SourceVideo(video)
    assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 40
    for f in wanted:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        assert cap.get(cv2.CAP_PROP_POS_FRAMES) == f
        ok, image = cap.read()
        assert ok and np.array_equal(image, truth[f])
        assert cap.get(cv2.CAP_PROP_POS_FRAMES) == f + 1
    cap.release()


def test_sequential_reads_and_grabs_continue_after_a_seek(video):
    truth = read_frames(video, list(range(40)))
    cap = SourceVideo(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 5)
    assert cap.grab() and cap.grab()
    ok, image = cap.read()
    assert ok and np.array_equal(image, truth[7])
    cap.set(cv2.CAP_PROP_POS_FRAMES, 40)
    assert cap.read() == (False, None)
    cap.release()


def test_no_module_seeks_with_opencv():
    """CAP_PROP_POS_FRAMES on a raw cv2.VideoCapture returns a nearby frame on phone videos."""
    offenders = []
    for path in ROOT.rglob('*.py'):
        if path.name == 'video_frames.py':
            continue
        text = path.read_text()
        if re.search(r'\.set\(\s*cv2\.CAP_PROP_POS_FRAMES', text) and re.search(r'cv2\.VideoCapture\(', text):
            seeks = [m.start() for m in re.finditer(r'\.set\(\s*cv2\.CAP_PROP_POS_FRAMES', text)]
            for at in seeks:
                opened = [m for m in re.finditer(r'(cv2\.VideoCapture|SourceVideo)\(', text[:at])]
                if opened and opened[-1].group(1) == 'cv2.VideoCapture':
                    offenders.append(f'{path.relative_to(ROOT.parent)}:{text[:at].count(chr(10)) + 1}')
    assert not offenders, offenders


def test_sheets_show_just_the_listed_frames(video, tmp_path):
    from obj_retarget.video_frames import main, sheets
    value = sheets(video, tmp_path / 'listed', frame_ids=[12, 3, 3, 30])
    assert value['frames'] == 3 and Path(value['sheets'][0]).name == 'sheet_000003_000030.jpg'
    main(['sheets', str(video), str(tmp_path / 'cli'), '--frames', '5,6'])
    assert [p.name for p in (tmp_path / 'cli').iterdir()] == ['sheet_000005_000006.jpg']
    with pytest.raises(ValueError, match='outside the video'):
        sheets(video, tmp_path / 'bad', frame_ids=[40])
