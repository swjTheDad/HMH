"""The frames stage writes every frame and the gallery exactly as one thread writing them and reading them back did."""
import hashlib
from pathlib import Path

import cv2
import numpy as np
import pytest

from obj_retarget.workflow import media


class Capture:
    """A video of given frames, its container declaring `declared` of them."""

    def __init__(self, frames, declared=None, fps=30.):
        self.frames, self.declared, self.fps, self.at = frames, len(frames) if declared is None else declared, fps, 0

    def get(self, prop):
        return dict([(cv2.CAP_PROP_FPS, self.fps), (cv2.CAP_PROP_FRAME_COUNT, self.declared)]).get(prop, 0)

    def isOpened(self):
        return True

    def read(self):
        if self.at >= len(self.frames):
            return False, None
        self.at += 1
        return True, self.frames[self.at - 1].copy()

    def release(self):
        pass


def frames(n=37, size=(96, 64)):
    rng = np.random.default_rng(3)
    base = rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    return [np.roll(base, 3 * i, axis=1) for i in range(n)]


def one_thread(video, output):
    """The stage as it was: each frame written in turn, then every PNG read back for the gallery."""
    output = Path(output); directory = output / 'frames'; directory.mkdir()
    cap = cv2.VideoCapture(str(video)); fps = float(cap.get(cv2.CAP_PROP_FPS))
    declared = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); n = 0; size = None
    while True:
        ok, im = cap.read()
        if not ok:
            break
        size = [im.shape[1], im.shape[0]]
        assert cv2.imwrite(str(directory / f'{n:06d}.png'), im)
        n += 1
    cap.release()
    if n < 2 or (declared > 0 and declared != n):
        raise ValueError(f'Decoded {n} of declared {declared} frames')
    gallery = media.pages(((i, cv2.imread(str(directory / f'{i:06d}.png'))) for i in range(n)), output / 'source_gallery', 'source')
    return dict(frames_dir=str(directory), frame_count=n, fps=fps, size=size, gallery=gallery,
                frame_convention='zero-based sequential decode', video=str(video))


def files(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob('*')) if p.is_file()}


def test_frames_and_gallery_are_the_same_bytes_as_one_thread_writing_and_reading_back(tmp_path, monkeypatch):
    shown = frames()
    monkeypatch.setattr(cv2, 'VideoCapture', lambda path: Capture(shown))
    (tmp_path / 'a').mkdir(); (tmp_path / 'b').mkdir()
    before = one_thread('v.mp4', tmp_path / 'a')
    after = media.decode('v.mp4', tmp_path / 'b', writers=3)
    assert files(tmp_path / 'a') == files(tmp_path / 'b') and len(files(tmp_path / 'b')) == 37 + 3
    same = lambda r, root: {k: (v.replace(str(root), '') if isinstance(v, str) else [p.replace(str(root), '') for p in v]
                                if k == 'gallery' else v) for k, v in r.items()}
    assert same(before, tmp_path / 'a') == same(after, tmp_path / 'b')


def test_a_video_that_does_not_decode_whole_still_raises_and_leaves_no_gallery(tmp_path, monkeypatch):
    shown = frames(20)
    monkeypatch.setattr(cv2, 'VideoCapture', lambda path: Capture(shown, declared=25))
    with pytest.raises(ValueError, match='Decoded 20 of declared 25 frames'):
        media.decode('v.mp4', tmp_path, writers=2)
    assert not (tmp_path / 'source_gallery').exists() and len(list((tmp_path / 'frames').glob('*.png'))) == 20


def test_a_frame_that_cannot_be_written_raises_as_before(tmp_path, monkeypatch):
    shown = frames(30)
    monkeypatch.setattr(cv2, 'VideoCapture', lambda path: Capture(shown))
    write = cv2.imwrite
    monkeypatch.setattr(cv2, 'imwrite', lambda path, im, *a: False if path.endswith('000007.png') else write(path, im, *a))
    with pytest.raises(IOError, match='Frame write failed'):
        media.decode('v.mp4', tmp_path, writers=2)
    assert not (tmp_path / 'source_gallery').exists()
