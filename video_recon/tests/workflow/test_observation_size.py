"""The observations keep the video's own shape: 640 x 360 for 16:9 as before, 640 x 480 for 4:3 (not squashed)."""
import cv2
import numpy as np

from obj_retarget.workflow.backend import observation_size


def make(path, w, h):
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 30, (w, h))
    for _ in range(3):
        out.write(np.zeros((h, w, 3), np.uint8))
    out.release()


def test_the_observation_size_follows_the_video_aspect(tmp_path):
    for (w, h), want in (((1280, 720), [640, 360]), ((2048, 1536), [640, 480]), ((720, 1280), [640, 1138])):
        make(tmp_path / f'{w}x{h}.mp4', w, h)
        assert observation_size(tmp_path / f'{w}x{h}.mp4') == want
