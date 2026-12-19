"""Durations of the asset tools in real time.

A "frame" in a setting is a reference frame of 1/30 s, the rate the settings were tuned at (humanfit/units.py holds
the conversion); a video's own frame rate and the stride of its observations are read once, where the observations are
loaded. At 30 fps with every frame observed, each number is exactly what it was.
"""
import numpy as np

from ..humanfit.units import REFERENCE_FPS, frames


def clock(obs):
    """(fps, stride) of loaded observations (a dict or an open npz): the video's frame rate (30 where none is recorded)
    and the source frames between consecutive observation rows."""
    names = obs.files if hasattr(obs, 'files') else obs
    fps = float(obs['fps']) if 'fps' in names and np.isfinite(float(obs['fps'])) and float(obs['fps']) > 0 else REFERENCE_FPS
    ids = np.asarray(obs['frame_ids'])
    stride = max(1, int(round(float(np.median(np.diff(ids)))))) if len(ids) > 1 else 1
    return fps, stride


def source_frames(count, fps):
    """A duration of `count` reference frames as a difference of this video's source frame numbers."""
    return frames(count, fps)


def rows(count, fps, stride=1, least=1):
    """A duration of `count` reference frames in observation rows (`stride` source frames apart), at least `least`."""
    if fps == REFERENCE_FPS and stride == 1:
        return count
    return max(least, int(round(count * fps / REFERENCE_FPS / stride)))
