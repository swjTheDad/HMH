"""Where each foot is planted, from the reviewed foot states and the image.

The semantics give intervals (fixed, pivot, slide, airborne, unknown); a fixed
interval often hides small steps and shuffles. A foot is planted only where its
ankle keypoint is still in the image: inside a fixed interval moving frames
become 'near' (on or near the floor, free to move); in an unknown interval a long
still stretch becomes planted (a stance foot while walking). Planted runs are
split where the ankle has drifted, so one anchor never spans a step.

A pivot (the foot turning in place) holds only where the ankle stays at its place in the
image too: 33 frames of one clip were reviewed as pivots while the ankles took two walking steps
(.6 of the person's height); holding them there crossed the legs.
"""
import numpy as np
from scipy.ndimage import median_filter

from . import units
from .clip import runs

ANKLES = {'left': 15, 'right': 16}     # COCO keypoints
SMPLX_ANKLES = {'left': 7, 'right': 8}
DEFAULTS = dict(still=.008, drift=.03, min_run=3, unknown_min_run=6, min_score=.5, settle=2, window=5)
# still: the ankle keypoint's speed below which a foot is still, in the person's image heights per reference frame
# (units.py: 1/30 s, so .24 heights a second); min_run, unknown_min_run, settle and the speed's median window are
# durations in reference frames. units.at_rate converts them to the clip's frame rate (TIME).
TIME = dict(still='speed', min_run='frames', unknown_min_run='frames', settle='frames', window='window')


def views(clip, joints):
    """Per side, the ankle keypoint's units.View: the keypoint taken at the depth the body's ankle has in each frame's
    camera (joints (n, J, 3), camera), so a moving camera's own image motion is not read as the foot's."""
    return {side: units.View(clip.K, units.steady_of(clip), np.asarray(joints)[:, j, 2]) for side, j in SMPLX_ANKLES.items()}


def person_heights(people):
    """Height in pixels of each frame's person mask (NaN where empty)."""
    rows = people.any(2)
    first, last = rows.argmax(1), rows.shape[1] - 1 - rows[:, ::-1].argmax(1)
    return np.where(rows.any(1), last - first + 1, np.nan).astype(float)


def plan(states, keypoints, scores, people, valid, options=None, floor=True, fps=None, view=None):
    """Per side: planted (n,), near (n,) masks and planted runs [(start, end)], in frames. An ankle counts as seen
    inside the image only. floor: whether the scene has the floor the person stands on; without one, a foot whose state
    is unknown is not taken for planted however still its keypoint (nothing it would stand on), the states a reviewer
    gave (fixed, pivot, slide) still hold. fps: the clip's frame rate (the tolerances are per reference frame, units.py;
    None: 30). view: per side a units.View of the ankle keypoint (views); with it "still" and "drifted" are measured with
    the camera's own motion taken out (a planted foot seen by a hand-held camera moves in the image); None: a camera
    at rest."""
    o = units.at_rate(dict(DEFAULTS, **(options or {})), units.REFERENCE_FPS if fps is None else fps, TIME)
    H, W = np.asarray(people).shape[1:]
    height = person_heights(people)
    height = np.where(np.isfinite(height), height, np.nanmedian(height))
    out = {}
    for side, k in ANKLES.items():
        p = keypoints[:, k]
        look = view[side] if view else None
        speed = np.zeros(len(p))
        if len(p) > 2:
            if look is None:
                speed[1:-1] = np.linalg.norm(p[2:] - p[:-2], axis=1) / 2
            else:                                      # both neighbours as the middle frame's camera sees them
                middle = np.arange(1, len(p) - 1)
                speed[1:-1] = np.linalg.norm(look.seen(p, middle, middle + 1) - look.seen(p, middle, middle - 1), axis=1) / 2
            speed[0], speed[-1] = speed[1], speed[-2]
        speed = median_filter(speed, o['window'], mode='nearest') / height
        inside = (p[:, 0] >= 0) & (p[:, 0] < W) & (p[:, 1] >= 0) & (p[:, 1] < H)
        seen = (scores[:, k] >= o['min_score']) & valid & inside
        still = (speed < o['still']) & seen
        state = np.asarray(states[side])
        planted = (state == 'fixed') & still
        for a, b in runs((state == 'unknown') & still) if floor else ():
            if b - a + 1 >= o['unknown_min_run']:
                planted[a:b + 1] = True
        near = ((state == 'fixed') & ~planted) | np.isin(state, ('pivot', 'slide'))
        out[side] = dict(planted=planted & valid, near=near & valid, runs=steady_runs(p, height, planted, o, look),
                         pivots=steady_runs(p, height, (state == 'pivot') & seen, o, look), speed=speed)
    return out


def steady_runs(p, height, mask, o, view=None):
    """Runs of a mask, split where the ankle drifted from the run start, so one anchor never spans a step. The next
    anchor starts `settle` frames after the split: the foot gets those frames to move from one place to the next
    (back to back, it had to jump within a frame). view: the ankle's units.View (the drift as the run start's camera
    sees it)."""
    anchors = []
    for a, b in runs(mask):
        start, f = a, a + 1
        while f <= b:
            here = p[f] if view is None else view.seen(p, [start], [f])[0]
            if np.linalg.norm(here - p[start]) / height[f] > o['drift']:
                if f - start >= o['min_run']:
                    anchors.append((start, f - 1))
                start = f = f + o['settle']
            f += 1
        if b + 1 - start >= o['min_run']:
            anchors.append((start, b))
    return anchors
