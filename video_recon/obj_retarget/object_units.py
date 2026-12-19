"""The lengths and times of the object stage, declared once.

A scene's unit is whatever its reconstruction made it: the same number is a different distance in every video. So a
tolerance of the object is never a number of scene units:

  length   a share of the object's length (its longest extent at the session's scale; `length`). A contact band of .01
           is one percent of the object, whatever the scene's scale. Environment priors written with
           `"lengths": "object_length"` (the template writes it) give every band, sigma and tolerance this way, and
           `scaled` turns them into scene units once, where the priors are loaded. Priors without the field are read
           as before, in scene units: sessions frozen earlier keep their numbers.
  time     seconds. `frames` turns a duration into this clip's frames and `per_frame` a speed per second into one per
           frame, at the clip's frame rate (30 fps where a programmatic clip has none).
"""
import numpy as np

REFERENCE_FPS = 30.
LENGTHS = ('scene', 'object_length')

# Shares of the object's length (priors with lengths: object_length).
PENETRATION = .005      # how far a vertex may enter a scene box, or pass a barrier, before the pose is not physical
CONTACT_SIGMA = .015    # the scale of a contact band's violation in the solve, and of a collision's loss
COLLISION_STEP = .005   # the penetration past the tolerance that costs one unit in the solver's collision residual
# The same three in scene units, for priors written before the field existed (their sessions must load as they were).
LEGACY = dict(penetration=.001, contact_sigma=.003, collision_step=.001)


def length(vertices):
    """The object's length: the longest extent of its (scaled) vertices."""
    return float(np.ptp(np.asarray(vertices, float), axis=0).max())


def scales(spec, object_length):
    """(factor, defaults) of an environment-priors spec: the scene units of one unit of its lengths, and its default
    penetration tolerance, contact sigma and collision step in scene units."""
    mode = spec.get('lengths', 'scene')
    if mode not in LENGTHS:
        raise ValueError(f'lengths is one of {LENGTHS}')
    if mode == 'scene':
        return 1., dict(LEGACY)
    return float(object_length), dict(penetration=PENETRATION * object_length, contact_sigma=CONTACT_SIGMA * object_length,
                                      collision_step=COLLISION_STEP * object_length)


def fps_of(value):
    """A frame rate (frames per second); 30 where none is given."""
    value = REFERENCE_FPS if value is None else float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError('a clip needs a positive frame rate')
    return value


def frames(seconds, fps=None, least=1):
    """A duration in seconds as a whole number of this clip's frames, at least `least`."""
    return max(int(least), int(round(float(seconds) * fps_of(fps))))


def per_frame(rate, fps=None):
    """A speed per second as one per frame of this clip."""
    return float(rate) / fps_of(fps)
