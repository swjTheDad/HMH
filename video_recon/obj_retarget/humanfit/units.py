"""The units and the time of a clip, converted in one place.

Every tolerance of the person is declared in the person's own units and in real time, whatever the scene's scale, the
video's frame rate or the camera's motion:

  length   millimetres or centimetres of the body model's metres. `metres(clip, size)` gives the scene units of one such
           metre (Human3R's global scale times the fitted body size); a length in scene units is never a default.
  time     a "frame" in a tolerance is a reference frame of 1/REFERENCE_FPS s (30 fps: the rate the tolerances were
           tuned at). `frames` turns a duration in reference frames into this clip's frames, `per_frame` a speed
           (order 1) or an acceleration (order 2) per reference frame into one per frame of this clip, and `at_rate`
           converts a whole options dict by a table of its keys' kinds. A measured row is normalised the other way
           (`per_reference`), so one tolerance reads it at every frame rate. At 30 fps every factor is exactly 1.
  frame    what must not move (a planted foot) or must move smoothly (a joint) is measured in a fixed frame, not in
           the camera: `steady` gives each frame's rigid transform from its camera to the first frame's camera through
           the world (the world itself up to one rigid transform, so every distance, speed and acceleration is the
           world's), and `fixed` applies it. A camera at rest (`camera`: its estimated path stays within the estimate's
           own drift) transforms nothing, so its clips' numbers are exactly what they are in the camera.

Programmatic clips (tests, tools) may lack a frame rate or camera poses: 30 fps and a camera at rest are assumed there.
"""
import numpy as np

REFERENCE_FPS = 30.


def fps_of(clip):
    """The clip's frame rate (frames per second); 30 where a programmatic clip has none."""
    value = clip if isinstance(clip, (int, float)) else getattr(clip, 'fps', None)
    value = REFERENCE_FPS if value is None else float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError('a clip needs a positive frame rate')
    return value


def rate(clip):
    """This clip's frames per reference frame (1 at 30 fps, 2 at 60)."""
    return fps_of(clip) / REFERENCE_FPS


def frames(count, clip, odd=False):
    """A duration of `count` reference frames in this clip's frames: at least 1 (0 stays 0), odd for a filter window."""
    if count is None or not np.isfinite(count) or count <= 0:
        return count
    r = rate(clip)
    k = count if r == 1. else max(1, int(round(count * r)))
    if odd and r != 1. and k % 2 == 0:
        k += 1
    return type(count)(k) if isinstance(count, (int, np.integer)) else k


def per_frame(value, clip, order=1):
    """A speed (order 1) or an acceleration (order 2) per reference frame, as one per frame of this clip."""
    r = rate(clip)
    return value if r == 1. else value / r ** order


def per_reference(value, clip, order=1):
    """A measured speed (order 1) or acceleration (order 2) per frame of this clip, per reference frame."""
    r = rate(clip)
    return value if r == 1. else value * r ** order


def at_rate(options, clip, kinds):
    """A copy of `options` at this clip's frame rate. kinds: {key: 'frames' | 'window' (frames, kept odd) | 'speed' |
    'acceleration'}; a tuple value converts each entry; keys the options lack are skipped."""
    r = rate(clip)
    if r == 1.:
        return dict(options)
    out = dict(options)
    convert = dict(frames=lambda v: frames(v, clip), window=lambda v: frames(v, clip, odd=True),
                   speed=lambda v: per_frame(v, clip, 1), acceleration=lambda v: per_frame(v, clip, 2))
    for key, kind in kinds.items():
        if key in out and out[key] is not None and not isinstance(out[key], bool):
            v = out[key]
            out[key] = type(v)(convert[kind](x) for x in v) if isinstance(v, (tuple, list)) else convert[kind](v)
    return out


def knots(n, clip):
    """Where a per-frame unknown lives in time: None when the clip has at most one frame per reference frame (one
    unknown a frame), else (frames (k,), weights (n, k)): one unknown every 1/30 s (at those frames, the last frame
    included) and each frame's value linear between its two neighbours. An optimiser then has as many unknowns a second,
    and the same conditioning against a smoothness tolerance, at every frame rate; what the unknowns correct keeps the
    clip's own frames."""
    r = rate(clip)
    if r <= 1. or n < 3:
        return None
    at = np.arange(0., n - 1, r)
    at = np.r_[at, n - 1.] if at[-1] < n - 1 - 1e-9 else at
    weights = np.zeros((n, len(at)))
    for f in range(n):
        j = int(np.clip(np.searchsorted(at, f, side='right') - 1, 0, len(at) - 2))
        u = (f - at[j]) / (at[j + 1] - at[j])
        weights[f, j], weights[f, j + 1] = 1 - u, u
    return np.round(at).astype(int), weights


def metres(clip, size=1.):
    """Scene units of one metre of the person (the body model's scale times the fitted size)."""
    return float(clip.scale) * float(size)


REST = dict(window=15, drift_mm=50., drift_deg=1., despike=3)
# A camera's path is an estimate: a camera on a tripod reads a path that jitters about one place (the clips this was
# tuned on: 1-2 mm a frame in the person's units, single frames 10-20 mm and 0.5 deg off, a slow drift of up to 30 mm
# over a clip). Taken for motion, that jitter would be put into everything the fit keeps still or smooth in the world.
# So the path is first smoothed over `window` reference frames (median, then mean); a camera that stays within
# drift_mm (the person's millimetres) and drift_deg of where it started is at rest, and nothing is transformed (the
# estimate cannot tell less from its own drift). A camera that moves keeps its path frame by frame, with single-frame
# spikes removed (a median over `despike` frames).


def camera(c2w, scale_s=1., fps=REFERENCE_FPS, mode=None):
    """What a clip's camera does: dict(motion 'at rest' | 'moving', drift_mm, drift_deg (the smoothed path's largest
    distance and turn from its start), jitter_mm (the median step between frames), steady: (n, 4, 4) each frame's
    camera -> the first frame's camera through the world, or None at rest). mode: 'at_rest' or 'moving' decides it
    whatever the path says (an agent's call); None: by the path (REST). scale_s: scene units per metre of the person."""
    from scipy.ndimage import median_filter, uniform_filter1d
    from scipy.spatial.transform import Rotation
    if mode not in (None, 'at_rest', 'moving'):
        raise ValueError('camera is None (decided by its path), "at_rest" or "moving"')
    if c2w is None or np.ndim(c2w) != 3 or len(c2w) < 2:
        return dict(motion='at rest', drift_mm=0., drift_deg=0., jitter_mm=0., steady=None)
    c2w = np.asarray(c2w, float)
    n = len(c2w)
    place = c2w[:, :3, 3] / float(scale_s) * 1000
    turn = (Rotation.from_matrix(c2w[0, :3, :3]).inv() * Rotation.from_matrix(c2w[:, :3, :3])).as_rotvec()
    window = min(frames(REST['window'], fps, odd=True), n)
    smooth = lambda x: uniform_filter1d(median_filter(x, size=(window, 1), mode='nearest'), window, axis=0, mode='nearest')
    drift_mm = float(np.linalg.norm(smooth(place) - smooth(place)[0], axis=1).max())
    drift_deg = float(np.degrees(np.linalg.norm(smooth(turn) - smooth(turn)[0], axis=1).max()))
    info = dict(drift_mm=round(drift_mm, 2), drift_deg=round(drift_deg, 3),
                jitter_mm=round(float(np.median(np.linalg.norm(np.diff(place, axis=0), axis=1))), 3))
    moving = mode == 'moving' or (mode is None and (drift_mm > REST['drift_mm'] or drift_deg > REST['drift_deg']))
    if np.array_equal(c2w, np.broadcast_to(c2w[0], c2w.shape)) or not moving:
        return dict(info, motion='at rest', steady=None)
    k = min(frames(REST['despike'], fps, odd=True), n)
    path = c2w.copy()
    if k >= 3:                                      # a frame's pose against its neighbours': the median, spike-free
        path[:, :3, 3] = median_filter(c2w[:, :3, 3], size=(k, 1), mode='nearest')
        local = np.stack([(Rotation.from_matrix(c2w[:, :3, :3]).inv()
                           * Rotation.from_matrix(c2w[np.clip(np.arange(n) + d, 0, n - 1), :3, :3])).as_rotvec()
                          for d in range(-(k // 2), k // 2 + 1)])
        path[:, :3, :3] = (Rotation.from_matrix(c2w[:, :3, :3]) * Rotation.from_rotvec(np.median(local, 0))).as_matrix()
    return dict(info, motion='moving', steady=np.linalg.inv(path[0])[None] @ path)


def steady(c2w, scale_s=1., fps=REFERENCE_FPS, mode=None):
    """(n, 4, 4) rigid transforms from each frame's camera to the first frame's camera through the world, or None for
    a camera at rest (camera: no poses, all the same, or a path within its estimate's own drift): then nothing is
    transformed and nothing changes numerically."""
    return camera(c2w, scale_s, fps, mode)['steady']


def steady_of(clip):
    """steady() of a clip's camera (its poses, the person's scale, its frame rate and `camera`, an agent's decision
    'at_rest' / 'moving' or None), cached on the clip with what was found (`camera_motion`)."""
    cached = getattr(clip, '_steady', False)
    if cached is False:
        scale = getattr(clip, 'scale', None) or getattr(clip, 's', None) or 1.
        found = camera(getattr(clip, 'c2w', None), scale, fps_of(clip), getattr(clip, 'camera', None))
        cached = found.pop('steady')
        try:
            clip._steady, clip.camera_motion = cached, found
        except AttributeError:
            pass
    return cached


def fixed(points, transforms):
    """(n, ..., 3) points in each frame's camera -> the fixed frame (steady); numpy or torch. None: as they are."""
    if transforms is None:
        return points
    R, t = transforms[:, :3, :3], transforms[:, :3, 3]
    shape = points.shape
    flat = points.reshape(shape[0], -1, 3)
    return (flat @ R.swapaxes(-1, -2) + t[:, None]).reshape(shape)


def turned(rotations, transforms):
    """(n, 3, 3) rotations in each frame's camera -> the fixed frame (steady). None: as they are."""
    return rotations if transforms is None else transforms[:, :3, :3] @ rotations


class View:
    """Image points of one frame as another frame's camera sees them, each taken at a given depth (the world point a
    keypoint shows, where the body puts it): what the camera's own motion adds to a point's motion in the image is
    removed, so a still point stays still. Without camera poses, or where a depth is unknown, the pixels as they are."""

    def __init__(self, K, transforms, depth):
        self.K, self.steady = np.asarray(K, float), transforms             # transforms: units.steady (None: at rest)
        self.depth = np.asarray(depth, float)

    def points(self, pixels):
        """(n, 2) pixels -> (n, 3) in the fixed frame, and where that is known."""
        z = self.depth
        known = np.isfinite(z) & (z > 0)
        rays = np.einsum('nij,nj->ni', np.linalg.inv(self.K), np.concatenate([pixels, np.ones((len(pixels), 1))], 1))
        return fixed(rays * np.where(known, z, 1.)[:, None], self.steady), known

    def seen(self, pixels, target, source):
        """pixels[source] as the camera of frames `target` sees them ((k,) frame ids each)."""
        target, source = np.asarray(target), np.asarray(source)
        if self.steady is None:
            return pixels[source]
        world, known = self.points(pixels)
        R, t = self.steady[target, :3, :3], self.steady[target, :3, 3]
        local = np.einsum('nji,nj->ni', R, world[source] - t)
        uv = np.einsum('nij,nj->ni', self.K[target], local)
        ok = known[source] & (uv[:, 2] > 1e-9)
        return np.where(ok[:, None], uv[:, :2] / np.where(ok, uv[:, 2], 1.)[:, None], pixels[source])
