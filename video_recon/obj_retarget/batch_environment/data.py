"""Explicit frame mapping and image sizes; never infer a cross-video gauge."""
from pathlib import Path
import cv2
import numpy as np
from ..workflow.io import read
from ..workflow.shared_environment import similarity
from .geometry import unproject
from ..video_frames import SourceVideo


def frame_index(ids, frame):
    matches = np.flatnonzero(np.asarray(ids) == frame)
    if len(matches) != 1:
        raise ValueError(f'Frame {frame} has no unique cache entry')
    return int(matches[0])


def video_info(path):
    cap = cv2.VideoCapture(str(path))
    result = dict(frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), fps=cap.get(cv2.CAP_PROP_FPS),
                  size=[int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))])
    cap.release()
    if result['frames'] < 2 or result['fps'] <= 0 or min(result['size']) < 1:
        raise ValueError('Cannot read video: ' + str(path))
    return result


def image(row, frame):
    if not 0 <= frame < row['frames']:
        raise ValueError('Video frame outside range')
    cap = SourceVideo(row['video']); cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
    ok, result = cap.read(); cap.release()
    if not ok:
        raise ValueError('Cannot decode requested source frame')
    return result


class Clip:
    def __init__(self, row):
        self.row = row
        with np.load(row['cameras']) as z:
            self.K = z['K'].copy(); self.C = z['c2w'].copy()
            self.ids = z['frame_ids'].copy() if 'frame_ids' in z else np.arange(len(self.C))
        if len(set(self.ids.tolist())) != len(self.ids) or len(self.K) != len(self.C):
            raise ValueError('Invalid camera/frame mapping')
        if not np.isfinite(self.C).all() or not np.isfinite(self.K).all():
            raise ValueError('Nonfinite camera')
        if not np.allclose(self.C[:, 3], [0, 0, 0, 1]) or not np.allclose(
                self.C[:, :3, :3].transpose(0, 2, 1) @ self.C[:, :3, :3], np.eye(3), atol=1e-4):
            raise ValueError('Camera c2w must be rigid')
        if np.any(np.linalg.det(self.C[:, :3, :3]) < .999) or np.any(self.K[:, [0, 1], [0, 1]] <= 0):
            raise ValueError('Invalid camera rotation/intrinsics')
        self.scale, self.T = similarity(row['registration'])
        self._obs = None; self._depth = None; self._conf = None; self._people = None; self._masks = None

    def camera(self, frame, size=None):
        i = frame_index(self.ids, frame); C = self.C[i].copy()
        C[:3, :3] = self.T[:3, :3] @ C[:3, :3]
        C[:3, 3] = self.scale * (self.T[:3, :3] @ C[:3, 3]) + self.T[:3, 3]
        size = size or self.row['size']; K = self.K[i].copy()
        K[0] *= size[0] / self.row['camera_size'][0]
        K[1] *= size[1] / self.row['camera_size'][1]
        return K, C

    def observations(self):
        if self._obs is None:
            self._obs = np.load(self.row['observations'])
        return self._obs

    def obs_index(self, frame):
        z = self.observations()
        if 'frame_ids' not in z:
            raise ValueError('Observations require explicit frame_ids')
        return frame_index(z['frame_ids'], frame)

    def depth(self, frame):
        z = self.observations(); i = self.obs_index(frame)
        if self._depth is None:
            if self.row.get('depth_dir'):
                root = Path(self.row['depth_dir'])
                self._depth = np.load(root/'depth.npy', mmap_mode='r')
                self._conf = np.load(root/'conf.npy', mmap_mode='r')
                ids_path = root/'frame_ids.npy'
                self._depth_ids = np.load(ids_path) if ids_path.exists() else np.arange(len(self._depth))
            else:
                self._depth = z['depth']; self._conf = z['conf']; self._depth_ids = z['frame_ids']
        j = frame_index(self._depth_ids, frame)
        return self._depth[j], self._conf[j], i

    def dynamic(self, frame, size):
        z = self.observations(); i = self.obs_index(frame)
        if self._people is None:
            self._people=z['people']; self._masks=z['masks']
        mask = (self._people[i] > 0) | (self._masks[i] > 0)
        return cv2.resize(mask.astype(np.uint8), tuple(size), interpolation=cv2.INTER_NEAREST)

    def sample(self, frame, polygon, maximum=600, confidence_quantile=.3):
        dep, conf, _ = self.depth(frame); h, w = dep.shape
        poly = np.asarray(polygon, float) * [w / self.row['size'][0], h / self.row['size'][1]]
        region = np.zeros((h, w), np.uint8)
        cv2.fillPoly(region, [np.rint(poly).astype(np.int32)], 1)
        radius = max(1, round(min(h, w) * .006))
        dynamic = cv2.dilate(self.dynamic(frame, [w, h]), np.ones((2*radius+1, 2*radius+1), np.uint8))
        valid = (region > 0) & (dynamic == 0) & np.isfinite(dep) & (dep > 0) & np.isfinite(conf)
        if valid.sum() < 30:
            return np.empty((0, 3))
        valid &= conf >= np.quantile(conf[valid], confidence_quantile)
        y, x = np.where(valid)
        take = np.linspace(0, len(x)-1, min(maximum, len(x)), dtype=int); x, y = x[take], y[take]
        K, C = self.camera(frame, [w, h])
        return unproject(np.c_[x, y], dep[y, x], K, C, self.scale)

    def close(self):
        if self._obs is not None:
            self._obs.close()
        self._obs=None; self._depth=None; self._conf=None; self._people=None; self._masks=None


def normalize_manifest(value, base):
    if value.get('schema') != 'batch-environment/v1':
        raise ValueError('Expected batch-environment/v1')
    rows = value.get('videos', [])
    if not rows or len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Need distinct video ids')
    for row in rows:
        for key in ('video', 'cameras', 'observations', 'depth_dir'):
            if key in row:
                p = Path(row[key]); row[key] = str((p if p.is_absolute() else base/p).resolve())
                if not Path(row[key]).exists():
                    raise FileNotFoundError(row[key])
        if isinstance(row['registration'], str):
            p = Path(row['registration']); p = p if p.is_absolute() else base/p
            row['registration'] = read(p)
        similarity(row['registration'])
        if len(row['camera_size']) != 2 or min(row['camera_size']) <= 0:
            raise ValueError('camera_size is the resolution of K, not necessarily video resolution')
        row.update(video_info(row['video']))
        clip = Clip(row)
        if min(clip.ids) < 0 or max(clip.ids) >= row['frames']:
            raise ValueError('Camera frame ids outside video')
        clip.close()
    ids = {r['id'] for r in rows}
    if value['reference'] not in ids or not value.get('fit_videos') or not set(value['fit_videos']) <= ids:
        raise ValueError('Reference and fit_videos must identify manifest members')
    if not value.get('scene_group'):
        raise ValueError('Name the shared physical scene; split moved/different rooms into groups')
    return value
