"""Explicit source-ground evidence and translation-only foot-plane residuals."""
from pathlib import Path

import numpy as np
from scipy import sparse

from . import cache
from .common import read_json
from .input_checks import checked_digest as sha256

SCHEMA = 'obj-retarget-human-floor-contact/v1'
FOOT_JOINTS = {'left': (7, 10), 'right': (8, 11)}


def positive_number(value, name):
    if (isinstance(value, (bool, str)) or not np.isscalar(value)
            or not np.isfinite(value) or value <= 0):
        raise ValueError(f'{name} must be a finite positive number')
    return float(value)


def _file_record(record, label):
    if not isinstance(record, dict) or not isinstance(record.get('path'), str):
        raise TypeError(f'{label} requires path and sha256')
    path = Path(record['path']).resolve()
    if not path.is_file() or sha256(path) != record.get('sha256'):
        raise ValueError(f'{label} file/hash changed or missing: {path}')
    return {'path': str(path), 'sha256': record['sha256']}


def _da3_record(report):
    if not isinstance(report.get('da3_directory'), str):
        raise TypeError('Floor report must identify its source DA3 reconstruction')
    directory = Path(report['da3_directory']).resolve()
    manifest = _file_record({'path': str(directory/'cache.json'),
                             'sha256': report.get('da3_cache_sha256')}, 'Floor DA3 cache manifest')
    contents = cache.verify(directory)
    arrays = ('depth.npy', 'conf.npy', 'intrinsics.npy', 'extrinsics.npy')
    if any(name not in contents['files'] for name in arrays):
        raise ValueError('Floor DA3 cache must bind depth/confidence/intrinsics/extrinsics arrays')
    reported = report.get('da3_array_hashes', {})
    if (not isinstance(reported, dict)
            or any(contents['files'].get(name) != digest for name, digest in reported.items())):
        raise ValueError('Floor DA3 array hashes do not match its cache manifest')
    if sha256(manifest['path']) != manifest['sha256']:
        raise ValueError('Floor DA3 cache manifest changed while reading')
    return directory, manifest, {name: contents['files'][name] for name in arrays}


def load_floor_contact(path):
    """Bind observed support intervals, one independent plane, and source video."""
    path = Path(path).resolve()
    digest = sha256(path)
    evidence = read_json(path)
    if (evidence.get('schema_version') != SCHEMA or evidence.get('status') != 'reviewed'
            or evidence.get('reviewer') not in ('assistant_visual', 'user_visual')):
        raise ValueError('Floor contact requires explicit reviewed source evidence')
    video = _file_record(evidence.get('source_video'), 'Source video')
    floor = _file_record(evidence.get('floor_report'), 'Floor report')
    report = read_json(floor['path'])
    if report.get('source_video_sha256') != video['sha256']:
        raise ValueError('Floor report belongs to another source video')
    plane = report.get('ground_plane_source', {})
    normal = np.asarray(plane.get('normal'), dtype=float)
    offset = plane.get('offset')
    if (normal.shape != (3,) or not np.isfinite(normal).all()
            or not np.isclose(np.linalg.norm(normal), 1., atol=1e-6, rtol=0)
            or isinstance(offset, (bool, str)) or not np.isscalar(offset) or not np.isfinite(offset)):
        raise ValueError('Floor requires a unit source-world normal and finite source-unit offset')
    da3_directory, da3_manifest, da3_arrays = _da3_record(report)
    count = evidence.get('frame_count')
    if type(count) is not int or count < 3:
        raise ValueError('Floor contact frame_count must be an integer >= 3')
    fps = positive_number(evidence.get('fps'), 'Floor contact fps')
    segments = evidence.get('segments')
    if not isinstance(segments, list) or not segments:
        raise ValueError('Explicit floor contact segments are required; no default grounded task')
    occupied = set()
    for segment in segments:
        if not isinstance(segment, dict):
            raise TypeError('Floor contact segment must be an object')
        start, end = segment.get('start'), segment.get('end')
        if (type(start) is not int or type(end) is not int or not 0 <= start <= end < count
                or segment.get('contact') != 'at_least_one_foot'
                or not str(segment.get('rationale', '')).strip()):
            raise ValueError('Floor segment needs an in-range closed source-frame interval, at_least_one_foot, and rationale')
        frames = segment.get('source_frames')
        if (not isinstance(frames, list) or not frames
                or any(type(frame) is not int or not start <= frame <= end for frame in frames)
                or len(set(frames)) != len(frames)):
            raise ValueError('Every contact interval needs actual reviewed source frames within that interval')
        interval = set(range(start, end+1))
        if occupied & interval:
            raise ValueError('Floor contact intervals must not overlap')
        occupied |= interval
    if sha256(path) != digest or sha256(floor['path']) != floor['sha256']:
        raise ValueError('Floor evidence changed while reading')
    return {'path': str(path), 'sha256': digest, 'source_video': video, 'floor_report': floor,
            'normal_source': normal.tolist(), 'offset_source': float(offset),
            'da3_directory': str(da3_directory), 'da3_cache': da3_manifest, 'da3_array_hashes': da3_arrays,
            'frame_count': count, 'fps': fps, 'segments': segments,
            'reviewer': evidence['reviewer'], 'interval_convention': 'closed original source frame IDs'}


def verify_floor_contact(binding):
    if load_floor_contact(binding['path']) != binding:
        raise ValueError('Floor contact evidence/binding changed')


def validate_floor_inputs(binding, obs, sources):
    verify_floor_contact(binding)
    if sha256(sources['video']) != binding['source_video']['sha256']:
        raise ValueError('Floor contact belongs to another pipeline video')
    if Path(sources['da3_dir']).resolve() != Path(binding['da3_directory']):
        raise ValueError('Floor and human use different source-world DA3 reconstructions')
    ids = np.asarray(obs['frame_ids'])
    if (ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer)
            or not np.array_equal(ids, np.arange(binding['frame_count']))
            or float(obs['fps']) != binding['fps']):
        raise ValueError('Floor contact frame_count/fps/source frame IDs do not match observations')
    active = np.zeros(len(ids), dtype=bool)
    for segment in binding['segments']:
        active |= (ids >= segment['start']) & (ids <= segment['end'])
    return active


def foot_vertex_ids(lbs_weights, threshold=.5):
    """SMPL-X ankle/foot influence, independent of video-specific vertex IDs."""
    weights = np.asarray(lbs_weights, dtype=float)
    threshold = positive_number(threshold, 'foot_lbs_weight_threshold')
    if (weights.ndim != 2 or weights.shape[1] < 12 or not np.isfinite(weights).all()
            or (weights < 0).any() or threshold > 1):
        raise ValueError('Expected finite nonnegative SMPL-X LBS weights and threshold <= 1')
    selected = {side: np.flatnonzero(weights[:, joint_ids].sum(axis=1) >= threshold)
                for side, joint_ids in FOOT_JOINTS.items()}
    if any(len(indices) == 0 for indices in selected.values()):
        raise ValueError('Ankle/foot LBS selection must contain both feet')
    return selected


class FootFloorConstraint:
    """Minimum of the two foot surfaces under a shared frame translation.

    With fixed articulation/camera/scale, every foot vertex has the same
    translation term. The min is therefore affine, with an exact constant Jac.
    """
    def __init__(self, centered, camera_to_world, scene_scale, foot_ids, active,
                 normal, offset, *, sigma=.015):
        centered, camera = np.asarray(centered, dtype=float), np.asarray(camera_to_world, dtype=float)
        self.scale = positive_number(scene_scale, 'Floor scene_scale')
        self.sigma = positive_number(sigma, 'floor_sigma_model_units')
        normal = np.asarray(normal, dtype=float)
        active = np.asarray(active)
        n = len(centered)
        if (centered.ndim != 3 or centered.shape[2] != 3 or not np.isfinite(centered).all()
                or camera.shape != (n, 4, 4) or not np.isfinite(camera).all()
                or active.shape != (n,) or active.dtype != np.bool_ or not active.any()
                or normal.shape != (3,) or not np.isfinite(normal).all()
                or not np.isclose(np.linalg.norm(normal), 1., atol=1e-6, rtol=0)
                or not np.isscalar(offset) or not np.isfinite(offset)):
            raise ValueError('Invalid fixed foot geometry, source plane, cameras or contact mask')
        rotation = camera[:, :3, :3]
        if (not np.allclose(rotation @ rotation.transpose(0, 2, 1), np.eye(3), atol=1e-4)
                or np.any(np.linalg.det(rotation) <= 0)
                or not np.allclose(camera[:, 3], [0, 0, 0, 1])):
            raise ValueError('Floor cameras must be rigid source-world transformations')
        self.normal_camera = np.einsum('fji,j->fi', rotation, normal)
        origin = (camera[:, :3, 3] @ normal + float(offset))/self.scale
        self.side_base = {}
        self.foot_ids = {}
        for side in FOOT_JOINTS:
            ids = np.asarray(foot_ids[side])
            if (ids.ndim != 1 or not len(ids) or not np.issubdtype(ids.dtype, np.integer)
                    or (ids < 0).any() or (ids >= centered.shape[1]).any()):
                raise ValueError('Foot indices must select existing mesh vertices')
            self.foot_ids[side] = ids.copy()
            self.side_base[side] = np.einsum('fvi,fi->fv', centered[:, ids], self.normal_camera).min(axis=1)+origin
        self.base = np.minimum(self.side_base['left'], self.side_base['right'])
        self.active = active.copy()
        self.frames = np.flatnonzero(active)
        self.n = n
        rows = np.repeat(np.arange(len(self.frames)), 3)
        columns = (self.frames[:, None]*3+np.arange(3)).ravel()
        self.jacobian = sparse.coo_matrix((self.normal_camera[active].ravel()/self.sigma, (rows, columns)),
                                         shape=(len(self.frames), 3*n)).tocsr()
        self.residual_offset = self.base[active]/self.sigma

    def residual(self, flat_translation):
        return self.jacobian @ flat_translation + self.residual_offset

    def heights(self, translation):
        translation = np.asarray(translation, dtype=float)
        if translation.shape != (self.n, 3) or not np.isfinite(translation).all():
            raise ValueError('Floor evaluation requires finite camera translations')
        shift = np.einsum('fi,fi->f', translation, self.normal_camera)
        return {side: self.side_base[side]+shift for side in FOOT_JOINTS}

    def summary(self, translation):
        sides = self.heights(translation)
        height = np.minimum(sides['left'], sides['right'])
        value = height[self.active]
        return {'minimum_foot_height_model_units': height.tolist(),
                'left_minimum_model_units': sides['left'].tolist(), 'right_minimum_model_units': sides['right'].tolist(),
                'active_indices': self.frames.tolist(), 'active_abs_height_p50_p95_max': np.quantile(np.abs(value), [.5, .95, 1.]).tolist(),
                'active_min_max': [float(value.min()), float(value.max())],
                'left_foot_vertices': len(self.foot_ids['left']), 'right_foot_vertices': len(self.foot_ids['right'])}
