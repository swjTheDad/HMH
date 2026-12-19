"""Explicit source-scene OBB constraints for translation-only human registration."""
from pathlib import Path

import numpy as np
from scipy import sparse

from .human_floor import _file_record, positive_number
from .scene import geometry_boxes, load_scene, quaternion_matrix, scene_sha256

# SMPL-X shoulder/elbow/wrist and all finger joints; same kinematic indices as hands.model.
ARM_HAND_JOINTS = (16, 18, 20, 17, 19, 21, *range(25, 55))


def bind_static_scene(spec, floor_binding):
    if (not isinstance(spec, dict) or spec.get('acknowledge_inferred_geometry') is not True
            or spec.get('reviewer') not in ('assistant_visual', 'user_visual')
            or not isinstance(spec.get('rationale'), str) or not spec['rationale'].strip()):
        raise ValueError('Static constraint requires an explicit reviewer, rationale and inferred-geometry acknowledgement')
    supplied_scene = spec.get('scene')
    if not isinstance(supplied_scene, dict) or not isinstance(supplied_scene.get('path'), str):
        raise TypeError('Static source scene requires path and scene_sha256')
    scene_path = Path(supplied_scene['path']).resolve()
    scene = load_scene(scene_path)
    semantic_sha = scene_sha256(scene)
    if semantic_sha != supplied_scene.get('scene_sha256'):
        raise ValueError('Static source scene semantic hash changed or missing')
    scene_record = {'path': str(scene_path), 'scene_sha256': semantic_sha}
    floor_record = _file_record(spec.get('floor_report'), 'Static source floor report')
    if floor_record != floor_binding['floor_report']:
        raise ValueError('Static scene must acknowledge the same bound source floor report')
    source = scene.get('source', {})
    if (source.get('video_sha256') != floor_binding['source_video']['sha256']
            or source.get('frame_count') != floor_binding['frame_count']
            or source.get('fps') != floor_binding['fps']
            or scene['coordinates']['world_frame'] not in ('da3_world', 'episode_source_world')
            or not np.allclose(scene['coordinates']['up_axis'], floor_binding['normal_source'], atol=1e-6, rtol=0)):
        raise ValueError('Static scene must share source video, timeline, DA3 world and floor up direction')
    names = spec.get('object_names')
    if (not isinstance(names, list) or not names or any(not isinstance(name, str) for name in names)
            or len(set(names)) != len(names)):
        raise ValueError('Static constraint needs unique explicit object_names')
    objects = {obj['name']: obj for obj in scene['objects']}
    if not set(names) <= objects.keys():
        raise ValueError('Unknown static scene object_names')
    boxes = []
    for name in names:
        obj = objects[name]
        rotation = np.asarray(quaternion_matrix(obj['quaternion_wxyz']))
        for box in geometry_boxes(obj):
            center = np.asarray(obj['position'])+rotation @ np.asarray(box['position'])
            boxes.append({'name': name+'/'+box['name'], 'center_source': center.tolist(),
                          'rotation_source': rotation.tolist(), 'half_size_source': box['half_size']})
    if scene_sha256(load_scene(scene_path)) != semantic_sha:
        raise ValueError('Static source scene changed while reading')
    return {'spec': spec, 'scene': scene_record, 'scene_semantic_sha256': scene_sha256(scene),
            'floor_report': floor_record, 'boxes': boxes,
            'source_video_sha256': source['video_sha256'], 'frame_count': source['frame_count'], 'fps': source['fps']}


def verify_static_binding(binding, floor_binding):
    if bind_static_scene(binding['spec'], floor_binding) != binding:
        raise ValueError('Static source scene constraint binding changed')


def validate_static_inputs(binding, floor_binding, obs, environment_scene):
    verify_static_binding(binding, floor_binding)
    if not environment_scene or Path(environment_scene).resolve() != Path(binding['scene']['path']):
        raise ValueError('Static human constraint must use the actual pipeline environment_scene')
    if (not np.array_equal(obs['frame_ids'], np.arange(binding['frame_count']))
            or float(obs['fps']) != binding['fps']):
        raise ValueError('Static human constraint timeline mismatch')


def fixed_body_vertex_ids(lbs_weights, max_arm_hand_weight=.05):
    weights = np.asarray(lbs_weights, dtype=float)
    threshold = positive_number(max_arm_hand_weight, 'fixed_body_max_arm_hand_weight')
    if (weights.ndim != 2 or weights.shape[1] < 55 or not np.isfinite(weights).all()
            or (weights < 0).any() or threshold > 1):
        raise ValueError('Expected SMPL-X LBS weights and fixed-body threshold <= 1')
    ids = np.flatnonzero(weights[:, ARM_HAND_JOINTS].sum(axis=1) < threshold)
    if not len(ids):
        raise ValueError('Static constraint has no approximately fixed body vertices')
    return ids


def box_signed_distance(points, half_size, *, return_gradient=False):
    """Exact local box SDF; deterministic one-sided subgradient at face ties."""
    points, half = np.asarray(points, dtype=float), np.asarray(half_size, dtype=float)
    if (points.shape[-1:] != (3,) or half.shape != (3,) or not np.isfinite(points).all()
            or not np.isfinite(half).all() or (half <= 0).any()):
        raise ValueError('Box points must be finite with positive half sizes')
    q = np.abs(points)-half
    positive = np.maximum(q, 0.)
    outside = np.linalg.norm(positive, axis=-1)
    distance = outside+np.minimum(q.max(axis=-1), 0.)
    if not return_gradient:
        return distance
    sign = np.where(points < 0, -1., 1.)
    gradient = np.zeros_like(points)
    np.divide(positive, outside[..., None], out=gradient, where=outside[..., None] > 0)
    gradient *= sign
    inside_gradient = np.eye(3)[q.argmax(axis=-1)]*sign
    gradient = np.where((outside > 0)[..., None], gradient, inside_gradient)
    return distance, gradient


class StaticOBBConstraint:
    """One deepest-penetration residual per frame/box, no sampling-density weight."""
    def __init__(self, centered, camera_to_world, scene_scale, vertex_ids, boxes, *, sigma=.01):
        self.scale = positive_number(scene_scale, 'Static scene_scale')
        self.sigma = positive_number(sigma, 'static_sigma_model_units')
        centered, camera = np.asarray(centered, dtype=float), np.asarray(camera_to_world, dtype=float)
        ids = np.asarray(vertex_ids)
        self.n = len(centered)
        if (centered.ndim != 3 or centered.shape[2] != 3 or not np.isfinite(centered).all()
                or camera.shape != (self.n, 4, 4) or not np.isfinite(camera).all()
                or ids.ndim != 1 or not len(ids) or not np.issubdtype(ids.dtype, np.integer)
                or (ids < 0).any() or (ids >= centered.shape[1]).any() or not boxes):
            raise ValueError('Invalid fixed body/cameras/box geometry')
        rotation = camera[:, :3, :3]
        if (not np.allclose(rotation @ rotation.transpose(0, 2, 1), np.eye(3), atol=1e-4, rtol=0)
                or np.any(np.linalg.det(rotation) <= 0) or not np.allclose(camera[:, 3], [0, 0, 0, 1])):
            raise ValueError('Static cameras must be proper rigid transforms')
        self.vertex_ids = ids.copy()
        self.boxes = []
        for box in boxes:
            br = np.asarray(box['rotation_source'], dtype=float)
            center = np.asarray(box['center_source'], dtype=float)
            half = np.asarray(box['half_size_source'], dtype=float)/self.scale
            if (br.shape != (3, 3) or center.shape != (3,) or half.shape != (3,)
                    or not all(np.isfinite(x).all() for x in (br, center, half)) or (half <= 0).any()
                    or not np.allclose(br @ br.T, np.eye(3), atol=1e-6, rtol=0) or np.linalg.det(br) <= 0):
                raise ValueError('Static boxes require proper source-world OBB geometry')
            matrix = np.einsum('ij,fjk->fik', br.T, rotation)
            base = np.einsum('fij,fvj->fvi', matrix, centered[:, ids])
            base += ((camera[:, :3, 3]-center) @ br/self.scale)[:, None]
            self.boxes.append({'name': box['name'], 'base': base, 'matrix': matrix, 'half': half})
        self._last_x = None

    def _evaluate(self, flat_translation):
        x = np.asarray(flat_translation, dtype=float)
        if x.shape != (self.n*3,) or not np.isfinite(x).all():
            raise ValueError('Static constraint requires finite frame camera translations')
        if self._last_x is not None and np.array_equal(x, self._last_x):
            return self._distance, self._gradient
        translation = x.reshape(self.n, 3)
        distances, gradients = [], []
        frames = np.arange(self.n)
        for box in self.boxes:
            points = box['base']+np.einsum('fij,fj->fi', box['matrix'], translation)[:, None]
            d = box_signed_distance(points, box['half'])
            chosen = d.argmin(axis=1)
            value, gradient = box_signed_distance(points[frames, chosen], box['half'], return_gradient=True)
            distances.append(value)
            gradients.append(np.einsum('fi,fij->fj', gradient, box['matrix']))
        self._last_x = x.copy()
        self._distance, self._gradient = np.asarray(distances), np.asarray(gradients)
        return self._distance, self._gradient

    def residual(self, flat_translation):
        distance, _ = self._evaluate(flat_translation)
        return np.minimum(distance, 0.).ravel()/self.sigma

    def jacobian(self, flat_translation):
        distance, gradient = self._evaluate(flat_translation)
        gradient = gradient*(distance < 0)[..., None]/self.sigma
        rows = np.repeat(np.arange(distance.size), 3)
        columns = np.tile((np.arange(self.n)[:, None]*3+np.arange(3)).ravel(), len(self.boxes))
        return sparse.coo_matrix((gradient.ravel(), (rows, columns)), shape=(distance.size, self.n*3)).tocsr()

    def summary(self, translation):
        distance, _ = self._evaluate(np.asarray(translation).ravel())
        return {'vertex_count': len(self.vertex_ids),
                'boxes': [{'name': box['name'], 'minimum_signed_distance_model_units': distance[i].tolist(),
                           'penetrating_frame_indices': np.flatnonzero(distance[i] < 0).tolist(),
                           'minimum_model_units': float(distance[i].min())} for i, box in enumerate(self.boxes)],
                'worst_penetration_model_units': float(np.maximum(-distance, 0.).max())}
