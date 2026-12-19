"""Static-scene depth in the same source gauge and camera as object fitting."""
from pathlib import Path

import numpy as np

from .render import Renderer
from .scene import body_transforms, load_scene, mujoco_fragments, scene_sha256


def render_environment_depth(binding, obs, intrinsics, size):
    """Render once per frame; object candidates reuse this immutable depth buffer.

    This is a visibility hypothesis, not a collision constraint or scene acceptance.
    The existing scene renderer's geometry and source-world transform are reused;
    no metric conversion or human/hand geometry enters the numerical objective.
    """
    path = Path(binding['scene'])
    scene = load_scene(path)
    if scene_sha256(scene) != binding['scene_sha256']:
        raise ValueError('Environment occlusion geometry/evidence changed; create a new run')
    count = len(obs['masks'])
    cameras = np.asarray(obs.get('c2w'), dtype=float)
    if cameras.shape != (count, 4, 4) or not np.isfinite(cameras).all():
        raise ValueError('Environment occlusion requires matching finite camera-to-world transforms')
    rotations = cameras[:, :3, :3]
    if (not np.allclose(cameras[:, 3], [0, 0, 0, 1], atol=1e-7)
            or not np.allclose(rotations.transpose(0, 2, 1) @ rotations, np.eye(3), atol=1e-6)
            or not np.allclose(np.linalg.det(rotations), 1., atol=1e-6)):
        raise ValueError('Environment occlusion requires proper rigid camera-to-world transforms')
    source = scene.get('source', {})
    if 'frame_count' in source:
        frames = np.asarray(obs.get('frame_ids'))
        if (frames.shape != (count,) or not np.issubdtype(frames.dtype, np.integer)
                or np.any(frames < 0) or np.any(frames >= source['frame_count'])
                or len(np.unique(frames)) != count):
            raise ValueError('Environment occlusion source timeline does not match observations')
    if 'fps' in source and not np.isclose(float(obs.get('fps', np.nan)), source['fps'], rtol=0, atol=1e-6):
        raise ValueError('Environment occlusion source timeline does not match observations')
    assets, bodies = mujoco_fragments(scene, base_dir=path.parent, mocap=True)
    w, h = map(int, size)
    depths = np.full((count, h, w), np.inf, dtype=np.float32)
    hidden_object = np.eye(4)
    hidden_object[2, 3] = -1.  # Render only the environment; dummy object is behind camera.
    with Renderer(None, 1., size, scene_assets=assets, scene_bodies=bodies) as renderer:
        far = renderer.model.vis.map.zfar * renderer.model.stat.extent
        for i, camera in enumerate(cameras):
            for name, (position, quaternion) in body_transforms(scene, np.linalg.inv(camera)).items():
                mocap_id = int(renderer.model.body(name).mocapid[0])
                renderer.data.mocap_pos[mocap_id] = position
                renderer.data.mocap_quat[mocap_id] = quaternion
            _, depth, _ = renderer.render(hidden_object, intrinsics[i])
            valid = np.isfinite(depth) & (depth > 0) & (depth < far * (1 - 1e-5))
            depths[i, valid] = depth[valid]
    return depths
