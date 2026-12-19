"""plane_check: a rectangle lying on a surface against where the scene puts that surface."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from obj_retarget.plane_check import SCHEMA, check


def look_at(eye, target):
    f = np.asarray(target, float) - eye; f /= np.linalg.norm(f)
    right = np.cross(f, [0., 0., 1.]); right /= np.linalg.norm(right)
    C = np.eye(4); C[:3, :3] = np.stack([right, np.cross(f, right), f], 1); C[:3, 3] = eye
    return C


def case(tmp_path, scene_tilt_deg):
    """A rectangle on a level table, seen from above at an angle; the scene's table turned scene_tilt_deg about x."""
    K = np.array([[700., 0, 320], [0, 700., 240], [0, 0, 1]])
    C = look_at(np.array([.3, -3., 2.]), [0, 0, 0])
    np.savez(tmp_path / 'cams.npz', intrinsics=K[None], camera_to_world=C[None], frame_ids=[0], image_size=[640, 480])
    w2c = np.linalg.inv(C)
    corners = []
    for x, y in ((-.4, .25), (.4, .25), (.4, -.25), (-.4, -.25)):
        q = K @ (w2c[:3, :3] @ np.array([x, y, 0.]) + w2c[:3, 3])
        corners.append((q[:2] / q[2]).tolist())
    quat = Rotation.from_euler('x', scene_tilt_deg, degrees=True).as_quat(scalar_first=True).tolist()
    scene = tmp_path / 'scene.json'
    scene.write_text(json.dumps(dict(schema_version='task-scene/v1',
        coordinates=dict(world_frame='source', units='m', meters_per_unit=1., scale_status='calibrated', calibration='synthetic',
                         up_axis=[0, 0, 1]),
        objects=[dict(name='table', role='support', kind='box', position=[0, 0, -.05], quaternion_wxyz=quat,
                      geometry=dict(half_size=[1, 1, .05]), friction=[.5, .005, .0001], provenance=dict(evidence=[], assumptions=[]))],
        goal_support='table', review=dict(status='needs_scene_review'))))
    request = tmp_path / 'request.json'
    request.write_text(json.dumps(dict(schema=SCHEMA, motion=str(tmp_path / 'cams.npz'), scene=str(scene), uv_size=[640, 480],
                                       features=[dict(surface='table', frame=0, corners=corners, radius_px=1.)])))
    return request


def test_a_level_scene_surface_agrees_with_the_rectangle_on_it(tmp_path):
    row = check(case(tmp_path, 0.), tmp_path / 'out')['features'][0]
    assert row['angle_deg'] < .05 and abs(row['edges_dot']) < 1e-3 and 0 < row['spread_deg'][2] < 10.   # one rectangle: degrees, not tenths


def test_a_tilted_scene_surface_shows_its_tilt(tmp_path):
    row = check(case(tmp_path, 10.), tmp_path / 'out')['features'][0]
    assert abs(row['angle_deg'] - 10.) < .1
