"""The environment-priors template: scene faces and barriers on the room side of thin walls."""
import numpy as np

from obj_retarget.object_refinement import priors
from obj_retarget.shared_object_scale import statics


def box(name, role, centre, half):
    return dict(name=name, role=role, R=np.eye(3), centre=np.asarray(centre, float), half=np.asarray(half, float))


def test_walls_bar_the_camera_side_of_thin_obstacles_only(monkeypatch):
    scene = [box('rear_wall', 'obstacle', [0, 1, 3], [2, 1.5, .05]),      # thin: a wall 3 m in front of the camera
             box('cabinet', 'obstacle', [1, .5, 2], [.3, .5, .3]),        # a box: audited, not barred
             box('floor', 'support', [0, -.01, 2], [3, .01, 3])]
    monkeypatch.setattr(statics, 'scene_boxes', lambda path: (scene, np.array([0., 1, 0])))
    catalog = priors.faces('scene.json')
    assert len(catalog) == 18 and {f['facing'] for f in catalog if f['object'] == 'floor'} == {'up', 'down', 'side'}
    rows = priors.walls(catalog, np.zeros(3))
    assert [r['face'] for r in rows] == ['rear_wall.-z']
    assert np.allclose(rows[0]['surface']['point'], [0, 1, 2.95]) and np.allclose(rows[0]['surface']['normal'], [0, 0, -1])
