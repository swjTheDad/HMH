import numpy as np

from obj_retarget.shared_object_scale.statics import face_surface, face_towards

SLAB = dict(name='floor', centre=np.zeros(3), R=np.eye(3), half=np.array([1.0, 0.8, 0.01]))   # thin floor, top +z


def test_a_contact_inside_a_thin_slab_belongs_to_its_top():
    # the contact mean dips into the slab, far along its long axis: normalized |local|/half would pick the x side
    inside = np.array([0.7265, 0.3832 * .8, 0.02575 * .01])
    assert face_towards(SLAB, inside) == (2, 1)


def test_the_object_side_decides_when_the_contact_is_below_the_mid_plane():
    below = np.array([0.5, 0.2, -0.002])
    assert face_towards(SLAB, below) == (2, -1)
    assert face_towards(SLAB, below, toward=np.array([0.5, 0.2, 0.3])) == (2, 1)      # the object sits above it
    s = face_surface(SLAB, below, toward=np.array([0.5, 0.2, 0.3]))
    assert np.allclose(s['normal'], [0, 0, 1]) and np.isclose(s['point'][2], 0.01)


def test_points_outside_keep_the_face_they_lie_beyond():
    assert face_towards(SLAB, np.array([0.2, 0.1, 0.05])) == (2, 1)                  # above the top
    assert face_towards(SLAB, np.array([1.3, 0.1, 0.0])) == (0, 1)                   # beside the +x side
    wall = dict(name='wall', centre=np.zeros(3), R=np.eye(3), half=np.array([0.05, 2.0, 1.5]))
    assert face_towards(wall, np.array([-0.2, 0.5, 0.3])) == (0, -1)
