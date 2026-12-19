import numpy as np


def arch(radius=.5, tube=.03, rings=24, around=12):
    """A closed mesh: a semicircular tube in the x-z plane (the strap, faces marked) capped at both feet (the body)."""
    angles = np.linspace(np.pi, 0, rings)
    centres = np.stack([radius * np.cos(angles), np.zeros(rings), radius * np.sin(angles)], 1)
    vertices, faces = [], []
    for i, c in enumerate(centres):
        tangent = np.array([-np.sin(angles[i]), 0., np.cos(angles[i])])
        normal = np.cross(tangent, [0., 1., 0.]); binormal = np.cross(tangent, normal)
        for a in np.linspace(0, 2 * np.pi, around, endpoint=False):
            vertices.append(c + tube * (np.cos(a) * normal + np.sin(a) * binormal))
    for i in range(rings - 1):
        for k in range(around):
            a, b = i * around + k, i * around + (k + 1) % around
            faces += [[a, b, b + around], [a, b + around, a + around]]
    part = np.ones(len(faces), bool)
    for ring, centre in ((0, centres[0]), (rings - 1, centres[-1])):
        middle = len(vertices); vertices.append(centre)
        for k in range(around):
            a, b = ring * around + k, ring * around + (k + 1) % around
            faces.append([b, a, middle] if ring == 0 else [a, b, middle])
    part = np.r_[part, np.zeros(len(faces) - len(part), bool)]
    return np.asarray(vertices), np.asarray(faces), part, centres


def test_a_strap_part_runs_from_one_foot_to_the_other():
    from obj_retarget.asset_parts import strap
    vertices, faces, part, centres = arch()
    model = strap(vertices, faces, part)
    assert np.allclose(sorted(model['ends'][:, 0]), [-.5, .5], atol=.01)
    assert abs(model['length'] - np.pi * .5) < .03                      # the arch's length, foot to foot
    assert abs(model['centreline'][len(model['centreline']) // 2][2] - .5) < .02     # its top


def test_a_strap_bends_back_into_its_rest_shape():
    from obj_retarget.asset_parts import strap
    from obj_retarget.humanfit.strap import Strap
    vertices, faces, part, _ = arch()
    held = Strap(dict(strap(vertices, faces, part), name='handle', faces=np.flatnonzero(part)), 1.)
    assert np.allclose(held.bend(held.rest), vertices[held.vertices], atol=1e-9)


def test_the_rigid_rest_without_the_strap_is_closed():
    from obj_retarget.asset_parts import body
    import trimesh
    box = trimesh.creation.box(extents=[1., 1., 1.])
    faces = np.asarray(box.faces)
    part = box.face_normals[:, 2] > .99                                 # the top's two triangles: a hole once removed
    rest = body(np.asarray(box.vertices), faces, part)
    assert rest.is_watertight and abs(rest.volume - 1.) < 1e-6


def test_a_strap_runs_across_the_fingers_and_says_how_far_it_is_from_taut():
    from obj_retarget.asset_parts import strap
    from obj_retarget.humanfit.strap import Strap
    vertices, faces, part, _ = arch()
    held = Strap(dict(strap(vertices, faces, part), name='handle', faces=np.flatnonzero(part)), 1.)
    crooks = np.array([[-.1, 0., .3], [-.03, 0., .32], [.03, 0., .32], [.1, 0., .3]])     # four fingers low over the middle
    line, over = held.over(crooks[::-1])                                 # either order: the nearer end first
    assert np.allclose(line[0], held.a) and np.allclose(line[-1], held.b)
    for c in crooks:
        assert np.linalg.norm(line - c, axis=1).min() < 1e-9            # through every crook
    pulled = np.linalg.norm(crooks[0] - held.a) + np.linalg.norm(np.diff(crooks, axis=0), axis=1).sum() + np.linalg.norm(held.b - crooks[-1])
    assert abs(over - (pulled - held.length)) < 1e-9 and over < 0         # shorter than the strap: slack, by this much
    assert abs(np.linalg.norm(np.diff(line, axis=0), axis=1).sum() - held.length) < 5e-3       # its spare length bowed out
    assert held.over(crooks + [0., 0., .6])[1] > 0                       # a hand higher than it reaches: stretched
