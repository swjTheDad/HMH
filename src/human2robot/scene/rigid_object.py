"""One native mesh, material and inertia definition for retargeting and physics replay."""

from pathlib import Path

import mujoco
import numpy as np


def rigid_object_spec(config):
    spec = mujoco.MjSpec()
    paths = [Path(p) for p in (config.visual_mesh, *config.collision_meshes)]
    spec.assets = {str(p): p.read_bytes() for p in paths}
    spec.add_mesh(name=config.name + "_visual_mesh", file=str(config.visual_mesh), maxhullvert=128)
    body = spec.worldbody.add_body(name=config.body)
    body.add_freejoint(name=config.free_joint)
    body.add_geom(
        name=config.name + "_visual",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname=config.name + "_visual_mesh",
        density=0,
        contype=0,
        conaffinity=0,
        group=2,
        rgba=(0.72, 0.77, 0.83, 1),
    )
    fractions = config.part_mass_fractions
    if fractions and (len(fractions) != len(config.collision_meshes) or min(fractions) <= 0
                      or not np.isclose(sum(fractions), 1.0)):
        raise ValueError("Object mass fractions must be positive and sum to one across the collision meshes")
    if any(i < 0 or i >= len(config.collision_meshes) for i in config.soft_parts):
        raise ValueError("Object soft part outside collision mesh list")
    for i, path in enumerate(config.collision_meshes):
        name = f"{config.name}_hull_{i:03d}"
        spec.add_mesh(name=name, file=str(path), maxhullvert=64)
        body.add_geom(
            name=f"{config.name}_collision_{i:03d}",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=name,
            **({"mass": fractions[i] * config.mass_kg} if fractions else {"density": 1.}),
            **({"solref": (.03, 1.), "solimp": (.5, .9, .02, .5, 2.)} if i in config.soft_parts else {}),
            contype=1,
            conaffinity=3,
            condim=4,
            friction=config.friction,
            group=3,
            rgba=(0.7, 0.75, 0.8, 0),
        )
    if not fractions:
        spec.compiler.settotalmass = config.mass_kg
    model = spec.compile()
    if not np.isclose(model.body_mass[1], config.mass_kg, rtol=1e-5):
        raise ValueError("Compiled object inertia differs from the reviewed mass")
    body.explicitinertial = True
    body.mass = model.body_mass[1]
    body.inertia = model.body_inertia[1]
    body.ipos = model.body_ipos[1]
    body.iquat = model.body_iquat[1]
    spec.compiler.settotalmass = -1
    return spec
