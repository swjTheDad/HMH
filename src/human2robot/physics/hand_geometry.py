#!/usr/bin/env python3
"""Build terminal finger collision hulls from the actual rigid visual segments.

No task/object coordinates, trajectory fitting, sphere-radius tuning, or hidden
collision exclusions. Each named fingertip collision covers its distal rigid
assembly, expressed in the existing fingertip body frame.
"""

import json

import mujoco
import numpy as np
import trimesh


def build(source, output):
    output.mkdir(parents=True, exist_ok=False)
    spec = mujoco.MjSpec.from_file(str(source))
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    rows = []
    for side in ("left", "right"):
        for finger in ("thumb_rota", "index_rota", "mid", "ring", "pinky"):
            tip = side + "_hand_" + finger + "_tip"
            bid = model.body(tip).id
            distal = int(model.body_parentid[bid])
            # Include the articulated distal body and only its rigid descendants.
            bodies = {distal}
            for b in range(distal + 1, model.nbody):
                if model.body_parentid[b] in bodies and model.body_jntnum[b] == 0:
                    bodies.add(b)
            parts, sources = [], []
            for g in range(model.ngeom):
                if (
                    int(model.geom_bodyid[g]) not in bodies
                    or model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH
                ):
                    continue
                if model.geom_contype[g] or model.geom_conaffinity[g]:
                    continue
                mesh = int(model.geom_dataid[g])
                start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
                vertices = model.mesh_vert[start : start + count]
                world = vertices @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
                local = (world - data.xpos[bid]) @ data.xmat[bid].reshape(3, 3)
                parts.append(local)
                sources.append(model.geom(g).name)
            assert len(parts) >= 2, tip
            points = np.concatenate(parts)
            hull = trimesh.convex.convex_hull(points)
            assert hull.is_watertight and hull.volume > 0
            name = tip + "_distal_hull"
            path = output / (name + ".obj")
            hull.export(path)
            rows.append(
                {
                    "geom_name": tip + "_collision",
                    "body_name": tip,
                    "mesh_name": name,
                    "mesh_file": str(path.resolve()),
                    "source_visual_geoms": sources,
                    "hull_vertices": len(hull.vertices),
                    "bounds_m": hull.bounds.tolist(),
                    "volume_m3": float(hull.volume),
                }
            )
    manifest = {
        "schema": "xhand-distal-visual-hulls-v1",
        "source_xml": str(source),
        "method": "Convex envelope of distal link and rigid covers in existing tip frame",
        "task_or_trajectory_dependent": False,
        "geoms": rows,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        json.dumps(
            {r["geom_name"]: {"bounds_m": r["bounds_m"], "vertices": r["hull_vertices"]} for r in rows},
            indent=2,
        )
    )
