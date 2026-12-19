"""Compile declarative `RoomSpec` into dual-layer MuJoCo XMLs + textured `aesthetics.json`."""

from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .object_texturing import compile_room_object_texture, has_obj_texcoords, unwrap_uvless_obj_bytes
from .schema import (
    EntitySpec,
    FrustumSpec,
    PlanarPanelSpec,
    RoomSpec,
    load_room_spec,
    save_room_spec,
)
from .textures import generate_procedural_texture, save_rgb_png, unwarp_planar_quad_texture


def _fmt_vec(vals: Any) -> str:
    return " ".join(f"{float(x):.6f}" for x in vals)


def _resolve_panel_map(spec: RoomSpec) -> dict[str, PlanarPanelSpec]:
    out: dict[str, PlanarPanelSpec] = {}
    for ent in spec.entities:
        for p in ent.panels:
            out[f"{ent.name}/{p.name}"] = p
            out[p.name] = p
    return out


def _compile_material_assets(
    spec: RoomSpec,
    context_dir: Path | None,
    textures_dir: Path,
) -> dict[str, dict[str, Any]]:
    textures_dir.mkdir(parents=True, exist_ok=True)
    panel_map = _resolve_panel_map(spec)
    constraints = (
        json.loads((context_dir / "scene_constraints.json").read_text())
        if context_dir is not None and (context_dir / "scene_constraints.json").is_file()
        else {"episodes": {}}
    )
    ep_cams: dict[str, dict[str, Any]] = constraints.get("episodes", {})

    compiled_mats: dict[str, dict[str, Any]] = {}
    for idx_m, mat in enumerate(spec.materials):
        tex_path: Path | None = None
        if mat.kind == "video_homography" and context_dir is not None:
            ep_id = mat.source_episode or (next(iter(ep_cams)) if ep_cams else None)
            plate_path = context_dir / "clean_plates" / f"{ep_id}_clean.png" if ep_id else None
            if ep_id and ep_id in ep_cams and plate_path and plate_path.is_file():
                import cv2

                plate_bgr = cv2.imread(str(plate_path), cv2.IMREAD_COLOR)
                if mat.homography_panel and mat.homography_panel in panel_map:
                    pan = panel_map[mat.homography_panel]
                    _, rot, half = pan.frame_and_center()
                    q_c = np.asarray(pan.inward_face_center, dtype=np.float64)
                    q_u = rot[:, 0] * half[0]
                    q_v = rot[:, 1] * half[1]
                elif mat.quad_center is not None and mat.quad_u_vec is not None and mat.quad_v_vec is not None:
                    q_c = np.asarray(mat.quad_center, dtype=np.float64)
                    q_u = np.asarray(mat.quad_u_vec, dtype=np.float64)
                    q_v = np.asarray(mat.quad_v_vec, dtype=np.float64)
                else:
                    q_c = None
                if plate_bgr is not None and q_c is not None:
                    rgb = unwarp_planar_quad_texture(
                        plate_bgr,
                        ep_cams[ep_id]["camera"],
                        q_c,
                        q_u,
                        q_v,
                        fallback_rgb=mat.rgba[:3],
                        out_size=1024,
                    )
                    tex_path = textures_dir / f"{mat.name}.png"
                    save_rgb_png(rgb, tex_path)
            if tex_path is None:
                rgb = generate_procedural_texture(
                    "procedural_plaster", mat.rgba[:3], mat.secondary_rgb, size=1024, seed=100 + idx_m
                )
                tex_path = textures_dir / f"{mat.name}.png"
                save_rgb_png(rgb, tex_path)
        elif mat.kind.startswith("procedural_"):
            rgb = generate_procedural_texture(
                mat.kind, mat.rgba[:3], mat.secondary_rgb, size=1024, seed=200 + idx_m
            )
            tex_path = textures_dir / f"{mat.name}.png"
            save_rgb_png(rgb, tex_path)

        compiled_mats[mat.name] = {
            "name": mat.name,
            "kind": mat.kind,
            "texture_png": f"textures/{tex_path.name}" if tex_path is not None else None,
            "rgba": list(mat.rgba),
            "specular": float(mat.specular),
            "shininess": float(mat.shininess),
            "reflectance": float(mat.reflectance),
            "texrepeat": list(mat.texrepeat),
            "texuniform": bool(mat.texuniform),
        }

    # Ensure floor_material always exists even if omitted from spec.materials:
    if spec.floor_material not in compiled_mats:
        rgb = generate_procedural_texture(
            "procedural_wood_floor", (0.80, 0.68, 0.52), (0.64, 0.51, 0.36), size=1024, seed=7
        )
        tex_path = textures_dir / f"{spec.floor_material}.png"
        save_rgb_png(rgb, tex_path)
        compiled_mats[spec.floor_material] = {
            "name": spec.floor_material,
            "kind": "procedural_wood_floor",
            "texture_png": f"textures/{tex_path.name}",
            "rgba": [1.0, 1.0, 1.0, 1.0],
            "specular": 0.18,
            "shininess": 0.35,
            "reflectance": 0.04,
            "texrepeat": [1.2, 1.2],
            "texuniform": True,
        }
    return compiled_mats


def _build_frustum_mesh_arrays(fr: FrustumSpec) -> tuple[np.ndarray, np.ndarray]:
    """Generate watertight triangle mesh `(verts, faces)` for a solid or hollow elliptical frustum."""
    p0 = np.asarray(fr.bottom_center, dtype=np.float64)
    p1 = np.asarray(fr.top_center, dtype=np.float64)
    axis = p1 - p0
    height = float(np.linalg.norm(axis))
    if height < 1e-6:
        raise ValueError(f"Frustum {fr.name} has zero height")
    w_dir = axis / height

    if fr.tangent_u is not None:
        u_dir = np.asarray(fr.tangent_u, dtype=np.float64)
        u_dir = u_dir - float(u_dir @ w_dir) * w_dir
        if float(np.linalg.norm(u_dir)) < 1e-6:
            u_dir = np.array([1.0, 0.0, 0.0], dtype=np.float64) - w_dir[0] * w_dir
    else:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(w_dir[0]) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
        u_dir = ref - float(ref @ w_dir) * w_dir
    u_dir = u_dir / float(np.linalg.norm(u_dir))
    v_dir = np.cross(w_dir, u_dir)
    v_dir = v_dir / float(np.linalg.norm(v_dir))

    ru0 = max(float(fr.bottom_radius), 1e-4)
    rv0 = max(float(fr.bottom_radius_v) if fr.bottom_radius_v is not None else ru0, 1e-4)
    ru1 = max(float(fr.top_radius), 1e-4)
    rv1 = max(float(fr.top_radius_v) if fr.top_radius_v is not None else ru1, 1e-4)
    n = max(8, int(fr.segments))
    th = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False, dtype=np.float64)
    ct, st = np.cos(th)[:, None], np.sin(th)[:, None]

    ring_b = p0[None, :] + ru0 * ct * u_dir[None, :] + rv0 * st * v_dir[None, :]
    ring_t = p1[None, :] + ru1 * ct * u_dir[None, :] + rv1 * st * v_dir[None, :]

    if not fr.hollow:
        # Vertices: [0..n-1]=outer bottom, [n..2n-1]=outer top, [2n]=bottom center, [2n+1]=top center
        verts = np.vstack([ring_b, ring_t, p0[None, :], p1[None, :]])
        cb, ct_idx = 2 * n, 2 * n + 1
        faces: list[list[int]] = []
        for i in range(n):
            j = (i + 1) % n
            faces.append([i, j, n + j])
            faces.append([i, n + j, n + i])
            faces.append([cb, j, i])
            faces.append([ct_idx, n + i, n + j])
        return verts, np.asarray(faces, dtype=np.int32)

    wt = min(max(float(fr.wall_thickness), 0.002), 0.45 * min(ru0, rv0, ru1, rv1))
    floor_h = min(max(wt * 1.5, 0.006), 0.25 * height)
    p0_in = p0 + floor_h * w_dir
    ru0_in, rv0_in = max(ru0 - wt, 1e-4), max(rv0 - wt, 1e-4)
    ru1_in, rv1_in = max(ru1 - wt, 1e-4), max(rv1 - wt, 1e-4)
    ring_b_in = p0_in[None, :] + ru0_in * ct * u_dir[None, :] + rv0_in * st * v_dir[None, :]
    ring_t_in = p1[None, :] + ru1_in * ct * u_dir[None, :] + rv1_in * st * v_dir[None, :]
    # [0..n-1]=outer_b, [n..2n-1]=outer_t, [2n..3n-1]=inner_t, [3n..4n-1]=inner_b, [4n]=outer_b_c, [4n+1]=inner_b_c
    verts = np.vstack([ring_b, ring_t, ring_t_in, ring_b_in, p0[None, :], p0_in[None, :]])
    cb_out, cb_in = 4 * n, 4 * n + 1
    faces = []
    for i in range(n):
        j = (i + 1) % n
        # Outer wall (outward normal):
        faces.extend([[i, j, n + j], [i, n + j, n + i]])
        # Top rim annulus (+w_dir normal):
        faces.extend([[n + i, n + j, 2 * n + j], [n + i, 2 * n + j, 2 * n + i]])
        # Inner cavity wall (inward normal):
        faces.extend([[2 * n + i, 2 * n + j, 3 * n + j], [2 * n + i, 3 * n + j, 3 * n + i]])
        # Outer bottom cap (-w_dir) and inner floor (+w_dir):
        faces.append([cb_out, j, i])
        faces.append([cb_in, 3 * n + i, 3 * n + j])
    return verts, np.asarray(faces, dtype=np.int32)


def _write_entity_xml(
    ent: EntitySpec,
    compiled_mats: dict[str, dict[str, Any]],
    xml_path: Path,
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """Write single-root-body dual-layer MJCF `<entity>.xml` with origin at world `(0,0,0)`."""
    root = ET.Element("mujoco", model=ent.name)
    asset_el = ET.SubElement(root, "asset") if ent.frustums else None
    body = ET.SubElement(ET.SubElement(root, "worldbody"), "body", name=ent.name)

    geom_material_map: dict[str, str] = {}
    collision_records: list[dict[str, Any]] = []

    all_prims: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, str, str, bool]] = []
    for pan in ent.panels:
        c, r, h = pan.frame_and_center()
        lean_flag = bool(ent.load_bearing_or_lean) if pan.supports_object_lean is None else bool(pan.supports_object_lean)
        all_prims.append((pan.name, c, r, h, pan.role, pan.material, lean_flag))
    for bx in ent.boxes:
        c, r, h = bx.frame_and_center()
        all_prims.append((bx.name, c, r, h, bx.role, bx.material, bool(ent.load_bearing_or_lean)))

    has_collision = False
    for pname, center, rot, half, role, mat_name, lean_flag in all_prims:
        quat = Rotation.from_matrix(rot).as_quat(scalar_first=True)
        rgba_vis = compiled_mats.get(mat_name, {}).get("rgba", [0.86, 0.85, 0.83, 1.0])
        if role in ("both", "collision"):
            has_collision = True
            col_gname = f"{ent.name}_{pname}_col"
            ET.SubElement(
                body,
                "geom",
                name=col_gname,
                type="box",
                pos=_fmt_vec(center),
                quat=_fmt_vec(quat),
                size=_fmt_vec(half),
                rgba="0.70 0.75 0.80 0.0",
                friction=_fmt_vec(ent.friction),
                contype="1",
                conaffinity="3",
                condim="3",
                group="3",
            )
            collision_records.append(
                {
                    "entity": ent.name,
                    "geom": col_gname,
                    "center": center.tolist(),
                    "rot": rot.tolist(),
                    "half_size": half.tolist(),
                    "load_bearing_or_lean": bool(lean_flag),
                }
            )
        if role in ("both", "visual"):
            vis_gname = f"{ent.name}_{pname}_vis"
            ET.SubElement(
                body,
                "geom",
                name=vis_gname,
                type="box",
                pos=_fmt_vec(center),
                quat=_fmt_vec(quat),
                size=_fmt_vec(half),
                rgba=_fmt_vec(rgba_vis),
                contype="0",
                conaffinity="0",
                density="0",
                group="2",
            )
            geom_material_map[f"{ent.name}/{vis_gname}"] = mat_name
            geom_material_map[vis_gname] = mat_name

    # Smooth 3D cylindrical / capsule / ellipsoid / sphere primitives:
    for cyl in ent.cylinders:
        if cyl.role not in ("visual", "both"):
            continue
        vis_gname = f"{ent.name}_{cyl.name}_vis"
        rgba_vis = compiled_mats.get(cyl.material, {}).get("rgba", [0.78, 0.78, 0.78, 1.0])
        shape_t = cyl.shape if cyl.shape in ("cylinder", "capsule", "ellipsoid", "sphere") else "cylinder"
        attrs: dict[str, str] = {
            "name": vis_gname,
            "type": shape_t,
            "rgba": _fmt_vec(rgba_vis),
            "contype": "0",
            "conaffinity": "0",
            "density": "0",
            "group": "2",
        }
        if cyl.from_point is not None and cyl.to_point is not None and shape_t in ("cylinder", "capsule"):
            attrs["fromto"] = _fmt_vec([*cyl.from_point, *cyl.to_point])
            attrs["size"] = f"{float(cyl.radius):.6f}"
        else:
            q_c = np.asarray(cyl.quat_wxyz, dtype=np.float64)
            q_c = q_c / max(float(np.linalg.norm(q_c)), 1e-12)
            attrs["pos"] = _fmt_vec(cyl.center)
            attrs["quat"] = _fmt_vec(q_c)
            attrs["size"] = _fmt_vec(cyl.size)
        ET.SubElement(body, "geom", **attrs)
        geom_material_map[f"{ent.name}/{vis_gname}"] = cyl.material
        geom_material_map[vis_gname] = cyl.material

    # Smooth 3D circular/elliptical tapered frustums & hollow containers:
    for fr in ent.frustums:
        if fr.role not in ("visual", "both") or asset_el is None:
            continue
        verts_f, faces_f = _build_frustum_mesh_arrays(fr)
        mesh_name = f"{ent.name}_{fr.name}_mesh"
        ET.SubElement(
            asset_el,
            "mesh",
            name=mesh_name,
            vertex="  ".join(f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f}" for v in verts_f),
            face="  ".join(f"{tri[0]} {tri[1]} {tri[2]}" for tri in faces_f),
        )
        vis_gname = f"{ent.name}_{fr.name}_vis"
        rgba_vis = compiled_mats.get(fr.material, {}).get("rgba", [0.78, 0.76, 0.74, 1.0])
        ET.SubElement(
            body,
            "geom",
            name=vis_gname,
            type="mesh",
            mesh=mesh_name,
            rgba=_fmt_vec(rgba_vis),
            contype="0",
            conaffinity="0",
            density="0",
            group="2",
        )
        geom_material_map[f"{ent.name}/{vis_gname}"] = fr.material
        geom_material_map[vis_gname] = fr.material

    if not has_collision:
        raise ValueError(
            f"Entity {ent.name} has zero collision geoms; every task.environment entity requires >=1 collision box."
        )

    ET.indent(root)
    xml_path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(xml_path, encoding="unicode")
    # Sanity-compile standalone XML in MuJoCo:
    mujoco.MjModel.from_xml_path(str(xml_path))
    return geom_material_map, collision_records


def compile_room_package(
    spec_or_path: RoomSpec | str | Path,
    output_room_dir: str | Path,
    context_dir: str | Path | None = None,
    *,
    obj_visual_mesh: str | Path | None = None,
    episodes_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Compile `RoomSpec` into `environment.json`, `<entity>.xml`, `textures/*.png`, and `aesthetics.json`."""
    spec = load_room_spec(spec_or_path) if not isinstance(spec_or_path, RoomSpec) else spec_or_path
    out_dir = Path(output_room_dir).resolve()
    ctx_dir = Path(context_dir).resolve() if context_dir is not None else None
    out_dir.mkdir(parents=True, exist_ok=True)
    save_room_spec(spec, out_dir / "room_spec.json")

    compiled_mats = _compile_material_assets(spec, ctx_dir, out_dir / "textures")
    env_entries: list[dict[str, Any]] = []
    geom_mat_map: dict[str, str] = {}
    collision_boxes: list[dict[str, Any]] = []

    for ent in spec.entities:
        xml_path = out_dir / f"{ent.name}.xml"
        gmap, crecs = _write_entity_xml(ent, compiled_mats, xml_path)
        geom_mat_map.update(gmap)
        collision_boxes.extend(crecs)
        env_entries.append(
            {
                "name": ent.name,
                "kind": "xml",
                "xml": str(xml_path),
                "position": [0.0, 0.0, 0.0],
                "yaw": 0.0,
                "friction": list(ent.friction),
                "protect_robot_body": True,
            }
        )

    (out_dir / "environment.json").write_text(json.dumps(env_entries, indent=2) + "\n")
    aesthetics = {
        "schema": "a3-room-aesthetics/v1",
        "room_id": spec.room_id,
        "description": spec.description,
        "floor_material": spec.floor_material,
        "object_material": spec.object_material,
        "sky_top_rgb": list(spec.sky_top_rgb),
        "sky_bottom_rgb": list(spec.sky_bottom_rgb),
        "headlight": {
            "ambient": list(spec.headlight_ambient),
            "diffuse": list(spec.headlight_diffuse),
            "specular": list(spec.headlight_specular),
        },
        "lights": [
            {
                "name": lg.name,
                "pos": list(lg.pos),
                "dir": list(lg.dir),
                "directional": bool(lg.directional),
                "castshadow": bool(lg.castshadow),
                "diffuse": list(lg.diffuse),
                "specular": list(lg.specular),
                "ambient": list(lg.ambient),
            }
            for lg in spec.lights
        ],
        "materials": compiled_mats,
        "geom_materials": geom_mat_map,
        "collision_boxes": collision_boxes,
    }
    (out_dir / "aesthetics.json").write_text(json.dumps(aesthetics, indent=2) + "\n")
    auto_obj_mesh = Path(obj_visual_mesh) if obj_visual_mesh is not None else None
    auto_eps_dir = Path(episodes_dir) if episodes_dir is not None else None
    if auto_obj_mesh is None and ctx_dir is not None and (ctx_dir / "scene_constraints.json").is_file():
        sc_doc = json.loads((ctx_dir / "scene_constraints.json").read_text())
        if sc_doc.get("object_visual_mesh"):
            auto_obj_mesh = Path(sc_doc["object_visual_mesh"])
        if auto_eps_dir is None and sc_doc.get("episode_dirs"):
            auto_eps_dir = Path(sc_doc["episode_dirs"][0]).parent
    if auto_obj_mesh is not None and auto_obj_mesh.is_file():
        compile_room_object_texture(
            out_dir,
            auto_obj_mesh,
            context_dir=ctx_dir,
            episodes_dir=auto_eps_dir,
        )
        aesthetics = json.loads((out_dir / "aesthetics.json").read_text())
    return aesthetics


def _convert_visual_box_to_uv_mesh(
    spec: mujoco.MjSpec,
    geom: Any,
    mesh_name: str,
    texrepeat: tuple[float, float] = (1.0, 1.0),
    texuniform: bool = False,
) -> None:
    """Convert a `contype=0` visual `mjGEOM_BOX` into an exact 24-vertex UV-mapped box mesh in-place.

    On the `+Z` room-facing skin (`z = +hz`), `(-hx, +hy)` maps to `(u=0, v=0)` (top-left of PNG),
    `(+hx, +hy)` maps to `(u=1, v=0)` (top-right), `(-hx, -hy)` to `(u=0, v=1)` (bottom-left),
    and `(+hx, -hy)` to `(u=1, v=1)` (bottom-right), matching `unwarp_planar_quad_texture`!
    """
    hx, hy, hz = [float(x) for x in geom.size]
    ru, rv = float(texrepeat[0]), float(texrepeat[1])
    if texuniform:
        su_xy, sv_xy = 2.0 * hx * ru, 2.0 * hy * rv
        su_xz, sv_xz = 2.0 * hx * ru, 2.0 * hz * rv
        su_yz, sv_yz = 2.0 * hy * ru, 2.0 * hz * rv
    else:
        su_xy, sv_xy = ru, rv
        su_xz, sv_xz = ru, rv * max(hz / max(hy, 1e-4), 0.05)
        su_yz, sv_yz = ru * max(hz / max(hx, 1e-4), 0.05), rv

    # 6 faces: each has 4 vertices (CCW from outside), outward normal, and (s, t) texcoords:
    faces_def = [
        # +Z face (room-facing primary skin!): +X right, +Y up
        (
            [(-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)],
            (0.0, 0.0, 1.0),
            [(0.0, sv_xy), (su_xy, sv_xy), (su_xy, 0.0), (0.0, 0.0)],
        ),
        # -Z face (back):
        (
            [(hx, -hy, -hz), (-hx, -hy, -hz), (-hx, hy, -hz), (hx, hy, -hz)],
            (0.0, 0.0, -1.0),
            [(0.0, sv_xy), (su_xy, sv_xy), (su_xy, 0.0), (0.0, 0.0)],
        ),
        # +X face:
        (
            [(hx, -hy, hz), (hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz)],
            (1.0, 0.0, 0.0),
            [(0.0, sv_yz), (su_yz, sv_yz), (su_yz, 0.0), (0.0, 0.0)],
        ),
        # -X face:
        (
            [(-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz), (-hx, hy, -hz)],
            (-1.0, 0.0, 0.0),
            [(0.0, sv_yz), (su_yz, sv_yz), (su_yz, 0.0), (0.0, 0.0)],
        ),
        # +Y face (top):
        (
            [(-hx, hy, hz), (hx, hy, hz), (hx, hy, -hz), (-hx, hy, -hz)],
            (0.0, 1.0, 0.0),
            [(0.0, sv_xz), (su_xz, sv_xz), (su_xz, 0.0), (0.0, 0.0)],
        ),
        # -Y face (bottom):
        (
            [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz)],
            (0.0, -1.0, 0.0),
            [(0.0, sv_xz), (su_xz, sv_xz), (su_xz, 0.0), (0.0, 0.0)],
        ),
    ]
    verts_local = np.zeros((24, 3), dtype=np.float64)
    norms_local = np.zeros((24, 3), dtype=np.float64)
    uvs: list[float] = []
    tris: list[int] = []
    v_cursor = 0
    for f_idx, (quad_v, nrm, quad_uv) in enumerate(faces_def):
        base = 4 * f_idx
        for vx, uv in zip(quad_v, quad_uv):
            verts_local[v_cursor] = vx
            norms_local[v_cursor] = nrm
            uvs.extend(uv)
            v_cursor += 1
        tris.extend([base, base + 1, base + 2, base, base + 2, base + 3])

    # Bake `geom.pos` and `geom.quat` into body-frame vertices and reset geom pose to identity,
    # so MuJoCo's internal mesh principal-axis frame (`mesh_pos` / `mesh_quat`) cancels identically!
    g_pos = np.asarray(geom.pos, dtype=np.float64)
    g_quat = np.asarray(geom.quat, dtype=np.float64)
    g_quat = g_quat / max(float(np.linalg.norm(g_quat)), 1e-12)
    g_rot = Rotation.from_quat(g_quat, scalar_first=True).as_matrix()
    verts_body = verts_local @ g_rot.T + g_pos
    norms_body = norms_local @ g_rot.T

    spec.add_mesh(
        name=mesh_name,
        uservert=verts_body.ravel().tolist(),
        usernormal=norms_body.ravel().tolist(),
        usertexcoord=uvs,
        userface=tris,
    )
    geom.type = mujoco.mjtGeom.mjGEOM_MESH
    geom.meshname = mesh_name
    geom.pos = [0.0, 0.0, 0.0]
    geom.quat = [1.0, 0.0, 0.0, 0.0]


def dress_scene_spec(
    spec: mujoco.MjSpec,
    room_dir: str | Path,
    *,
    obj_name: str | None = None,
    shadowsize: int = 4096,
    offsamples: int = 4,
) -> dict[str, Any]:
    """Attach compiled textures, PBR materials, skybox, and multi-light indoor rig onto an `MjSpec`."""
    rdir = Path(room_dir)
    aes = json.loads((rdir / "aesthetics.json").read_text())

    vis = spec.visual
    vis.quality.shadowsize = shadowsize
    vis.quality.offsamples = offsamples
    vis.headlight.active = 1
    vis.headlight.ambient = aes["headlight"]["ambient"]
    vis.headlight.diffuse = aes["headlight"]["diffuse"]
    vis.headlight.specular = aes["headlight"]["specular"]

    spec.add_texture(
        name="room_skybox",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=aes["sky_top_rgb"],
        rgb2=aes["sky_bottom_rgb"],
        width=512,
        height=2048,
    )

    for lg in aes.get("lights", ()):
        ltype = (
            mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
            if bool(lg.get("directional", True))
            else mujoco.mjtLightType.mjLIGHT_SPOT
        )
        spec.worldbody.add_light(
            name=f"room_{lg['name']}",
            pos=lg["pos"],
            dir=lg["dir"],
            type=ltype,
            castshadow=bool(lg.get("castshadow", True)),
            diffuse=lg["diffuse"],
            specular=lg["specular"],
            ambient=lg["ambient"],
        )

    def _resolve_tex_file(tex_str: str | None) -> Path | None:
        if not tex_str:
            return None
        p_raw = Path(tex_str)
        for cand in (rdir / p_raw, rdir / "textures" / p_raw.name, p_raw):
            if cand.is_file():
                return cand.resolve()
        return None

    loaded_textures: set[str] = set()
    for mname, mcfg in aes["materials"].items():
        tfile = _resolve_tex_file(mcfg.get("texture_png"))
        mat = spec.add_material(
            name=f"rmat_{mname}",
            rgba=[1.0, 1.0, 1.0, float(mcfg["rgba"][3])] if tfile is not None else mcfg["rgba"],
            specular=float(mcfg["specular"]),
            shininess=float(mcfg["shininess"]),
            reflectance=float(mcfg["reflectance"]),
            texrepeat=mcfg["texrepeat"],
            texuniform=bool(mcfg["texuniform"]),
        )
        if tfile is not None:
            tpath = str(tfile)
            spec.assets[tpath] = tfile.read_bytes()
            tex_name = f"rtex_{mname}"
            spec.add_texture(name=tex_name, type=mujoco.mjtTexture.mjTEXTURE_2D, file=tpath)
            mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tex_name
            loaded_textures.add(mname)

    # Check which meshes in `spec` have explicit UV texcoords, and auto-unwrap UV-less visual object meshes:
    obj_mat = aes.get("object_material")
    obj_uv_mode = str(aes.get("object_uv_mode", "auto"))
    meshes_with_uv: set[str] = set()
    for m in spec.meshes:
        mname_cur = m.name or ""
        mbase = mname_cur.split("/")[-1]
        mfile = m.file or ""
        if mfile in spec.assets and isinstance(spec.assets[mfile], (bytes, bytearray)):
            raw_bytes = bytes(spec.assets[mfile])
            if has_obj_texcoords(raw_bytes):
                meshes_with_uv.add(mname_cur)
                meshes_with_uv.add(mbase)
            elif (
                obj_name
                and obj_mat in loaded_textures
                and mbase in (f"{obj_name}_visual_mesh", f"{obj_name}_visual")
            ):
                try:
                    uv_bytes, _, _ = unwrap_uvless_obj_bytes(raw_bytes, mode=obj_uv_mode)
                    spec.assets[mfile] = uv_bytes
                    meshes_with_uv.add(mname_cur)
                    meshes_with_uv.add(mbase)
                except ValueError:
                    pass
        elif len(m.usertexcoord) > 0:
            meshes_with_uv.add(mname_cur)
            meshes_with_uv.add(mbase)

    floor_mat = aes["floor_material"]
    gmap = aes["geom_materials"]
    uv_box_counter = 0
    for geom in list(spec.geoms):
        gname = geom.name or ""
        gbase = gname.split("/")[-1]
        gkey = gname if gname in gmap else (gbase if gbase in gmap else None)
        if gname in ("terrain", "floor") and floor_mat in aes["materials"]:
            geom.material = f"rmat_{floor_mat}"
            geom.rgba = [1.0, 1.0, 1.0, 1.0]
        elif gkey is not None and gmap[gkey] in aes["materials"]:
            mat_id = gmap[gkey]
            mcfg = aes["materials"][mat_id]
            has_tex = mat_id in loaded_textures
            if has_tex and geom.type == mujoco.mjtGeom.mjGEOM_BOX and int(geom.contype) == 0:
                uv_mesh_name = f"uvbox_{uv_box_counter}_{gname.replace('/', '_')}"
                uv_box_counter += 1
                _convert_visual_box_to_uv_mesh(
                    spec,
                    geom,
                    uv_mesh_name,
                    texrepeat=tuple(mcfg.get("texrepeat", (1.0, 1.0))),
                    texuniform=bool(mcfg.get("texuniform", False)),
                )
                # Mesh UVs already bake texrepeat/texuniform, so use a [1,1] non-uniform material variant:
                mat_box_name = f"rmat_{mat_id}_uvmesh"
                if not any((mm.name or "") == mat_box_name for mm in spec.materials):
                    mb = spec.add_material(
                        name=mat_box_name,
                        rgba=[1.0, 1.0, 1.0, float(mcfg["rgba"][3])],
                        specular=float(mcfg["specular"]),
                        shininess=float(mcfg["shininess"]),
                        reflectance=float(mcfg["reflectance"]),
                        texrepeat=[1.0, 1.0],
                        texuniform=False,
                    )
                    mb.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = f"rtex_{mat_id}"
                geom.material = mat_box_name
                geom.rgba = [1.0, 1.0, 1.0, float(mcfg["rgba"][3])]
            else:
                # Non-box geoms (inline frustum meshes, cylinders, capsules) without explicit UVs
                # must bind a texture-less solid variant so MuJoCo never errors on missing texcoords:
                g_mesh = (geom.meshname or "").split("/")[-1]
                geom_has_uv = (
                    geom.type != mujoco.mjtGeom.mjGEOM_MESH
                    or (geom.meshname in meshes_with_uv)
                    or (g_mesh in meshes_with_uv)
                )
                if has_tex and not geom_has_uv:
                    solid_v = f"rmat_{mat_id}_solid"
                    if not any((mm.name or "") == solid_v for mm in spec.materials):
                        spec.add_material(
                            name=solid_v,
                            rgba=mcfg["rgba"],
                            specular=float(mcfg["specular"]),
                            shininess=float(mcfg["shininess"]),
                            reflectance=float(mcfg["reflectance"]),
                        )
                    geom.material = solid_v
                    geom.rgba = mcfg["rgba"]
                else:
                    geom.material = f"rmat_{mat_id}"
                    geom.rgba = [1.0, 1.0, 1.0, float(mcfg["rgba"][3])] if has_tex else mcfg["rgba"]
        elif obj_name and gbase in (f"{obj_name}_visual", f"{obj_name}_visual_geom") and obj_mat in aes["materials"]:
            mcfg = aes["materials"][obj_mat]
            has_tex = obj_mat in loaded_textures
            m_mesh = (geom.meshname or "").split("/")[-1]
            has_uv = (geom.meshname in meshes_with_uv) or (m_mesh in meshes_with_uv)
            if has_tex and not has_uv:
                notex_name = f"rmat_{obj_mat}_solid"
                if not any((mm.name or "") == notex_name for mm in spec.materials):
                    spec.add_material(
                        name=notex_name,
                        rgba=mcfg["rgba"],
                        specular=float(mcfg["specular"]),
                        shininess=float(mcfg["shininess"]),
                        reflectance=float(mcfg["reflectance"]),
                    )
                geom.material = notex_name
                geom.rgba = mcfg["rgba"]
            else:
                geom.material = f"rmat_{obj_mat}"
                geom.rgba = [1.0, 1.0, 1.0, 1.0] if has_tex else mcfg["rgba"]

    return aes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True, help="Path to declarative room_spec.json")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output RoomPackage directory")
    parser.add_argument("--context-dir", type=Path, default=None, help="Optional extracted SceneAgentContext directory")
    args = parser.parse_args()
    aes = compile_room_package(args.spec, args.out_dir, args.context_dir)
    print(
        f"[ROOM-COMPILER OK] {aes['room_id']}: {len(aes['collision_boxes'])} collision boxes, "
        f"{len(aes['materials'])} materials -> {args.out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
