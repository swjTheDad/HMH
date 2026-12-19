"""Unit tests for the universal `scene_agent` dual-layer room compiler and texture pipeline."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

from human2robot.data.contracts import EnvironmentSpec
from human2robot.scene.builder import environment_spec as h2r_env_spec

from .scene_agent import (
    EntitySpec,
    MaterialSpec,
    OrientedBoxSpec,
    PlanarPanelSpec,
    RoomSpec,
    compile_room_package,
    dress_scene_spec,
    load_room_spec,
    save_room_spec,
)
from .scene_agent.textures import unwarp_planar_quad_texture


def test_planar_panel_grows_strictly_outward() -> None:
    panel = PlanarPanelSpec(
        name="north_wall",
        inward_face_center=(0.0, 1.5, 1.1),
        room_normal=(0.0, -1.0, 0.0),
        width=2.4,
        height=2.2,
        thickness=0.08,
    )
    center, rot, half = panel.frame_and_center()
    assert np.allclose(half, [1.2, 1.1, 0.04])
    # +Z local must align with room_normal (0, -1, 0):
    assert np.allclose(rot[:, 2], [0.0, -1.0, 0.0])
    # Room-facing skin `center + half[2] * rot[:, 2]` must equal `inward_face_center` with 0 inward inflation:
    assert np.allclose(center + half[2] * rot[:, 2], [0.0, 1.5, 1.1])
    # Back face must sit at y = 1.58 (strictly outside the room):
    assert np.allclose(center - half[2] * rot[:, 2], [0.0, 1.58, 1.1])


def test_compile_and_dress_dual_layer_room_package(tmp_path: Path) -> None:
    spec = RoomSpec(
        room_id="unit_test_room",
        description="Dual-layer test room",
        floor_material="wood_floor",
        object_material="cardboard_box",
        materials=(
            MaterialSpec(
                name="wood_floor",
                kind="procedural_wood_floor",
                rgba=(0.78, 0.65, 0.48, 1.0),
                secondary_rgb=(0.62, 0.49, 0.35),
                texrepeat=(2.0, 2.0),
                texuniform=True,
            ),
            MaterialSpec(
                name="wall_plaster",
                kind="procedural_plaster",
                rgba=(0.92, 0.91, 0.89, 1.0),
                secondary_rgb=(0.86, 0.85, 0.82),
            ),
            MaterialSpec(
                name="trim_wood",
                kind="procedural_wood_grain",
                rgba=(0.45, 0.30, 0.18, 1.0),
                secondary_rgb=(0.32, 0.20, 0.11),
            ),
            MaterialSpec(
                name="cardboard_box",
                kind="procedural_cardboard",
                rgba=(0.74, 0.58, 0.39, 1.0),
                secondary_rgb=(0.62, 0.47, 0.30),
            ),
        ),
        entities=(
            EntitySpec(
                name="back_wall",
                load_bearing_or_lean=True,
                panels=(
                    PlanarPanelSpec(
                        name="pillar",
                        inward_face_center=(0.0, -1.2, 1.1),
                        room_normal=(0.0, 1.0, 0.0),
                        width=0.6,
                        height=2.2,
                        thickness=0.06,
                        role="both",
                        material="wall_plaster",
                        supports_object_lean=True,
                    ),
                    PlanarPanelSpec(
                        name="recessed_door",
                        inward_face_center=(0.8, -1.27, 1.0),
                        room_normal=(0.0, 1.0, 0.0),
                        width=0.9,
                        height=2.0,
                        thickness=0.05,
                        role="both",
                        material="trim_wood",
                        supports_object_lean=False,
                    ),
                ),
                boxes=(
                    OrientedBoxSpec(
                        name="baseboard",
                        center=(0.0, -1.19, 0.04),
                        half_size=(0.3, 0.01, 0.04),
                        role="visual",
                        material="trim_wood",
                    ),
                ),
            ),
        ),
    )

    spec_json = tmp_path / "spec_in.json"
    save_room_spec(spec, spec_json)
    reloaded = load_room_spec(spec_json)
    assert reloaded.room_id == "unit_test_room"
    assert reloaded.entities[0].panels[0].supports_object_lean is True
    assert reloaded.entities[0].panels[1].supports_object_lean is False

    pkg_dir = tmp_path / "pkg"
    aes = compile_room_package(reloaded, pkg_dir)
    assert len(aes["collision_boxes"]) == 2
    assert (pkg_dir / "environment.json").is_file()
    assert (pkg_dir / "back_wall.xml").is_file()

    # Verify Stage A `EnvironmentSpec` + `environment_spec` contract:
    env_cfg = EnvironmentSpec(
        name="back_wall",
        kind="xml",
        xml=pkg_dir / "back_wall.xml",
        position=(0.0, 0.0, 0.0),
    )
    env_mj = h2r_env_spec(env_cfg).compile()
    # 2 collision boxes (contype=1) + 3 visual boxes (contype=0):
    assert env_mj.ngeom == 5
    assert int(np.sum(env_mj.geom_contype > 0)) == 2
    assert int(np.sum(env_mj.geom_contype == 0)) == 3

    # Verify `dress_scene_spec` compiles cleanly even when an object mesh lacks UV coordinates:
    scene = mujoco.MjSpec()
    scene.worldbody.add_geom(
        name="terrain", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5.0, 5.0, 0.1], contype=0, conaffinity=0
    )
    cube_obj = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 2 3\nf 1 2 4\nf 1 3 4\nf 2 3 4\n"
    scene.assets["cube.obj"] = cube_obj
    scene.add_mesh(name="box_visual_mesh", file="cube.obj")
    b_obj = scene.worldbody.add_body(name="box")
    b_obj.add_geom(name="box_visual", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="box_visual_mesh")
    scene.attach(h2r_env_spec(env_cfg), prefix="back_wall/", frame=scene.worldbody.add_frame())

    dress_scene_spec(scene, pkg_dir, obj_name="box")
    compiled = scene.compile()
    assert compiled.ntex >= 3


def test_unwarp_planar_quad_uv_orientation() -> None:
    # Build synthetic image with red top-left, green top-right, blue bottom-left, white bottom-right:
    img_bgr = np.zeros((200, 200, 3), dtype=np.uint8)
    img_bgr[:100, :100] = (0, 0, 255)      # top-left = red in BGR
    img_bgr[:100, 100:] = (0, 255, 0)      # top-right = green
    img_bgr[100:, :100] = (255, 0, 0)      # bottom-left = blue
    img_bgr[100:, 100:] = (255, 255, 255)  # bottom-right = white

    # Identity pinhole camera at origin looking along +Z_cam = +Y_world, +X_cam = +X_world, +Y_cam = -Z_world:
    c2w = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    cam_meta = {
        "K_pixel": [[100.0, 0.0, 100.0], [0.0, 100.0, 100.0], [0.0, 0.0, 1.0]],
        "c2w_source": c2w.tolist(),
        "meters_per_source_unit": 1.0,
        "rotation_src_to_metric": np.eye(3).tolist(),
        "translation_src_to_metric": [0.0, 0.0, 0.0],
    }
    rgb = unwarp_planar_quad_texture(
        img_bgr,
        cam_meta,
        quad_center=np.array([0.0, 2.0, 0.0]),
        quad_u_vec=np.array([1.0, 0.0, 0.0]),
        quad_v_vec=np.array([0.0, 0.0, 1.0]),
        out_size=64,
    )
    # Top-left of texture (`-u, +v`) should be red `(255, 0, 0)` in RGB:
    assert rgb[8, 8, 0] > 220 and rgb[8, 8, 1] < 30 and rgb[8, 8, 2] < 30
    # Top-right (`+u, +v`) should be green:
    assert rgb[8, 56, 1] > 220 and rgb[8, 56, 0] < 30
    # Bottom-left (`-u, -v`) should be blue:
    assert rgb[56, 8, 2] > 220 and rgb[56, 8, 0] < 30


def test_mujoco_rendered_homography_panel_matches_source_image(tmp_path: Path) -> None:
    import json

    # Create a fake clean plate with unmistakable 4-corner colors:
    img_bgr = np.zeros((240, 240, 3), dtype=np.uint8)
    img_bgr[:120, :120] = (0, 0, 255)      # top-left = RED
    img_bgr[:120, 120:] = (0, 255, 0)      # top-right = GREEN
    img_bgr[120:, :120] = (255, 0, 0)      # bottom-left = BLUE
    img_bgr[120:, 120:] = (255, 255, 255)  # bottom-right = WHITE

    ctx_dir = tmp_path / "ctx"
    (ctx_dir / "clean_plates").mkdir(parents=True)
    import cv2
    cv2.imwrite(str(ctx_dir / "clean_plates" / "ep0_clean.png"), img_bgr)

    # Camera at origin looking along +Y_world (`+X_cam = +X_world`, `+Y_cam = -Z_world`, `+Z_cam = +Y_world`):
    c2w = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    (ctx_dir / "scene_constraints.json").write_text(
        json.dumps(
            {
                "episodes": {
                    "ep0": {
                        "camera": {
                            "image_width": 240,
                            "image_height": 240,
                            "K_pixel": [[120.0, 0.0, 120.0], [0.0, 120.0, 120.0], [0.0, 0.0, 1.0]],
                            "fovy_deg": 90.0,
                            "c2w_source": c2w.tolist(),
                            "meters_per_source_unit": 1.0,
                            "rotation_src_to_metric": np.eye(3).tolist(),
                            "translation_src_to_metric": [0.0, 0.0, 0.0],
                            "cam_pos_metric": [0.0, 0.0, 0.0],
                            "cam_right_metric": [1.0, 0.0, 0.0],
                            "cam_up_metric": [0.0, 0.0, 1.0],
                            "cam_forward_metric": [0.0, 1.0, 0.0],
                        }
                    }
                }
            }
        )
    )

    # Panel at y = +2.0 facing camera (`room_normal = (0, -1, 0)`):
    spec = RoomSpec(
        room_id="homog_check",
        description="End-to-end camera -> homography -> MuJoCo render check",
        materials=(
            MaterialSpec(
                name="wall_vid",
                kind="video_homography",
                source_episode="ep0",
                homography_panel="wall/main",
                specular=0.0,
                shininess=0.0,
            ),
        ),
        entities=(
            EntitySpec(
                name="wall",
                panels=(
                    PlanarPanelSpec(
                        name="main",
                        inward_face_center=(0.0, 2.0, 0.0),
                        room_normal=(0.0, -1.0, 0.0),
                        width=4.0,
                        height=4.0,
                        thickness=0.05,
                        material="wall_vid",
                    ),
                ),
            ),
        ),
    )
    pkg_dir = tmp_path / "pkg"
    compile_room_package(spec, pkg_dir, ctx_dir)

    mj_spec = mujoco.MjSpec()
    env_cfg = EnvironmentSpec(name="wall", kind="xml", xml=pkg_dir / "wall.xml", position=(0.0, 0.0, 0.0))
    mj_spec.attach(h2r_env_spec(env_cfg), prefix="wall/", frame=mj_spec.worldbody.add_frame())
    dress_scene_spec(mj_spec, pkg_dir, shadowsize=512, offsamples=1)
    mj_spec.worldbody.add_camera(name="src_cam", pos=[0.0, 0.0, 0.0], xyaxes=[1, 0, 0, 0, 0, 1], fovy=90.0)
    m = mj_spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    s_opt = mujoco.MjvOption()
    s_opt.geomgroup[3] = 0
    ren = mujoco.Renderer(m, height=240, width=240)
    ren.update_scene(d, camera="src_cam", scene_option=s_opt)
    out_rgb = ren.render()
    ren.close()

    # Rendered MuJoCo image MUST reproduce RED top-left, GREEN top-right, BLUE bottom-left!
    tl = out_rgb[50, 50].astype(float)
    tr = out_rgb[50, 190].astype(float)
    bl = out_rgb[190, 50].astype(float)
    assert tl[0] > 1.8 * tl[1] and tl[0] > 1.8 * tl[2], f"Expected RED top-left, got {tl}"
    assert tr[1] > 1.8 * tr[0] and tr[1] > 1.8 * tr[2], f"Expected GREEN top-right, got {tr}"
    assert bl[2] > 1.8 * bl[0] and bl[2] > 1.8 * bl[1], f"Expected BLUE bottom-left, got {bl}"


def test_auto_uv_unwrap_and_object_texture_baking(tmp_path: Path) -> None:
    import trimesh

    from .scene_agent import compile_room_object_texture, unwrap_uvless_obj_bytes
    from .scene_agent.textures import save_rgb_png

    # 1. UV-less box mesh (`0` `vt` lines) -> `box_6face_atlas` with bit-identical MuJoCo `mesh_pos`/`mesh_quat`:
    box_tm = trimesh.creation.box(extents=(0.16, 0.12, 0.66))
    raw_box_obj = trimesh.exchange.obj.export_obj(box_tm, include_normals=False, include_texture=False).encode("utf-8")
    assert b"\nvt " not in raw_box_obj
    uv_box_obj, mode_box, _ = unwrap_uvless_obj_bytes(raw_box_obj)
    assert mode_box == "box_6face_atlas"
    assert b"\nvt " in uv_box_obj

    s_raw = mujoco.MjSpec()
    s_raw.assets["b.obj"] = raw_box_obj
    s_raw.add_mesh(name="bm", file="b.obj")
    s_raw.worldbody.add_body(name="b").add_geom(
        type=mujoco.mjtGeom.mjGEOM_MESH, meshname="bm", density=0, contype=0, conaffinity=0
    )
    m_raw = s_raw.compile()

    s_uv = mujoco.MjSpec()
    s_uv.assets["b.obj"] = uv_box_obj
    s_uv.add_mesh(name="bm", file="b.obj")
    s_uv.worldbody.add_body(name="b").add_geom(
        type=mujoco.mjtGeom.mjGEOM_MESH, meshname="bm", density=0, contype=0, conaffinity=0
    )
    m_uv = s_uv.compile()
    assert np.allclose(m_raw.mesh_pos, m_uv.mesh_pos, atol=0.0)
    assert np.allclose(m_raw.mesh_quat, m_uv.mesh_quat, atol=0.0)
    assert m_uv.nmeshtexcoord > 0

    # Verify +Y tile (`col=2, row=0`) top-vs-bottom orientation in MuJoCo renderer:
    atlas = np.zeros((128, 192, 3), dtype=np.uint8)
    atlas[0:32, 128:192] = (255, 0, 0)   # top half of +Y tile = RED
    atlas[32:64, 128:192] = (0, 0, 255)  # bottom half of +Y tile = BLUE
    png_p = tmp_path / "atlas.png"
    save_rgb_png(atlas, png_p)

    s_ren = mujoco.MjSpec()
    s_ren.assets["b.obj"] = uv_box_obj
    s_ren.assets[str(png_p)] = png_p.read_bytes()
    s_ren.add_mesh(name="bm", file="b.obj")
    s_ren.add_texture(name="tx", type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(png_p))
    mt = s_ren.add_material(name="mt")
    mt.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "tx"
    s_ren.worldbody.add_body(name="b").add_geom(
        type=mujoco.mjtGeom.mjGEOM_MESH, meshname="bm", material="mt", density=0, contype=0, conaffinity=0
    )
    s_ren.visual.headlight.ambient = [1.0, 1.0, 1.0]
    s_ren.visual.headlight.diffuse = [0.0, 0.0, 0.0]
    m_ren = s_ren.compile()
    d_ren = mujoco.MjData(m_ren)
    mujoco.mj_forward(m_ren, d_ren)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.0, 0.0, 0.0]
    cam.distance = 0.9
    cam.azimuth = -90.0  # Camera at +Y looking along -Y at +Y face
    cam.elevation = 0.0
    with mujoco.Renderer(m_ren, height=128, width=128) as ren:
        ren.update_scene(d_ren, cam)
        px = ren.render()
    assert px[36, 64, 0] > 200 and px[36, 64, 2] < 40, f"Expected RED on top (+Z), got {px[36, 64]}"
    assert px[92, 64, 2] > 200 and px[92, 64, 0] < 40, f"Expected BLUE on bottom (-Z), got {px[92, 64]}"

    # 2. Elongated tool mesh (`elongated_tool_atlas`) + `compile_room_object_texture` + `dress_scene_spec`:
    rod = trimesh.creation.cylinder(radius=0.015, height=0.95)
    head = trimesh.creation.box(extents=(0.26, 0.06, 0.08))
    head.apply_translation([0.0, 0.0, -0.48])
    mop_tm = trimesh.util.concatenate([rod, head])
    mop_obj_path = tmp_path / "mop_vis.obj"
    mop_obj_path.write_text(trimesh.exchange.obj.export_obj(mop_tm, include_normals=False, include_texture=False))

    pkg_dir = tmp_path / "mop_pkg"
    compile_room_package(RoomSpec(room_id="r_mop", description="test"), pkg_dir, obj_visual_mesh=mop_obj_path)
    info = compile_room_object_texture(pkg_dir, mop_obj_path)
    assert info["uv_mode"] == "elongated_tool_atlas"
    assert (pkg_dir / "textures" / "object_baked.png").is_file()

    sc2 = mujoco.MjSpec()
    sc2.worldbody.add_geom(name="terrain", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[4, 4, 0.1], contype=0, conaffinity=0)
    sc2.assets["mop.obj"] = mop_obj_path.read_bytes()
    sc2.add_mesh(name="mop_visual_mesh", file="mop.obj")
    sc2.worldbody.add_body(name="mop").add_geom(
        name="mop/mop_visual",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="mop_visual_mesh",
        contype=0,
        conaffinity=0,
        density=0,
    )
    dress_scene_spec(sc2, pkg_dir, obj_name="mop")
    cm2 = sc2.compile()
    assert cm2.nmeshtexcoord > 0

    # 3. Native-UV arbitrary mesh (`uv_mode == "existing"`, e.g. Hunyuan3D `.obj` with `vt`) + video projection:
    import json

    import cv2

    native_uv_obj = (
        "v -0.15 0.00 -0.15\n"
        "v  0.15 0.00 -0.15\n"
        "v  0.15 0.00  0.15\n"
        "v -0.15 0.00  0.15\n"
        "v  0.00 0.20  0.00\n"
        "vt 0.10 0.10\n"
        "vt 0.90 0.10\n"
        "vt 0.90 0.90\n"
        "vt 0.10 0.90\n"
        "vt 0.50 0.50\n"
        "f 1/1 2/2 3/3\n"
        "f 1/1 3/3 4/4\n"
        "f 1/1 5/5 2/2\n"
        "f 2/2 5/5 3/3\n"
        "f 3/3 5/5 4/4\n"
        "f 4/4 5/5 1/1\n"
    )
    kettle_obj_path = tmp_path / "kettle_native_uv.obj"
    kettle_obj_path.write_text(native_uv_obj)

    # Synthetic video looking along +Y at object placed at `(0, 1.0, 0)` painted bright orange `(RGB = 240, 120, 30)`:
    vid_path = tmp_path / "kettle.mp4"
    vw = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 160))
    frame_bgr = np.full((160, 160, 3), (30, 120, 240), dtype=np.uint8)
    for _ in range(3):
        vw.write(frame_bgr)
    vw.release()

    ep_dir = tmp_path / "ep_kettle"
    (ep_dir / "input").mkdir(parents=True)
    np.savez_compressed(
        ep_dir / "input" / "object.npz",
        qpos=np.tile([[0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0]], (3, 1)).astype(np.float32),
    )
    (ep_dir / "task.json").write_text(
        json.dumps({"fps": 30.0, "inputs": {"source_video": str(vid_path)}})
    )
    ctx_k = tmp_path / "ctx_kettle"
    ctx_k.mkdir()
    c2w = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=np.float64)
    (ctx_k / "scene_constraints.json").write_text(
        json.dumps(
            {
                "episodes": {
                    "ep_kettle": {
                        "task_json": str(ep_dir / "task.json"),
                        "camera": {
                            "K_pixel": [[120.0, 0.0, 80.0], [0.0, 120.0, 80.0], [0.0, 0.0, 1.0]],
                            "c2w_source": c2w.tolist(),
                            "meters_per_source_unit": 1.0,
                            "rotation_src_to_metric": np.eye(3).tolist(),
                            "translation_src_to_metric": [0.0, 0.0, 0.0],
                            "cam_pos_metric": [0.0, 0.0, 0.0],
                        },
                    }
                }
            }
        )
    )
    pkg_k = tmp_path / "kettle_pkg"
    compile_room_package(RoomSpec(room_id="r_kettle", description="native uv"), pkg_k, ctx_k, obj_visual_mesh=kettle_obj_path)
    info_k = compile_room_object_texture(pkg_k, kettle_obj_path, context_dir=ctx_k)
    assert info_k["uv_mode"] == "existing"
    assert info_k["material_kind"] == "video_baked_native_uv"
    from PIL import Image

    baked_arr = np.asarray(Image.open(pkg_k / "textures" / "object_baked.png").convert("RGB"))
    # Center of native UV island `(0.5, 0.5)` must capture the orange video color (`R > 180`, `B < 80`):
    c_rgb = baked_arr[baked_arr.shape[0] // 2, baked_arr.shape[1] // 2]
    assert int(c_rgb[0]) > 180 and int(c_rgb[2]) < 80, f"Expected orange video color on native UV, got {c_rgb}"


def test_cylinders_frustums_and_homography_clip_gate(tmp_path: Path) -> None:
    import numpy as np

    from .scene_agent import CylinderSpec, FrustumSpec

    spec = RoomSpec(
        room_id="props_room",
        description="Test 3D cylinders, elliptical broom frustums, hollow wastebaskets, and homography clip gate",
        materials=(
            MaterialSpec(name="steel", kind="solid_pbr", rgba=(0.75, 0.77, 0.79, 1.0), specular=0.35),
            MaterialSpec(name="bristle", kind="solid_pbr", rgba=(0.34, 0.14, 0.12, 1.0), specular=0.05),
            MaterialSpec(name="rose_bin", kind="solid_pbr", rgba=(0.72, 0.56, 0.58, 1.0), specular=0.08),
        ),
        entities=(
            EntitySpec(
                name="wall",
                panels=(
                    PlanarPanelSpec(
                        name="main_wall",
                        inward_face_center=(0.0, -1.0, 1.0),
                        room_normal=(0.0, 1.0, 0.0),
                        width=2.0,
                        height=2.0,
                    ),
                ),
                cylinders=(
                    CylinderSpec(
                        name="broom_shaft",
                        shape="capsule",
                        from_point=(0.5, -0.90, 0.18),
                        to_point=(0.52, -0.95, 0.92),
                        radius=0.011,
                        material="steel",
                    ),
                    CylinderSpec(
                        name="dial_knob",
                        shape="cylinder",
                        center=(-0.6, -0.8, 0.85),
                        size=(0.016, 0.010),
                        material="steel",
                    ),
                ),
                frustums=(
                    FrustumSpec(
                        name="broom_skirt",
                        bottom_center=(0.5, -0.89, 0.0),
                        top_center=(0.5, -0.90, 0.16),
                        bottom_radius=0.14,
                        bottom_radius_v=0.025,
                        top_radius=0.09,
                        top_radius_v=0.018,
                        tangent_u=(1.0, 0.0, 0.0),
                        hollow=False,
                        material="bristle",
                    ),
                    FrustumSpec(
                        name="wastebasket",
                        bottom_center=(0.8, -0.75, 0.0),
                        top_center=(0.8, -0.75, 0.28),
                        bottom_radius=0.10,
                        top_radius=0.13,
                        hollow=True,
                        wall_thickness=0.008,
                        segments=32,
                        material="rose_bin",
                    ),
                ),
            ),
        ),
    )
    spec_p = tmp_path / "props_spec.json"
    save_room_spec(spec, spec_p)
    reloaded = load_room_spec(spec_p)
    assert len(reloaded.entities[0].cylinders) == 2
    assert len(reloaded.entities[0].frustums) == 2

    pkg_dir = tmp_path / "props_pkg"
    compile_room_package(reloaded, pkg_dir)
    env_cfg = EnvironmentSpec(name="wall", kind="xml", xml=pkg_dir / "wall.xml", position=(0.0, 0.0, 0.0))
    mj_s = mujoco.MjSpec()
    mj_s.worldbody.add_geom(name="terrain", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[4, 4, 0.1], contype=0, conaffinity=0)
    mj_s.attach(h2r_env_spec(env_cfg), prefix="wall/", frame=mj_s.worldbody.add_frame())
    dress_scene_spec(mj_s, pkg_dir)
    m = mj_s.compile()
    assert m.ngeom >= 6

    # Verify out-of-frustum homography panel rejects edge-smearing cleanly:
    img_bgr = np.zeros((200, 200, 3), dtype=np.uint8)
    img_bgr[:, :20] = (0, 255, 255)  # bright yellow edge strip
    c2w = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=np.float64)
    cam_meta = {
        "K_pixel": [[100.0, 0.0, 100.0], [0.0, 100.0, 100.0], [0.0, 0.0, 1.0]],
        "c2w_source": c2w.tolist(),
        "meters_per_source_unit": 1.0,
        "rotation_src_to_metric": np.eye(3).tolist(),
        "translation_src_to_metric": [0.0, 0.0, 0.0],
    }
    # Quad 80% outside left border (`x = -2.5` at `y = 2.0`): must fall back to clean `fallback_rgb` (~220):
    tex = unwarp_planar_quad_texture(
        img_bgr,
        cam_meta,
        quad_center=np.array([-2.5, 2.0, 0.0]),
        quad_u_vec=np.array([0.8, 0.0, 0.0]),
        quad_v_vec=np.array([0.0, 0.0, 0.8]),
        fallback_rgb=(0.86, 0.86, 0.86),
        out_size=64,
    )
    assert abs(float(tex.mean()) - 219.0) < 15.0
