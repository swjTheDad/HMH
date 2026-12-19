"""Prepare reviewed human-object demonstrations in their shared metric room frame.

Compose each delivery's source-to-room registration with one calibrated
room-to-metric transform for every task that uses the same physical room.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("MUJOCO_GL", "egl")

import coacd
import cv2
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

WORKSPACE = Path(os.environ.get("A3_E2E_REPO_ROOT", str(Path(__file__).resolve().parents[1])))
sys.path.insert(0, str(WORKSPACE))
sys.path.insert(0, str(WORKSPACE / "pipeline"))

from e2e_paths import A3_DERIVED_DIR as A3_ASSETS  # noqa: E402
from e2e_paths import HARNESS_ROOT as HARNESS  # noqa: E402
from e2e_paths import object_mass_kg, resolve_prior

OUT_ROOT = Path(os.environ.get("A3_E2E_WORK_ROOT", str(WORKSPACE / "work"))) / "tasks_shared"
VIEW_FROM = np.radians(-45.0)

SHARED_SCENES: dict[str, Path] = {}
FAMILY_DEFAULTS: dict[str, dict] = {}
EPISODES: dict[str, dict] = {}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def sha256_file(path: Path) -> str:
    return hashlib.file_digest(path.open("rb"), "sha256").hexdigest()


def latest_delivery(deliveries_dir_or_file: Path, *, allow_unaccepted: bool = False) -> Path:
    p = Path(deliveries_dir_or_file)
    if p.is_file() and p.suffix == ".json":
        if p.name != "delivery.json" and not allow_unaccepted:
            try:
                doc = json.loads(p.read_text())
            except Exception:
                doc = {}
            if doc.get("visual_acceptance") is False:
                raise ValueError(
                    f"Refusing unaccepted render manifest {p} (visual_acceptance=false); "
                    f"complete delivery or pass allow_unaccepted=True explicitly"
                )
        return p
    candidates = sorted(glob.glob(str(p / "*/delivery.json")))
    if not candidates:
        raise FileNotFoundError(f"No delivery.json found under {p}")
    return Path(candidates[-1])


def load_cluster_handoff(handoff_path: Path, *, replace_defaults: bool = True) -> list[str]:
    """Register a generic `cluster_handoff.json` (`obj-human-to-robot-cluster/v1`) into runtime tables."""
    doc = read_json(handoff_path)
    if doc.get("schema") != "obj-human-to-robot-cluster/v1":
        raise ValueError(f"Unsupported cluster handoff schema in {handoff_path}: {doc.get('schema')}")
    if replace_defaults:
        EPISODES.clear()
    tg = str(doc["task_group"])
    SHARED_SCENES[tg] = Path(doc["shared_scene"]).resolve()
    prior = resolve_prior(str(doc["family"]))
    FAMILY_DEFAULTS[tg] = {
        "family": str(doc["family"]),
        "object_name": str(doc.get("object_name") or doc["family"]),
        "mass_kg": object_mass_kg(prior, doc.get("mass_kg")),
        "mass_basis": "Asset physics prior or supplied measurement",
        "coacd_threshold": float(doc.get("coacd_threshold", 0.05)),
        **({"upstream_kinematics": doc["kinematics"]} if isinstance(doc.get("kinematics"), dict) else {}),
    }
    loaded_eps: list[str] = []
    for ep_id, ep_cfg in sorted((doc.get("episodes") or {}).items()):
        d_target = Path(ep_cfg["delivery_json"]) if ep_cfg.get("delivery_json") else Path(ep_cfg["deliveries_dir"])
        EPISODES[ep_id] = {
            "task_group": str(ep_cfg.get("task_group", tg)),
            "deliveries_dir": d_target,
            "intent": str(ep_cfg.get("intent") or f"{doc['family']} object manipulation ({ep_id})."),
        }
        loaded_eps.append(ep_id)
    return loaded_eps


def load_packaged_sources(root: Path) -> None:
    """Recover the original reviewed deliveries and room calibration from package provenance."""
    manifest = read_json(root / "manifest.json") if (root / "manifest.json").is_file() else {}
    for task in sorted(root.glob("*/task.json")):
        ep = task.parent.name
        info = read_json(task.parent / "input_provenance.json")
        doc = read_json(task)
        group = str(info["task_group"])
        family = str(manifest.get(ep, {}).get("family") or info["family"])
        frame = Path(info["shared_room_frame"])
        room = Path(read_json(frame)["shared_scene_path"])
        if group in SHARED_SCENES and SHARED_SCENES[group] != room:
            raise ValueError(f"Conflicting static scenes for task group {group}")
        SHARED_SCENES[group] = room
        FAMILY_DEFAULTS[group] = {"family": family, "object_name": doc["object"]["name"],
                                 "mass_kg": object_mass_kg(resolve_prior(family), doc["object"].get("mass_kg")),
                                 "mass_basis": "Asset physics prior or supplied measurement", "coacd_threshold": .05,
                                 "calibration": frame}
        room_package = task.parent / "room_package.json"
        EPISODES[ep] = {"task_group": group, "deliveries_dir": Path(info["upstream_manifest"]),
                        "reviewed_room": read_json(room_package)["room_dir"] if room_package.is_file() else None,
                        "intent": str(doc.get("intent") or "Object manipulation")}
    if not EPISODES:
        raise ValueError(f"No reviewed package provenance in {root}; supply a source task directory or cluster handoff")


def _find_floor_object(scene: dict) -> dict:
    """Locate the primary floor box in a shared_environment scene.json.

    Preserves exact ``name == "floor"`` priority for backward compatibility,
    and generalizes to level floor/support slabs such as ``corridor_floor``.
    """
    objects = list(scene.get("objects") or [])
    for obj in objects:
        if obj.get("name") == "floor":
            return obj

    up = np.asarray(scene["coordinates"]["up_axis"], float)
    up /= np.linalg.norm(up)
    cos_tol = float(np.cos(np.radians(5.0)))

    def _level_offset(obj: dict) -> float | None:
        geom = obj.get("geometry") or {}
        if "half_size" not in geom or "quaternion_wxyz" not in obj or "position" not in obj:
            return None
        rot = Rotation.from_quat(obj["quaternion_wxyz"], scalar_first=True).as_matrix()
        half = np.asarray(geom["half_size"], float)
        k = int(np.argmin(half))
        normal = rot[:, k] * np.sign(rot[:, k] @ up)
        if float(normal @ up) <= cos_tol:
            return None
        return float(normal @ (np.asarray(obj["position"], float) + normal * half[k]))

    named_candidates: list[tuple[float, dict]] = []
    support_candidates: list[tuple[float, dict]] = []
    for obj in objects:
        off = _level_offset(obj)
        if off is None:
            continue
        lname = str(obj.get("name") or "").lower()
        if "floor" in lname or "ground" in lname:
            named_candidates.append((off, obj))
        elif str(obj.get("role") or "").lower() == "support":
            support_candidates.append((off, obj))

    if named_candidates:
        return min(named_candidates, key=lambda pair: pair[0])[1]
    if support_candidates:
        return min(support_candidates, key=lambda pair: pair[0])[1]
    raise ValueError(
        f"No level floor object found in scene objects {[o.get('name') for o in objects]}"
    )


def floor_plane(scene: dict) -> tuple[np.ndarray, float]:
    up = np.asarray(scene["coordinates"]["up_axis"], float)
    up /= np.linalg.norm(up)
    floor = _find_floor_object(scene)
    rot = Rotation.from_quat(floor["quaternion_wxyz"], scalar_first=True).as_matrix()
    half = np.asarray(floor["geometry"]["half_size"], float)
    k = int(np.argmin(half))
    normal = rot[:, k] * np.sign(rot[:, k] @ up)
    if normal @ up <= np.cos(np.radians(5.0)):
        raise ValueError("Scene floor box is not level with scene up_axis")
    offset = float(normal @ (np.asarray(floor["position"], float) + normal * half[k]))
    return normal, offset


def compute_room_transform(
    s_room: float, scene: dict, ref_root_task: np.ndarray, ref_eye_task: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    normal, offset = floor_plane(scene)
    ref = np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = ref - (ref @ normal) * normal
    x /= np.linalg.norm(x)
    rotation = np.stack([x, np.cross(normal, x), normal])
    d = rotation @ (ref_eye_task - ref_root_task)
    rotation = Rotation.from_euler("z", VIEW_FROM - np.arctan2(d[1], d[0])).as_matrix() @ rotation
    translation = -s_room * (rotation @ ref_root_task)
    translation[2] = -s_room * offset
    return rotation, translation


def transform_world_points(
    points: np.ndarray, scale: float, rotation: np.ndarray, translation: np.ndarray
) -> np.ndarray:
    return scale * (points @ rotation.T) + translation


def build_environment_objects(
    scene: dict, assets_dir: Path, scale: float, rotation: np.ndarray, translation: np.ndarray
) -> list[dict]:
    floor_name = _find_floor_object(scene)["name"]
    objects = []
    for source in scene["objects"]:
        if source["name"] == floor_name:
            continue
        name = source["name"]
        g = source["geometry"]
        orient = rotation @ Rotation.from_quat(source["quaternion_wxyz"], scalar_first=True).as_matrix()
        pos = scale * (rotation @ np.asarray(source["position"], float)) + translation
        quat = Rotation.from_matrix(orient).as_quat(scalar_first=True)
        friction = source.get("friction", [0.8, 0.015, 0.001])
        if source["kind"] == "box":
            boxes = [("box", np.zeros(3), g["half_size"])]
        elif source["kind"] == "table":
            x, y, z = g["half_size"]
            h = (g["top_z"] - 2 * z) / 2
            boxes = [("top", [0, 0, g["top_z"] - z], [x, y, z])]
            for i, (sx, sy) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1))):
                boxes.append(
                    (
                        f"leg_{i}",
                        [sx * (x - g["leg_edge_inset"]), sy * (y - g["leg_edge_inset"]), h],
                        [g["leg_half_width"], g["leg_half_width"], h],
                    )
                )
        else:
            raise ValueError(f"Unsupported scene object kind: {source['kind']}")
        root = ET.Element("mujoco", model=name)
        body = ET.SubElement(ET.SubElement(root, "worldbody"), "body", name=name)
        for label, center, half in boxes:
            attrs = {
                "name": f"{name}_{label}",
                "type": "box",
                "pos": scale * (orient @ np.asarray(center, float)),
                "quat": quat,
                "size": scale * np.asarray(half, float),
                "rgba": [0.85, 0.83, 0.80, 1.0],
                "friction": friction,
                "contype": "1",
                "conaffinity": "3",
                "group": "2",
            }
            ET.SubElement(
                body,
                "geom",
                **{k: v if isinstance(v, str) else " ".join(map(str, v)) for k, v in attrs.items()},
            )
        xml_path = assets_dir / f"{name}.xml"
        ET.indent(root)
        ET.ElementTree(root).write(xml_path, encoding="unicode")
        objects.append(
            {
                "name": name,
                "kind": "xml",
                "xml": str(xml_path),
                "position": pos.tolist(),
                "friction": friction,
                "protect_robot_body": True,
            }
        )
    return objects


def make_video_sheet(video_path: Path, out_jpg: Path, cols: int = 4, rows: int = 4, tile_w: int = 480) -> None:
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = min(cols * rows, max(total, 1))
    indices = np.linspace(0, max(total - 1, 0), n, dtype=int)
    tiles = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok:
            continue
        h, w = frame.shape[:2]
        new_h = int(round(h * (tile_w / w)))
        tile = cv2.resize(frame, (tile_w, new_h), interpolation=cv2.INTER_AREA)
        cv2.rectangle(tile, (0, 0), (220, 28), (0, 0, 0), -1)
        cv2.putText(
            tile,
            f"f={idx:03d} ({idx/fps:.2f}s)",
            (8, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        tiles.append(tile)
    cap.release()
    if not tiles:
        return
    while len(tiles) < cols * rows:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[r * cols : (r + 1) * cols]) for r in range(rows)])
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_jpg), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 90])


def box_signed_dist(pts_w: np.ndarray, box_pos: np.ndarray, box_rot: np.ndarray, box_half: np.ndarray) -> np.ndarray:
    rel = (pts_w - box_pos) @ box_rot
    q = np.abs(rel) - box_half
    outside = np.linalg.norm(np.maximum(q, 0.0), axis=-1)
    inside = np.minimum(np.max(q, axis=-1), 0.0)
    return outside + inside


def ensure_shared_family_assets(task_group: str, *, frozen_lock: dict | None = None) -> dict:
    shared_dir = OUT_ROOT / f"{task_group}_shared_assets"
    room_json = shared_dir / "room_frame.json"
    if frozen_lock is not None:
        met = frozen_lock["metric"]
        src_dir = Path(met["shared_dir"]).resolve()
        info = read_json(Path(met["room_frame_json"]).resolve())
        vis_p = Path(met["object_visual_obj"]).resolve()
        if sha256_file(vis_p) != met["visual_sha256"] or sha256_file(vis_p) != info["visual_sha256"]:
            raise ValueError(f"Frozen metric object_visual.obj digest mismatch in {src_dir}")
        if met.get("render_visual_obj") and met.get("render_visual_sha256"):
            rvis_p = Path(met["render_visual_obj"]).resolve()
            if not rvis_p.is_file() or sha256_file(rvis_p) != met["render_visual_sha256"]:
                raise ValueError(f"Frozen metric render visual mesh digest mismatch: {rvis_p}")
        for pname, expected_h in (met.get("collision_part_sha256") or {}).items():
            hp = src_dir / "collision" / pname
            if not hp.is_file() or sha256_file(hp) != expected_h:
                raise ValueError(f"Frozen CoACD hull digest mismatch for {pname} in {src_dir}")
        if not room_json.is_file() or sha256_file(room_json) != met["room_frame_sha256"]:
            shutil.copytree(src_dir, shared_dir, dirs_exist_ok=True)
            env_p = shared_dir / "environment.json"
            if env_p.is_file():
                env_entries = read_json(env_p)
                for item in env_entries:
                    if item.get("xml"):
                        cand = shared_dir / Path(item["xml"]).name
                        if cand.is_file():
                            item["xml"] = str(cand.resolve())
                write_json(env_p, env_entries)
        return info

    if room_json.is_file():
        return read_json(room_json)

    calibration = FAMILY_DEFAULTS[task_group].get("calibration")
    if calibration is not None:
        info = read_json(calibration)
        if (Path(info["shared_scene_path"]).resolve() != SHARED_SCENES[task_group].resolve()
                or sha256_file(calibration.parent / "object_visual.obj") != info["visual_sha256"]):
            raise ValueError(f"Room or object differs from the reviewed calibration in {calibration}")
        shutil.copytree(calibration.parent, shared_dir, dirs_exist_ok=True)
        return info

    shared_dir.mkdir(parents=True, exist_ok=True)
    collision_dir = shared_dir / "collision"
    collision_dir.mkdir(parents=True, exist_ok=True)

    scene_path = SHARED_SCENES[task_group]
    scene = read_json(scene_path)
    fdef = FAMILY_DEFAULTS[task_group]

    hs_list, os_list, roots_task, eyes_task = [], [], [], []
    raw_ep_poses: dict[str, tuple[np.ndarray, float, np.ndarray, np.ndarray]] = {}
    ref_mesh_path = None
    used_eps = []
    for ep, spec in EPISODES.items():
        if spec["task_group"] != task_group:
            continue
        try:
            dpath = latest_delivery(spec["deliveries_dir"])
        except FileNotFoundError:
            continue
        d = read_json(dpath)
        reg = read_json(Path(d["registration"]["path"]))
        h = np.load(d["exports"]["human"]["path"], allow_pickle=False)
        o = np.load(d["exports"]["object"]["path"], allow_pickle=False)
        s_reg = float(reg["source_to_task_scale"])
        T_reg = np.asarray(reg["source_to_task_rigid"], float)
        R_reg, t_reg = T_reg[:3, :3], T_reg[:3, 3]
        hs_list.append(float(h["global_scale"]) * s_reg)
        os_list.append(float(o["scale"]) * s_reg)
        roots_task.append(s_reg * (R_reg @ h["joints_world"][0, 0]) + t_reg)
        eyes_task.append(s_reg * (R_reg @ h["camera_to_world"][0, :3, 3]) + t_reg)
        raw_ep_poses[ep] = (np.asarray(o["poses_world"], dtype=float), s_reg, R_reg, t_reg)
        if ref_mesh_path is None:
            ref_mesh_path = Path(d["mesh"]["path"])
        used_eps.append(ep)

    if not hs_list or ref_mesh_path is None:
        raise RuntimeError(f"No delivered episodes found for {task_group}")
    if np.ptp(os_list) > 1e-4:
        raise ValueError(f"Inconsistent shared object scale across {task_group}: {os_list}")

    s_room = 1.0 / float(np.median(hs_list))
    R_room, t_room = compute_room_transform(
        s_room, scene, np.mean(roots_task, axis=0), np.mean(eyes_task, axis=0)
    )
    mesh_metric_scale = float(np.median(os_list)) * s_room

    mesh = trimesh.load(ref_mesh_path, force="mesh", process=False)
    mesh.apply_scale(mesh_metric_scale)
    vis_path = shared_dir / "object_visual.obj"
    mesh.export(vis_path)

    coacd.set_log_level("warn")
    coacd_cfg = {
        "threshold": fdef["coacd_threshold"],
        "real_metric": True,
        "resolution": 3000,
        "mcts_iterations": 120,
        "max_ch_vertex": 64,
        "decimate": True,
        "seed": 42,
    }
    coacd_mesh = coacd.Mesh(np.asarray(mesh.vertices), np.asarray(mesh.faces))
    parts = coacd.run_coacd(coacd_mesh, **coacd_cfg)

    def _to_convex_parts(raw_parts: list) -> list[trimesh.Trimesh]:
        out_parts = []
        for v, f in raw_parts:
            part = trimesh.Trimesh(v, f, process=False)
            if not (part.is_watertight and part.is_convex):
                part = part.convex_hull
            out_parts.append(part)
        return out_parts

    hull_parts = _to_convex_parts(parts)
    from human2robot.hands.collision_proxy import single_hull_erases_concavity

    bulk_hollow = mesh.is_watertight and any(
        len(pts := trimesh.sample.volume_mesh(p, 256)) > 0 and float((~mesh.contains(pts)).mean()) > 0.35
        for p in hull_parts
        if p.volume > 1e-9
    )
    local_concave, _ = single_hull_erases_concavity(mesh, hull_parts)
    if bulk_hollow:
        coacd_cfg = {
            **coacd_cfg,
            "threshold": min(float(coacd_cfg["threshold"]), 0.008),
            "resolution": max(int(coacd_cfg["resolution"]), 15000),
        }
        hull_parts = _to_convex_parts(coacd.run_coacd(coacd_mesh, **coacd_cfg))
    elif local_concave:
        coacd_cfg = {
            **coacd_cfg,
            "threshold": min(float(coacd_cfg["threshold"]), 0.010),
            "resolution": max(int(coacd_cfg["resolution"]), 5000),
        }
        hull_parts = _to_convex_parts(coacd.run_coacd(coacd_mesh, **coacd_cfg))

    part_names = []
    for i, part in enumerate(hull_parts):
        pname = f"part_{i:03d}.obj"
        part.export(collision_dir / pname)
        part_names.append(pname)
    write_json(
        collision_dir / "decomposition.json",
        {
            "settings": coacd_cfg,
            "part_count": len(part_names),
            "source_sha256": sha256_file(vis_path),
        },
    )

    env_shared = build_environment_objects(scene, shared_dir, s_room, R_room, t_room)
    write_json(shared_dir / "environment.json", env_shared)

    # General 1-DOF articulation: prefer Stage 0a upstream discovered kinematics (`object-kinematics/v1`),
    # falling back to `visual_physics_priors.json["articulation"]` for legacy handoffs.
    prior = resolve_prior(fdef["family"])
    art_prior = prior.get("articulation") if isinstance(prior.get("articulation"), dict) else {}
    upstream_kin = fdef.get("upstream_kinematics") if isinstance(fdef.get("upstream_kinematics"), dict) else None
    upstream_dof = (
        str(upstream_kin.get("dof_type") or "free").strip().lower()
        if (upstream_kin and str(upstream_kin.get("enforcement") or "hard") == "hard")
        else None
    )
    eff_joint_type = upstream_dof if upstream_dof in ("hinge", "slide") else (
        str(art_prior.get("joint_type") or "").strip().lower() if art_prior else None
    )
    articulation_meta = None
    if eff_joint_type in ("hinge", "slide"):
        from human2robot.scene.articulated_object import (
            fit_cluster_hinge_joint,
            hinge_fk_pose,
            hinge_ik_angle,
            kinematics_from_stage0a_handoff,
            slide_fk_pose,
            slide_ik_pos,
            write_hinged_object_xml,
            write_slid_object_xml,
        )

        poses_metric_by_ep: dict[str, np.ndarray] = {}
        for ep_id, (poses_src_e, s_reg_e, R_reg_e, t_reg_e) in raw_ep_poses.items():
            sc_e = s_room * s_reg_e
            rot_e = R_room @ R_reg_e
            tr_e = s_room * (R_room @ t_reg_e) + t_room
            R_m = rot_e @ poses_src_e[:, :3, :3]
            p_m = transform_world_points(poses_src_e[:, :3, 3], sc_e, rot_e, tr_e)
            q_m = Rotation.from_matrix(R_m).as_quat(scalar_first=True)
            poses_metric_by_ep[ep_id] = np.column_stack((p_m, q_m))
        obj_name_shared = fdef["object_name"]
        joint_name = f"{obj_name_shared}_{eff_joint_type}"
        kin_from_up = (
            kinematics_from_stage0a_handoff(
                upstream_kin,
                s_room=s_room,
                R_room=R_room,
                t_room=t_room,
                body_name=obj_name_shared,
                joint_name=joint_name,
                damping=float(art_prior.get("damping", 0.80 if eff_joint_type == "hinge" else 2.0)),
                frictionloss=float(art_prior.get("frictionloss", 0.35 if eff_joint_type == "hinge" else 0.50)),
                armature=float(art_prior.get("armature", 0.02)),
            )
            if upstream_dof in ("hinge", "slide")
            else None
        )
        verts_m = np.asarray(mesh.vertices, dtype=float)
        if kin_from_up is not None:
            kin = kin_from_up
            # Verify cluster vertex RMS against the exact Stage 0a locked 1-DoF manifold
            lo_v, hi_v = verts_m.min(axis=0), verts_m.max(axis=0)
            corners = np.array([[x, y, z] for x in (lo_v[0], hi_v[0]) for y in (lo_v[1], hi_v[1]) for z in (lo_v[2], hi_v[2])])
            ep_rms_list = []
            ep_max_list = []
            for ep_id, q_ep in sorted(poses_metric_by_ep.items()):
                if eff_joint_type == "hinge":
                    q_1d = hinge_ik_angle(kin, q_ep, sample_verts=verts_m)
                    q_proj = hinge_fk_pose(kin, q_1d)
                else:
                    q_1d = slide_ik_pos(kin, q_ep)
                    q_proj = slide_fk_pose(kin, q_1d)
                R_a = Rotation.from_quat(q_ep[:, [4, 5, 6, 3]]).as_matrix()
                R_b = Rotation.from_quat(q_proj[:, [4, 5, 6, 3]]).as_matrix()
                pa = np.einsum("tij,mj->tmi", R_a, corners) + q_ep[:, None, :3]
                pb = np.einsum("tij,mj->tmi", R_b, corners) + q_proj[:, None, :3]
                err_mm = np.linalg.norm(pa - pb, axis=-1) * 1000.0
                ep_rms_list.append(float(np.sqrt(np.mean(err_mm**2))))
                ep_max_list.append(float(np.max(err_mm)))
            fit_report = {
                "source": "stage0a_kinematics",
                "dof_type": eff_joint_type,
                "inlier_count": len(poses_metric_by_ep),
                "rejected_episodes": {},
                "cluster_vertex_rms_mm": float(np.median(ep_rms_list)) if ep_rms_list else 0.0,
                "cluster_vertex_max_mm": float(np.max(ep_max_list)) if ep_max_list else 0.0,
                "stage0a_source": upstream_kin.get("source"),
            }
        else:
            kin, _, fit_report = fit_cluster_hinge_joint(
                poses_metric_by_ep,
                verts_m,
                axis_mode=str(art_prior.get("axis", "vertical")),
                damping=float(art_prior.get("damping", 0.80)),
                frictionloss=float(art_prior.get("frictionloss", 0.35)),
                armature=float(art_prior.get("armature", 0.02)),
                range_margin_rad=float(art_prior.get("range_margin_rad", 0.35)),
                closed_margin_rad=float(art_prior.get("closed_margin_rad", 0.035)),
                body_name=obj_name_shared,
                joint_name=joint_name,
            )
        fit_path = shared_dir / "articulation_fit.json"
        write_json(fit_path, fit_report)
        xml_name = f"{obj_name_shared}_articulated.xml"
        shared_xml = shared_dir / xml_name
        writer_fn = write_hinged_object_xml if eff_joint_type == "hinge" else write_slid_object_xml
        writer_fn(
            shared_xml,
            name=obj_name_shared,
            body=obj_name_shared,
            visual_mesh=vis_path,
            collision_meshes=[collision_dir / pn for pn in part_names],
            mass_kg=float(fdef["mass_kg"]),
            friction=(
                float(prior.get("object_support_friction", 0.35)),
                float(prior.get("object_torsional_friction", 0.02)),
                float(prior.get("object_rolling_friction", 0.002)),
            ),
            kin=kin,
            part_mass_fractions=tuple(prior.get("part_mass_fractions") or ()),
            soft_parts=tuple(prior.get("soft_parts") or ()),
        )
        articulation_meta = {
            "joint_type": eff_joint_type,
            "xml_name": xml_name,
            "joint_name": joint_name,
            "kinematics": kin.to_dict(),
            "fit_report": str(fit_path),
            "source": fit_report.get("source", "prior_cluster_fit"),
            "inlier_count": fit_report.get("inlier_count", len(poses_metric_by_ep)),
            "rejected_episodes": fit_report.get("rejected_episodes", {}),
            "cluster_vertex_rms_mm": fit_report["cluster_vertex_rms_mm"],
            "cluster_vertex_max_mm": fit_report["cluster_vertex_max_mm"],
        }

    info = {
        "task_group": task_group,
        "shared_scene_path": str(scene_path),
        "calibrated_from_episodes": used_eps,
        "s_room": s_room,
        "R_room": R_room.tolist(),
        "t_room": t_room.tolist(),
        "mesh_metric_scale": mesh_metric_scale,
        "object_extent_m": mesh.extents.tolist(),
        "collision_part_names": part_names,
        "visual_sha256": sha256_file(vis_path),
        **({"articulation": articulation_meta} if articulation_meta is not None else {}),
    }
    write_json(room_json, info)
    return info


def observed_interval(semantics: dict, contacts: dict, object_poses: np.ndarray, meters_per_unit: float):
    """Retain every observed body, hand interaction and change in the prescribed object pose."""
    count = len(object_poses)
    foot = np.column_stack([np.asarray(semantics[f"{side}_feet"]).astype(str) for side in ("left", "right")])
    body = np.asarray(semantics.get("human_valid", np.ones(count)), dtype=bool).reshape(count)
    observed = body & np.any(foot != "unknown", axis=1)
    held = np.logical_or.reduce([np.any(contacts[f"{s}_weights"] > 0, axis=1) for s in ("left", "right")])
    change_p = np.linalg.norm(np.diff(object_poses[:, :3, 3], axis=0), axis=1) * meters_per_unit
    orientation = Rotation.from_matrix(object_poses[:, :3, :3])
    change_r = (orientation[1:] * orientation[:-1].inv()).magnitude() if count > 1 else np.empty(0)
    moved = (change_p > 5e-4) | (change_r > 5e-4)
    keep = np.flatnonzero(observed | held | np.r_[False, moved] | np.r_[moved, False])
    if not keep.size:
        raise ValueError("No observed person, contact or moving object in source delivery")
    return int(keep[0]), int(keep[-1]) + 1


def prepare_episode(
    ep: str,
    run_prepare_evidence: bool = True,
    *,
    frozen_lock: dict | None = None,
    skip_existing: bool = False,
) -> dict:
    from human2robot.data.contracts import load_task
    from human2robot.hands.prepare import prepare_problem
    from human2robot.retarget.gait.reference import build_reference, intervals, smooth
    from human2robot.retarget.omni.interaction import HumanKeypointMap
    from tasks.shared_trajectory.contact_evidence import grounded_evidence

    out_dir = OUT_ROOT / ep
    if skip_existing and (out_dir / "task.json").is_file() and (out_dir / "input_provenance.json").is_file():
        return read_json(out_dir / "input_provenance.json")

    spec = EPISODES[ep]
    task_group = spec["task_group"]
    fdef = FAMILY_DEFAULTS[task_group]
    room_info = ensure_shared_family_assets(task_group, frozen_lock=frozen_lock)
    shared_dir = OUT_ROOT / f"{task_group}_shared_assets"
    shared_scene = read_json(
        Path(frozen_lock["upstream"]["scene_json"]).resolve() if frozen_lock else SHARED_SCENES[task_group]
    )

    s_room = float(room_info["s_room"])
    R_room = np.asarray(room_info["R_room"], dtype=float)
    t_room = np.asarray(room_info["t_room"], dtype=float)
    shared_mesh_scale = float(room_info["mesh_metric_scale"])

    manifest_path = latest_delivery(spec["deliveries_dir"])
    delivery = read_json(manifest_path)
    if frozen_lock is not None:
        expected_mesh_sha = frozen_lock["upstream"].get("canonical_mesh_sha256")
        deliv_mesh = Path((delivery.get("mesh") or {}).get("path", "")).resolve()
        if not deliv_mesh.is_file():
            raise FileNotFoundError(f"{ep}: missing delivery mesh {deliv_mesh}")
        if expected_mesh_sha and sha256_file(deliv_mesh) != expected_mesh_sha:
            raise ValueError(
                f"{ep}: delivery canonical mesh sha256 {sha256_file(deliv_mesh)[:12]} != "
                f"frozen {expected_mesh_sha[:12]}"
            )
    reg = read_json(Path(delivery["registration"]["path"]))
    s_reg = float(reg["source_to_task_scale"])
    T_reg = np.asarray(reg["source_to_task_rigid"], dtype=float)
    R_reg, t_reg = T_reg[:3, :3], T_reg[:3, 3]

    # Exact similarity transform from episode source world -> unified shared metric room
    scale = s_room * s_reg
    rotation = R_room @ R_reg
    translation = s_room * (R_room @ t_reg) + t_room

    human = dict(np.load(delivery["exports"]["human"]["path"], allow_pickle=False))
    obj = dict(np.load(delivery["exports"]["object"]["path"], allow_pickle=False))
    hands_src = dict(np.load(delivery["exports"]["human_hands"]["path"], allow_pickle=False))
    contacts_src = dict(np.load(delivery["exports"]["contact_targets"]["path"], allow_pickle=False))
    cs_src = dict(np.load(delivery["exports"]["contact_semantics"]["path"], allow_pickle=False))

    ep_mesh_scale = float(obj["scale"]) * scale
    if abs(ep_mesh_scale - shared_mesh_scale) > 1e-4:
        raise ValueError(f"{ep}: mesh_scale {ep_mesh_scale} != shared {shared_mesh_scale}")

    fps = float(human["fps"])
    full_count = len(human["frame_ids"])
    cams_full = np.asarray(human["camera_to_world"], dtype=float)
    joints_w_full = transform_world_points(human["joints_world"], scale, rotation, translation)

    n_j = min(int(joints_w_full.shape[1]), 55)
    trim_start, trim_end = observed_interval(cs_src, contacts_src, obj["poses_world"], scale)
    # Strip off-screen sentinel boundary frames ONLY where human_valid=False, unheld,
    # object is stationary across the transition, and pelvis teleports (>0.5m/frame or absurd height).
    body_valid = np.asarray(cs_src.get("human_valid", np.ones(full_count)), dtype=bool).reshape(full_count)
    held_any = np.logical_or.reduce([np.any(contacts_src[f"{s}_weights"] > 0, axis=1) for s in ("left", "right")])
    pelv_full = joints_w_full[:, 0, :]
    obj_poses_full = np.asarray(obj["poses_world"], dtype=np.float64)

    def _obj_step_stationary(i0: int, i1: int) -> bool:
        t0, t1 = obj_poses_full[i0, :3, 3], obj_poses_full[i1, :3, 3]
        if float(np.linalg.norm((t1 - t0) * scale)) > 0.0005:
            return False
        r_rel = obj_poses_full[i0, :3, :3].T @ obj_poses_full[i1, :3, :3]
        ang = float(np.arccos(np.clip(0.5 * (float(np.trace(r_rel)) - 1.0), -1.0, 1.0)))
        return ang <= 0.005

    while trim_end - trim_start > 2:
        f_last = trim_end - 1
        if (not body_valid[f_last]) and (not held_any[f_last]) and _obj_step_stationary(f_last - 1, f_last) and (
            float(np.linalg.norm(pelv_full[f_last] - pelv_full[f_last - 1])) > 0.50
            or float(pelv_full[f_last, 2]) > 2.50
            or float(pelv_full[f_last, 2]) < -0.50
        ):
            trim_end -= 1
            continue
        break
    while trim_end - trim_start > 2:
        f_first = trim_start
        if (not body_valid[f_first]) and (not held_any[f_first]) and _obj_step_stationary(f_first, f_first + 1) and (
            float(np.linalg.norm(pelv_full[f_first + 1] - pelv_full[f_first])) > 0.50
            or float(pelv_full[f_first, 2]) > 2.50
            or float(pelv_full[f_first, 2]) < -0.50
        ):
            trim_start += 1
            continue
        break
    trim_reason = "Discarded only unobserved/off-screen sentinel boundary frames with stationary object and no hand contact."
    sl = slice(trim_start, trim_end)
    count = trim_end - trim_start

    # Missing stance in a human observation is retained as evidence for the robot gait solver.
    orig_kp = HumanKeypointMap().extract(joints_w_full[sl, :n_j])
    sm_kp = smooth(orig_kp, fps)
    gait_chk = grounded_evidence(build_reference(orig_kp, sm_kp, fps, sm_kp[:, [12, 13]]), fps)
    flight_ivs = [list(map(int, iv)) for iv in intervals(~gait_chk.contacts.any(1))]

    out_dir = OUT_ROOT / ep
    if out_dir.exists():
        shutil.rmtree(out_dir)
    assets_dir = out_dir / "assets"
    inputs_dir = out_dir / "input"
    raw_dir = out_dir / "upstream_v2"
    collision_dir = assets_dir / "collision"
    for d in (assets_dir, inputs_dir, raw_dir, collision_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Copy upstream visual/audit evidence
    res_mp4 = Path(delivery["videos"]["result"]["path"])
    shutil.copy2(res_mp4, raw_dir / "result.mp4")
    cmp_v2 = HARNESS / "verification_v2" / ep / "comparison_final.mp4"
    if cmp_v2.is_file():
        shutil.copy2(cmp_v2, raw_dir / "comparison_final.mp4")
        make_video_sheet(raw_dir / "comparison_final.mp4", raw_dir / "comparison_sheet.jpg", cols=4, rows=4)
    else:
        cmp_deliv = delivery.get("videos", {}).get("comparison", {}).get("path")
        if cmp_deliv and Path(cmp_deliv).is_file():
            shutil.copy2(cmp_deliv, raw_dir / "comparison_final.mp4")
            make_video_sheet(raw_dir / "comparison_final.mp4", raw_dir / "comparison_sheet.jpg", cols=4, rows=4)
        else:
            make_video_sheet(raw_dir / "result.mp4", raw_dir / "comparison_sheet.jpg", cols=4, rows=4)
    shutil.copy2(Path(delivery["exports"]["dynamics"]["path"]), raw_dir / "dynamics.json")
    shutil.copy2(Path(delivery["exports"]["contact_semantics"]["path"]), raw_dir / "contact_semantics.npz")

    # Slice and save metric trajectories (supporting either camera-space or world-space digital human meshes)
    frames = np.asarray(human["frame_ids"], dtype=np.int64)[sl]
    joints_w = joints_w_full[sl, :n_j]
    if "vertices_world" in human:
        verts_world_src = np.asarray(human["vertices_world"], dtype=float)[sl]
    else:
        verts_world_src = (
            np.einsum("tij,tnj->tni", cams_full[sl, :3, :3], human["vertices_camera"][sl])
            + cams_full[sl, None, :3, 3]
        )
    vertices_w = transform_world_points(verts_world_src, scale, rotation, translation)
    faces = np.asarray(human["faces"], dtype=np.int32)

    poses_src = np.asarray(obj["poses_world"], dtype=float)[sl]
    poses_m = np.repeat(np.eye(4)[None], count, axis=0)
    poses_m[:, :3, :3] = rotation @ poses_src[:, :3, :3]
    poses_m[:, :3, 3] = transform_world_points(poses_src[:, :3, 3], scale, rotation, translation)
    qpos_raw = np.column_stack(
        (poses_m[:, :3, 3], Rotation.from_matrix(poses_m[:, :3, :3]).as_quat(scalar_first=True))
    )
    qpos = qpos_raw
    art_info = room_info.get("articulation")
    ep_art_joint_names: list[str] = []
    ep_art_joint_pos: np.ndarray | None = None
    ep_kin = None
    if isinstance(art_info, dict) and art_info.get("joint_type") in ("hinge", "slide"):
        from human2robot.scene.articulated_object import (
            HingeKinematics,
            SlideKinematics,
            hinge_fk_pose,
            hinge_ik_angle,
            slide_fk_pose,
            slide_ik_pos,
        )

        if art_info["joint_type"] == "hinge":
            ep_kin = HingeKinematics.from_dict(art_info["kinematics"])
            mesh_for_ik = trimesh.load(shared_dir / "object_visual.obj", force="mesh", process=False)
            theta = hinge_ik_angle(ep_kin, qpos_raw, sample_verts=np.asarray(mesh_for_ik.vertices, dtype=float))
            qpos = hinge_fk_pose(ep_kin, theta)
        else:
            ep_kin = SlideKinematics.from_dict(art_info["kinematics"])
            theta = slide_ik_pos(ep_kin, qpos_raw)
            qpos = slide_fk_pose(ep_kin, theta)
        R_raw_chk = Rotation.from_quat(qpos_raw[:, [4, 5, 6, 3]]).as_matrix()
        R_proj_chk = Rotation.from_quat(qpos[:, [4, 5, 6, 3]]).as_matrix()
        rot_err_deg = np.degrees(Rotation.from_matrix(R_proj_chk @ R_raw_chk.transpose(0, 2, 1)).magnitude())
        rot_rms_deg = float(np.sqrt(np.mean(rot_err_deg**2)))
        rejected_map = art_info.get("rejected_episodes") or {}
        if ep in rejected_map or rot_rms_deg > 45.0:
            raise ValueError(
                f"Episode {ep} failed articulated {art_info['joint_type']} orientation consistency "
                f"(rot_rms={rot_rms_deg:.1f} deg > 45.0 deg; upstream mesh orientation inverted/inconsistent)"
            )
        ep_art_joint_names = [ep_kin.joint_name]
        ep_art_joint_pos = theta[:, None]
        poses_m = np.repeat(np.eye(4)[None], count, axis=0)
        poses_m[:, :3, :3] = Rotation.from_quat(qpos[:, 3:7], scalar_first=True).as_matrix()
        poses_m[:, :3, 3] = qpos[:, :3]

    timing = {
        "frames": frames,
        "fps": fps,
        "source_pts": np.asarray(human["source_pts"], dtype=np.int64)[sl],
        "source_time_base": np.asarray(human["source_time_base"], dtype=np.int64),
    }
    np.savez_compressed(inputs_dir / "human.npz", human_joints=joints_w, **timing)
    np.savez_compressed(inputs_dir / "human_mesh.npz", vertices=vertices_w, faces=faces, **timing)
    obj_save = dict(qpos=qpos, **timing)
    if ep_art_joint_pos is not None:
        obj_save.update(
            raw_qpos=qpos_raw,
            joint_names=np.array(ep_art_joint_names),
            joint_pos=ep_art_joint_pos,
        )
    np.savez_compressed(inputs_dir / "object.npz", **obj_save)

    hands_out = dict(timing)
    contacts_out = dict(timing)
    for side in ("left", "right"):
        for key in ("joints_world", "tips_world", "vertices_world"):
            hands_out[f"{side}_{key}"] = transform_world_points(
                hands_src[f"{side}_{key}"][sl], scale, rotation, translation
            )
        hands_out[f"{side}_faces"] = np.asarray(hands_src[f"{side}_faces"], dtype=np.int32)
        contacts_out[f"{side}_weights"] = np.asarray(contacts_src[f"{side}_weights"][sl], dtype=float)
        contacts_out[f"{side}_targets_obj"] = (
            np.asarray(contacts_src[f"{side}_targets_obj"][sl], dtype=float) * shared_mesh_scale
        )
    np.savez_compressed(inputs_dir / "human_hands.npz", **hands_out)
    np.savez_compressed(inputs_dir / "contacts.npz", **contacts_out)

    # Copy byte-for-byte identical shared visual mesh, optional UV-baked visual mesh, CoACD parts, and shared room obstacles
    shutil.copy2(shared_dir / "object_visual.obj", assets_dir / "object_visual.obj")
    task_visual_mesh = assets_dir / "object_visual.obj"
    if frozen_lock is not None:
        rvis_ref = (frozen_lock.get("metric") or {}).get("render_visual_obj")
        rvis_sha = (frozen_lock.get("metric") or {}).get("render_visual_sha256")
        if rvis_ref:
            rvis_name = Path(rvis_ref).name
            rvis_src = shared_dir / rvis_name
            if not rvis_src.is_file():
                raise FileNotFoundError(f"Missing frozen render visual mesh {rvis_src}")
            if rvis_sha and sha256_file(rvis_src) != rvis_sha:
                raise ValueError(f"Frozen render visual mesh digest mismatch: {rvis_src}")
            if rvis_name != "object_visual.obj":
                shutil.copy2(rvis_src, assets_dir / rvis_name)
            task_visual_mesh = assets_dir / rvis_name
    shutil.copy2(shared_dir / "collision" / "decomposition.json", collision_dir / "decomposition.json")
    part_paths = []
    for pname in room_info["collision_part_names"]:
        dst_p = collision_dir / pname
        shutil.copy2(shared_dir / "collision" / pname, dst_p)
        part_paths.append(str(dst_p))

    shared_env = read_json(shared_dir / "environment.json")
    environment = []
    for item in shared_env:
        xml_name = Path(item["xml"]).name
        dst_xml = assets_dir / xml_name
        shutil.copy2(shared_dir / xml_name, dst_xml)
        ep_item = dict(item)
        ep_item["xml"] = str(dst_xml)
        environment.append(ep_item)
    write_json(out_dir / "environment.json", environment)

    # Contact regions in object-local metric coordinates
    regions, radii = {}, []
    for side in ("left", "right"):
        w = contacts_out[f"{side}_weights"]
        pts_obj = contacts_out[f"{side}_targets_obj"][w > 0]
        if len(pts_obj) == 0:
            center = np.zeros(3)
            radii.append(0.12)
        else:
            center = (pts_obj.max(axis=0) + pts_obj.min(axis=0)) / 2.0
            radii.append(float(np.linalg.norm(pts_obj - center, axis=1).max()) + 0.03)
        regions[side] = {"center": center.tolist()}
    shared_radius = float(max(radii))
    for r in regions.values():
        r["radius"] = shared_radius

    tpl_path = Path(
        os.environ.get("A3_TASK_TEMPLATE", str(WORKSPACE / "configs" / "a3_task_template.json"))
    )
    a3_template = read_json(tpl_path)
    optimization = dict(a3_template["optimization"])
    optimization["gait_initial"] = None

    hand_problem_dir = inputs_dir / "hand_problem"
    dummy_task = SimpleNamespace(
        fps=fps,
        inputs=SimpleNamespace(object_motion=inputs_dir / "object.npz"),
        object=SimpleNamespace(
            xml=None,
            visual_mesh=assets_dir / "object_visual.obj",
            collision_meshes=[Path(p) for p in part_paths],
            name=fdef["object_name"],
        ),
    )
    prepare_problem(dummy_task, inputs_dir / "human_hands.npz", inputs_dir / "contacts.npz", hand_problem_dir)

    obj_name = fdef["object_name"]
    ep_obj_xml: str | None = None
    if ep_kin is not None:
        from human2robot.scene.articulated_object import SlideKinematics, write_hinged_object_xml, write_slid_object_xml

        prior = resolve_prior(fdef["family"])
        ep_xml_path = assets_dir / f"{obj_name}_articulated.xml"
        ep_writer = write_slid_object_xml if isinstance(ep_kin, SlideKinematics) else write_hinged_object_xml
        ep_writer(
            ep_xml_path,
            name=obj_name,
            body=obj_name,
            visual_mesh=task_visual_mesh,
            collision_meshes=[Path(p) for p in part_paths],
            mass_kg=float(fdef["mass_kg"]),
            friction=(
                float(prior.get("object_support_friction", 0.35)),
                float(prior.get("object_torsional_friction", 0.02)),
                float(prior.get("object_rolling_friction", 0.002)),
            ),
            kin=ep_kin,
            part_mass_fractions=tuple(prior.get("part_mass_fractions") or ()),
            soft_parts=tuple(prior.get("soft_parts") or ()),
        )
        ep_obj_xml = str(ep_xml_path)

    task_doc = {
        "schema_version": "human2robot-task/v1",
        "name": f"{ep}_a3_ultra",
        "intent": spec["intent"],
        "output_dir": str(out_dir / "robot_v1"),
        "inputs": {
            "human_motion": str(inputs_dir / "human.npz"),
            "human_mesh": str(inputs_dir / "human_mesh.npz"),
            "object_motion": str(inputs_dir / "object.npz"),
            "hand_trajectory": None,
            "hand_problem": str(hand_problem_dir),
            "human_hands": str(inputs_dir / "human_hands.npz"),
            "contact_targets": str(inputs_dir / "contacts.npz"),
            "wrist_targets": None,
            "source_scene": None,
            "source_scene_motion": None,
            "source_video": delivery["source"]["path"],
        },
        "robot": {
            "xml": str(A3_ASSETS / "robot.xml"),
            "omni_xml": str(A3_ASSETS / "body.mjb"),
            "hand_package": str(A3_ASSETS),
            "hand_collision_manifest": None,
            "palm_bounds": {},
            "root_body": "pelvis",
            "protected_bodies": [
                "pelvis",
                "waist_yaw_link",
                "waist_roll_link",
                "torso_link",
            ],
            "soft_limit_factor": 0.9,
        },
        "object": {
            "name": obj_name,
            "body": obj_name,
            "free_joint": None if ep_kin is not None else f"{obj_name}_free_joint",
            "visual_mesh": str(task_visual_mesh),
            "collision_meshes": part_paths,
            "xml": ep_obj_xml,
            "mass_kg": fdef["mass_kg"],
            "friction": [0.9, 0.015, 0.001],
            "articulated_joint_names": ep_art_joint_names,
            "wheel_joint_names": [],
        },
        "environment": environment,
        "goal_support": None,
        "fps": fps,
        "optimization": optimization,
        "training": {
            "num_envs_per_gpu": 512,
            "iterations": 10000,
            "save_interval": 100,
            "seed": 42,
            "gpu_ids": [0, 1, 2, 3],
            "env_spacing": 0.0,
            "solver_tolerance": None,
            "reward_profile": "tray_v1",
            "reward_changes": [],
            "min_rollout_frames": min(100, count - 2),
        },
        "contact_regions": regions,
        "model_review": str(out_dir / "model_review.json"),
        "evaluation": a3_template["evaluation"],
        "plugin_modules": [],
    }
    task_path = out_dir / "task.json"
    write_json(task_path, task_doc)
    loaded_task = load_task(task_path)

    if run_prepare_evidence:
        from human2robot.understanding.review import prepare_prompt
        from human2robot.visualization.render import render_human

        evidence = render_human(loaded_task, loaded_task.output_dir / "evidence")
        prepare_prompt(loaded_task, evidence)

    # Audit object-to-floor and object-to-obstacle signed distances for review verification
    mesh_vis = trimesh.load(assets_dir / "object_visual.obj", force="mesh", process=False)
    v_sub = np.asarray(mesh_vis.vertices, dtype=float)
    if len(v_sub) > 1500:
        v_sub = v_sub[np.random.default_rng(0).choice(len(v_sub), 1500, replace=False)]
    pts_w = np.einsum("tij,vj->tvi", poses_m[:, :3, :3], v_sub) + poses_m[:, None, :3, 3]
    prox = {"floor_min_z_m": float(pts_w[..., 2].min()), "obstacles": {}}
    floor_name = _find_floor_object(shared_scene)["name"]
    for src_obs in shared_scene["objects"]:
        if src_obs["name"] == floor_name:
            continue
        b_rot = R_room @ Rotation.from_quat(src_obs["quaternion_wxyz"], scalar_first=True).as_matrix()
        b_pos = s_room * (R_room @ np.asarray(src_obs["position"], float)) + t_room
        b_half = s_room * np.asarray(src_obs["geometry"]["half_size"], float)
        sd = box_signed_dist(pts_w, b_pos, b_rot, b_half)
        near = np.where(sd.min(axis=1) < 0.015)[0]
        prox["obstacles"][src_obs["name"]] = {
            "min_signed_dist_m": float(sd.min()),
            "near_frames_15mm": [int(near[0]), int(near[-1])] if len(near) else None,
        }

    lw = np.where(contacts_out["left_weights"].sum(axis=1) > 0)[0]
    rw = np.where(contacts_out["right_weights"].sum(axis=1) > 0)[0]
    provenance = {
        "episode": ep,
        "task_group": task_group,
        "family": fdef["family"],
        "shared_room_frame": str(shared_dir / "room_frame.json"),
        "upstream_manifest": str(manifest_path),
        "registration_manifest": str(delivery["registration"]["path"]),
        "frames": count,
        "fps": fps,
        "s_room": s_room,
        "s_reg": s_reg,
        "meters_per_source_unit": scale,
        "mesh_metric_scale": shared_mesh_scale,
        "object_extent_m": room_info["object_extent_m"],
        "collision_parts": len(part_paths),
        "human_height_m": float(np.median(np.ptp(vertices_w[..., 2], axis=1))),
        "floor_min_z_quantiles_m": np.quantile(vertices_w[:, :, 2].min(axis=1), [0.0, 0.5, 1.0]).tolist(),
        "contact_span_frames": {
            "left": [int(lw[0]), int(lw[-1])] if len(lw) else None,
            "right": [int(rw[0]), int(rw[-1])] if len(rw) else None,
            "left_count": int(len(lw)),
            "right_count": int(len(rw)),
        },
        "scene_proximity": prox,
        "gait_flight_intervals": flight_ivs,
        "physics_assumptions": {
            "mass_kg": fdef["mass_kg"],
            "mass_basis": fdef["mass_basis"],
        },
    }
    if trim_start > 0 or trim_end < full_count:
        provenance["trim"] = {
            "source_frames": full_count,
            "start_frame": trim_start,
            "end_frame": trim_end,
            "reason": trim_reason,
            "geometry_changed": False,
            "human_or_object_poses_changed": False,
        }
    if spec.get("reviewed_room"):
        from tasks.agibot_a3.scene_agent.apply_room import apply_room_package_to_episodes

        apply_room_package_to_episodes(spec["reviewed_room"], [out_dir])
    write_json(out_dir / "input_provenance.json", provenance)
    return provenance


def main() -> None:
    global OUT_ROOT
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cluster-handoff", type=Path, default=None, help="Path to cluster_handoff.json for any new task cluster")
    p.add_argument("--frozen-lock", type=Path, default=None, help="Path to frozen_assets/lock.json to freeze room_frame + object assets")
    p.add_argument("--source-tasks", type=Path, default=Path(os.environ.get("A3_TASKS_DIR", OUT_ROOT)),
                   help="Reviewed input packages used to locate original deliveries when no handoff is supplied")
    p.add_argument("--tasks-dir", type=Path, default=None, help="Override output tasks_shared directory")
    p.add_argument("--episodes", nargs="*", default=None, help="Subset of episodes to prepare (default: all delivered)")
    p.add_argument("--skip-existing", action="store_true", help="Do not overwrite already-packaged episodes")
    p.add_argument("--quarantine-dir", type=Path, default=None, help="Write per-episode failure JSONs instead of aborting batch")
    p.add_argument("--no-evidence", action="store_true", help="Skip render_human / prepare_prompt")
    args = p.parse_args()

    if args.tasks_dir is not None:
        OUT_ROOT = args.tasks_dir.resolve()
    if not OUT_ROOT.resolve().is_relative_to(Path(os.environ["A3_E2E_WORK_ROOT"]).resolve()):
        p.error("Package output must stay under A3_E2E_WORK_ROOT")
    frozen_lock = read_json(args.frozen_lock.resolve()) if args.frozen_lock else None
    handoff_p = args.cluster_handoff or (
        Path(os.environ["A3_CLUSTER_HANDOFF"]) if os.environ.get("A3_CLUSTER_HANDOFF") else None
    )
    if handoff_p is not None:
        load_cluster_handoff(handoff_p.resolve(), replace_defaults=True)
    else:
        if args.source_tasks.resolve() == OUT_ROOT.resolve():
            p.error("Source packages and rebuilt output must have separate directories")
        load_packaged_sources(args.source_tasks.resolve())

    target_eps = args.episodes or list(EPISODES.keys())
    manifest_path = OUT_ROOT / "manifest.json"
    summary = read_json(manifest_path) if manifest_path.is_file() else {}

    for ep in target_eps:
        try:
            latest_delivery(EPISODES[ep]["deliveries_dir"])
            prov = prepare_episode(
                ep,
                run_prepare_evidence=not args.no_evidence,
                frozen_lock=frozen_lock,
                skip_existing=args.skip_existing,
            )
        except FileNotFoundError:
            print(f"[SKIP] {ep}: delivery.json not ready yet", flush=True)
            continue
        except Exception as exc:
            if args.quarantine_dir is None:
                raise
            args.quarantine_dir.mkdir(parents=True, exist_ok=True)
            write_json(
                args.quarantine_dir / f"{ep}.json",
                {"episode_id": ep, "stage": "package_0b", "reason": f"{type(exc).__name__}: {exc}"},
            )
            print(f"[QUARANTINE package_0b] {ep}: {type(exc).__name__}: {exc}", flush=True)
            continue
        summary[ep] = prov
        print(
            f"[OK] {ep}: frames={prov['frames']} scale={prov['meters_per_source_unit']:.4f} "
            f"mesh_scale={prov['mesh_metric_scale']:.6f} height={prov['human_height_m']:.3f}m "
            f"contacts=L{prov['contact_span_frames']['left']}/R{prov['contact_span_frames']['right']}",
            flush=True,
        )
    write_json(manifest_path, summary)


if __name__ == "__main__":
    main()
