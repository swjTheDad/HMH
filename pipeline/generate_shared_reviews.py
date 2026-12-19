"""Packaging-time generation of `model_review.json` for shared-room episodes.

`refresh_scene_proximity` and `generate_for_episode` write into the task directory and therefore
belong to packaging (step0/step0b). Stage A only calls `validate_episode_review`, which is read-only.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
from e2e_paths import ALL_EPISODES, HUMAN2ROBOT_DIR, REPO_ROOT

for _p in (str(HUMAN2ROBOT_DIR), str(HUMAN2ROBOT_DIR / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from human2robot.data.contracts import load_task  # noqa: E402
from human2robot.understanding.review import validate_review  # noqa: E402


def build_phases_and_hand_spans(
    count: int, fps: float, lw: np.ndarray, rw: np.ndarray
) -> tuple[list[dict], tuple[int, int], tuple[int, int]]:
    l_span = (max(0, int(lw[0]) - 1), min(count, int(lw[-1]) + 2)) if len(lw) else (-1, -1)
    r_span = (max(0, int(rw[0]) - 1), min(count, int(rw[-1]) + 2)) if len(rw) else (-1, -1)

    old_time = np.arange(count) / fps
    n50 = int(np.floor(old_time[-1] * 50.0 + 1e-8)) + 1

    def to50(idx: int) -> int:
        return min(n50, int(np.ceil(idx * 50.0 / fps)))

    raw_bounds = sorted({0, count} | {x for x in (*l_span, *r_span) if 0 < x < count})

    bounds = [0]
    for b in raw_bounds[1:-1]:
        if to50(b) <= to50(bounds[-1]):
            continue
        if to50(b) >= to50(count):
            continue
        bounds.append(b)
    bounds.append(count)

    phases = []
    used_ids = set()
    for i in range(len(bounds) - 1):
        s, e = bounds[i], bounds[i + 1]
        mid = (s + e) // 2
        l_on = l_span[0] <= mid < l_span[1] or (s >= l_span[0] and e <= l_span[1])
        r_on = r_span[0] <= mid < r_span[1] or (s >= r_span[0] and e <= r_span[1])
        if l_span[0] >= 0 and max(s, l_span[0]) < min(e, l_span[1]):
            l_on = True
        if r_span[0] >= 0 and max(s, r_span[0]) < min(e, r_span[1]):
            r_on = True

        if l_on and r_on:
            base_id = "bimanual_manipulation"
            desc = f"Both hands in contact with object (frames {s}-{e})"
        elif r_on and not l_on:
            base_id = "right_hand_contact" if s < max(l_span[0], 0) else "right_hand_hold"
            desc = f"Right hand in contact with object; left hand free (frames {s}-{e})"
        elif l_on and not r_on:
            base_id = "left_hand_contact" if s < max(r_span[0], 0) else "left_hand_hold"
            desc = f"Left hand in contact with object; right hand free (frames {s}-{e})"
        else:
            base_id = "approach" if e <= max(l_span[0], r_span[0]) + 1 else "retreat"
            desc = f"Hands free of object ({base_id}, frames {s}-{e})"

        pid = base_id
        k = 2
        while pid in used_ids:
            pid = f"{base_id}_{k}"
            k += 1
        used_ids.add(pid)
        phases.append({"id": pid, "start": s, "end": e, "description": desc, "_l": l_on, "_r": r_on})

    cur50 = 0
    for p in phases:
        s50, e50 = to50(p["start"]), to50(p["end"])
        assert s50 == cur50 and e50 > s50, f"50Hz phase collapse: {p} -> [{s50}, {e50}] (n50={n50})"
        cur50 = e50
    assert cur50 == n50

    return phases, l_span, r_span


def generate_for_episode(ep_dir: Path) -> dict:
    ep = ep_dir.name
    task_path = ep_dir / "task.json"
    task_doc = json.loads(task_path.read_text())
    is_free_object = bool(task_doc.get("object", {}).get("free_joint"))
    prov = json.loads((ep_dir / "input_provenance.json").read_text())
    ctx = json.loads((ep_dir / "robot_v1" / "review_context.json").read_text())
    contacts_npz = np.load(ep_dir / "input" / "contacts.npz")
    obj_npz = np.load(ep_dir / "input" / "object.npz")

    count = int(prov["frames"])
    fps = float(prov["fps"])
    lw = np.where(contacts_npz["left_weights"].sum(axis=1) > 0)[0]
    rw = np.where(contacts_npz["right_weights"].sum(axis=1) > 0)[0]

    raw_phases, l_span, r_span = build_phases_and_hand_spans(count, fps, lw, rw)
    all_pids = [p["id"] for p in raw_phases]
    l_allow = [p["id"] for p in raw_phases if p["_l"]]
    l_avoid = [p["id"] for p in raw_phases if not p["_l"]]
    r_allow = [p["id"] for p in raw_phases if p["_r"]]
    r_avoid = [p["id"] for p in raw_phases if not p["_r"]]
    phases = [{k: v for k, v in p.items() if not k.startswith("_")} for p in raw_phases]

    rules = [
        {
            "id": "left_foot_ground",
            "a": "left_foot",
            "b": "ground",
            "mode": "allow",
            "load_bearing": True,
            "phases": all_pids,
            "clearance_m": 0.0,
            "penetration_tolerance_m": 0.001,
            "reason": "Body support through native foot collision shapes",
        },
        {
            "id": "right_foot_ground",
            "a": "right_foot",
            "b": "ground",
            "mode": "allow",
            "load_bearing": True,
            "phases": all_pids,
            "clearance_m": 0.0,
            "penetration_tolerance_m": 0.001,
            "reason": "Body support through native foot collision shapes",
        },
        {
            "id": "left_foot_object",
            "a": "left_foot",
            "b": "object",
            "mode": "avoid",
            "load_bearing": False,
            "phases": all_pids,
            "clearance_m": 0.005,
            "penetration_tolerance_m": 0.0,
            "reason": "Feet never step on or kick the manipulated object",
        },
        {
            "id": "right_foot_object",
            "a": "right_foot",
            "b": "object",
            "mode": "avoid",
            "load_bearing": False,
            "phases": all_pids,
            "clearance_m": 0.005,
            "penetration_tolerance_m": 0.0,
            "reason": "Feet never step on or kick the manipulated object",
        },
        {
            "id": "object_ground_support",
            "a": "object",
            "b": "ground",
            "mode": "allow",
            "load_bearing": is_free_object,
            "phases": all_pids,
            "clearance_m": 0.0,
            "penetration_tolerance_m": 0.012,
            "reason": (
                "Object rests, pivots, or slides on the floor throughout the clip"
                if is_free_object
                else "Articulated object is supported by its fixed joint; near-floor clearance permitted"
            ),
        },
    ]

    if l_allow:
        rules.append(
            {
                "id": "left_hand_object_grasp",
                "a": "left_hand",
                "b": "object",
                "mode": "allow",
                "load_bearing": False,
                "phases": l_allow,
                "clearance_m": 0.0,
                "penetration_tolerance_m": 0.002,
                "reason": "Left hand contact anchors active; native palm/finger pads touch the object",
            }
        )
    if l_avoid:
        rules.append(
            {
                "id": "left_hand_object_free",
                "a": "left_hand",
                "b": "object",
                "mode": "avoid",
                "load_bearing": False,
                "phases": l_avoid,
                "clearance_m": 0.0,
                "penetration_tolerance_m": 0.0,
                "reason": "Outside left-hand contact span: preshape/withdraw without penetrating the object",
            }
        )
    if r_allow:
        rules.append(
            {
                "id": "right_hand_object_grasp",
                "a": "right_hand",
                "b": "object",
                "mode": "allow",
                "load_bearing": False,
                "phases": r_allow,
                "clearance_m": 0.0,
                "penetration_tolerance_m": 0.002,
                "reason": "Right hand contact anchors active; native palm/finger pads touch the object",
            }
        )
    if r_avoid:
        rules.append(
            {
                "id": "right_hand_object_free",
                "a": "right_hand",
                "b": "object",
                "mode": "avoid",
                "load_bearing": False,
                "phases": r_avoid,
                "clearance_m": 0.0,
                "penetration_tolerance_m": 0.0,
                "reason": "Outside right-hand contact span: preshape/withdraw without penetrating the object",
            }
        )

    obs_prox = prov.get("scene_proximity", {}).get("obstacles", {})
    obs_notes = []
    for obs_name, oinfo in obs_prox.items():
        min_sd = float(oinfo["min_signed_dist_m"])
        near = oinfo["near_frames_15mm"]
        if near is not None and min_sd < 0.015:
            ns, ne = max(0, near[0] - 10), min(count, near[1] + 11)
            ov_pids = [p["id"] for p in phases if max(p["start"], ns) < min(p["end"], ne)]
            tol = max(0.004, round(abs(min(0.0, min_sd)) + 0.003, 4))
            rules.append(
                {
                    "id": f"object_{obs_name}_support",
                    "a": "object",
                    "b": obs_name,
                    "mode": "allow",
                    "load_bearing": True,
                    "phases": ov_pids or all_pids,
                    "clearance_m": 0.0,
                    "penetration_tolerance_m": tol,
                    "reason": f"Upstream object trajectory rests against or grazes {obs_name} (min signed distance {min_sd*1000:.1f} mm over frames {near[0]}-{near[1]})",
                }
            )
            obs_notes.append(f"{obs_name}: min_sd={min_sd*1000:.1f}mm near frames {near[0]}-{near[1]}")

    ev_ids = [item["id"] for item in ctx["evidence"]]
    obj_disp = np.linalg.norm(np.diff(obj_npz["qpos"][:, :3], axis=0), axis=1)
    mov_idx = np.where(obj_disp > 0.002)[0]
    mov_str = f"{int(mov_idx[0])}-{int(mov_idx[-1])+1}" if len(mov_idx) else "minimal"
    ev_str = f"{ev_ids[0]}..{ev_ids[-1]}" if ev_ids else "kinematic_inputs"

    observations = [
        f"Visual/kinematic inspection ({ev_str}) in unified shared-room frame ({prov['task_group']}_shared_assets, s_room={prov['s_room']:.4f}, mesh_scale={prov['mesh_metric_scale']:.6f}): human and {prov['family']} aligned on z=0 floor with shared static scene obstacles.",
        f"Hand-object contact targets (contacts.npz): left_hand active on frames {l_span[0]}..{l_span[1]-1} ({len(lw)} frames), right_hand active on frames {r_span[0]}..{r_span[1]-1} ({len(rw)} frames).",
        f"Object frame-to-frame motion (>2 mm) spans frames {mov_str}; floor min vertex z = {prov['scene_proximity']['floor_min_z_m']*1000:.1f} mm.",
    ]
    if obs_notes:
        observations.append("Object-to-obstacle proximity (<15 mm): " + "; ".join(obs_notes) + ".")
    if "trim" in prov:
        observations.append(
            f"Source clip trimmed to [{prov['trim']['start_frame']}, {prov['trim']['end_frame']}) of {prov['trim']['source_frames']} frames: {prov['trim']['reason']}"
        )

    review_doc = {
        "schema_version": "human2robot-review/v1",
        "author": "Automated Shared-Room Proximity & Contact Review",
        "default_clearance_m": 0.003,
        "reward_baseline": "tray_v1",
        "reward_changes": [],
        "regions": [],
        "optional_constraints": [],
        "reward_reasoning": "Baseline tray_v1 rewards and weights are preserved unchanged for Stage A kinematic retargeting; closed-loop object manipulation and world-model joint training are handled in Stage B (SuperMimic-ObjWM-A3).",
        "task_name": ctx["task_name"],
        "task_signature": ctx["task_signature"],
        "evidence_ids": ev_ids,
        "phases": phases,
        "contacts": rules,
        "observations": observations,
        "uncertain": [
            f"Object mass ({prov['physics_assumptions']['mass_kg']} kg) and uniform density are engineering baselines ({prov['physics_assumptions']['mass_basis']}), not directly weighed.",
            "Exact contact normal forces and floor friction sharing during manipulation cannot be observed from monocular video alone.",
        ],
        "success_reasoning": (
            f"Kinematic Stage A success requires native A3 hands to track reviewed contact patches over left [{l_span[0]}, {l_span[1]}) and right [{r_span[0]}, {r_span[1]}), "
            "zero penetration outside active contact phases, grounded feet clear of the object, zero robot-scene penetration beyond tolerance, and exact reproduction of the shared-room object trajectory."
        ),
    }
    out_path = ep_dir / "model_review.json"
    out_path.write_text(json.dumps(review_doc, indent=2, ensure_ascii=False) + "\n")
    task = load_task(task_path)
    validate_review(task)
    return {"episode": ep, "phases": len(phases), "rules": len(rules), "signature": ctx["task_signature"][:12]}


def _tasks_root() -> Path:
    return Path(os.environ.get("A3_TASKS_DIR", str(REPO_ROOT / "work" / "tasks_shared")))


def validate_episode_review(ep: str) -> dict:
    """Read-only check that the packaged review matches the packaged task (no writes)."""
    ep_dir = _tasks_root() / ep
    task = load_task(ep_dir / "task.json")
    review = validate_review(task)
    prov_path = ep_dir / "input_provenance.json"
    prov = json.loads(prov_path.read_text()) if prov_path.is_file() else {}
    return {
        "episode": ep,
        "phases": len(review.phases),
        "rules": len(review.contacts),
        "obstacles": prov.get("scene_proximity", {}).get("obstacles", {}),
    }


def _box_signed_distance(pts: np.ndarray, center: np.ndarray, rot: np.ndarray, half: np.ndarray) -> np.ndarray:
    rel = (pts - center) @ rot
    q = np.abs(rel) - half
    return np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(np.max(q, axis=-1), 0.0)


def refresh_scene_proximity(ep_dir: Path) -> dict:
    """Recompute object-obstacle proximity for the packaged room and store it in the task provenance."""
    import mujoco
    import trimesh
    from scipy.spatial.transform import Rotation

    from human2robot.understanding.review import signature

    task = load_task(ep_dir / "task.json")
    prov_path = ep_dir / "input_provenance.json"
    prov = json.loads(prov_path.read_text())
    ctx_path = ep_dir / "robot_v1" / "review_context.json"
    if not ctx_path.is_file() or json.loads(ctx_path.read_text()).get("task_signature") != signature(task):
        from human2robot.understanding.review import prepare_prompt
        from human2robot.visualization.render import render_human

        prepare_prompt(task, render_human(task, task.output_dir / "evidence", video=False))
    ctx = json.loads(ctx_path.read_text())

    mesh = trimesh.load(task.object.visual_mesh, force="mesh", process=False)
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    vertices = vertices[:: max(1, len(vertices) // 800)]
    oq = np.asarray(np.load(task.inputs.object_motion)["qpos"], dtype=np.float64)
    rots = Rotation.from_quat(oq[:, 3:7], scalar_first=True).as_matrix()
    points = np.einsum("tij,vj->tvi", rots, vertices) + oq[:, None, :3]

    obstacles: dict = {}
    for env_cfg in task.environment:
        model = mujoco.MjModel.from_xml_path(str(env_cfg.xml))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        base = np.asarray(env_cfg.position, dtype=np.float64)
        per_frame = np.full(len(oq), np.inf)
        for g in range(model.ngeom):
            if not (model.geom_contype[g] or model.geom_conaffinity[g]):
                continue
            kind = model.geom_type[g]
            if kind == mujoco.mjtGeom.mjGEOM_BOX:
                half = model.geom_size[g]
            elif kind in (mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_CAPSULE):
                rad, hz = float(model.geom_size[g, 0]), float(model.geom_size[g, 1])
                half = np.array([rad, rad, hz + (rad if kind == mujoco.mjtGeom.mjGEOM_CAPSULE else 0.0)])
            else:
                half = np.full(3, float(model.geom_rbound[g]))
            distance = _box_signed_distance(
                points, base + data.geom_xpos[g], data.geom_xmat[g].reshape(3, 3), half
            ).min(axis=1)
            per_frame = np.minimum(per_frame, distance)
        near = np.flatnonzero(per_frame < 0.015)
        obstacles[env_cfg.name] = {
            "min_signed_dist_m": round(float(per_frame.min()), 5),
            "near_frames_15mm": [int(near[0]), int(near[-1])] if len(near) else None,
        }

    prov.setdefault("scene_proximity", {})["obstacles"] = obstacles
    prov_path.write_text(json.dumps(prov, indent=2, ensure_ascii=False) + "\n")
    ctx["task_signature"] = signature(task)
    ctx_path.write_text(json.dumps(ctx, indent=2, ensure_ascii=False) + "\n")
    return obstacles


def main() -> None:
    tasks_root = _tasks_root()
    results = []
    for ep in ALL_EPISODES:
        ep_dir = tasks_root / ep
        if (ep_dir / "task.json").is_file():
            refresh_scene_proximity(ep_dir)
            res = generate_for_episode(ep_dir)
            print(f"[REVIEW OK] {res['episode']}: phases={res['phases']} rules={res['rules']} sig={res['signature']}", flush=True)
            results.append(res)
    print(f"All {len(results)} reviews generated and validated successfully.")


if __name__ == "__main__":
    main()
