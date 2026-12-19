#!/usr/bin/env python3
"""Stage 0.5 (`build_room`): Automated Scene Agent 3D Room + Object UV/PBR Reconstruction.

For every `task_group` in `--tasks-dir`:
  1. Extracts calibrated 6-DoF cameras, ghost-free clean background plates, and human/wrist/object
     occupancy clearances (`extract_scene_context` -> `scene_constraints.json`).
  2. Reuses a pre-validated `configs/rooms/<tg>_room_pkg` if present (unless `--rebuild`), OR for
     any brand-new unseen video cluster:
       a) Synthesizes a guaranteed zero-penetration dual-layer `RoomSpec` from `fitted_planes` and
          `lateral_occupancy_bins`,
       b) Optionally invokes `codex exec` (`gpt-6.2-astra`) with `CylinderSpec` / `FrustumSpec` 3D
          prop primitives to enrich recessed doorways, furniture, household props, and lighting,
       c) Compiles `RoomPackage` + auto-UV video-baked object texture (`object_baked.png`) and
          enforces all 4 objective physics/clearance/Warp/visual gates (`audit_room_package`).
  3. Wires the validated `RoomPackage` into all episodes (`apply_room_package_to_episodes`).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
H2R_ROOT = REPO_ROOT if (REPO_ROOT / "src/human2robot").is_dir() else (REPO_ROOT / "human2robot")
for _p in (str(REPO_ROOT / "pipeline"), str(H2R_ROOT), str(H2R_ROOT / "src"), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from e2e_paths import (  # noqa: E402
    H2R_PYTHON,
    HUMAN2ROBOT_DIR,
    allowed_gpu_ids,
    human2robot_env,
    read_json,
    write_json,
)
from generate_shared_reviews import generate_for_episode, refresh_scene_proximity  # noqa: E402

from tasks.agibot_a3.scene_agent import (  # noqa: E402
    EntitySpec,
    MaterialSpec,
    PlanarPanelSpec,
    RoomSpec,
    apply_room_package_to_episodes,
    audit_episode_clearance,
    audit_room_package,
    compile_room_package,
    extract_scene_context,
    load_room_spec,
    save_room_spec,
)


def build_seed_room_spec_from_constraints(task_group: str, sc: dict[str, Any]) -> RoomSpec:
    """Synthesize a clean, physically safe dual-layer `RoomSpec` directly from `scene_constraints.json`."""
    episodes = sc.get("episodes") or {}
    best_ep = next(iter(episodes.keys()), None)

    materials: list[MaterialSpec] = [
        MaterialSpec(
            name="floor_wood_main",
            kind="procedural_wood_floor",
            rgba=(0.79, 0.72, 0.62, 1.0),
            secondary_rgb=(0.68, 0.60, 0.50),
            specular=0.13,
            shininess=0.28,
            reflectance=0.025,
            texrepeat=(1.2, 1.0),
            texuniform=True,
        ),
        MaterialSpec(
            name="matte_plaster_fallback",
            kind="procedural_plaster",
            rgba=(0.86, 0.85, 0.82, 1.0),
            secondary_rgb=(0.79, 0.78, 0.75),
            specular=0.03,
            shininess=0.14,
        ),
    ]

    entities: list[EntitySpec] = []
    for p_name, p_info in (sc.get("fitted_planes") or {}).items():
        n_vec = np.asarray(p_info["room_normal"], dtype=np.float64)
        n_vec = n_vec / max(float(np.linalg.norm(n_vec)), 1e-8)
        f_center = np.asarray(p_info["fitted_plane_center_m"], dtype=np.float64)
        min_skin = float(p_info.get("min_human_skin_normal_m", 0.05))
        min_wrist = float(p_info.get("min_active_wrist_center_normal_m", 0.10))

        # Shift collision/visual skin outward (`-n_vec`) if human skin or active wrist needs clearance:
        req_shift = min(0.0, min_skin - 0.008, min_wrist - 0.028)
        safe_center = (f_center + req_shift * n_vec).tolist()
        half_ext = p_info.get("half_size_m") or [1.5, 1.2, 0.04]
        width = max(float(2.0 * half_ext[0]), 0.6)
        height = max(float(2.0 * half_ext[1]), 1.2)

        lean_pts = p_info.get("object_rest_or_lean_points") or []
        supports_lean = any(abs(float(lp.get("normal_coord_from_fitted_plane_m", 1.0)) - req_shift) <= 0.042 for lp in lean_pts)

        mat_name = f"{p_name}_plate"
        materials.append(
            MaterialSpec(
                name=mat_name,
                kind="video_homography" if best_ep else "procedural_plaster",
                rgba=(0.85, 0.84, 0.81, 1.0),
                secondary_rgb=(0.76, 0.75, 0.72),
                specular=0.04,
                shininess=0.18,
                source_episode=best_ep,
                homography_panel=f"{p_name}/main_panel",
            )
        )
        entities.append(
            EntitySpec(
                name=p_name,
                load_bearing_or_lean=bool(supports_lean),
                panels=(
                    PlanarPanelSpec(
                        name="main_panel",
                        inward_face_center=(float(safe_center[0]), float(safe_center[1]), max(float(safe_center[2]), 0.5 * height)),
                        room_normal=(float(n_vec[0]), float(n_vec[1]), float(n_vec[2])),
                        width=width,
                        height=height,
                        thickness=0.06,
                        role="both",
                        material=mat_name,
                        supports_object_lean=bool(supports_lean),
                    ),
                ),
            )
        )

    return RoomSpec(
        room_id=f"{task_group}_room_pkg",
        description=f"Auto-compiled Scene Agent dual-layer room package for task cluster {task_group}",
        floor_material="floor_wood_main",
        materials=tuple(materials),
        entities=tuple(entities),
    )


def _run_codex_room_refinement(room_dir: Path, context_dir: Path, gpu_id: int) -> None:
    backend = os.environ.get("A3_SCENE_AGENT_BACKEND", "codex").strip().lower()
    model = os.environ.get("A3_SCENE_AGENT_MODEL", "").strip()
    effort = os.environ.get("A3_SCENE_AGENT_EFFORT", "").strip()
    prompt = f"""You are the Scene & Aesthetics Modeling Agent refining `{room_dir / 'room_spec.json'}`.
1. Inspect `{context_dir / 'scene_constraints.json'}` and the clean plates in `{context_dir / 'clean_plates'}`.
2. Keep the exact top-level entity names in `room_spec.json`! Refine recessed doorways, architectural trim, and 3D household props using `PlanarPanelSpec`, `OrientedBoxSpec`, `CylinderSpec`, and `FrustumSpec` in `{HUMAN2ROBOT_DIR / 'tasks/agibot_a3/scene_agent/schema.py'}` (never apply `video_homography` to edge-clipped small props; model 3D props cleanly!).
3. Compile and audit on physical GPU {gpu_id} until `{room_dir / 'room_validation.json'}` reports `"all_gates_passed": true`:
   PYTHONPATH={HUMAN2ROBOT_DIR}:{HUMAN2ROBOT_DIR / 'src'} {H2R_PYTHON} -m tasks.agibot_a3.scene_agent.compiler --spec {room_dir / 'room_spec.json'} --out-dir {room_dir} --context-dir {context_dir}
   CUDA_VISIBLE_DEVICES={gpu_id} MUJOCO_EGL_DEVICE_ID={gpu_id} PYTHONPATH={HUMAN2ROBOT_DIR}:{HUMAN2ROBOT_DIR / 'src'} {H2R_PYTHON} -m tasks.agibot_a3.scene_agent.auditor --room-dir {room_dir} --context-dir {context_dir} --gpu-id {gpu_id}
4. Inspect `{room_dir / 'audit_textured_renders.jpg'}` (all 4 columns) and `{room_dir / 'audit_reprojection_board.jpg'}` before finishing. Write ONLY inside `{room_dir}` (and `/tmp` if needed). Do NOT inspect any external dataset or historical directories.
"""
    env = {
        **human2robot_env(),
        "CUDA_VISIBLE_DEVICES": str(gpu_id),
        "MUJOCO_EGL_DEVICE_ID": str(gpu_id),
    }
    if backend == "agy":
        agy_bin = os.environ.get("AGY_BIN") or shutil.which("agy") or str(Path.home() / ".local/bin/agy")
        cmd = [
            agy_bin,
            "-p",
            prompt,
            "--model",
            model or os.environ.get("HMH_NEON_MODEL") or os.environ.get("A3_SCENE_AGENT_MODEL", "gemini-4-neon-high"),
            "--effort",
            effort or os.environ.get("A3_SCENE_AGENT_EFFORT", "high"),
            "--dangerously-skip-permissions",
            "--disable-slash-commands",
            "--add-dir",
            str(REPO_ROOT),
            "--add-dir",
            str(room_dir.parent),
            "--new-project",
        ]
        subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, check=True)
        return

    codex_bin = shutil.which("codex")
    if not codex_bin:
        return
    cmd = [codex_bin, "exec", "-C", str(REPO_ROOT), "--dangerously-bypass-approvals-and-sandbox", "--skip-git-repo-check"]
    if model:
        cmd += ["-m", model]
    if effort:
        cmd += ["-c", f"model_reasoning_effort={effort}"]
    cmd += [
        "-c", "features.memories=false",
        "-c", "memories.use_memories=false",
        "-c", "memories.generate_memories=false",
        "-c", "features.external_agent_memory_import=false",
        "-c", 'web_search="disabled"',
        "-",
    ]
    subprocess.run(cmd, input=prompt, text=True, env=env, check=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks-dir", type=Path, required=True, help="Directory containing <ep>/task.json")
    p.add_argument("--rooms-out", type=Path, required=True, help="Output directory for <tg>_context and <tg>_room_pkg")
    p.add_argument("--episodes", nargs="*", default=None)
    p.add_argument("--gpu-id", type=int, default=None, help="Assigned physical GPU for MuJoCo-Warp room audit")
    p.add_argument("--rebuild", action="store_true", help="Build a new room from its measured scene constraints")
    p.add_argument("--no-codex", action="store_true", help="Use deterministic geometric RoomSpec compiler without invoking codex CLI")
    p.add_argument("--room-spec", type=Path, help="Compile a reviewed local spec without a nested backend session")
    p.add_argument("--frozen-room-pkg", type=Path, default=None, help="Audit new episodes read-only against this validated RoomPackage and wire only passing ones")
    p.add_argument("--audit-out", type=Path, default=None, help="Directory for per-episode incremental clearance reports")
    p.add_argument("--quarantine-dir", type=Path, default=None, help="Quarantine failing episodes instead of aborting")
    a = p.parse_args()
    gpu_id = a.gpu_id if a.gpu_id is not None else allowed_gpu_ids()[0]

    tasks_dir = a.tasks_dir.resolve()
    rooms_out = a.rooms_out.resolve()
    allowed = Path(os.environ["A3_E2E_WORK_ROOT"]).resolve()
    if not all(p.is_relative_to(allowed) for p in (tasks_dir, rooms_out)):
        p.error(f"Room outputs and editable task packages must stay under {allowed}")
    rooms_out.mkdir(parents=True, exist_ok=True)

    # Group episodes by `task_group` from `input_provenance.json`:
    by_group: dict[str, list[Path]] = {}
    cand_dirs = (
        [tasks_dir / ep for ep in a.episodes]
        if a.episodes
        else sorted(d for d in tasks_dir.iterdir() if d.is_dir() and (d / "task.json").is_file())
    )
    for ep_d in cand_dirs:
        if not (ep_d / "task.json").is_file():
            continue
        prov_p = ep_d / "input_provenance.json"
        tg = str(read_json(prov_p).get("task_group", ep_d.name.rsplit("_", 1)[0])) if prov_p.is_file() else ep_d.name.rsplit("_", 1)[0]
        by_group.setdefault(tg, []).append(ep_d)

    if a.room_spec is not None and len(by_group) != 1:
        p.error("--room-spec requires one task group")

    if not by_group:
        raise FileNotFoundError(f"No episode task.json directories found under {tasks_dir}")

    wired_dirs: list[Path] = []
    for tg, ep_dirs in sorted(by_group.items()):
        if a.frozen_room_pkg is not None:
            frozen_pkg = a.frozen_room_pkg.resolve()
            audit_dir = (a.audit_out or (rooms_out / f"{tg}_incremental_audits")).resolve()
            passing_dirs: list[Path] = []
            for ep_dir in ep_dirs:
                try:
                    rep = audit_episode_clearance(frozen_pkg, ep_dir, out_dir=audit_dir)
                except Exception as exc:
                    if a.quarantine_dir is None:
                        raise
                    a.quarantine_dir.mkdir(parents=True, exist_ok=True)
                    write_json(
                        a.quarantine_dir / f"{ep_dir.name}.json",
                        {"episode_id": ep_dir.name, "stage": "room_0c", "reason": f"{type(exc).__name__}: {exc}"},
                    )
                    print(f"[QUARANTINE room_0c] {ep_dir.name}: {type(exc).__name__}: {exc}", flush=True)
                    continue
                if rep["passed"]:
                    passing_dirs.append(ep_dir)
                    print(
                        f"[ROOM-AUDIT PASS] {ep_dir.name}: human_pen={rep['worst_human_penetration_mm']}mm "
                        f"wrist_clr={rep['worst_active_wrist_clearance_mm']}mm "
                        f"obj_pen={rep['worst_moving_object_penetration_mm']}mm",
                        flush=True,
                    )
                else:
                    msg = "; ".join(rep["reasons"])
                    if a.quarantine_dir is not None:
                        a.quarantine_dir.mkdir(parents=True, exist_ok=True)
                        write_json(
                            a.quarantine_dir / f"{ep_dir.name}.json",
                            {"episode_id": ep_dir.name, "stage": "room_0c", "reason": msg, "evidence": rep},
                        )
                        print(f"[QUARANTINE room_0c] {ep_dir.name}: {msg}", flush=True)
                    else:
                        raise RuntimeError(f"Incremental room clearance failed for {ep_dir.name}: {msg}")
            if passing_dirs:
                updated = apply_room_package_to_episodes(frozen_pkg, passing_dirs)
                wired_dirs.extend(passing_dirs)
                print(f"[ROOM-AGENT FROZEN-WIRED] {tg}: wired {frozen_pkg.name} -> {updated}", flush=True)
            continue

        existing = [ep / "room_package.json" for ep in ep_dirs]
        reviewed = {Path(read_json(p)["room_dir"]).resolve() for p in existing if p.is_file()}
        if len(reviewed) > 1:
            raise ValueError(f"Task group {tg} refers to multiple measured rooms")
        prebuilt = next(iter(reviewed)) if reviewed else None
        target_pkg = rooms_out / f"{tg}_room_pkg"
        ctx_dir = rooms_out / f"{tg}_context"

        if (
            not a.rebuild
            and a.room_spec is None
            and prebuilt is not None
            and (prebuilt / "room_validation.json").is_file()
            and read_json(prebuilt / "room_validation.json").get("all_gates_passed") is True
        ):
            if target_pkg.resolve() != prebuilt.resolve():
                if target_pkg.exists():
                    shutil.rmtree(target_pkg)
                shutil.copytree(prebuilt, target_pkg)
                env_list = read_json(target_pkg / "environment.json")
                for entry in env_list:
                    entry["xml"] = str((target_pkg / Path(entry["xml"]).name).resolve())
                write_json(target_pkg / "environment.json", env_list)
            # Audit any newly added episodes that did not previously have room_package.json
            unwired = [ep for ep in ep_dirs if not (ep / "room_package.json").is_file()]
            ok_eps = [ep for ep in ep_dirs if (ep / "room_package.json").is_file()]
            for ep in unwired:
                rep = audit_episode_clearance(target_pkg, ep, out_dir=rooms_out / f"{tg}_incremental_audits")
                if rep["passed"]:
                    ok_eps.append(ep)
                elif a.quarantine_dir is not None:
                    a.quarantine_dir.mkdir(parents=True, exist_ok=True)
                    write_json(
                        a.quarantine_dir / f"{ep.name}.json",
                        {"episode_id": ep.name, "stage": "room_0c", "reason": "; ".join(rep["reasons"]), "evidence": rep},
                    )
                else:
                    raise RuntimeError(f"Incremental room clearance failed for {ep.name}: {rep['reasons']}")
            updated = apply_room_package_to_episodes(target_pkg, ok_eps)
            wired_dirs.extend(ok_eps)
            print(f"[ROOM-AGENT REUSED] {tg}: applied validated {prebuilt.name} -> {updated}", flush=True)
            continue

        sc = extract_scene_context(ep_dirs, ctx_dir)
        seed_spec = load_room_spec(a.room_spec) if a.room_spec else build_seed_room_spec_from_constraints(tg, sc)
        if seed_spec.room_id != target_pkg.name:
            raise ValueError(f"Room spec ID {seed_spec.room_id} does not match {target_pkg.name}")
        target_pkg.mkdir(parents=True, exist_ok=True)
        save_room_spec(seed_spec, target_pkg / "room_spec.json")
        compile_room_package(target_pkg / "room_spec.json", target_pkg, ctx_dir)

        if not a.no_codex and a.room_spec is None:
            _run_codex_room_refinement(target_pkg, ctx_dir, gpu_id=gpu_id)

        rep = audit_room_package(target_pkg, ctx_dir, gpu_id=gpu_id)
        if not rep.get("all_gates_passed"):
            raise RuntimeError(f"RoomPackage audit failed for {tg}: {json.dumps(rep, indent=2)}")
        updated = apply_room_package_to_episodes(target_pkg, ep_dirs)
        wired_dirs.extend(ep_dirs)
        print(f"[ROOM-AGENT BUILT & VERIFIED] {tg}: all 4 gates passed -> {updated}", flush=True)

    for ep_dir in wired_dirs:
        refresh_scene_proximity(ep_dir)
        generate_for_episode(ep_dir)


if __name__ == "__main__":
    main()
