#!/usr/bin/env python3
"""Unified incremental expansion orchestrator (Stage 0a -> 0b -> 0c -> 1 -> 2 -> 3 -> 4).

Expands an adopted immutable-baseline task cluster (e.g. 6 completed Joint V3.1 episodes) by adding
new raw monocular `.mp4` videos of the same semantic task/object/room:
  0a. Frozen-assets camera attach + canonical asset scale binding + P11 (`sol`) post-processing
  0b. Frozen metric `room_frame.json` + CoACD hull packaging (SHA-256 & scale gated)
  0c. Read-only clearance audit against frozen PBR `RoomPackage`
  1.  Stage A V3 whole-body retargeting (per-episode parallel + quarantine)
  2.  Unified Joint V3.1 wrench preload bridge & reset certifier gate
  3.  Stage B dynamics:
      - Tier 1: Zero-shot probe with frozen parent EMA checkpoint
      - Tier 2 (default): `sharded_warmstart` (<= 5 clips/shard, parallel multi-GPU DDP, v31 `policy_hold_cosine`, 0 forgetting on parent)
      - Tier 3 (optional): `joint_finetune` (parent + new clips in one policy with old-clip regression check)
  4.  Held-out s2+s3 strict-stable trajectory export, front-view MP4 rendering & atomic release promotion.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import socket
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
PIPELINE_DIR = REPO_ROOT / "pipeline"
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

from cluster_workspace import (  # noqa: E402
    BatchRequest,
    ClusterWorkspace,
    TrainingSpec,
)
from e2e_paths import (  # noqa: E402
    CARI4D_PYTHON,
    H2R_PYTHON,
    SM_PYTHON,
    TORCHRUN_BIN,
    UPSTREAM_RETARGET_CODE,
    human2robot_env,
    read_json,
    resolve_prior,
    sha256_file,
    supermimic_env,
    write_json,
)


def _bin(name: str, fallback: str) -> str:
    cand = REPO_ROOT / "bin" / name
    return str(cand) if cand.is_file() else fallback


def _run(cmd: list[str], *, env: dict[str, str], cwd: Path = REPO_ROOT) -> None:
    print(f"[EXEC] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, env=env, cwd=str(cwd), check=True)


def _alloc_free_port(preferred: int, used: set[int] | None = None) -> int:
    """Return ``preferred`` if positive, unbound and unused, else an OS-assigned free TCP port."""
    taken = used if used is not None else set()
    if preferred > 0 and preferred not in taken:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", preferred))
                taken.add(preferred)
                return preferred
            except OSError:
                pass
    for _ in range(32):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = int(s.getsockname()[1])
        if port not in taken:
            taken.add(port)
            return port
    raise RuntimeError("Could not allocate a free TCP port for torchrun master_port")


def _partition_shards(episodes: list[str], max_shard: int) -> list[list[str]]:
    eps = sorted(episodes)
    if not eps:
        return []
    n_shards = max(1, (len(eps) + max_shard - 1) // max_shard)
    base, rem = divmod(len(eps), n_shards)
    shards, idx = [], 0
    for i in range(n_shards):
        sz = base + (1 if i < rem else 0)
        shards.append(eps[idx : idx + sz])
        idx += sz
    return shards


def _discover_checkpoints(run_dir: Path, min_step: int = 1) -> list[str]:
    ckpt_root = run_dir / "checkpoints"
    if not ckpt_root.is_dir():
        return []
    found = []
    for d in sorted(ckpt_root.glob("step_*")):
        if not (d / "actor_ema.pt").is_file() or not (d / "world_model.pt").is_file():
            continue
        try:
            step = int(d.name.split("_")[1])
        except (IndexError, ValueError):
            continue
        if step >= min_step:
            found.append((step, d.name))
    found.sort()
    return [name for _, name in found]


def _next_model_attempt_dir(models_root: Path, base_arm: str) -> tuple[str, Path]:
    """Return an immutable attempt directory so retraining never overwrites prior checkpoints."""
    cand = models_root / base_arm
    if not (cand / "checkpoints").exists():
        return base_arm, cand
    idx = 2
    while True:
        arm_i = f"{base_arm}_a{idx}"
        cand_i = models_root / arm_i
        if not (cand_i / "checkpoints").exists():
            return arm_i, cand_i
        idx += 1


def _clear_stage_quarantine(qdir: Path, episodes: list[str]) -> None:
    """Clear stale quarantine markers before re-attempting episodes in a stage."""
    for ep in episodes:
        qp = qdir / f"{ep}.json"
        if qp.is_file():
            qp.unlink()


def _merge_handoff(main_path: Path, delta_path: Path) -> None:
    """Merge newly exported Stage 0a episodes into the batch's main cluster_handoff.json."""
    delta = read_json(delta_path)
    if not main_path.is_file():
        write_json(main_path, delta)
        return
    base = read_json(main_path)
    merged_eps = dict(base.get("episodes") or {})
    merged_eps.update(delta.get("episodes") or {})
    base["episodes"] = merged_eps
    base["episode_count"] = len(merged_eps)
    write_json(main_path, base)


def _next_release_id(ws: ClusterWorkspace) -> str:
    cur = ws.current_release_id()
    if cur.startswith("r") and cur[1:].isdigit():
        return f"r{int(cur[1:]) + 1:04d}"
    return f"r_{int(os.getpid())}"


def _finite_float(val: Any, default: float) -> float:
    if val is None:
        return default
    try:
        out = float(val)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _episode_val_s1_stats(ep: str, ep_row: dict[str, Any], report_cache: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Resolve validation-s1 stats for a published release row without touching held-out s2/s3."""
    ev = ep_row.get("eval_evidence") or {}
    v1 = ev.get("val_s1_stats")
    if isinstance(v1, dict) and v1:
        return v1
    rp = ev.get("report_6axis")
    if rp and Path(rp).is_file():
        if rp not in report_cache:
            try:
                report_cache[rp] = read_json(Path(rp))
            except Exception:
                report_cache[rp] = {}
        rep = report_cache.get(rp) or {}
        selected_map = rep.get("selected_ckpt") or {}
        producer = ep_row.get("producer") or {}
        prod_ckpt = producer.get("checkpoint")
        prod_arm = Path(str(producer.get("run_dir") or "")).name
        sweep_map = rep.get("sweep_s1") or {}
        ordered_arms = (
            [prod_arm] + [a for a in sweep_map if a != prod_arm]
            if prod_arm and prod_arm in sweep_map
            else list(sweep_map.keys())
        )
        for arm_name in ordered_arms:
            ck_map = sweep_map.get(arm_name)
            if not isinstance(ck_map, dict):
                continue
            ck = prod_ckpt if (prod_ckpt and prod_ckpt in ck_map) else selected_map.get(arm_name)
            if ck and isinstance(ck_map.get(ck), dict):
                ep_s1 = ((ck_map[ck] or {}).get("by_ep") or {}).get(ep)
                if isinstance(ep_s1, dict) and ep_s1:
                    return ep_s1
    return {}


def _gait_rank_key(stats: dict[str, Any]) -> tuple[float, float, float, float]:
    """NaN/None-safe monotone gait-quality ranking key (higher is strictly better)."""
    stab = _finite_float(stats.get("stable_sr", stats.get("strict_sr")), 0.0)
    sr = _finite_float(stats.get("sr", stats.get("success_rate")), 0.0)
    foot = _finite_float(stats.get("stance_foot_tilt_p95_deg"), 90.0)
    slip = _finite_float(stats.get("sole_slip_ms"), 10.0)
    return (stab, sr, -foot, -slip)


def expand_batch(
    ws: ClusterWorkspace,
    request: BatchRequest,
    training: TrainingSpec,
    *,
    plan_only: bool = False,
    from_stage: str = "reconstruct_0a",
    to_stage: str = "release_4",
    zero_shot_strict_floor: float = 0.15,
    zero_shot_raw_floor: float = 0.40,
    allow_partial_release: bool = False,
    allow_upgrade: bool = False,
    skip_render: bool = False,
) -> dict[str, Any]:
    stages_order = ("reconstruct_0a", "package_0b", "room_0c", "stage_a_v3", "bridge_pack", "stage_b", "release_4")
    lo, hi = stages_order.index(from_stage), stages_order.index(to_stage)
    if lo > hi:
        raise ValueError(f"to_stage {to_stage!r} precedes from_stage {from_stage!r}")
    active_stages = set(stages_order[lo : hi + 1])

    plan = ws.plan_batch(request, training, allow_upgrade=allow_upgrade)
    print(
        f"[PLAN] cluster={ws.root.name} batch={request.batch_id} "
        f"already_published={plan['already_published_count']} new={plan['new_episode_count']} "
        f"strategy={training.strategy}",
        flush=True,
    )
    if plan_only or plan["new_episode_count"] == 0:
        return {"plan": plan, "status": "plan_only" if plan_only else "nothing_to_do"}

    lock_doc = ws.verify_frozen_assets()
    lock_sha = lock_doc["lock_sha256"]
    bdir = ws.batch_dir(request.batch_id)
    qdir = bdir / "quarantine"
    qdir.mkdir(parents=True, exist_ok=True)
    meta = ws.meta()
    tg = str(meta["task_group"])
    family = str(meta["family"])
    obj_name = str(meta["object_name"])
    gpu_str = ",".join(str(g) for g in request.gpus)

    item_by_ep = {it["episode_id"]: it for it in plan["items"]}
    all_new_eps = [it["episode_id"] for it in plan["items"]]

    # ------------------------------------------------------------------
    # Stage 0a: Frozen-assets monocular video reconstruction
    # ------------------------------------------------------------------
    handoff_path = bdir / "cluster_handoff.json"
    family_prior = resolve_prior(family)
    mass_kg = float(family_prior.get("object_mass_kg", 0.80))
    if "reconstruct_0a" in active_stages:
        pending_0a = [
            ep for ep in all_new_eps
            if not ws.has_valid_receipt(request.batch_id, ep, "reconstruct_0a", item_by_ep[ep]["sha256"], lock_sha)
        ]
        if pending_0a:
            _clear_stage_quarantine(qdir, pending_0a)
            harness_0a = bdir / "harness_0a"
            harness_0a.mkdir(parents=True, exist_ok=True)
            case_suffix = hashlib.sha256(",".join(sorted(pending_0a)).encode("utf-8")).hexdigest()[:8]
            case_id = f"{meta['cluster_id']}_{request.batch_id}_{case_suffix}"
            delta_handoff = bdir / f"cluster_handoff_{case_suffix}.json"
            resume_flag = (harness_0a / "execution" / case_id / "launch.json").is_file()
            export_script = UPSTREAM_RETARGET_CODE / "scripts" / "run_cluster_and_export.py"
            cmd = [
                _bin("py-recon", CARI4D_PYTHON),
                str(export_script),
                "--task-group", tg,
                "--case-id", case_id,
                "--family", family,
                "--object-name", obj_name,
                "--mass-kg", f"{mass_kg:.4g}",
                "--frozen-assets", str(ws.asset_lock_path),
                "--videos", *[item_by_ep[ep]["source_video"] for ep in pending_0a],
                "--ids", ",".join(pending_0a),
                "--gpu", gpu_str,
                "--harness-root", str(harness_0a),
                "--video-backend", request.video_backend,
                "--video-model", request.video_model,
                "--video-effort", request.video_effort,
                "--allow-dirty",
                "--out-handoff", str(delta_handoff),
            ]
            if resume_flag:
                cmd.append("--resume")
            env_0a = {
                **os.environ,
                "A3_E2E_WORK_ROOT": str(ws.root),
                "OBJ_RETARGET_AGY_MODEL": os.environ.get("OBJ_RETARGET_AGY_MODEL", "gemini-4-neon-xhigh"),
                "OBJ_RETARGET_AGY_EFFORT": os.environ.get("OBJ_RETARGET_AGY_EFFORT", "xhigh"),
            }
            _run(cmd, env=env_0a, cwd=UPSTREAM_RETARGET_CODE)
            if delta_handoff.is_file():
                _merge_handoff(handoff_path, delta_handoff)

        if handoff_path.is_file():
            hdoc = read_json(handoff_path)
            for ep in all_new_eps:
                ep_row = (hdoc.get("episodes") or {}).get(ep)
                if ep_row and Path(ep_row["delivery_json"]).is_file():
                    ws.record_receipt(
                        request.batch_id, ep, "reconstruct_0a",
                        video_sha256=item_by_ep[ep]["sha256"],
                        lock_sha256=lock_sha,
                        outputs={"delivery_json": ep_row["delivery_json"]},
                    )
                elif not ws.has_valid_receipt(request.batch_id, ep, "reconstruct_0a", item_by_ep[ep]["sha256"], lock_sha):
                    ws.quarantine_episode(request.batch_id, ep, "reconstruct_0a", "missing delivery after Stage 0a")

    # Determine episodes surviving 0a
    eps_after_0a = [
        ep for ep in all_new_eps
        if ws.has_valid_receipt(request.batch_id, ep, "reconstruct_0a", item_by_ep[ep]["sha256"], lock_sha)
    ]

    # ------------------------------------------------------------------
    # Stage 0b: Frozen metric room_frame + CoACD packaging
    # ------------------------------------------------------------------
    tasks_dir = ws.root / "tasks_shared"
    if "package_0b" in active_stages and eps_after_0a:
        pending_0b = [
            ep for ep in eps_after_0a
            if not ws.has_valid_receipt(request.batch_id, ep, "package_0b", item_by_ep[ep]["sha256"], lock_sha)
        ]
        if pending_0b:
            _clear_stage_quarantine(qdir, pending_0b)
            env_0b = {
                **human2robot_env(),
                "A3_E2E_WORK_ROOT": str(ws.root),
                "A3_TASKS_DIR": str(tasks_dir),
                "A3_CLUSTER_HANDOFF": str(handoff_path),
            }
            _run(
                [
                    _bin("py-retarget", H2R_PYTHON),
                    str(PIPELINE_DIR / "step0_package_human_task.py"),
                    "--no-evidence",
                    "--cluster-handoff", str(handoff_path),
                    "--frozen-lock", str(ws.asset_lock_path),
                    "--tasks-dir", str(tasks_dir),
                    "--episodes", *pending_0b,
                    "--skip-existing",
                    "--quarantine-dir", str(qdir),
                ],
                env=env_0b,
            )
            for ep in pending_0b:
                human_p = tasks_dir / ep / "input" / "human.npz"
                obj_p = tasks_dir / ep / "input" / "object.npz"
                vis_p = tasks_dir / ep / "assets" / "object_visual.obj"
                t_p = tasks_dir / ep / "task.json"
                prov_p = tasks_dir / ep / "input_provenance.json"
                if (
                    human_p.is_file()
                    and obj_p.is_file()
                    and vis_p.is_file()
                    and t_p.is_file()
                    and prov_p.is_file()
                    and not (qdir / f"{ep}.json").is_file()
                ):
                    # Hash immutable Stage 0b artifacts only; Stage 0c owns wired task.json & provenance.
                    ws.record_receipt(
                        request.batch_id, ep, "package_0b",
                        video_sha256=item_by_ep[ep]["sha256"],
                        lock_sha256=lock_sha,
                        outputs={
                            "human_npz": str(human_p),
                            "object_npz": str(obj_p),
                            "object_visual_obj": str(vis_p),
                        },
                    )
                elif not (qdir / f"{ep}.json").is_file():
                    ws.quarantine_episode(request.batch_id, ep, "package_0b", "missing packaged Stage 0b outputs")

    eps_after_0b = [
        ep for ep in eps_after_0a
        if ws.has_valid_receipt(request.batch_id, ep, "package_0b", item_by_ep[ep]["sha256"], lock_sha)
    ]

    # ------------------------------------------------------------------
    # Stage 0c: Read-only clearance audit against frozen PBR RoomPackage
    # ------------------------------------------------------------------
    if "room_0c" in active_stages and eps_after_0b:
        pending_0c = [
            ep for ep in eps_after_0b
            if not ws.has_valid_receipt(request.batch_id, ep, "room_0c", item_by_ep[ep]["sha256"], lock_sha)
        ]
        if pending_0c:
            _clear_stage_quarantine(qdir, pending_0c)
            env_0c = {
                **human2robot_env(),
                "A3_E2E_WORK_ROOT": str(ws.root),
                "A3_TASKS_DIR": str(tasks_dir),
            }
            _run(
                [
                    _bin("py-retarget", H2R_PYTHON),
                    str(PIPELINE_DIR / "step0b_build_room_scene_agent.py"),
                    "--tasks-dir", str(tasks_dir),
                    "--rooms-out", str(bdir / "room_audits"),
                    "--frozen-room-pkg", lock_doc["room_pkg"]["room_dir"],
                    "--audit-out", str(bdir / "room_audits"),
                    "--quarantine-dir", str(qdir),
                    "--episodes", *pending_0c,
                ],
                env=env_0c,
            )
            for ep in pending_0c:
                rp_p = tasks_dir / ep / "room_package.json"
                t_p = tasks_dir / ep / "task.json"
                prov_p = tasks_dir / ep / "input_provenance.json"
                if rp_p.is_file() and t_p.is_file() and prov_p.is_file() and not (qdir / f"{ep}.json").is_file():
                    ws.record_receipt(
                        request.batch_id, ep, "room_0c",
                        video_sha256=item_by_ep[ep]["sha256"],
                        lock_sha256=lock_sha,
                        outputs={
                            "room_package": str(rp_p),
                            "task_json": str(t_p),
                            "provenance": str(prov_p),
                        },
                    )
                elif not (qdir / f"{ep}.json").is_file():
                    ws.quarantine_episode(request.batch_id, ep, "room_0c", "missing wired Stage 0c outputs")

    eps_after_0c = [
        ep for ep in eps_after_0b
        if ws.has_valid_receipt(request.batch_id, ep, "room_0c", item_by_ep[ep]["sha256"], lock_sha)
    ]

    # ------------------------------------------------------------------
    # Stage 1: Stage A V3 whole-body retargeting
    # ------------------------------------------------------------------
    stage_a_dir = ws.root / "stage_a_v3"
    if "stage_a_v3" in active_stages and eps_after_0c:
        pending_1 = [
            ep for ep in eps_after_0c
            if not ws.has_valid_receipt(request.batch_id, ep, "stage_a_v3", item_by_ep[ep]["sha256"], lock_sha)
        ]
        if pending_1:
            _clear_stage_quarantine(qdir, pending_1)
            env_1 = {
                **human2robot_env(),
                "A3_E2E_WORK_ROOT": str(ws.root),
                "A3_TASKS_DIR": str(tasks_dir),
            }
            _run(
                [
                    _bin("py-retarget", H2R_PYTHON),
                    str(PIPELINE_DIR / "step1_retarget_stage_a.py"),
                    "--out-root", str(stage_a_dir),
                    "--episodes", *pending_1,
                    "--parallel-episodes", str(min(12, len(pending_1))),
                    "--skip-existing",
                    "--allow-partial",
                    "--quarantine-dir", str(qdir),
                ],
                env=env_1,
            )
            for ep in pending_1:
                rep_p = stage_a_dir / ep / "report.json"
                ref_p = stage_a_dir / ep / "reference_50hz" / "motion_50hz.npz"
                if rep_p.is_file() and ref_p.is_file() and not (qdir / f"{ep}.json").is_file():
                    ws.record_receipt(
                        request.batch_id, ep, "stage_a_v3",
                        video_sha256=item_by_ep[ep]["sha256"],
                        lock_sha256=lock_sha,
                        outputs={"report": str(rep_p), "motion_50hz": str(ref_p)},
                    )
                elif not (qdir / f"{ep}.json").is_file():
                    ws.quarantine_episode(request.batch_id, ep, "stage_a_v3", "missing Stage A V3 outputs")

    eps_after_1 = [
        ep for ep in eps_after_0c
        if ws.has_valid_receipt(request.batch_id, ep, "stage_a_v3", item_by_ep[ep]["sha256"], lock_sha)
    ]

    # ------------------------------------------------------------------
    # Stage 2: Joint V3.1 Unified Bridge pack + strict reset/CPU gate
    # ------------------------------------------------------------------
    clips_dir = ws.root / "clips"
    batch_suite_path = bdir / "admitted_new_suite.json"
    if "bridge_pack" in active_stages and eps_after_1:
        pending_2 = [
            ep for ep in eps_after_1
            if not ws.has_valid_receipt(request.batch_id, ep, "bridge_pack", item_by_ep[ep]["sha256"], lock_sha)
        ]
        if pending_2:
            _clear_stage_quarantine(qdir, pending_2)
            env_2 = {
                **supermimic_env(ws.root / "eval"),
                "A3_E2E_WORK_ROOT": str(ws.root),
                "A3_TASKS_DIR": str(tasks_dir),
            }
            _run(
                [
                    _bin("py-supermimic", SM_PYTHON),
                    str(PIPELINE_DIR / "pack_joint_v3_clips.py"),
                    "--stage-a-dir", str(stage_a_dir),
                    "--tasks-dir", str(tasks_dir),
                    "--out-dir", str(clips_dir),
                    "--episodes", *pending_2,
                    "--suite-out", str(batch_suite_path),
                    "--suite-name", f"{tg}_{request.batch_id}_new",
                    "--skip-existing",
                    "--strict-gate",
                    "--quarantine-dir", str(qdir),
                ],
                env=env_2,
            )
            for ep in pending_2:
                cp = clips_dir / ep / "clip.json"
                mp = clips_dir / ep / "motion_objwm.npz"
                if cp.is_file() and mp.is_file() and not (qdir / f"{ep}.json").is_file():
                    ws.record_receipt(
                        request.batch_id, ep, "bridge_pack",
                        video_sha256=item_by_ep[ep]["sha256"],
                        lock_sha256=lock_sha,
                        outputs={"clip_json": str(cp), "motion_objwm": str(mp)},
                    )
                elif not (qdir / f"{ep}.json").is_file():
                    ws.quarantine_episode(request.batch_id, ep, "bridge_pack", "missing Stage 2 bridge outputs")

    cur_ds_snapshot = ws.current_dataset()
    admitted_new = [
        ep for ep in eps_after_1
        if ws.has_valid_receipt(request.batch_id, ep, "bridge_pack", item_by_ep[ep]["sha256"], lock_sha)
    ]
    if allow_upgrade and from_stage in ("stage_b", "release_4"):
        for ep in all_new_eps:
            if ep in admitted_new or not item_by_ep[ep].get("is_upgrade"):
                continue
            pub_row = (cur_ds_snapshot.get("episodes") or {}).get(ep) or {}
            pub_clip = pub_row.get("clip_json")
            if (
                pub_row.get("origin") != "adopted_baseline"
                and pub_row.get("source_video_sha256") == item_by_ep[ep]["sha256"]
                and pub_clip
                and Path(pub_clip).is_file()
            ):
                admitted_new.append(ep)
        admitted_new = sorted(admitted_new)

    def _clip_json_for(ep: str) -> str:
        local_cp = clips_dir / ep / "clip.json"
        if local_cp.is_file():
            return str(local_cp.resolve())
        pub_cp = ((cur_ds_snapshot.get("episodes") or {}).get(ep) or {}).get("clip_json")
        if pub_cp and Path(pub_cp).is_file():
            return str(Path(pub_cp).resolve())
        return str(local_cp.resolve())

    # ------------------------------------------------------------------
    # Stage 3: Dynamics (Zero-shot Probe -> sharded_warmstart / joint_finetune)
    # ------------------------------------------------------------------
    eval_root = ws.root / "eval"
    cache_root = ws.root / "eval" / "cache"
    eval_root.mkdir(parents=True, exist_ok=True)
    sm_env = {**supermimic_env(eval_root), "A3_E2E_WORK_ROOT": str(ws.root)}

    def _record_stage_b_win(ep: str, ex_meta: dict[str, Any]) -> None:
        ws.record_receipt(
            request.batch_id, ep, "stage_b",
            video_sha256=item_by_ep[ep]["sha256"],
            lock_sha256=lock_sha,
            outputs={
                "strict_trajectory_npz": ex_meta["trajectory_npz"],
                "report_6axis": ex_meta["report_6axis"],
            },
            metrics=ex_meta,
        )

    if "stage_b" in active_stages and admitted_new:
        pending_3 = [
            ep for ep in admitted_new
            if not ws.has_valid_receipt(request.batch_id, ep, "stage_b", item_by_ep[ep]["sha256"], lock_sha)
        ]
        if pending_3:
            _clear_stage_quarantine(qdir, pending_3)
            base_b = lock_doc["base_stage_b"]
            parent_run = Path(base_b["run_dir"])
            parent_ckpt = str(base_b["checkpoint"])
            parent_ckpt_dir = Path(training.init_from).resolve() if training.init_from else Path(base_b["checkpoint_dir"])

            def _select_replay_anchors(exclude_eps: set[str], need: int) -> list[tuple[str, str]]:
                """Pick up to `need` high-StrictSR published clips as training-only WM replay anchors,
                balancing left-hand, right-hand, and bimanual grasps when available."""
                if need <= 0:
                    return []
                cur_ds = ws.current_dataset()
                rep_cache: dict[str, dict[str, Any]] = {}
                cands: list[tuple[str, float, float, str, str]] = []
                for ep_id, meta in cur_ds.get("episodes", {}).items():
                    if ep_id in exclude_eps:
                        continue
                    cpath = str(meta.get("clip_json", ""))
                    if not cpath or not Path(cpath).is_file():
                        continue
                    # Rank replay anchors purely on validation-s1 stats (never held-out s2/s3).
                    v1 = _episode_val_s1_stats(ep_id, meta, rep_cache)
                    stab = _finite_float(v1.get("stable_sr", v1.get("strict_sr")), 0.0)
                    sr = _finite_float(v1.get("sr", v1.get("success_rate")), 0.0)
                    # Classify handedness bucket from motion_objwm.npz for balanced replay diversity
                    bucket = "other"
                    mp = Path(cpath).parent / "motion_objwm.npz"
                    if mp.is_file():
                        try:
                            import numpy as _np
                            with _np.load(mp) as _m:
                                if "contact_phase" in _m:
                                    _cp = _m["contact_phase"]
                                    hl_m = _cp[:, 0] > 0.5
                                    hr_m = _cp[:, 1] > 0.5
                                    if bool((hl_m & hr_m).any()):
                                        bucket = "bi"
                                    elif bool(hl_m.any()) and not bool(hr_m.any()):
                                        bucket = "L"
                                    elif bool(hr_m.any()) and not bool(hl_m.any()):
                                        bucket = "R"
                                    elif bool(hl_m.any()) and bool(hr_m.any()):
                                        bucket = "L" if int(hl_m.sum()) >= int(hr_m.sum()) else "R"
                        except Exception:
                            pass
                    cands.append((ep_id, stab, sr, bucket, str(Path(cpath).resolve())))
                cands.sort(key=lambda x: (-x[1], -x[2], x[0]))
                picked: list[tuple[str, str]] = []
                used_ids: set[str] = set()
                # Round-robin across handedness buckets first so L/R/bi are all anchored
                for b in ("L", "R", "bi", "other"):
                    if len(picked) >= need:
                        break
                    for ep_id, _, _, bk, cpath in cands:
                        if bk == b and ep_id not in used_ids:
                            picked.append((ep_id, cpath))
                            used_ids.add(ep_id)
                            break
                for ep_id, _, _, _, cpath in cands:
                    if len(picked) >= need:
                        break
                    if ep_id not in used_ids:
                        picked.append((ep_id, cpath))
                        used_ids.add(ep_id)
                return picked

            remaining_for_train = list(pending_3)

            # Tier 1: Validation-only (seed 1) zero-shot parent EMA screen, then clean held-out s2+s3 eval
            if training.probe_parent_first or training.strategy == "probe_only":
                probe_s1_manifest = bdir / "probe_new_clips_s1.json"
                write_json(probe_s1_manifest, {ep: _clip_json_for(ep) for ep in pending_3})
                probe_s1_report_p = bdir / "probe_parent_s1_6axis.json"
                _run(
                    [
                        _bin("py-supermimic", SM_PYTHON),
                        str(PIPELINE_DIR / "eval_joint_v3_6axis.py"),
                        "--suite", "custom",
                        "--clips-manifest", str(probe_s1_manifest),
                        "--eval-root", str(eval_root),
                        "--cache-root", str(cache_root),
                        "--seeds", "1",
                        "--arms", f"parent_zs:{parent_run}:FIXED={parent_ckpt}",
                        "--out-json", str(probe_s1_report_p),
                        "--gpus", gpu_str,
                        "--no-videos",
                    ],
                    env=sm_env,
                )
                probe_s1_rep = read_json(probe_s1_report_p)
                by_ep_s1 = probe_s1_rep["arms"]["parent_zs"]["by_ep"]
                zs_candidates: list[str] = []
                still_need: list[str] = []
                for ep in pending_3:
                    st1 = by_ep_s1[ep]
                    if st1["stable_sr"] >= zero_shot_strict_floor and st1["sr"] >= zero_shot_raw_floor:
                        zs_candidates.append(ep)
                    else:
                        still_need.append(ep)

                if zs_candidates:
                    zs_manifest = bdir / "probe_zs_heldout_clips.json"
                    write_json(zs_manifest, {ep: _clip_json_for(ep) for ep in zs_candidates})
                    probe_report_p = bdir / "probe_parent_6axis.json"
                    probe_export_dir = bdir / "exports_parent_zeroshot"
                    _run(
                        [
                            _bin("py-supermimic", SM_PYTHON),
                            str(PIPELINE_DIR / "eval_joint_v3_6axis.py"),
                            "--suite", "custom",
                            "--clips-manifest", str(zs_manifest),
                            "--eval-root", str(eval_root),
                            "--cache-root", str(cache_root),
                            "--seeds", "2,3",
                            "--export-strict-dir", str(probe_export_dir),
                            "--arms", f"parent_zs:{parent_run}:FIXED={parent_ckpt}",
                            "--out-json", str(probe_report_p),
                            "--gpus", gpu_str,
                            "--no-videos",
                        ],
                        env=sm_env,
                    )
                    probe_rep = read_json(probe_report_p)
                    by_ep = probe_rep["arms"]["parent_zs"]["by_ep"]
                    exp_map = probe_rep.get("strict_exports", {}).get("parent_zs", {})
                    for ep in zs_candidates:
                        stats = by_ep[ep]
                        if exp_map.get(ep, {}).get("qualified"):
                            ex_meta = {
                                **exp_map[ep],
                                "selection_mode": "parent_zeroshot",
                                "val_s1_stats": by_ep_s1[ep],
                                "heldout_stats": stats,
                                "report_6axis": str(probe_report_p.resolve()),
                            }
                            _record_stage_b_win(ep, ex_meta)
                            print(
                                f"[ZERO-SHOT PASS] {ep}: s1_Stab={by_ep_s1[ep]['stable_sr']*100:.1f}% -> "
                                f"s2+s3 SR={stats['sr']*100:.1f}% StrictSR={stats['stable_sr']*100:.1f}%",
                                flush=True,
                            )
                        else:
                            # Do not feed held-out s2/s3 failure back into warm-start training.
                            ws.quarantine_episode(
                                request.batch_id, ep, "stage_b",
                                f"0 strict-stable worlds on s2+s3 after s1 zero-shot commit "
                                f"(raw SR={_finite_float(stats.get('sr'), 0.0)*100:.1f}%)",
                                evidence=stats,
                            )

                remaining_for_train = still_need
                if training.strategy == "probe_only":
                    for ep in remaining_for_train:
                        ws.quarantine_episode(
                            request.batch_id, ep, "stage_b",
                            "failed parent zero-shot probe under strategy=probe_only",
                            evidence={"validation_s1": by_ep_s1.get(ep)},
                        )

            # Tier 2: Default `sharded_warmstart` (<=5 clips/shard in parallel from parent EMA, v31 policy_hold_cosine)
            if remaining_for_train and training.strategy == "sharded_warmstart":
                shards = _partition_shards(remaining_for_train, training.max_shard_clips)
                gpus_all = list(request.gpus)
                n_sh = len(shards)
                gpus_per_shard = max(1, len(gpus_all) // n_sh)
                _used_ports: set[int] = set()
                shard_ports = [_alloc_free_port(29650 + i * 7, _used_ports) for i in range(n_sh)]

                def _train_shard(shard_idx: int, shard_eps: list[str]) -> tuple[str, Path, list[str]]:
                    base_arm = f"{tg}_{request.batch_id}_shard{shard_idx}"
                    arm_name, run_out = _next_model_attempt_dir(ws.root / "models", base_arm)
                    suite_p = bdir / f"{arm_name}_suite.json"
                    eval_clips = [_clip_json_for(ep) for ep in shard_eps]
                    write_json(suite_p, {
                        "schema": "supermimic-objwm-a3-suite/v1",
                        "suite": arm_name,
                        "clips": eval_clips,
                    })
                    # For small polish shards (< min_train_shard_clips), add mastered training-only
                    # replay anchors from CURRENT release to prevent World-Model buffer collapse;
                    # evaluation & qualification remain strictly on `shard_eps` via `suite_p`.
                    anchor_need = max(0, int(training.min_train_shard_clips) - len(shard_eps))
                    anchors = _select_replay_anchors(set(shard_eps), anchor_need)
                    train_suite_p = suite_p
                    eff_wm_lr = float(training.wm_lr)
                    if anchors:
                        train_suite_p = bdir / f"{arm_name}_train_suite.json"
                        write_json(train_suite_p, {
                            "schema": "supermimic-objwm-a3-suite/v1",
                            "suite": f"{arm_name}_anchored",
                            "clips": eval_clips + [cp for _, cp in anchors],
                            "replay_anchors": [ep for ep, _ in anchors],
                        })
                        if len(shard_eps) <= 3:
                            eff_wm_lr = min(eff_wm_lr, 8e-5)
                        print(
                            f"[REPLAY ANCHORS] {arm_name}: training {shard_eps} + anchors {[ep for ep, _ in anchors]} "
                            f"(wm_lr={eff_wm_lr}, init_from={parent_ckpt_dir.name})",
                            flush=True,
                        )
                    shard_gpus = gpus_all[shard_idx * gpus_per_shard : (shard_idx + 1) * gpus_per_shard]
                    if not shard_gpus:
                        shard_gpus = [gpus_all[shard_idx % len(gpus_all)]]
                    port = shard_ports[shard_idx]
                    env_sh = {**sm_env, "CUDA_VISIBLE_DEVICES": ",".join(str(g) for g in shard_gpus)}
                    cmd = [
                        _bin("torchrun-supermimic", TORCHRUN_BIN),
                        "--standalone",
                        f"--nproc_per_node={len(shard_gpus)}",
                        f"--master_port={port}",
                        "-m", "supermimic.scripts.train_objwm_a3",
                        "--clip", str(train_suite_p),
                        "--out", str(run_out),
                        "--recipe", "universal_v3",
                        "--sampling-mode", "return",
                        "--init-from", str(parent_ckpt_dir),
                        "--init-mode", training.init_mode,
                        "--init-actor-source", "ema" if training.init_actor_from_ema else "online",
                        "--init-critic", training.init_critic,
                        "--lr-schedule", training.lr_schedule,
                        "--lr-hold-frac", str(training.lr_hold_frac),
                        "--lr-min-ratio", str(training.lr_min_ratio),
                        "--policy-lr", str(training.policy_lr),
                        "--wm-lr", str(eff_wm_lr),
                        "--policy-horizon", "32",
                        "--wm-horizon", "8",
                        "--max-iterations", str(training.max_iterations),
                        "--save-interval", str(training.save_interval),
                        "--snapshot-every", str(training.save_interval),
                        "--num-envs", str(training.num_envs),
                        "--minutes", str(training.minutes),
                        "--seed", str(100 + shard_idx),
                    ]
                    if training.warmstart_norm_count_cap is not None:
                        cmd += ["--warmstart-norm-count-cap", str(training.warmstart_norm_count_cap)]
                    _run(cmd, env=env_sh)
                    return arm_name, run_out, shard_eps

                with ThreadPoolExecutor(max_workers=len(shards)) as pool:
                    futs = [pool.submit(_train_shard, i, sh) for i, sh in enumerate(shards)]
                    trained_shards = [f.result() for f in futs]

                for arm_name, run_out, shard_eps in trained_shards:
                    ckpts = _discover_checkpoints(run_out, min_step=1)
                    if not ckpts:
                        raise RuntimeError(f"No checkpoints produced in {run_out}")
                    suite_p = bdir / f"{arm_name}_suite.json"
                    rep_p = bdir / f"{arm_name}_6axis.json"
                    exp_dir = bdir / f"exports_{arm_name}"
                    _run(
                        [
                            _bin("py-supermimic", SM_PYTHON),
                            str(PIPELINE_DIR / "eval_joint_v3_6axis.py"),
                            "--suite", "custom",
                            "--clips-manifest", str(suite_p),
                            "--eval-root", str(eval_root),
                            "--cache-root", str(cache_root),
                            "--export-strict-dir", str(exp_dir),
                            "--select-by", "worst_clip_strict_sr",
                            "--arms", f"{arm_name}:{run_out}:{','.join(ckpts)}",
                            "--out-json", str(rep_p),
                            "--gpus", gpu_str,
                            "--no-videos",
                        ],
                        env=sm_env,
                    )
                    rep = read_json(rep_p)
                    by_ep = rep["arms"][arm_name]["by_ep"]
                    exp_map = rep.get("strict_exports", {}).get(arm_name, {})
                    selected_shard_ckpt = (rep.get("selected_ckpt") or {}).get(arm_name)
                    sweep_s1 = (rep.get("sweep_s1") or {}).get(arm_name, {})
                    for ep in shard_eps:
                        # Leakage-free per-episode checkpoint selection decided PURELY on validation s1
                        # BEFORE consulting held-out s2/s3 results. Once an episode commits to its s1
                        # checkpoint, it is evaluated once on untouched s2/s3 with no held-out fallback.
                        shard_ep_s1 = ((sweep_s1.get(selected_shard_ckpt or "") or {}).get("by_ep") or {}).get(ep) or {}
                        shard_ep_s1_stab = _finite_float(shard_ep_s1.get("stable_sr"), 0.0)
                        shard_ep_s1_sr = _finite_float(shard_ep_s1.get("sr"), 0.0)
                        best_ep_ckpt = None
                        best_ep_s1: dict[str, Any] = {}
                        best_ep_key = (-1.0, -1.0, -1.0)
                        for ck_name, ck_row in sweep_s1.items():
                            ep_s1 = (ck_row.get("by_ep") or {}).get(ep)
                            if not ep_s1:
                                continue
                            key = (
                                _finite_float(ep_s1.get("stable_sr"), 0.0),
                                _finite_float(ep_s1.get("sr"), 0.0),
                                _finite_float(ep_s1.get("cf"), 0.0),
                            )
                            if key > best_ep_key:
                                best_ep_key = key
                                best_ep_ckpt = ck_name
                                best_ep_s1 = ep_s1
                        use_ep_s1_ckpt = (
                            best_ep_ckpt is not None
                            and best_ep_ckpt != selected_shard_ckpt
                            and (
                                (shard_ep_s1_stab == 0.0 and (best_ep_key[0] > 0.0 or (shard_ep_s1_sr < 0.30 and best_ep_key[1] >= 0.30)))
                                or (best_ep_key[0] >= shard_ep_s1_stab + 0.15)
                            )
                        )
                        if use_ep_s1_ckpt:
                            ep_arm = f"{arm_name}_ep_{ep}"
                            ep_manifest = bdir / f"{ep_arm}_clip.json"
                            write_json(ep_manifest, {ep: _clip_json_for(ep)})
                            ep_rep_p = bdir / f"{ep_arm}_6axis.json"
                            ep_exp_dir = bdir / f"exports_{ep_arm}"
                            print(
                                f"[PER-EP S1 PICK] {ep}: committing to validation-s1 best {best_ep_ckpt} "
                                f"(s1 Stab={best_ep_key[0]*100:.1f}% vs shard {selected_shard_ckpt} {shard_ep_s1_stab*100:.1f}%, "
                                f"SR={best_ep_key[1]*100:.1f}%) for held-out s2+s3",
                                flush=True,
                            )
                            _run(
                                [
                                    _bin("py-supermimic", SM_PYTHON),
                                    str(PIPELINE_DIR / "eval_joint_v3_6axis.py"),
                                    "--suite", "custom",
                                    "--clips-manifest", str(ep_manifest),
                                    "--eval-root", str(eval_root),
                                    "--cache-root", str(cache_root),
                                    "--seeds", "2,3",
                                    "--export-strict-dir", str(ep_exp_dir),
                                    "--arms", f"{ep_arm}:{run_out}:FIXED={best_ep_ckpt}",
                                    "--out-json", str(ep_rep_p),
                                    "--gpus", gpu_str,
                                    "--no-videos",
                                ],
                                env=sm_env,
                            )
                            ep_rep = read_json(ep_rep_p)
                            ep_exp = (ep_rep.get("strict_exports") or {}).get(ep_arm, {}).get(ep, {})
                            ep_stats = (ep_rep.get("arms") or {}).get(ep_arm, {}).get("by_ep", {}).get(ep, {})
                            if ep_exp.get("qualified"):
                                _record_stage_b_win(
                                    ep,
                                    {
                                        **ep_exp,
                                        "selection_mode": "sharded_warmstart_ep_s1_ckpt",
                                        "val_s1_stats": best_ep_s1,
                                        "heldout_stats": ep_stats,
                                        "report_6axis": str(ep_rep_p.resolve()),
                                    },
                                )
                            else:
                                ws.quarantine_episode(
                                    request.batch_id, ep, "stage_b",
                                    f"0 strict-stable worlds on s2+s3 at validation-s1 ckpt {best_ep_ckpt} "
                                    f"(raw SR={_finite_float(ep_stats.get('sr'), 0.0)*100:.1f}%)",
                                    evidence=ep_stats,
                                )
                        elif bool(exp_map.get(ep, {}).get("qualified")):
                            _record_stage_b_win(
                                ep,
                                {
                                    **exp_map[ep],
                                    "selection_mode": "sharded_warmstart",
                                    "val_s1_stats": shard_ep_s1,
                                    "heldout_stats": by_ep[ep],
                                    "report_6axis": str(rep_p.resolve()),
                                },
                            )
                        else:
                            ws.quarantine_episode(
                                request.batch_id, ep, "stage_b",
                                f"0 strict-stable worlds on s2+s3 (raw SR={_finite_float(by_ep[ep].get('sr'), 0.0)*100:.1f}%)",
                                evidence=by_ep[ep],
                            )

            # Tier 3: Optional `joint_finetune` (parent old clips + all admitted new clips in one policy)
            elif remaining_for_train and training.strategy == "joint_finetune":
                cur_ds = ws.current_dataset()
                old_eps = sorted(cur_ds["episodes"].keys())
                old_clip_paths = [cur_ds["episodes"][ep]["clip_json"] for ep in old_eps]
                new_only = [ep for ep in admitted_new if ep not in cur_ds["episodes"]]
                new_clip_paths = [str((clips_dir / ep / "clip.json").resolve()) for ep in new_only]
                base_arm = f"{tg}_{request.batch_id}_joint{len(old_clip_paths) + len(new_clip_paths)}"
                arm_name, run_out = _next_model_attempt_dir(ws.root / "models", base_arm)
                joint_suite = bdir / f"{arm_name}_suite.json"
                write_json(joint_suite, {
                    "schema": "supermimic-objwm-a3-suite/v1",
                    "suite": arm_name,
                    "clips": old_clip_paths + new_clip_paths,
                })
                env_j = {**sm_env, "CUDA_VISIBLE_DEVICES": gpu_str}
                cmd = [
                    _bin("torchrun-supermimic", TORCHRUN_BIN),
                    "--standalone",
                    f"--nproc_per_node={len(request.gpus)}",
                    f"--master_port={_alloc_free_port(29680)}",
                    "-m", "supermimic.scripts.train_objwm_a3",
                    "--clip", str(joint_suite),
                    "--out", str(run_out),
                    "--recipe", "universal_v3",
                    "--sampling-mode", "return",
                    "--init-from", str(parent_ckpt_dir),
                    "--init-mode", training.init_mode,
                    "--init-actor-source", "ema" if training.init_actor_from_ema else "online",
                    "--init-critic", training.init_critic,
                    "--lr-schedule", training.lr_schedule,
                    "--lr-hold-frac", str(training.lr_hold_frac),
                    "--lr-min-ratio", str(training.lr_min_ratio),
                    "--policy-lr", str(training.policy_lr),
                    "--wm-lr", str(training.wm_lr),
                    "--policy-horizon", "32",
                    "--wm-horizon", "8",
                    "--max-iterations", str(max(training.max_iterations, 60000)),
                    "--save-interval", str(training.save_interval),
                    "--snapshot-every", str(training.save_interval),
                    "--num-envs", str(training.num_envs),
                    "--minutes", str(max(training.minutes, 150.0)),
                    "--seed", "0",
                ]
                if training.warmstart_norm_count_cap is not None:
                    cmd += ["--warmstart-norm-count-cap", str(training.warmstart_norm_count_cap)]
                _run(cmd, env=env_j)

                ckpts = _discover_checkpoints(run_out, min_step=1)
                if not ckpts:
                    raise RuntimeError(f"No checkpoints produced in {run_out}")
                rep_p = bdir / f"{arm_name}_6axis.json"
                exp_dir = bdir / f"exports_{arm_name}"
                _run(
                    [
                        _bin("py-supermimic", SM_PYTHON),
                        str(PIPELINE_DIR / "eval_joint_v3_6axis.py"),
                        "--suite", "custom",
                        "--clips-manifest", str(joint_suite),
                        "--eval-root", str(eval_root),
                        "--cache-root", str(cache_root),
                        "--export-strict-dir", str(exp_dir),
                        "--select-by", "worst_clip_strict_sr",
                        "--parent", "parent_ref",
                        "--arms", f"parent_ref:{parent_run}:FIXED={parent_ckpt}", f"{arm_name}:{run_out}:{','.join(ckpts)}",
                        "--out-json", str(rep_p),
                        "--gpus", gpu_str,
                        "--no-videos",
                    ],
                    env=sm_env,
                )
                rep = read_json(rep_p)
                parent_by_ep = rep["arms"]["parent_ref"]["by_ep"]
                by_ep = rep["arms"][arm_name]["by_ep"]
                exp_map = rep.get("strict_exports", {}).get(arm_name, {})

                # Enforce strict non-regression on every retained parent episode before admitting
                regressions = []
                for old_ep in old_eps:
                    p_st = parent_by_ep[old_ep]
                    c_st = by_ep[old_ep]
                    if (
                        c_st["stable_sr"] <= 0.0
                        or c_st["sr"] < p_st["sr"] - 0.10
                        or c_st["stable_sr"] < p_st["stable_sr"] - 0.10
                    ):
                        regressions.append({"episode": old_ep, "parent": p_st, "child": c_st})

                if regressions:
                    for ep in remaining_for_train:
                        ws.quarantine_episode(
                            request.batch_id, ep, "stage_b",
                            f"joint_finetune rejected: retained-clip regression on {[r['episode'] for r in regressions]}",
                            evidence={"regressions": regressions},
                        )
                else:
                    sel_joint_ck = (rep.get("selected_ckpt") or {}).get(arm_name)
                    joint_s1_map = ((rep.get("sweep_s1") or {}).get(arm_name) or {}).get(sel_joint_ck or "", {}).get("by_ep") or {}
                    for ep in remaining_for_train:
                        if exp_map.get(ep, {}).get("qualified"):
                            _record_stage_b_win(
                                ep,
                                {
                                    **exp_map[ep],
                                    "selection_mode": "joint_finetune",
                                    "val_s1_stats": joint_s1_map.get(ep) or {},
                                    "heldout_stats": by_ep[ep],
                                    "report_6axis": str(rep_p.resolve()),
                                },
                            )
                        else:
                            ws.quarantine_episode(
                                request.batch_id, ep, "stage_b",
                                "0 strict-stable worlds on s2+s3 under joint_finetune",
                                evidence=by_ep[ep],
                            )

    # ------------------------------------------------------------------
    # Stage 4: Merge release dataset, render front-view MP4 & promote atomically
    # ------------------------------------------------------------------
    # Reload qualified Stage B results from persisted receipts so --from-stage release_4 resumes cleanly
    qualified_exports: dict[str, dict[str, Any]] = {}
    for ep in all_new_eps:
        if ws.has_valid_receipt(request.batch_id, ep, "stage_b", item_by_ep[ep]["sha256"], lock_sha):
            rec_b = ws.read_receipt(request.batch_id, ep, "stage_b") or {}
            m = dict(rec_b.get("metrics") or {})
            if m.get("qualified") and m.get("trajectory_npz") and Path(m["trajectory_npz"]).is_file():
                qualified_exports[ep] = m

    quarantined = ws.list_quarantined(request.batch_id)
    incomplete_batch = (len(qualified_exports) < len(all_new_eps)) or bool(quarantined)
    release_doc = None
    status = "ok"
    if "release_4" in active_stages:
        if not qualified_exports or (incomplete_batch and not allow_partial_release):
            status = "incomplete"
            print(
                f"[INCOMPLETE BATCH] {len(qualified_exports)}/{len(all_new_eps)} qualified, "
                f"{len(quarantined)} quarantined ({sorted(quarantined)}). "
                f"Pass --allow-partial-release to publish qualified subset.",
                flush=True,
            )
        else:
            parent_rel = plan["parent_release_id"]
            parent_ds = ws.current_dataset()
            rep_cache: dict[str, dict[str, Any]] = {}
            next_rel = _next_release_id(ws)
            new_rows: dict[str, dict[str, Any]] = {}
            skipped_upgrades: list[str] = []
            for ep, ex in sorted(qualified_exports.items()):
                incumbent = (parent_ds.get("episodes") or {}).get(ep)
                if incumbent is not None:
                    if not allow_upgrade or incumbent.get("origin") == "adopted_baseline":
                        skipped_upgrades.append(ep)
                        continue
                    # Leakage-free upgrade gate: compare incumbent vs challenger strictly on
                    # validation-s1 metrics (never peeking at held-out s2/s3).
                    old_stats = _episode_val_s1_stats(ep, incumbent, rep_cache)
                    new_stats = ex.get("val_s1_stats") or {}
                    if not old_stats or not new_stats:
                        print(
                            f"[UPGRADE SKIPPED] {ep}: missing validation-s1 stats "
                            f"(old={bool(old_stats)}, new={bool(new_stats)}); refusing held-out s2/s3 comparison",
                            flush=True,
                        )
                        skipped_upgrades.append(ep)
                        continue
                    old_key = _gait_rank_key(old_stats)
                    new_key = _gait_rank_key(new_stats)
                    if new_key <= old_key:
                        print(
                            f"[UPGRADE SKIPPED] {ep}: new s1 StrictSR={new_key[0]*100:.1f}%/SR={new_key[1]*100:.1f}% "
                            f"<= incumbent s1 StrictSR={old_key[0]*100:.1f}%/SR={old_key[1]*100:.1f}%; keeping incumbent",
                            flush=True,
                        )
                        skipped_upgrades.append(ep)
                        continue
                    print(
                        f"[UPGRADE ACCEPTED] {ep}: validation s1 StrictSR {old_key[0]*100:.1f}% -> {new_key[0]*100:.1f}%, "
                        f"SR {old_key[1]*100:.1f}% -> {new_key[1]*100:.1f}%",
                        flush=True,
                    )
                r0a = ws.read_receipt(request.batch_id, ep, "reconstruct_0a") or {}
                r0c = ws.read_receipt(request.batch_id, ep, "room_0c") or {}
                r1 = ws.read_receipt(request.batch_id, ep, "stage_a_v3") or {}
                r2 = ws.read_receipt(request.batch_id, ep, "bridge_pack") or {}
                inc = incumbent or {}
                task_json_path = (r0c.get("outputs") or {}).get("task_json") or inc.get("task_json") or str((tasks_dir / ep / "task.json").resolve())
                # Bind publication strictly to the exact clip evaluated in Stage B.
                clip_json_path = _clip_json_for(ep)
                new_rows[ep] = {
                    "episode_id": ep,
                    "batch_id": request.batch_id,
                    "origin": ex["selection_mode"],
                    "source_video": item_by_ep[ep]["source_video"],
                    "source_video_sha256": item_by_ep[ep]["sha256"],
                    "delivery_json": (r0a.get("outputs") or {}).get("delivery_json") or inc.get("delivery_json"),
                    "task_json": task_json_path,
                    "stage_a_report": (r1.get("outputs") or {}).get("report") or inc.get("stage_a_report"),
                    "clip_json": clip_json_path,
                    "clip_sha256": sha256_file(clip_json_path),
                    "producer": ex["producer"],
                    "eval_evidence": {
                        "strict_trajectory_npz": ex["trajectory_npz"],
                        "strict_trajectory_sha256": ex.get("trajectory_sha256") or sha256_file(ex["trajectory_npz"]),
                        "selected_seed": ex["selected_seed"],
                        "selected_world_id": ex["selected_world_id"],
                        "strict_world_count": ex["strict_world_count"],
                        "val_s1_stats": ex.get("val_s1_stats") or {},
                        "heldout_stats": ex["heldout_stats"],
                        "report_6axis": ex["report_6axis"],
                    },
                }

            if not new_rows:
                status = "no_improvement"
                print(
                    f"[NO IMPROVEMENT] 0 episodes strictly improved over {parent_rel} (skipped={skipped_upgrades}); skipping release promotion.",
                    flush=True,
                )
            else:
                rel_dir = ws.root / "releases" / next_rel
                staged_mp4 = bdir / f"staged_{next_rel}_{meta['cluster_id']}_front_view.mp4"
                front_mp4 = rel_dir / f"{meta['cluster_id']}_{next_rel}_front_view.mp4"
                # Stage dataset and render front_view.mp4 inside batch dir BEFORE atomic locked promotion
                # so concurrent publishers can never overwrite a shared release MP4.
                if not skip_render:
                    staged_ds_path = bdir / f"staged_{next_rel}_dataset.json"
                    staged_episodes = dict(parent_ds["episodes"])
                    staged_episodes.update(new_rows)
                    write_json(
                        staged_ds_path,
                        {
                            **parent_ds,
                            "release_id": next_rel,
                            "parent_release_id": parent_rel,
                            "episode_count": len(staged_episodes),
                            "episodes": staged_episodes,
                        },
                    )
                    _run(
                        [
                            _bin("py-supermimic", SM_PYTHON),
                            str(PIPELINE_DIR / "render_release_mp4.py"),
                            "--dataset-json", str(staged_ds_path),
                            "--out-mp4", str(staged_mp4),
                        ],
                        env=sm_env,
                    )
                    if not staged_mp4.is_file() or staged_mp4.stat().st_size < 1024:
                        raise RuntimeError(f"Staged release MP4 missing or empty: {staged_mp4}")

                release_doc = ws.publish_release(
                    next_rel,
                    expected_parent=parent_rel,
                    batch_id=request.batch_id,
                    new_episodes=new_rows,
                    front_view_mp4=(None if skip_render else front_mp4),
                    staged_front_view_mp4=(None if skip_render else staged_mp4),
                    metadata={
                        "strategy": training.strategy,
                        "quarantined": sorted(quarantined),
                        "skipped_upgrades": sorted(skipped_upgrades),
                    },
                    allow_upgrade=allow_upgrade,
                )

    result = {
        "status": status,
        "cluster": str(ws.root),
        "batch_id": request.batch_id,
        "requested_new": all_new_eps,
        "admitted_for_stage_b": admitted_new,
        "qualified_count": len(qualified_exports),
        "qualified_episodes": sorted(qualified_exports),
        "quarantined_episodes": sorted(quarantined),
        "release_id": release_doc["release_id"] if release_doc else None,
        "current_release_id": ws.current_release_id(),
    }
    write_json(bdir / "expand_result.json", result)
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    pa = sub.add_parser("adopt", help="Adopt an existing verified baseline cluster as read-only r0000")
    pa.add_argument("--cluster", type=Path, required=True)
    pa.add_argument("--baseline", type=Path, required=True)

    pe = sub.add_parser("expand", help="Incrementally expand an adopted cluster with new raw .mp4 videos")
    pe.add_argument("--cluster", type=Path, required=True)
    pe.add_argument("--batch", required=True, help="Batch ID (e.g. b0001)")
    pe.add_argument("--videos", nargs="*", type=Path, default=())
    pe.add_argument("--inputs", type=Path, default=None, help="Optional JSON mapping {episode_id: video_path}")
    pe.add_argument("--plan", action="store_true", help="Inspect resolved batch plan without executing")
    pe.add_argument("--strategy", choices=("sharded_warmstart", "joint_finetune", "probe_only"), default="sharded_warmstart")
    pe.add_argument("--max-shard-clips", type=int, default=5)
    pe.add_argument("--no-probe-parent", action="store_true")
    pe.add_argument("--init-critic", choices=("keep", "reset"), default="keep")
    pe.add_argument("--init-mode", choices=("full", "wm_only"), default="full")
    pe.add_argument("--policy-lr", type=float, default=2e-4)
    pe.add_argument("--wm-lr", type=float, default=2e-4)
    pe.add_argument("--lr-schedule", choices=("constant", "hold_cosine", "policy_hold_cosine"), default="policy_hold_cosine")
    pe.add_argument("--lr-hold-frac", type=float, default=0.70)
    pe.add_argument("--lr-min-ratio", type=float, default=0.40)
    pe.add_argument("--max-iterations", type=int, default=50001)
    pe.add_argument("--minutes", type=float, default=120.0)
    pe.add_argument("--norm-count-cap", type=float, default=None)
    pe.add_argument("--init-from", type=Path, default=None, help="Optional checkpoint dir override for Stage B warm-start")
    pe.add_argument("--min-train-shard-clips", type=int, default=6, help="Min clips per training shard via replay anchors (0 disables)")
    pe.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    pe.add_argument("--video-backend", default="codex", choices=("codex", "agy", "claude"))
    pe.add_argument("--video-model", default="gpt-6.2-sol")
    pe.add_argument("--video-effort", default="max")
    pe.add_argument("--from-stage", default="reconstruct_0a")
    pe.add_argument("--to-stage", default="release_4")
    pe.add_argument("--allow-partial-release", action="store_true")
    pe.add_argument("--upgrade-published", action="store_true", help="Allow strictly-monotone Stage B steady-gait upgrades of non-baseline published episodes")
    pe.add_argument("--skip-render", action="store_true")

    a = p.parse_args()
    if a.cmd == "adopt":
        ws = ClusterWorkspace.adopt(a.cluster, a.baseline)
        print(json.dumps({"cluster": str(ws.root), "current": ws.current_release_id(), "episodes": ws.current_dataset()["episode_count"]}, indent=2))
        return

    ws = ClusterWorkspace.open(a.cluster)
    explicit = {k: Path(v) for k, v in read_json(a.inputs).items()} if a.inputs else {}
    gpus = tuple(int(g.strip()) for g in a.gpus.split(",") if g.strip())
    req = BatchRequest(
        batch_id=a.batch,
        videos=tuple(a.videos),
        explicit_inputs=explicit,
        video_backend=a.video_backend,
        video_model=a.video_model,
        video_effort=a.video_effort,
        gpus=gpus,
    )
    tspec = TrainingSpec(
        strategy=a.strategy,
        max_shard_clips=a.max_shard_clips,
        probe_parent_first=not a.no_probe_parent,
        init_critic=a.init_critic,
        init_mode=a.init_mode,
        policy_lr=a.policy_lr,
        wm_lr=a.wm_lr,
        lr_schedule=a.lr_schedule,
        lr_hold_frac=a.lr_hold_frac,
        lr_min_ratio=a.lr_min_ratio,
        max_iterations=a.max_iterations,
        minutes=a.minutes,
        warmstart_norm_count_cap=a.norm_count_cap,
        init_from=(str(a.init_from.resolve()) if a.init_from else None),
        min_train_shard_clips=a.min_train_shard_clips,
    )
    res = expand_batch(
        ws, req, tspec,
        plan_only=a.plan,
        from_stage=a.from_stage,
        to_stage=a.to_stage,
        allow_partial_release=a.allow_partial_release,
        allow_upgrade=a.upgrade_published,
        skip_render=a.skip_render,
    )
    print(json.dumps(res, indent=2))
    if not a.plan and a.to_stage == "release_4" and res.get("status") == "incomplete":
        sys.exit(2)


if __name__ == "__main__":
    main()
