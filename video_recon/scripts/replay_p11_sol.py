#!/usr/bin/env python3
"""Replay Stage 0a P11 post-processing (Sol/Codex or Neon/AGY) for selected episode(s)
from an existing completed main-prep batch inside a clean isolated workspace.

Never modifies the parent batch or external directories: copies only the lightweight main-prep
state and rewrites each target episode's handoff `runtime` / `geometry_cache` into the new run root.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from scripts.ordinary_launcher import BLENDER_PORT_BASE, environment, install_runtime  # noqa: E402


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


def _write(path: Path, doc: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)
    return path


def setup_p11_replay(
    *,
    parent_batch: Path,
    episodes: list[str],
    out_harness: Path,
    case_name: str,
    gpus: list[str],
    video_backend: str = "codex",
    video_model: str = os.environ.get("HMH_SOL_MODEL") or os.environ.get("OBJ_RETARGET_CODEX_MODEL", "gpt-6.2-sol"),
    video_effort: str = os.environ.get("HMH_SOL_EFFORT") or os.environ.get("OBJ_RETARGET_CODEX_EFFORT", "max"),
    blender_port_base: int = BLENDER_PORT_BASE,
) -> tuple[Path, Path, dict[str, str]]:
    parent_batch = parent_batch.resolve()
    out_harness = out_harness.resolve()
    owner = out_harness / "execution" / case_name
    owner.mkdir(parents=True, exist_ok=True)
    batch_root = out_harness / "runs" / case_name
    if (batch_root / "batch.json").exists():
        raise ValueError(f"Target batch already exists: {batch_root}; pass --resume or a new --case-name")

    parent_b = _read(parent_batch / "batch.json")
    parent_state = _read(parent_batch / "pipeline" / "state.json")
    parent_pipe = _read(parent_batch / "pipeline" / "pipeline.json")

    for ep in episodes:
        if ep not in parent_b.get("videos", {}):
            raise ValueError(f"Episode {ep!r} not found in parent batch {parent_batch}")
        if not parent_b["videos"][ep].get("handoff"):
            raise ValueError(f"Episode {ep!r} has no prepared MoGe handoff in {parent_batch}")

    rt_path = install_runtime(owner, CODE_ROOT, out_harness, None)

    # Clone lightweight batch.json pointing handoffs to isolated copies whose runtime/cache stay inside out_harness
    new_b = copy.deepcopy(parent_b)
    new_b["name"] = case_name
    new_b["gpus"] = [str(g) for g in gpus]
    new_b["python"] = sys.executable
    new_b["code"] = {"path": str(CODE_ROOT), "replay_from": str(parent_batch)}
    for idx, ep in enumerate(episodes):
        src_h = Path(parent_b["videos"][ep]["handoff"]).resolve()
        h_doc = _read(src_h)
        h_doc["runtime"] = str(rt_path)
        h_doc["geometry_cache"] = str(owner / "geometry_cache" / ep)
        dst_h = _write(batch_root / "handoffs" / f"{ep}_handoff.json", h_doc)
        new_b["videos"][ep]["handoff"] = str(dst_h)
        new_b["videos"][ep]["gpu"] = str(gpus[idx % len(gpus)])
        new_b["videos"][ep].pop("revision", None)
    _write(batch_root / "batch.json", new_b)

    # Carry forward accepted main-prep stages (intake..delivery), leaving ONLY `video` pending for `episodes`
    new_state = copy.deepcopy(parent_state)
    new_state["batch"] = str(batch_root)
    new_state.pop("finished", None)
    new_state["warnings"] = []
    new_state["repairs"] = {}
    new_state["stages"]["video"] = {
        "items": {ep: {"status": "pending", "attempts": []} for ep in episodes}
    }
    _write(batch_root / "pipeline" / "state.json", new_state)

    new_pipe = copy.deepcopy(parent_pipe)
    new_pipe["runtime"] = str(rt_path)
    new_pipe.setdefault("tiers", {})["TV"] = {
        "backend": video_backend,
        "model": video_model,
        "effort": video_effort,
    }
    if video_backend != "agy":
        new_pipe["stage_agents"] = {}
    new_pipe["p11_only"] = True
    new_pipe["items"] = {"video": list(episodes)}
    _write(batch_root / "pipeline" / "pipeline.json", new_pipe)

    env = environment(owner, batch_root / "videos", CODE_ROOT, out_harness)
    env["OBJ_RETARGET_BLENDER_PORT_BASE"] = str(blender_port_base)

    # Regenerate prompts + run.sh/job.sh pointing to local CODE_ROOT (video_recon)
    subprocess.run(
        [sys.executable, "-B", "-m", "obj_retarget.batch", "prompts", str(batch_root), "--videos", ",".join(episodes)],
        cwd=str(CODE_ROOT),
        env=env,
        check=True,
    )
    # Start/check Blender instances cleanly before launching P11 and verify status == 'ready'
    doc_proc = subprocess.run(
        [sys.executable, "-B", "-m", "obj_retarget.batch", "doctor", str(batch_root), "--start-blender", "--runtime", str(rt_path)],
        cwd=str(CODE_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    print(doc_proc.stdout, end="", flush=True)
    doc_info = json.loads(doc_proc.stdout)
    if doc_info.get("status") != "ready":
        raise RuntimeError(f"Batch doctor not ready: {doc_info.get('problems')}")
    return batch_root, owner, env


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent-batch", type=Path, required=True, help="Completed main-prep batch (e.g. t2-raw)")
    p.add_argument("--episodes", nargs="+", required=True, help="Episode ID(s) to replay P11 on (e.g. t2_01)")
    p.add_argument("--out-harness", type=Path, required=True, help="Isolated output harness root directory")
    p.add_argument("--case-name", default="repro_p11_sol", help="Batch/execution name")
    p.add_argument("--gpus", default="0", help="Comma-separated GPU IDs")
    p.add_argument("--video-backend", default="codex", choices=("codex", "agy"))
    p.add_argument("--video-model", default=os.environ.get("HMH_SOL_MODEL") or os.environ.get("OBJ_RETARGET_CODEX_MODEL", "gpt-6.2-sol"))
    p.add_argument("--video-effort", default=os.environ.get("HMH_SOL_EFFORT") or os.environ.get("OBJ_RETARGET_CODEX_EFFORT", "max"))
    p.add_argument("--blender-port-base", type=int, default=11400)
    p.add_argument("--setup-only", action="store_true")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()

    gpus = [g.strip() for g in a.gpus.split(",") if g.strip()]
    if a.resume:
        out_harness = a.out_harness.resolve()
        owner = out_harness / "execution" / a.case_name
        batch_root = out_harness / "runs" / a.case_name
        env = environment(owner, batch_root / "videos", CODE_ROOT, out_harness)
        env["OBJ_RETARGET_BLENDER_PORT_BASE"] = str(a.blender_port_base)
    else:
        batch_root, owner, env = setup_p11_replay(
            parent_batch=a.parent_batch,
            episodes=a.episodes,
            out_harness=a.out_harness,
            case_name=a.case_name,
            gpus=gpus,
            video_backend=a.video_backend,
            video_model=a.video_model,
            video_effort=a.video_effort,
            blender_port_base=a.blender_port_base,
        )

    print(f"[P11-REPLAY READY] batch_root={batch_root} episodes={a.episodes} tv={a.video_backend}/{a.video_model}/{a.video_effort}", flush=True)
    if a.setup_only:
        return

    cmd = [sys.executable, "-B", "-m", "obj_retarget.pipeline", "run", str(batch_root), "--every", "5"]
    res = subprocess.run(cmd, cwd=str(CODE_ROOT), env=env)
    sys.exit(res.returncode)


if __name__ == "__main__":
    main()
