#!/usr/bin/env python3
"""Ordinary entry launcher for monocular video / task-cluster 3D human+object+room reconstruction.

Supports:
1. Prepared single-video handoff task:
   python scripts/ordinary_launcher.py <case> --gpu <gpu_id> [--handoff /abs/path/to/input.json] [--resume]
2. Raw monocular video or multi-video task cluster:
   python scripts/ordinary_launcher.py <case> --videos /abs/path/*.mp4 --gpu <gpu_id> [--mesh /abs/path/mesh.obj] [--resume]
"""

import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

CODE_DEFAULT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("OBJ_RETARGET_HARNESS_ROOT", str(CODE_DEFAULT.parent)))
PYTHON = os.environ.get("CARI4D_PYTHON", sys.executable)
AGY_BIN = os.environ.get("AGY_BIN") or shutil.which("agy") or str(Path.home() / ".local/bin/agy")
DEFAULT_MODEL = os.environ.get("HMH_NEON_MODEL") or os.environ.get("OBJ_RETARGET_AGY_MODEL", "gemini-4-neon-high")
DEFAULT_EFFORT = os.environ.get("HMH_NEON_EFFORT") or os.environ.get("OBJ_RETARGET_AGY_EFFORT", "high")
DEFAULT_VIDEO_MODEL = os.environ.get("HMH_SOL_MODEL") or os.environ.get("OBJ_RETARGET_CODEX_MODEL", "gpt-6.2-sol")
DEFAULT_VIDEO_EFFORT = os.environ.get("HMH_SOL_EFFORT") or os.environ.get("OBJ_RETARGET_CODEX_EFFORT", "max")
BLENDER_PORT_BASE = int(os.environ.get("OBJ_RETARGET_BLENDER_PORT_BASE", "11400"))
BUDGET = int(os.environ.get("OBJ_RETARGET_BUDGET_S", "2700"))


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".writing")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def environment(owner, video_dir, code, harness_root):
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("ANTIGRAVITY_CONVERSATION_ID", "ANTIGRAVITY_TRAJECTORY_ID")
    }
    user_local_bin = str(Path.home() / ".local/bin")
    if user_local_bin not in env.get("PATH", ""):
        env["PATH"] = f"{user_local_bin}:{env.get('PATH', '')}"
    py_paths = [str(code)]
    h2r_src = os.environ.get("H2R_SRC_DIR", str(code.parent.parent / "a3-human2physics-e2e" / "src"))
    if Path(h2r_src).is_dir():
        py_paths.append(h2r_src)
    if env.get("PYTHONPATH"):
        py_paths.extend(p for p in env["PYTHONPATH"].split(os.pathsep) if p and p not in py_paths)
    env.update(
        PYTHONPATH=os.pathsep.join(py_paths),
        OBJ_RETARGET_ATTEMPT=str(owner),
        OBJ_RETARGET_WORKFLOW_RUNTIME=str(owner / "runtime.json"),
        OBJ_RETARGET_BATCHES=str(harness_root / "runs"),
        OBJ_RETARGET_BLENDER_INSTANCES=str(harness_root / "blender_instances"),
        OBJ_RETARGET_BLENDER_PORT_BASE=str(BLENDER_PORT_BASE),
        OBJ_RETARGET_BLENDER_RENDER_ROOT=str(video_dir / "blender_evidence"),
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        PYTHONUNBUFFERED="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    return env


def install_runtime(owner, code, harness_root, source=None):
    if str(code) not in sys.path:
        sys.path.insert(0, str(code))
    from obj_retarget.frontend.runtime import load_runtime

    default_cfg = os.environ.get("OBJ_RETARGET_WORKFLOW_RUNTIME") or code / "configs" / "workflow_runtime.json"
    base_cfg = Path(source) if source and Path(source).is_file() else Path(default_cfg)
    runtime = load_runtime(base_cfg)
    runtime["cache_root"] = str(owner / "model_cache")
    local_mr = harness_root / "model_recovery"

    # Resolve local model & external repo paths cleanly from HMH_DATA_ROOT / HMH_EXTERNAL_ROOT
    data_root = Path(
        os.environ.get("OBJ_RETARGET_DATA_ROOT")
        or os.environ.get("HMH_DATA_ROOT")
        or str(code.parent / "data")
    )
    ext_root = Path(
        os.environ.get("OBJ_RETARGET_EXTERNAL_ROOT")
        or os.environ.get("HMH_EXTERNAL_ROOT")
        or str(code / "external")
    )
    models_root = data_root / "models"
    if models_root.is_dir():
        if "sam3" in runtime and not Path(runtime["sam3"].get("checkpoint", "")).is_file():
            cand = models_root / "sam3/sam3.pt"
            if cand.is_file():
                runtime["sam3"]["checkpoint"] = str(cand)
        if "da3" in runtime and not Path(runtime["da3"].get("model", "")).exists():
            cand = models_root / "da3"
            if cand.exists():
                runtime["da3"]["model"] = str(cand)
        if "human3r" in runtime and not Path(runtime["human3r"].get("checkpoint", "")).is_file():
            cand = models_root / "human3r/human3r_896L.pth"
            if cand.is_file():
                runtime["human3r"]["checkpoint"] = str(cand)
        if "hunyuan2mv" in runtime and not Path(runtime["hunyuan2mv"].get("model", "")).exists():
            cand = models_root / "hunyuan2mv"
            if cand.exists():
                runtime["hunyuan2mv"]["model"] = str(cand)
        if "human" in runtime and not Path(runtime["human"].get("smplx_model", "")).is_file():
            cand = Path(os.environ.get("HMH_SMPLX_MODEL", str(models_root / "smplx/SMPLX_MALE.pkl")))
            if cand.is_file():
                runtime["human"]["smplx_model"] = str(cand)

    hamer_env = os.environ.get("OBJ_RETARGET_HAMER_ROOT", "").strip()
    hamer_cands = [Path(hamer_env)] if hamer_env else [ext_root / "hamer", code / "external" / "hamer"]
    if "hamer" in runtime and not Path(runtime["hamer"].get("repository", "")).is_dir():
        for hcand in hamer_cands:
            if hcand.is_dir():
                runtime["hamer"]["repository"] = str(hcand)
                runtime["hamer"]["cwd"] = str(hcand)
                runtime["hamer"]["pythonpath"] = [str(hcand)]
                runtime["hamer"]["checkpoint"] = str(hcand / "_DATA/hamer_ckpts/checkpoints/hamer.ckpt")
                runtime["hamer"]["model_config"] = str(hcand / "_DATA/hamer_ckpts/model_config.yaml")
                break
    anyhand_env = os.environ.get("OBJ_RETARGET_ANYHAND_ROOT", "").strip()
    anyhand_dir = Path(anyhand_env) if anyhand_env else (models_root / "anyhand_wilor")
    if "anyhand" in runtime and (local_mr / "anyhand_weights.local").is_file():
        runtime["anyhand"]["checkpoint"] = str(local_mr / "anyhand_weights.local")
        runtime["anyhand"]["model_config"] = str(local_mr / "model_config_wilor.yaml")
        runtime["anyhand"]["mano_dir"] = str(local_mr / "anyhand_mano")
        if "hamer" in runtime:
            runtime["hamer"]["mano_dir"] = str(local_mr / "anyhand_mano")
    elif "anyhand" in runtime and not Path(runtime["anyhand"].get("checkpoint", "")).is_file() and anyhand_dir.is_dir():
        runtime["anyhand"]["checkpoint"] = str(anyhand_dir / "weights/anyhand_wilor.ckpt")
        runtime["anyhand"]["model_config"] = str(anyhand_dir / "weights/model_config_wilor.yaml")
        runtime["anyhand"]["mano_dir"] = str(anyhand_dir / "mano_data")
        if "hamer" in runtime:
            runtime["hamer"]["mano_dir"] = str(anyhand_dir / "mano_data")
    h3r_override = os.environ.get("OBJ_RETARGET_HUMAN3R_CKPT", "").strip()
    if "human3r" in runtime and h3r_override and Path(h3r_override).is_file():
        runtime["human3r"]["checkpoint"] = h3r_override
    moge_env = os.environ.get("OBJ_RETARGET_MOGE_ROOT", "").strip()
    moge_alt = Path(moge_env) if moge_env else (ext_root / "moge")
    if "moge3" in runtime:
        if not Path(runtime["moge3"].get("python", "")).exists() and (moge_alt / ".venv/bin/python").is_file():
            runtime["moge3"]["python"] = str(moge_alt / ".venv/bin/python")
            runtime["moge3"]["cwd"] = str(moge_alt)
            runtime["moge3"]["pythonpath"] = [str(moge_alt)]
        if not Path(runtime["moge3"].get("checkpoint", "")).is_file():
            for mcand in (models_root / "moge3/model.pt", models_root / "moge3_vitl/model.pt"):
                if mcand.is_file():
                    runtime["moge3"]["checkpoint"] = str(mcand)
                    break
        runtime["moge3"].setdefault("num_tokens", 2400)
        runtime["moge3"].setdefault("refine_steps", 3)
        runtime["moge3"].setdefault("env", {})["XFORMERS_DISABLED"] = "1"
    if "sapiens" in runtime:
        sap_env = os.environ.get("OBJ_RETARGET_SAPIENS_ROOT", "").strip()
        sap_root = Path(sap_env) if sap_env else (ext_root / "sapiens")
        if not Path(runtime["sapiens"].get("python", "")).is_file() and (sap_root / ".venv/bin/python").is_file():
            runtime["sapiens"]["python"] = str(sap_root / ".venv/bin/python")
            runtime["sapiens"]["root"] = str(sap_root)
            runtime["sapiens"]["config"] = str(sap_root / "pose/configs/sapiens_pose/coco/sapiens_0.3b-210e_coco-1024x768.py")
        sap_ckpt = models_root / "sapiens/sapiens_0.3b_coco_best_coco_AP_796.pth"
        if not Path(runtime["sapiens"].get("checkpoint", "")).is_file() and sap_ckpt.is_file():
            runtime["sapiens"]["checkpoint"] = str(sap_ckpt)
    omni_env = os.environ.get("OBJ_RETARGET_OMNIHOI_ROOT", "").strip()
    if omni_env and Path(omni_env).is_dir():
        runtime.setdefault("omnihoi", {"repository": omni_env})
    for model_cfg in runtime.values():
        if isinstance(model_cfg, dict):
            env_map = model_cfg.setdefault("env", {})
            for key in ("HF_HOME", "TORCH_HOME", "XDG_CACHE_HOME", "MPLCONFIGDIR"):
                directory = owner / "runtime_cache" / key
                directory.mkdir(parents=True, exist_ok=True)
                env_map[key] = str(directory)
    write(owner / "runtime.json", runtime)
    return owner / "runtime.json"


def parse_agy_stream(events_path):
    conv_id, init_model, permission_mode = None, None, None
    last_step, results, tool_calls = None, [], []
    path = Path(events_path)
    if not path.is_file():
        return dict(conversation_id=None, init_model=None, status=None, response="")
    with path.open(errors="replace") as stream:
        for line in stream:
            try:
                e = json.loads(line)
            except ValueError:
                continue
            conv_id = (
                conv_id
                or e.get("conversation_id")
                or (e.get("init") or {}).get("conversation_id")
                or (e.get("result") or {}).get("conversation_id")
                or (e.get("step_update") or {}).get("conversation_id")
            )
            if e.get("event") == "init" and isinstance(e.get("init"), dict):
                init_model = e["init"].get("model") or init_model
                permission_mode = e["init"].get("permission_mode") or permission_mode
            elif e.get("event") == "step_update" and isinstance(e.get("step_update"), dict):
                su = e["step_update"]
                last_step = su
                if su.get("step_type") == "tool" and su.get("state") == "DONE":
                    info = su.get("tool_info") or {}
                    params = info.get("parameters") or {}
                    tool_calls.append(
                        dict(
                            step_index=su.get("step_index"),
                            tool=su.get("tool_name"),
                            summary=params.get("toolSummary") or params.get("Path") or params.get("AbsolutePath") or "",
                            command=(params.get("CommandLine") or "")[:300]
                            if su.get("tool_name") == "run_command"
                            else None,
                        )
                    )
            elif e.get("event") == "result" and isinstance(e.get("result"), dict):
                results.append(dict(e["result"], _last_step=last_step))
    status, error, response = None, None, ""
    usage = dict(input_tokens=0, cache_read_tokens=0, cache_write_tokens=0, output_tokens=0, thinking_tokens=0)
    if results:
        last = results[-1]
        response = str(last.get("response") or "")
        raw_status = str(last.get("status") or "").upper()
        if raw_status and raw_status != "SUCCESS":
            step = last.get("_last_step") or {}
            if step.get("step_type") == "agent_response" and step.get("state") == "DONE":
                status = "completed"
            else:
                status = "failed"
                error = str(last.get("error") or response or raw_status)[:500]
        else:
            status = "completed"
        for r in results:
            u = r.get("usage") or {}
            for k in usage:
                usage[k] += int(u.get(k) or 0)
    return dict(
        conversation_id=conv_id,
        init_model=init_model,
        permission_mode=permission_mode,
        status=status,
        error=error,
        response=response,
        usage=usage,
        tool_call_count=len(tool_calls),
        tool_calls=tool_calls,
    )


def inspect(owner, cfg, started):
    output = Path(cfg["output"])
    root = output / "video_task"
    stages = read(root / "session.json").get("stages", {}) if (root / "session.json").is_file() else {}
    jobs = {path.parent.name: read(path) for path in sorted(output.glob("jobs/*/status.json"))}

    def inventory(pattern):
        rows = []
        for p in sorted(output.glob(pattern), key=lambda x: x.stat().st_mtime_ns):
            if p.is_file():
                t_rel = round(p.stat().st_mtime - started, 3)
                rows.append(
                    dict(
                        path=str(p),
                        mtime_iso=datetime.fromtimestamp(p.stat().st_mtime).astimezone().isoformat(),
                        seconds_from_start=t_rel,
                        bytes=p.stat().st_size,
                    )
                )
        return rows

    joint_videos = inventory("**/first_result.mp4") + inventory("**/media/result.mp4")
    joint_videos.sort(key=lambda r: r["seconds_from_start"])
    manifests = inventory("**/media/manifest.json")
    deliveries = inventory("video_task/deliveries/*/delivery.json")
    milestones = dict(
        first_joint_video=joint_videos[0] if joint_videos else None,
        first_readable_motion_package=manifests[0] if manifests else None,
        latest_retained_package=(deliveries[-1] if deliveries else (manifests[-1] if manifests else None)),
    )
    return dict(
        local=datetime.now().astimezone().isoformat(),
        seconds=round(time.time() - started, 3),
        stages={k: v["status"] for k, v in stages.items()},
        jobs=jobs,
        milestones=milestones,
        joint_videos=joint_videos,
        hand_progress=inventory("**/progress.*.json"),
        hands=inventory("**/tracks/[lr]*.npz"),
        media=manifests,
        combined_motion=inventory("**/media/human_smplx.npz"),
        deliveries=deliveries,
    )


def take_snapshot(owner):
    path = owner / "snapshot_45min.json"
    with (owner / "snapshot.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        started = read(owner / "start.json")["epoch"]
        finish = started + BUDGET
        while not path.exists() and time.time() < finish:
            time.sleep(min(30, max(0, finish - time.time())))
        if not path.exists():
            write(path, inspect(owner, read(owner / "launch.json"), started))


def configure_handoff(case, gpu, code, harness_root, handoff_path, model=DEFAULT_MODEL, effort=DEFAULT_EFFORT):
    if not handoff_path:
        raise ValueError("Provide --handoff when launching in single-video handoff mode")
    owner = harness_root / "execution" / case
    owner.mkdir(parents=True, exist_ok=False)
    batch_name = f"{case}-ordinary"
    video = harness_root / "runs" / batch_name / "videos" / case
    commit = subprocess.check_output(["git", "-C", str(code), "rev-parse", "HEAD"], text=True).strip()
    if subprocess.check_output(["git", "-C", str(code), "status", "--porcelain", "--untracked-files=no"], text=True).strip():
        raise ValueError("Select a clean frozen checkout in " + str(code))
    handoff = read(Path(handoff_path))
    rt_path = install_runtime(owner, code, harness_root, None)
    handoff.update(runtime=str(rt_path), geometry_cache=str(owner / "geometry_cache"))
    write(owner / "input.json", handoff)
    write(owner / "inputs.json", {case: str(owner / "input.json")})
    env = environment(owner, video, code, harness_root)
    setup = [
        PYTHON,
        "-B",
        "-m",
        "obj_retarget.batch",
        "new",
        batch_name,
        "--root",
        str(harness_root / "runs"),
        "--handoffs",
        str(owner / "inputs.json"),
        "--gpus",
        str(gpu),
    ]
    with (owner / "batch_setup.log").open("w") as out:
        subprocess.run(setup, cwd=code, env=env, stdout=out, stderr=subprocess.STDOUT, check=True)
    prompt = harness_root / "runs" / batch_name / "prompts" / f"{case}.md"
    from obj_retarget.pipeline.prompts import backend_rules

    backend_rules(prompt, "agy")
    write(
        owner / "launch.json",
        dict(
            mode="handoff",
            case=case,
            commit=commit,
            code=str(code),
            harness_root=str(harness_root),
            gpu=str(gpu),
            batch_root=str(harness_root / "runs" / batch_name),
            output=str(video),
            source=handoff["video"],
            input=str(owner / "input.json"),
            prompt=str(prompt),
            observation=handoff["observations"],
            backend="agy",
            agy_bin=AGY_BIN,
            model=model,
            reasoning_effort=effort,
            blender_port_base=BLENDER_PORT_BASE,
            wall_seconds_snapshot=BUDGET,
            job_cleanup_at_snapshot=False,
            outer_timeout=None,
            command=setup,
        ),
    )
    return owner


def configure_raw_video(
    case,
    video_files,
    gpu,
    code,
    harness_root,
    ids=None,
    pilot_videos=None,
    mesh=None,
    frozen_assets=None,
    model=DEFAULT_MODEL,
    effort=DEFAULT_EFFORT,
    video_backend="codex",
    video_model=DEFAULT_VIDEO_MODEL,
    video_effort=DEFAULT_VIDEO_EFFORT,
    allow_dirty=False,
):
    owner = harness_root / "execution" / case
    owner.mkdir(parents=True, exist_ok=False)
    batch_name = f"{case}-raw"
    batch_root = harness_root / "runs" / batch_name
    vlist = [str(Path(v).resolve()) for v in (video_files if isinstance(video_files, (list, tuple)) else [video_files])]
    id_list = (
        [s.strip() for s in ids.split(",") if s.strip()]
        if ids
        else ([case] if len(vlist) == 1 else [f"{case}_{i:02d}" for i in range(1, len(vlist) + 1)])
    )
    video_dir = (batch_root / "videos" / id_list[0]) if len(id_list) == 1 else (batch_root / "videos")
    commit = subprocess.check_output(["git", "-C", str(code), "rev-parse", "HEAD"], text=True).strip()
    if not allow_dirty and subprocess.check_output(
        ["git", "-C", str(code), "status", "--porcelain", "--untracked-files=no", "--", "."], text=True
    ).strip():
        raise ValueError("Select a clean frozen checkout in " + str(code))
    rt_path = install_runtime(owner, code, harness_root, None)
    env = environment(owner, video_dir, code, harness_root)
    setup = [
        PYTHON,
        "-B",
        "-m",
        "obj_retarget.batch",
        "new",
        batch_name,
        "--root",
        str(harness_root / "runs"),
        "--videos",
        *vlist,
        "--ids",
        ",".join(id_list),
        "--gpus",
        str(gpu),
    ]
    if mesh:
        setup += ["--mesh", str(Path(mesh).resolve())]
    init_cmd = [
        PYTHON, "-B", "-m", "obj_retarget.pipeline", "init", str(batch_root),
        "--backend", "agy", "--video-backend", str(video_backend),
    ]
    if mesh:
        init_cmd += ["--mesh", str(Path(mesh).resolve())]
    if frozen_assets:
        init_cmd += ["--frozen-assets", str(Path(frozen_assets).resolve())]
    with (owner / "batch_setup.log").open("w") as out:
        subprocess.run(setup, cwd=code, env=env, stdout=out, stderr=subprocess.STDOUT, check=True)
        subprocess.run(init_cmd, cwd=code, env=env, stdout=out, stderr=subprocess.STDOUT, check=True)
    pipe_path = batch_root / "pipeline" / "pipeline.json"
    pipe_cfg = read(pipe_path)
    for tier in ("T1", "T2", "T3"):
        pipe_cfg["tiers"][tier] = dict(backend="agy", model=model, effort=effort)
    pipe_cfg["tiers"]["TV"] = dict(backend=str(video_backend), model=str(video_model), effort=str(video_effort))
    if str(video_backend) != "agy":
        pipe_cfg["stage_agents"] = {}
    pipe_cfg["runtime"] = str(rt_path)
    pilots = [s.strip() for s in pilot_videos.split(",") if s.strip()] if pilot_videos else None
    if pilots:
        pipe_cfg.setdefault("items", {})["video"] = pilots
    write(pipe_path, pipe_cfg)
    write(
        owner / "launch.json",
        dict(
            mode="raw_pipeline",
            case=case,
            commit=commit,
            code=str(code),
            harness_root=str(harness_root),
            gpu=str(gpu),
            batch_root=str(batch_root),
            output=str(video_dir),
            sources=vlist,
            ids=id_list,
            pilot_videos=pilots,
            frozen_assets=str(Path(frozen_assets).resolve()) if frozen_assets else None,
            runtime=str(rt_path),
            backend="agy",
            video_backend=str(video_backend),
            video_model=str(video_model),
            video_effort=str(video_effort),
            agy_bin=AGY_BIN,
            model=model,
            reasoning_effort=effort,
            blender_port_base=BLENDER_PORT_BASE,
            wall_seconds_snapshot=BUDGET,
            job_cleanup_at_snapshot=False,
            setup_commands=[setup, init_cmd],
        ),
    )
    return owner


def run(owner, resume=False, prompt_override=None):
    cfg = read(owner / "launch.json")
    code = Path(cfg["code"])
    harness_root = Path(cfg.get("harness_root") or owner.parents[1])
    output = Path(cfg["output"])
    env = environment(owner, output, code, harness_root)
    if cfg.get("mode") == "raw_pipeline":
        launch_number = len(list(owner.glob("pipeline-*.log"))) + 1
        start_path = owner / "start.json"
        start = read(start_path)["epoch"] if start_path.is_file() else time.time()
        cmd = [PYTHON, "-B", "-m", "obj_retarget.pipeline", "run", cfg["batch_root"], "--every", "3"]
        if not start_path.is_file():
            write(start_path, dict(epoch=start, local=datetime.now().astimezone().isoformat(), command=cmd))
        if not (owner / "snapshot_45min.json").exists() and time.time() < start + BUDGET:
            with (owner / "snapshot_scheduler.log").open("ab") as log:
                subprocess.Popen(
                    [sys.executable, str(Path(__file__).resolve()), owner.name, "--harness-root", str(harness_root), "--snapshot-only"],
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
        log_path = owner / f"pipeline-{launch_number:02}.log"
        with log_path.open("w") as log:
            proc = subprocess.Popen(
                cmd,
                cwd=code,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            write(owner / f"process-{launch_number:02}.json", dict(pid=proc.pid, command=cmd))
            rc = proc.wait()
        status_cmd = [PYTHON, "-B", "-m", "obj_retarget.pipeline", "status", cfg["batch_root"]]
        st = json.loads(subprocess.check_output(status_cmd, cwd=code, env=env, text=True))
        write(owner / f"end-{launch_number:02}.json", dict(exit_code=rc, seconds=round(time.time() - start, 3), pipeline_status=st))
        if rc == 0:
            v_stage = next((s for s in st.get("stages", []) if s.get("stage") == "video"), {})
            v_items = v_stage.get("items") or {}
            if not v_items.get("accepted"):
                return 2
        return rc

    launch_number = len(list(owner.glob("events-*.jsonl"))) + 1
    if not resume and launch_number != 1:
        raise ValueError("This task has already started; use --resume for its own conversation.")
    prompt_path = cfg["prompt"]
    if resume:
        first_tel = parse_agy_stream(owner / "events-01.jsonl")
        conv_id = first_tel["conversation_id"]
        if not conv_id:
            raise RuntimeError("Cannot --resume: no conversation_id found in events-01.jsonl")
        message = prompt_override or (
            f"继续完成原视频任务（先读 {output}/notes.md 和 `video_task next`，复用已完成检查点、候选和作业，不要重头重做）。"
        )
        tail_args = ["--conversation", conv_id]
    else:
        message = prompt_override or f"读取 {prompt_path}，严格按其中的要求执行。"
        tail_args = ["--new-project"]

    command = [
        cfg["agy_bin"],
        "-p",
        message,
        "--model",
        cfg["model"],
        "--effort",
        cfg["reasoning_effort"],
        "--output-format",
        "stream-json",
        "--dangerously-skip-permissions",
        "--disable-slash-commands",
        "--add-dir",
        str(code),
        "--add-dir",
        str(cfg["batch_root"]),
        "--add-dir",
        str(owner),
        *tail_args,
    ]
    start_path = owner / "start.json"
    start = read(start_path)["epoch"] if (resume and start_path.is_file()) else time.time()
    if not start_path.is_file():
        write(start_path, dict(epoch=start, local=datetime.now().astimezone().isoformat(), command=command))
    if not (owner / "snapshot_45min.json").exists() and time.time() < start + BUDGET:
        with (owner / "snapshot_scheduler.log").open("ab") as log:
            subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), owner.name, "--harness-root", str(harness_root), "--snapshot-only"],
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

    events_file = owner / f"events-{launch_number:02}.jsonl"
    stderr_file = owner / f"stderr-{launch_number:02}.log"
    with events_file.open("x") as events, stderr_file.open("x") as err:
        child = subprocess.Popen(
            command,
            cwd=code,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=events,
            stderr=err,
            start_new_session=True,
        )
        write(owner / f"process-{launch_number:02}.json", dict(pid=child.pid, command=command, started=time.time()))
        while child.poll() is None:
            time.sleep(5)
            try:
                if events_file.is_file() and time.time() - events_file.stat().st_mtime > 90:
                    tail = events_file.read_text(errors="replace").splitlines()[-2:]
                    if any('"step_type":"error_message"' in l or '"step_type": "error_message"' in l for l in tail):
                        os.killpg(child.pid, 15)
                        time.sleep(3)
                        if child.poll() is None:
                            os.killpg(child.pid, 9)
                        break
            except OSError:
                pass
        exit_code = child.wait()

    tel = parse_agy_stream(events_file)
    (owner / f"last_message-{launch_number:02}.md").write_text(tel["response"])
    if tel["init_model"] and tel["init_model"] != cfg["model"]:
        raise RuntimeError(f"Model identity mismatch: requested {cfg['model']!r}, runtime reported {tel['init_model']!r}")
    write(owner / f"telemetry-{launch_number:02}.json", tel)
    report = dict(
        exit_code=exit_code,
        conversation_id=tel["conversation_id"],
        verified_runtime_model=tel["init_model"],
        turn_status=tel["status"],
        turn_error=tel["error"],
        usage=tel["usage"],
        tool_call_count=tel["tool_call_count"],
        **inspect(owner, cfg, start),
    )
    write(owner / f"end-{launch_number:02}.json", report)
    return exit_code


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("case")
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--handoff", help="Path to prepared input.json (handoff mode)")
    parser.add_argument("--video", help="Path to a single raw monocular .mp4 (raw pipeline mode)")
    parser.add_argument("--videos", nargs="+", help="Paths to multiple raw monocular .mp4 files for shared main prep")
    parser.add_argument("--ids", help="Comma-separated episode IDs for --videos")
    parser.add_argument("--pilot-videos", help="Comma-separated subset of IDs to run in P11 video stage")
    parser.add_argument("--mesh", help="Optional object mesh for raw pipeline mode")
    parser.add_argument("--frozen-assets", help="Path to frozen_assets/lock.json for incremental expansion")
    parser.add_argument("--code", type=Path, default=CODE_DEFAULT)
    parser.add_argument("--harness-root", type=Path, default=ROOT)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--effort", default=DEFAULT_EFFORT)
    parser.add_argument("--video-backend", default="codex", choices=("codex", "agy", "claude"))
    parser.add_argument("--video-model", default=DEFAULT_VIDEO_MODEL)
    parser.add_argument("--video-effort", default=DEFAULT_VIDEO_EFFORT)
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--message", help="Optional message override when resuming")
    parser.add_argument("--snapshot-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    h_root = args.harness_root.resolve()
    if args.snapshot_only:
        take_snapshot(h_root / "execution" / args.case)
    else:
        sys.path.insert(0, str(args.code.resolve()))
        if args.resume:
            target = h_root / "execution" / args.case
        elif args.videos or args.video:
            vids = args.videos if args.videos else [args.video]
            target = configure_raw_video(
                args.case,
                vids,
                args.gpu,
                args.code.resolve(),
                h_root,
                args.ids,
                args.pilot_videos,
                args.mesh,
                args.frozen_assets,
                args.model,
                args.effort,
                args.video_backend,
                args.video_model,
                args.video_effort,
                args.allow_dirty,
            )
        else:
            target = configure_handoff(
                args.case,
                args.gpu,
                args.code.resolve(),
                h_root,
                args.handoff,
                args.model,
                args.effort,
            )
        sys.exit(run(target, args.resume, args.message))
