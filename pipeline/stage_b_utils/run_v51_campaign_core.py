"""Validate a 15-minute single-suite pilot, then train and evaluate complete held-out cohorts."""

from __future__ import annotations

import csv
import datetime as dt
import fcntl
import json
import math
import os
import queue
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from campaign_paths import (
    CLIPS,
    EPISODES,
    ROOT,
    RUNS,
    SCRIPTS,
    SM,
    SOURCE,
    SUITES,
    TORCHRUN,
    campaign_env,
    digest,
    fingerprint,
    read_json,
    write_json,
)

from human2robot.metrics.rollouts import STABILITY_THRESHOLDS, verify_cohort

EVAL_ENVS = 64
ENVS_PER_RANK = int(os.environ.get("A3_ENVS_PER_RANK", "1024"))


def utc() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def gpu_banks() -> list[list[int]]:
    def smi(*args):
        return subprocess.run(["nvidia-smi", *args], capture_output=True, text=True, cwd=RUNS)

    pinned = os.environ.get("A3_GPU_IDS", "").strip()
    if pinned:
        pool = [int(x) for x in pinned.split(",") if x.strip()]
        if not pool or len(set(pool)) != len(pool):
            raise ValueError(f"A3_GPU_IDS must list distinct GPU indices, got {pinned!r}")
        devices = smi("-i", ",".join(map(str, pool)), "--query-gpu=index,uuid,name", "--format=csv,noheader,nounits")
        devices.check_returncode()
        found = {int(row[0]) for row in csv.reader(devices.stdout.splitlines(), skipinitialspace=True) if row}
        if found != set(pool):
            raise RuntimeError(f"Assigned GPU pool {pool} does not match visible inventory {sorted(found)}")
        with (RUNS / "gpu_checks.jsonl").open("a") as f:
            f.write(json.dumps({"time_utc": utc(), "assigned": pool, "nvidia_smi": devices.stdout}) + "\n")
        ranks = min(int(os.environ.get("A3_RANKS_PER_SUITE", str(min(4, len(pool))))), len(pool))
        return [pool[i : i + ranks] for i in range(0, len(pool) - ranks + 1, ranks)]

    raw = smi()
    record = {"time_utc": utc(), "returncode": raw.returncode, "nvidia_smi": raw.stdout + raw.stderr}
    with (RUNS / "gpu_checks.jsonl").open("a") as f:
        f.write(json.dumps(record) + "\n")
    if raw.returncode:
        raise RuntimeError(record["nvidia_smi"].strip())
    devices = smi("--query-gpu=index,uuid,name", "--format=csv,noheader,nounits")
    procs = smi("--query-compute-apps=gpu_uuid,pid,process_name", "--format=csv,noheader,nounits")
    devices.check_returncode()
    procs.check_returncode()
    hardware = {}
    for idx, uuid, name in csv.reader(devices.stdout.splitlines(), skipinitialspace=True):
        hardware[int(idx)] = (uuid, name)
    if not hardware:
        raise RuntimeError("No NVIDIA GPUs detected via nvidia-smi")
    uuid_index = {value[0]: idx for idx, value in hardware.items()}
    busy = set()
    for row in csv.reader(procs.stdout.splitlines(), skipinitialspace=True):
        if row and row[0] in uuid_index:
            busy.add(uuid_index[row[0]])
    idle = [idx for idx in sorted(hardware) if idx not in busy]
    if not idle:
        raise RuntimeError(f"No idle GPUs available; busy GPUs: {sorted(busy)}")
    ranks = min(int(os.environ.get("A3_RANKS_PER_SUITE", str(min(4, len(idle))))), len(idle))
    banks = [idle[i : i + ranks] for i in range(0, len(idle) - ranks + 1, ranks)]
    return banks if banks else [idle[:1]]


def inventory() -> dict[str, list[int]]:
    banks = gpu_banks()
    return {fam: list(banks[i % len(banks)]) for i, fam in enumerate(SUITES)}


def run_process(argv, gpus, logfile: Path) -> None:
    logfile.parent.mkdir(parents=True, exist_ok=True)
    env = campaign_env()
    env.update(
        CUDA_VISIBLE_DEVICES=",".join(map(str, gpus)),
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        PYTHONUNBUFFERED="1",
    )
    with logfile.open("w") as log:
        subprocess.run(list(map(str, argv)), env=env, cwd=RUNS, stdout=log, stderr=subprocess.STDOUT, check=True)


def multiplex(items, devices, work) -> None:
    pending = queue.Queue()
    for item in items:
        pending.put(item)

    def worker(gpu):
        while True:
            try:
                item = pending.get_nowait()
            except queue.Empty:
                return
            work(item, gpu)

    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        list(pool.map(worker, devices))


def suite_stage(func) -> None:
    banks = gpu_banks()
    if len(banks) == 1 or len(SUITES) <= 1:
        for family in SUITES:
            func(family, list(banks[0]))
        return
    bank_pool: queue.Queue[list[int]] = queue.Queue()
    for b in banks:
        bank_pool.put(list(b))

    def _run_family(family: str) -> None:
        bank = bank_pool.get()
        try:
            func(family, bank)
        finally:
            bank_pool.put(bank)

    with ThreadPoolExecutor(max_workers=min(len(SUITES), len(banks))) as pool:
        futures = [pool.submit(_run_family, family) for family in SUITES]
        for fut in futures:
            fut.result()


def preflight(family: str, gpus: list[int]) -> None:
    folder = RUNS / "preflight_cuda"
    run_process([SM, SCRIPTS / "check_suite.py", family, "--device", "cuda:0"], gpus[:1], folder / (family + ".log"))
    report = read_json(folder / (family + ".json"))
    assert report["finite"] is True and report["graph_capture"] is True
    assert set(report["episodes"]) == set(SUITES[family])
    report["input_fingerprint"] = fingerprint(family)
    write_json(folder / (family + ".json"), report)


def run_name(family: str, polished: bool) -> str:
    return family + "_6clip_v5" + ("_polish" if polished else "")


def training_rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines(keepends=True) if line.endswith("\n")]
    for row in rows:
        for key, value in row.items():
            if isinstance(value, float) and not math.isfinite(value):
                raise FloatingPointError(f"{path}, record {row.get('it')}, field {key} = {value}")
    return rows


def pilot_gate(rows: list[dict], horizons: list[int]) -> dict | None:
    """Evaluate the last minute of the first fifteen post-warmup training minutes."""
    if not rows or max(r.get("training_elapsed_s", 0.0) for r in rows) < 900.0:
        return None
    keys = ("Episode_Termination/anchor_pos", "Episode_Termination/anchor_ori",
            "Metrics/motion/error_anchor_pos", "Pilot/anchor_failures", "Pilot/completed_episodes",
            "Pilot/completed_episode_ticks", "Pilot/rank_steps")
    window = [r for r in rows if 840.0 <= r.get("training_elapsed_s", -1.0) <= 900.0]
    valid = [r for r in window if all(isinstance(r.get(k), (int, float)) and math.isfinite(r[k]) for k in keys)]
    minimum = min(160.0, max(24.0, 0.42 * sum(horizons) / len(horizons)))
    doc = {"training_window_s": [840, 900], "records": len(window), "complete_records": len(valid),
           "min_episode_length_required": minimum, "max_anchor_fall_mean": 0.05,
           "max_anchor_position_error_m": 0.15, "passed": False}
    if len(valid) < 2 or any(any(k in r for k in keys) and r not in valid for r in window):
        return doc
    pos, tilt, error = (sum(r[k] for r in valid) / len(valid) for k in keys[:3])
    falls, episodes, ticks, rank_steps = (sum(r[k] for r in valid) for k in keys[3:])
    if episodes <= 0 or rank_steps <= 0:
        return doc
    duration = ticks / episodes
    doc.update(it_range=[valid[0]["it"], valid[-1]["it"]], anchor_pos_term_mean=pos,
               anchor_ori_term_mean=tilt, error_anchor_pos_mean=error, mean_episode_length=duration,
               completed_episodes=int(episodes), anchor_failures=int(falls),
               all_rank_anchor_failure_fraction=falls / episodes,
               passed=pos + tilt < 0.05 and falls / episodes < 0.05 and error < 0.15 and duration > minimum)
    return doc


def enforce_pilot(out: Path, family: str, rows: list[dict]) -> bool:
    clips = [read_json(CLIPS / ep / "clip.json") for ep in SUITES[family]]
    gate = pilot_gate(rows, [int(c["frames"]) - int(c["start_frame"]) for c in clips])
    if gate is None:
        return False
    gate.update(family=family, checked_utc=utc())
    write_json(out / "pilot_gate_15min.json", gate)
    if not gate["passed"]:
        raise RuntimeError(f"{family} failed its 15-minute pilot: {gate}")
    return True


def train(family: str, gpus: list[int], polished: bool, init_info: dict | None, *, pilot=False) -> None:
    name = family + "_pilot" if pilot else run_name(family, polished)
    out = RUNS / name
    done = out / "campaign_finished.json"
    inputs = fingerprint(family)
    init_dir = Path(init_info["checkpoint_dir"]) if init_info else None
    minutes = int(float(os.environ.get("A3_POLISH_MINUTES", "30")) if polished else float(os.environ.get("A3_PHASE1_MINUTES", "80")))
    if pilot:
        minutes = 15
    expected = {
        "fingerprint": inputs,
        "pilot_protocol": "post-warmup-900s-room-frame-v1",
        "warm_start": str(init_dir) if init_dir else None,
        "minutes": minutes,
    }
    if done.is_file() and all(read_json(done).get(k) == v for k, v in expected.items()):
        assert (out / "checkpoints/latest/world_model.pt").is_file()
        return
    if out.exists():
        archive = RUNS / "interrupted_runs"
        archive.mkdir(exist_ok=True)
        out.rename(archive / f"{name}-{time.time_ns()}")
    out.mkdir(parents=True)

    # If Phase 1 S1 winner was `learned_ema`, seed a clean warm-start dir where actor.pt
    # starts from actor_ema.pt so Phase 2 fine-tunes directly from the smooth EMA policy!
    warm_arg = init_dir
    if polished and init_info is not None and init_info.get("selected_policy") == "learned_ema":
        warm_stage = out / "_warm_start_ema"
        warm_stage.mkdir(parents=True, exist_ok=True)
        for fn in ("world_model.pt", "critic.pt", "actor_ema.pt"):
            if (init_dir / fn).is_file():
                shutil.copy2(init_dir / fn, warm_stage / fn)
        shutil.copy2(init_dir / "actor_ema.pt", warm_stage / "actor.pt")
        warm_arg = warm_stage

    port = 29510 + (gpus[0] if gpus else 0)
    args = [
        TORCHRUN,
        "--nnodes",
        "1",
        f"--nproc_per_node={len(gpus)}",
        "--master_addr",
        "127.0.0.1",
        "--local_addr",
        "127.0.0.1",
        "--master_port",
        str(port),
        "-m",
        "supermimic.scripts.train_objwm_a3",
        "--clips",
        *[CLIPS / ep / "clip.json" for ep in SUITES[family]],
        "--suite-name",
        name,
        "--out",
        out,
        "--minutes",
        str(minutes),
        "--num-envs",
        str(ENVS_PER_RANK),
        "--buffer-size",
        "1200",
        "--wm-horizon",
        "8",
        "--policy-horizon",
        "32",
        "--lr-schedule",
        "cosine" if polished else "constant",
        "--lr-min-ratio",
        "0.50" if polished else "1.0",
        "--snapshot-every",
        "2500" if polished else "5000",
        "--sampling-mode",
        "return",
    ]
    if polished:
        args += [
            "--wm-lr",
            "6e-5",
            "--policy-lr",
            "6e-5",
            "--explore-env-fraction",
            "0.10",
            "--explore-upper-sigma",
            "0.02",
            "--explore-leg-sigma",
            "0.008",
            "--explore-finger-sigma",
            "0.008",
            "--init-from",
            warm_arg,
        ]

    env = campaign_env()
    env.update(
        CUDA_VISIBLE_DEVICES=",".join(map(str, gpus)),
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        PYTHONUNBUFFERED="1",
    )
    log = out / "training.log"
    start = time.monotonic()
    seen = 0
    pilot_checked = polished  # Phase 1 enforces strict 15-min Pilot Gate at step ~14k
    with log.open("w") as f:
        proc = subprocess.Popen(list(map(str, args)), cwd=RUNS, env=env, stdout=f, stderr=subprocess.STDOUT)
        try:
            while proc.poll() is None:
                rows = training_rows(out / "metrics.jsonl")
                if len(rows) > seen:
                    seen = len(rows)
                    row = rows[-1]
                    health = {
                        k: row.get(k)
                        for k in (
                            "it",
                            "Perf/total_fps",
                            "Loss/state",
                            "Loss/contact",
                            "Episode_Termination/anchor_pos",
                            "Metrics/motion/error_anchor_pos",
                            "Train/mean_episode_length",
                            "Train/mean_reward",
                            "Policy/reward",
                            "Reset/top1_bin_prob",
                        )
                    }
                    print(utc(), name, health, flush=True)
                    if not pilot_checked and row.get("training_elapsed_s", 0.0) >= 900.0:
                        pilot_checked = enforce_pilot(out, family, rows)
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    pass
        except BaseException:
            proc.terminate()
            proc.wait()
            raise
    if proc.returncode:
        raise RuntimeError(f"{name} exited {proc.returncode}. See {log}")
    final = read_json(out / "checkpoints/latest/info.json")
    assert final["world_size"] == len(gpus) and final["total_envs"] == len(gpus) * ENVS_PER_RANK
    assert f"Wall-clock budget of {minutes}.0 min reached" in log.read_text()
    rows = training_rows(out / "metrics.jsonl")
    if not pilot_checked and not enforce_pilot(out, family, rows):
        raise RuntimeError(f"{family} stopped before the fifteen-minute pilot could be evaluated")
    if not any("Loss/state" in r and "Loss/contact" in r for r in rows):
        raise ValueError(f"{name} has no WM update metrics")
    write_json(
        done,
        {
            **expected,
            **final,
            "warm_start_policy": init_info.get("selected_policy") if init_info else None,
            "elapsed_seconds_including_setup": time.monotonic() - start,
            "gpus": gpus,
            "metrics_rows": len(rows),
        },
    )


def checked_metrics(path: Path, ep: str, run: Path, ckpt: str, policy: str, seed: int) -> dict:
    m = read_json(path / "metrics.json")
    verify_cohort(m, seed=seed, worlds=EVAL_ENVS)
    assert (m["episode"], m["env_seed"], m["num_envs"], m["policy"]) == (ep, seed, EVAL_ENVS, policy)
    assert Path(m["checkpoint"]).resolve() == (run / "checkpoints" / ckpt).resolve()
    assert 0.0 <= m["success_rate"] <= 1.0 and 0.0 <= m["completion_fraction_mean"] <= 1.0
    if policy in ("learned", "learned_ema"):
        for k in ("k1", "k4", "k8"):
            metrics = m["world_model_open_loop"][k]
            assert all(
                math.isfinite(metrics[v])
                for v in ("object_pos_err_m", "root_pos_err_m", "joint_pos_rmse_rad", "contact_positive_recall")
            )
    return m


def eval_one(item, gpu: int) -> None:
    run, ep, ckpt, seed, policy, video, out = item
    wfile = "actor_ema.pt" if policy == "learned_ema" else "actor.pt"
    signature = {
        "checkpoint": ckpt,
        "weights": digest(run / "checkpoints" / ckpt / wfile),
        "dynamics": digest(run / "checkpoints" / ckpt / "world_model.pt"),
        "clip": digest(CLIPS / ep / "clip.json"),
        "evaluation_protocol": "full-trajectory-raw-state-v3",
        "seed": seed,
        "policy": policy,
        "video": video,
    }
    stamp = out / "campaign_eval.json"
    if stamp.is_file() and read_json(stamp) == signature:
        checked_metrics(out, ep, run, ckpt, policy, seed)
        if not video or (out / f"{ep}_physics_vs_reference.mp4").is_file():
            return
    argv = [
        SM,
        "-m",
        "supermimic.scripts.eval_objwm_a3",
        "--run",
        run,
        "--clip",
        CLIPS / ep / "clip.json",
        "--checkpoint",
        ckpt,
        "--out",
        out,
        "--seed",
        str(seed),
        "--policy",
        policy,
        "--num-envs",
        str(EVAL_ENVS),
        "--device",
        "cuda:0",
    ]
    argv.append("--no-video")
    run_process(argv, [gpu], out / "evaluation.log")
    checked_metrics(out, ep, run, ckpt, policy, seed)
    if video:
        run_process(
            [SM, SCRIPTS / "render_zero.py", "--episode", ep, "--result-set", out.parent.name, "--skip-sheets"],
            [gpu],
            out / "render.log",
        )
        assert (out / f"{ep}_physics_vs_reference.mp4").stat().st_size > 0
    write_json(stamp, signature)


def sweep(family: str, gpus: list[int], polished: bool) -> None:
    name = run_name(family, polished)
    run = RUNS / name
    checkpoints = run / "checkpoints"
    steps = sorted(p.name for p in checkpoints.glob("step_*") if p.is_dir())
    if not steps:
        raise ValueError(f"{name} has no periodic snapshots")
    # For Phase 1 (5000-step intervals), skip the very earliest warm-up steps (<15000) if >=6 snapshots exist
    if not polished and len(steps) > 4:
        filtered = [s for s in steps if int(s.split("_")[1]) >= 15000]
        if filtered:
            steps = filtered
    ids = steps + ["latest"]
    folder = RUNS / "sweep_s1" / name
    modes = ("learned", "learned_ema")
    jobs = [
        (run, ep, ck, 1, mode, False, folder / f"{ck}_{mode}" / ep)
        for ck in ids
        for mode in modes
        for ep in SUITES[family]
    ]
    multiplex(jobs, gpus, eval_one)
    scores = {}
    for ck in ids:
        for mode in modes:
            cand_id = f"{ck}:{mode}"
            sub = folder / f"{ck}_{mode}"
            per_ep = {ep: checked_metrics(sub / ep, ep, run, ck, mode, 1) for ep in SUITES[family]}
            n_ep = max(1, len(per_ep))
            scores[cand_id] = {
                "checkpoint": ck,
                "policy": mode,
                "mean_stable_success_rate": sum(m["stable_success_rate"] for m in per_ep.values()) / n_ep,
                "mean_success_rate": sum(m["success_rate"] for m in per_ep.values()) / n_ep,
                "mean_completion_fraction": sum(m["completion_fraction_mean"] for m in per_ep.values()) / n_ep,
                "per_episode": {
                    ep: {
                        "stable_success_rate": m["stable_success_rate"],
                        "success_rate": m["success_rate"],
                        "completion_fraction": m["completion_fraction_mean"],
                        "stability_metrics_all_worlds": m.get("stability_metrics_all_worlds"),
                        "metrics_file": str((sub / ep / "metrics.json").relative_to(ROOT)),
                    }
                    for ep, m in per_ep.items()
                },
            }
    best_key = max(
        scores,
        key=lambda k: (
            scores[k]["mean_stable_success_rate"],
            scores[k]["mean_success_rate"],
            scores[k]["mean_completion_fraction"],
        ),
    )
    best_entry = scores[best_key]
    write_json(
        folder / "selection.json",
        {
            "suite": name,
            "seed": 1,
            "worlds_per_clip": EVAL_ENVS,
            "selected_candidate": best_key,
            "selected_checkpoint": best_entry["checkpoint"],
            "selected_policy": best_entry["policy"],
            "selected_mean_stable_success_rate": best_entry["mean_stable_success_rate"],
            "selected_mean_success_rate": best_entry["mean_success_rate"],
            "selected_mean_completion_fraction": best_entry["mean_completion_fraction"],
            "candidates": scores,
        },
    )
    print(
        utc(),
        f"S1 winner [{name}]: {best_key} -> StableSR={100*best_entry['mean_stable_success_rate']:.2f}%, "
        f"SR={100*best_entry['mean_success_rate']:.2f}%, CF={100*best_entry['mean_completion_fraction']:.2f}%",
        flush=True,
    )


def selected_info(family: str, polished: bool) -> dict:
    name = run_name(family, polished)
    sel = read_json(RUNS / "sweep_s1" / name / "selection.json")
    ck = sel["selected_checkpoint"]
    return {
        "run_name": name,
        "run_dir": str(RUNS / name),
        "checkpoint": ck,
        "checkpoint_dir": str(RUNS / name / "checkpoints" / ck),
        "selected_policy": sel["selected_policy"],
        "s1_mean_stable_success_rate": sel["selected_mean_stable_success_rate"],
        "s1_mean_success_rate": sel["selected_mean_success_rate"],
        "s1_mean_completion_fraction": sel["selected_mean_completion_fraction"],
    }


def overall_selected_info(family: str) -> dict:
    p1 = selected_info(family, False)
    p2 = selected_info(family, True)
    winner = max(
        (p1, p2),
        key=lambda d: (
            d["s1_mean_stable_success_rate"],
            d["s1_mean_success_rate"],
            d["s1_mean_completion_fraction"],
        ),
    )
    write_json(
        RUNS / "sweep_s1" / f"{family}_overall_selection.json",
        {"family": family, "seed": 1, "phase1": p1, "polish": p2, "overall_winner": winner},
    )
    return winner


def heldout(family: str, gpus: list[int]) -> None:
    p1 = selected_info(family, False)
    p2 = selected_info(family, True)
    best = overall_selected_info(family)
    jobs = []
    for ep in SUITES[family]:
        # 1. Zero-residual baseline on S2 (using Phase 1 ckpt container for runner init)
        jobs.append((Path(p1["run_dir"]), ep, p1["checkpoint"], 2, "zero", False, RUNS / "eval_zero_s2" / ep))
        # 2. Phase 1 S1 winner on S2 (with video)
        jobs.append(
            (Path(p1["run_dir"]), ep, p1["checkpoint"], 2, p1["selected_policy"], True, RUNS / "eval_s2" / ep)
        )
        # 3. Phase 2 Polish S1 winner on S2 (with video)
        jobs.append(
            (Path(p2["run_dir"]), ep, p2["checkpoint"], 2, p2["selected_policy"], True, RUNS / "eval_s2_polish" / ep)
        )
        # 4. S1-overall winner on S2 (with video)
        jobs.append(
            (Path(best["run_dir"]), ep, best["checkpoint"], 2, best["selected_policy"], True, RUNS / "eval_s2_best" / ep)
        )
        # 5. S1-overall winner on unseen S3=3 (64 fresh DR worlds/clip!)
        jobs.append(
            (Path(best["run_dir"]), ep, best["checkpoint"], 3, best["selected_policy"], False, RUNS / "eval_s3_best" / ep)
        )
    multiplex(jobs, gpus, eval_one)


def sheets() -> None:
    cmd = [SOURCE / "bin/video-sheets"]
    for dest in ("eval_s2", "eval_s2_polish", "eval_s2_best"):
        for ep in EPISODES:
            folder = RUNS / dest / ep
            video = folder / f"{ep}_physics_vs_reference.mp4"
            if not video.is_file():
                continue
            with (folder / "sheets.log").open("w") as f:
                subprocess.run(
                    [*cmd, video, folder / "sheets"],
                    check=True,
                    cwd=RUNS,
                    env=campaign_env(),
                    stdout=f,
                    stderr=subprocess.STDOUT,
                )
            assert (folder / "sheets/overview_sheet.jpg").stat().st_size > 0


def run_pilot(family, gpus):
    from gate_v51_preloads_cuda import zero_family

    zero_family(family, gpus)
    preflight(family, gpus)
    train(family, gpus, False, None, pilot=True)
    run = RUNS / (family + "_pilot")
    outputs = RUNS / "pilot_s1"
    jobs = [(run, ep, "latest", 1, "learned", True, outputs / ep) for ep in SUITES[family]]
    multiplex(jobs, gpus, eval_one)
    records = {}
    for ep in SUITES[family]:
        folder = outputs / ep
        video = folder / f"{ep}_physics_vs_reference.mp4"
        subprocess.run([SOURCE / "bin/video-sheets", video, folder / "sheets"], env=campaign_env(), check=True)
        data = read_json(folder / "metrics.json")
        baseline = read_json(RUNS / "zero_s1" / family / ep / "warp/metrics.json")
        verify_cohort(data, seed=1)
        verify_cohort(baseline, seed=1)
        metrics = data["stability_metrics_all_worlds"]
        records[ep] = {"metrics": str(folder / "metrics.json"), "worlds": data["num_envs"],
                       "contact_sheet": str(folder / "sheets/overview_sheet.jpg"),
                       "stable_success": data["stable_success_rate"], "zero_stable_success": baseline["stable_success_rate"],
                       "physical_stability": all(metrics[k] < v for k, v in data["stability_thresholds"].items())}
    learned = sum(x["stable_success"] for x in records.values()) / len(records)
    zero = sum(x["zero_stable_success"] for x in records.values()) / len(records)
    passed = (learned > zero or learned == zero == 1.) and all(
        r["stable_success"] > 0. and r["physical_stability"] for r in records.values()
    )
    gate = {"family": family, "seed": 1, "passed": passed, "episodes": records, "mean_stable_success": learned,
            "zero_mean_stable_success": zero, "training_gate": str(run / "pilot_gate_15min.json")}
    write_json(outputs / "pilot_evaluation.json", gate)
    if not passed:
        raise RuntimeError(f"{family} failed physical pilot evaluation. See {outputs / 'pilot_evaluation.json'}")


def summarize_heldout():
    results = {}
    for family, episodes in SUITES.items():
        records = {}
        for ep in episodes:
            records[ep] = {}
            for seed in (2, 3):
                path = RUNS / f"eval_s{seed}_best" / ep / "metrics.json"
                m = read_json(path)
                verify_cohort(m, seed=seed, worlds=EVAL_ENVS)
                stability = m["stability_metrics_all_worlds"]
                records[ep][seed] = {"metrics": str(path), "worlds": EVAL_ENVS, "success_rate": m["success_rate"],
                                     "stable_success_rate": m["stable_success_rate"], "stability": stability,
                                     "physical_stability_passed": all(stability[k] < v for k, v in STABILITY_THRESHOLDS.items())}
        scores = [v["stable_success_rate"] for row in records.values() for v in row.values()]
        results[family] = {"episodes": records, "stable_success_mean": sum(scores) / len(scores),
                           "physical_stability_passed": all(v["physical_stability_passed"] for row in records.values() for v in row.values()),
                           "stable_success_min": min(scores), "worlds": EVAL_ENVS * len(scores)}
    write_json(RUNS / "heldout_results.json", results)
    if not all(s["physical_stability_passed"] and s["stable_success_min"] > 0. for s in results.values()):
        raise RuntimeError(f"Held-out physical stability or clip coverage failed. See {RUNS / 'heldout_results.json'}")


def main() -> None:
    RUNS.mkdir(exist_ok=True)
    with (RUNS / "campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = {"started_utc": utc(), "status": "running"}
        try:
            from gate_v51_preloads_cuda import pilot_family, zero_family

            state["stage"] = "single_suite_pilot"
            write_json(RUNS / "campaign_state.json", state)
            run_pilot(pilot_family(), gpu_banks()[0])
            if os.environ.get("A3_PILOT_ONLY") == "1":
                state.update(status="pilot_evaluated", finished_utc=utc())
                return
            stages = [
                ("zero_cpu_and_warp", zero_family),
                ("gpu_preflight", preflight),
                ("phase1", lambda f, g: train(f, g, False, None)),
                ("phase1_s1", lambda f, g: sweep(f, g, False)),
                ("polish", lambda f, g: train(f, g, True, selected_info(f, False))),
                ("polish_s1", lambda f, g: sweep(f, g, True)),
                ("heldout_s2_s3", heldout),
            ]
            for stage, func in stages:
                state["stage"] = stage
                write_json(RUNS / "campaign_state.json", state)
                suite_stage(func)
            state["stage"] = "contact_sheets"
            write_json(RUNS / "campaign_state.json", state)
            sheets()
            summarize_heldout()
            state.update(status="rollouts_complete", stage="complete", finished_utc=utc())
        except Exception as exc:
            state.update(status="blocked", error=str(exc), checked_utc=utc())
            raise
        finally:
            write_json(RUNS / "campaign_state.json", state)


if __name__ == "__main__":
    main()
