#!/usr/bin/env python3
"""Retarget the complete reviewed human evidence and publish only an accepted suite."""

from __future__ import annotations

import argparse
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from pathlib import Path

from e2e_paths import ALL_EPISODES, episode_family, object_physics, read_json, resolve_prior, write_json
from stage_b_utils.prepare_clips import prepare

from human2robot.metrics.gates import check_report, check_suite
from tasks.agibot_a3.hands import run as solve_hands
from tasks.agibot_a3.resample_inputs import run as resample
from tasks.agibot_a3.trajopt_adapter import retarget_episode


IGNORED_LIBCCD_ARTIFACT_CHECKS = frozenset(("hand_pen_max_mm", "source_hand_pen_max_mm", "start_available"))


def exact_stage_a_failures(report: dict) -> list[str]:
    fails = [f for f in report.get("failed_checks", []) if f not in IGNORED_LIBCCD_ARTIFACT_CHECKS]
    if not bool((report.get("solver") or {}).get("converged", False)) and "solver_converged" not in fails:
        fails.append("solver_converged")
    if not bool((report.get("validation") or {}).get("kinematic_scene_passed", False)) and "kinematic_scene_passed" not in fails:
        fails.append("kinematic_scene_passed")
    return fails


def run_episode(ep: str, task_root: Path, dest: Path, *, skip_existing: bool = False) -> dict:
    started = time.perf_counter()
    task = task_root / ep / "task.json"
    out = dest / ep
    rep_path = out / "report.json"
    ref_npz = out / "reference_50hz" / "motion_50hz.npz"
    if skip_existing and rep_path.is_file() and ref_npz.is_file():
        cached = read_json(rep_path)
        if not exact_stage_a_failures(cached):
            return cached
        shutil.rmtree(out, ignore_errors=True)
    elif out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    prior = resolve_prior(episode_family(ep, task))
    target = resample(task, out / "input_50hz", **object_physics(prior, read_json(task)["object"]))
    room = task.parent / "room_package.json"
    if room.is_file():
        shutil.copyfile(room, target.parent / room.name)
    hand_dir = out / "hands_50hz"
    solve_hands(target, hand_dir)
    hands_at = time.perf_counter()
    report = retarget_episode(target, hand_dir / "hand_trajectory.npz", out, log=None)
    report["seconds"].update(inputs_and_hands=hands_at - started, end_to_end=time.perf_counter() - started)
    report["exact_fails"] = exact_stage_a_failures(report)
    write_json(out / "report.json", report)
    return report


def main():
    work = Path(os.environ["A3_E2E_WORK_ROOT"]).resolve()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", nargs="+", default=ALL_EPISODES)
    parser.add_argument("--out-root", type=Path, default=work / "stage_a_refs")
    parser.add_argument("--objwm-out", type=Path, help="Package the accepted references here for ObjWM")
    parser.add_argument("--parallel-episodes", type=int, default=12)
    parser.add_argument("--skip-existing", action="store_true", help="Reuse already-accepted Stage A V3 outputs")
    parser.add_argument("--allow-partial", action="store_true", help="Quarantine failed episodes instead of failing the whole batch")
    parser.add_argument("--quarantine-dir", type=Path, default=None, help="Directory for quarantined episode JSONs")
    args = parser.parse_args()
    tasks = Path(os.environ["A3_TASKS_DIR"]).resolve()
    dest = args.out_root.resolve()
    for path in [dest, *([args.objwm_out.resolve()] if args.objwm_out else [])]:
        if not path.is_relative_to(work) or path.is_relative_to(tasks):
            parser.error(f"Output {path} must be under {work} and outside source tasks")
    episodes = list(dict.fromkeys(args.episodes))
    if any(Path(ep).name != ep or ep in (".", "..") for ep in episodes) or args.parallel_episodes < 1:
        parser.error("Expected episode directory names and a positive worker count")
    dest.mkdir(parents=True, exist_ok=True)
    reports, errors = {}, {}
    started = time.perf_counter()
    with ProcessPoolExecutor(min(args.parallel_episodes, len(episodes))) as pool:
        pending = {pool.submit(run_episode, ep, tasks, dest, skip_existing=args.skip_existing): ep for ep in episodes}
        for f in as_completed(pending):
            ep = pending[f]
            try:
                reports[ep] = f.result()
            except Exception as exc:
                errors[ep] = f"{type(exc).__name__}: {exc}"
            print(ep, errors.get(ep) or exact_stage_a_failures(reports[ep]) or "passed", flush=True)

    admitted, quarantined = [], {}
    for ep in episodes:
        if ep in errors:
            quarantined[ep] = {"episode_id": ep, "stage": "stage_a_v3", "reason": errors[ep]}
            continue
        efails = exact_stage_a_failures(reports[ep])
        if efails:
            quarantined[ep] = {
                "episode_id": ep,
                "stage": "stage_a_v3",
                "reason": f"exact_fails={efails}",
                "failed_checks": reports[ep].get("failed_checks", []),
                "report_path": str(dest / ep / "report.json"),
            }
        else:
            admitted.append(ep)

    if args.quarantine_dir is not None:
        args.quarantine_dir.mkdir(parents=True, exist_ok=True)
        for ep, qdoc in quarantined.items():
            write_json(args.quarantine_dir / f"{ep}.json", qdoc)

    checks = [c for ep, r in reports.items() for c in check_report(ep, r)]
    if reports:
        checks.extend(c for c in check_suite({k: r["metrics"] for k, r in reports.items()}) if c.scope == "suite")
        source = check_suite({k: r["source_metrics"] for k, r in reports.items()})
        checks.extend(replace(c, name="source_" + c.name) for c in source if c.scope == "suite")
    passed_strict = len(reports) == len(episodes) and all(c.passed for c in checks)
    passed = (len(admitted) > 0) if args.allow_partial else (len(admitted) == len(episodes) and not errors)
    write_json(dest / "stage_a_gate.json", {
        "episodes": episodes,
        "admitted_episodes": admitted,
        "quarantined_episodes": sorted(quarantined.keys()),
        "passed": passed,
        "passed_strict": passed_strict,
        "errors": errors,
        "checks": [asdict(c) for c in checks],
        "elapsed_s": time.perf_counter() - started,
    })
    if not passed:
        raise SystemExit(2)
    if args.objwm_out:
        dst = args.objwm_out.resolve()
        docs = {ep: prepare(ep, refs=dest, clip_root=dst, logs=dest)[1] for ep in admitted}
        write_json(dst / "manifest_all.json", {ep: {"clip_json": str(dst / ep / "clip.json"),
                   "motion_file": doc["motion_file"]} for ep, doc in docs.items()})


if __name__ == "__main__":
    main()
