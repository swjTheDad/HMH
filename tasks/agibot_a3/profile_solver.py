"""Profile a real full-trajectory linearization and export its identical QP for backend benchmarks."""

import argparse
import cProfile
import json
import pstats
import time
from pathlib import Path

import numpy as np
from scipy import sparse

from human2robot.data.contracts import load_task
from tasks.shared_trajectory.evaluation import executor
from tasks.shared_trajectory.optimizer import ConstrainedTrajectory, Settings
from tasks.shared_trajectory.qp import elastic_problem, solve_qp

from .assets import save
from .scene import prepare_backend


def run(body, motion, anchors, output, workers=8, no_qp=False):
    output.mkdir(parents=True, exist_ok=False)
    task = load_task(body / "task.json")
    backend, provider, targets, raw = prepare_backend(task, output / "backend")
    config = json.loads((body / "settings.json").read_text())
    config["evaluation_workers"] = workers
    opt = ConstrainedTrajectory(backend, provider, raw, targets, Settings(**config))
    q = np.load(motion)["body_qpos"]
    anchors = np.load(anchors)
    timings = {}
    prof = cProfile.Profile()
    with executor(opt, workers) as pool:
        opt.pool = pool
        start = time.perf_counter()
        prof.enable()
        obj, con, hard, lo, hi = opt.linearize(q, anchors)
        prof.disable()
        timings["linearization_s"] = time.perf_counter() - start
        opt.trust_region *= 1.15
        start = time.perf_counter()
        cached_lo, cached_hi = opt.step_bounds(q)
        timings["cached_bound_refresh_s"] = time.perf_counter() - start
        start = time.perf_counter()
        fresh_obj, fresh_con, fresh_hard, fresh_lo, fresh_hi = opt.linearize(q, anchors)
        timings["avoided_relinearization_s"] = time.perf_counter() - start
        for cached, fresh in ((obj, fresh_obj), (con, fresh_con), (hard, fresh_hard)):
            difference = cached.matrix() - fresh.matrix()
            np.testing.assert_allclose(difference.data, 0, atol=1e-10)
            np.testing.assert_array_equal(cached.lower, fresh.lower)
            np.testing.assert_array_equal(cached.upper, fresh.upper)
        np.testing.assert_array_equal(cached_lo, fresh_lo)
        np.testing.assert_array_equal(cached_hi, fresh_hi)
        save(
            output / "cache_verification.json",
            {"all_objective_constraint_rows_and_bounds_identical": True, "trust_region_changed": True},
        )
    opt.pool = None
    save(output / "timings.json", timings)
    prof.dump_stats(str(output / "linearization.prof"))
    with (output / "linearization.txt").open("w") as f:
        pstats.Stats(prof, stream=f).sort_stats("cumtime").print_stats(45)
    if no_qp:
        return
    start = time.perf_counter()
    J, C, H = obj.matrix(), con.matrix(), hard.matrix()
    damping = sparse.diags(np.r_[np.full(opt.com_start, 0.1), np.zeros(opt.nvar - opt.com_start)])
    P, gradient, A, lower, upper = elastic_problem(
        J,
        np.asarray(obj.lower),
        C,
        con.lower,
        con.upper,
        H,
        hard.lower,
        hard.upper,
        lo,
        hi,
        damping,
        10000.0,
        exact=True,
    )
    timings["matrix_build_s"] = time.perf_counter() - start
    for name, value in (("P", P), ("A", A)):
        sparse.save_npz(output / (name + ".npz"), value)
    np.savez_compressed(output / "vectors.npz", gradient=gradient, lower=lower, upper=upper)
    save(
        output / "problem.json",
        {"variables": len(gradient), "constraints": A.shape[0], "nnz_P": P.nnz, "nnz_A": A.nnz},
    )
    for threads in (1, 8):
        start = time.perf_counter()
        result = solve_qp(P, gradient, A, lower, upper, threads=threads)
        timings[f"clarabel_{threads}_threads_s"] = time.perf_counter() - start
        timings[f"clarabel_{threads}_threads_residual"] = result.info.primal_violation
        np.save(output / f"clarabel_{threads}_solution.npy", result.x)
        save(output / "timings.json", timings)
        print(timings, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("body", "motion", "anchors", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--no-qp", action="store_true")
    a = p.parse_args()
    run(a.body, a.motion, a.anchors, a.output, a.workers, a.no_qp)
