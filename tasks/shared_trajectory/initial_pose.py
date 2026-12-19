"""Independent source-seeded body IK; continuity is restored by the whole-clip solve."""

import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
from scipy import sparse
from scipy.spatial.transform import Rotation

from .footsteps import anchor_error
from .geometry import integrate
from .initial_branches import select_branches
from .qp import elastic_problem, solve_qp

_optimizer = None


def _initialize_worker(opt):
    global _optimizer
    _optimizer = opt


def _frame(payload):
    t, iterations, *seed = payload
    opt = _optimizer
    q, anchors = opt.initial.copy(), opt.anchors_prior.copy()
    if seed:
        q[t] = seed[0]
    offset = t * opt.d
    segments = sorted({int(k) for k in opt.gait.segment_ids[t] if k >= 0})
    cols = np.r_[
        np.arange(offset, offset + opt.d),
        [opt.anchor_start + 3 * k + i for k in segments for i in range(3)],
    ].astype(int)
    for joint in opt.backend.joints:
        q[t, joint.qpos_address] = np.clip(q[t, joint.qpos_address], *opt.natural_limits[joint.name])
    trust = 0.15

    def systems(pose, foot_anchors):
        opt.trust_region = trust
        obj, con, _, lower, upper = opt.linearize(pose, foot_anchors, frame_indices=[t])
        for k in segments:
            sigma = opt.anchor_sigma
            obj.add(
                [(opt.anchor_start + 3 * k, np.diag(1 / sigma))],
                anchor_error(opt.anchors_prior[k], foot_anchors[k]) / sigma,
            )
        return obj, con, lower[cols], upper[cols]

    def forward_merit(pose, foot_anchors, pen):
        obj_sq, con_v, _ = opt._evaluate_frames_forward(pose, foot_anchors, True, [t])
        for k in segments:
            sigma = opt.anchor_sigma
            r_anc = anchor_error(opt.anchors_prior[k], foot_anchors[k]) / sigma
            obj_sq += float(r_anc @ r_anc)
        merit_val = 0.5 * (obj_sq + pen * float(con_v @ con_v))
        return merit_val, float(con_v.max(initial=0.0))

    cached_oc = None
    last_cost, last_con_max = None, None
    penalty = 1000.0
    for iteration in range(iterations):
        if cached_oc is None:
            obj, con, lo, hi = systems(q, anchors)
        else:
            obj, con = cached_oc
            opt.trust_region = trust
            full_lo, full_hi = opt.step_bounds(q)
            lo, hi = full_lo[cols], full_hi[cols]
        cached_oc = (obj, con)
        J, C = obj.matrix()[:, cols], con.matrix()[:, cols]
        rhs = np.asarray(obj.lower)
        error = opt.residuals(con)
        before = 0.5 * float(rhs @ rhs + penalty * (error @ error))
        last_cost, last_con_max = before, float(error.max(initial=0.0))
        problem = elastic_problem(
            J,
            rhs,
            C,
            con.lower,
            con.upper,
            sparse.csc_matrix((0, len(cols))),
            [],
            [],
            lo,
            hi,
            0.1 * sparse.eye(len(cols)),
            penalty,
        )
        solution = solve_qp(*problem)
        if solution.x is None or not np.isfinite(solution.x).all():
            raise RuntimeError(f"Frame {t} initialization QP: {solution.info.status}")
        step = solution.x[: len(cols)]
        if np.max(abs(step)) < 1e-4:
            break
        accepted = False
        for alpha in (1.0, 0.5, 0.25, 0.125):
            trial = q.copy()
            trial[t] = integrate(opt.model, opt.backend.dofs, q[t : t + 1], alpha * step[: opt.d][None])[0]
            next_anchors = anchors.copy()
            for i, k in enumerate(segments):
                next_anchors[k] += alpha * step[opt.d + 3 * i : opt.d + 3 * i + 3]
            after, trial_con_max = forward_merit(trial, next_anchors, penalty)
            if after < before:
                q, anchors = trial, next_anchors
                last_cost, last_con_max = after, trial_con_max
                cached_oc = None
                accepted = True
                break
        trust = min(0.15, trust * 1.2) if accepted and alpha == 1 else max(0.002, trust * 0.6)
        if (accepted and np.max(abs(alpha * step)) < 1e-4) or (not accepted and trust <= 0.0021):
            break
    if last_cost is None:
        last_cost, last_con_max = forward_merit(q, anchors, penalty)
    return (
        t,
        q[t],
        dict(
            frame=t,
            constraint_max=float(last_con_max),
            iterations=iteration + 1,
            seed="current_frame_source_human",
            local_cost=float(last_cost),
        ),
    )


def _transport(opt, pose, previous, current):
    pose = pose.copy()
    pose[:3] += opt.initial[current, :3] - opt.initial[previous, :3]
    delta = opt.pelvis_targets[current] @ opt.pelvis_targets[previous].T
    pose[3:7] = (Rotation.from_matrix(delta) * Rotation.from_quat(pose[3:7], scalar_first=True)).as_quat(
        scalar_first=True
    )
    return pose


def _continuation(payload):
    """An additional IK branch, never the sole source of body initialization."""
    indices, pose, iterations = payload
    previous, result = indices[0], []
    for t in indices:
        seed = _transport(_optimizer, pose, previous, t)
        item = _frame((t, iterations, seed))
        result.append(item)
        previous, pose = t, item[1]
    return result


def initialize_poses(opt, iterations=12):
    """Solve each frame from its own human seed, without propagating a bad body basin.

    Frames have independent provisional support anchors and identical constraints.
    The caller forms interval median anchors and projects velocity before the
    unchanged whole-clip optimizer restores contacts, continuity and dynamics.
    """
    q, reports, old_trust = opt.initial.copy(), [], opt.trust_region
    payloads = []
    for t in range(opt.n):
        neutral = opt.initial[t].copy()
        for side in ("left", "right"):
            for joint in opt.backend._arm_joints_by_side[side]:
                neutral[joint.qpos_address] = opt.model.qpos0[joint.qpos_address]
        payloads.extend([(t, iterations), (t, iterations, neutral)])
    workers = opt.settings.evaluation_workers

    def collect(mapper):
        start = time.monotonic()
        first = []
        for t, pose, report in mapper(_frame, payloads):
            first.append((t, pose, report))
            if len(first) % 2 == 0:
                best = min(first[-2:], key=lambda item: item[2]["local_cost"])
                q[t] = best[1]
            if t % 24 == 0 and len(first) % 2 == 0:
                print("Source body initialization", report, flush=True)
        first_seconds = time.monotonic() - start
        # Neighbor seeds are computed from the complete first pass, so no
        # previous-frame error is recursively propagated through the clip.
        extra = []
        neigh_iters = max(5, (2 * iterations) // 3)
        for t in range(opt.n):
            for neighbor in (max(0, t - 1), min(opt.n - 1, t + 1)):
                pose = _transport(opt, q[neighbor], neighbor, t)
                extra.append((t, neigh_iters, pose))
        start = time.monotonic()
        alternatives = list(mapper(_frame, extra))
        neighbor_seconds = time.monotonic() - start
        candidates = [
            [
                first[2 * t],
                first[2 * t + 1],
                alternatives[2 * t],
                alternatives[2 * t + 1],
            ]
            for t in range(opt.n)
        ]

        def select():
            poses = np.array([[item[1] for item in frame] for frame in candidates])
            costs = np.array([[item[2]["local_cost"] for item in frame] for frame in candidates])
            return select_branches(opt, poses, costs)

        selected, branch_report = select()
        continuation_seconds = 0.0
        # Pay for serial branch tracing only when parallel candidates still
        # have a genuine multi-radian branch jump (>0.85x speed limit). Minor
        # local speed excess is projected cleanly by project_initial_joint_velocity.
        if branch_report["maximum_relative_speed_excess_after"] > 1.25:
            cont_iters = 2
            start = time.monotonic()
            forward, backward = mapper(
                _continuation,
                [
                    (list(range(opt.n)), q[0], cont_iters),
                    (list(range(opt.n - 1, -1, -1)), q[-1], cont_iters),
                ],
            )
            backward.reverse()
            continuation_seconds = time.monotonic() - start
            for t in range(opt.n):
                candidates[t].extend([forward[t], backward[t]])
            selected, branch_report = select()
        branch_report.update(
            first_pass_s=first_seconds,
            neighbor_pass_s=neighbor_seconds,
            continuation_pass_s=continuation_seconds,
            evaluation_workers=workers,
        )
        for t, k in enumerate(selected):
            item = candidates[t][k]
            q[t] = item[1]
            reports.append(
                {
                    **item[2],
                    "selected_seed": [
                        "source",
                        "source_with_native_neutral_arms",
                        "previous_source_solution",
                        "next_source_solution",
                        "forward_continuation",
                        "backward_continuation",
                    ][k],
                    "branch_selection": branch_report if t == 0 else None,
                }
            )
        print("Whole-clip initialization branches", branch_report, flush=True)

    try:
        if workers > 1:
            with ProcessPoolExecutor(
                max_workers=workers,
                mp_context=get_context("fork"),
                initializer=_initialize_worker,
                initargs=(opt,),
            ) as pool:
                collect(pool.map)
        else:
            _initialize_worker(opt)
            collect(map)
    finally:
        opt.trust_region = old_trust
    return q, opt.anchors.copy(), reports
