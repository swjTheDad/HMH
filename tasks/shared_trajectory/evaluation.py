"""Parallel FK/geometry evaluation; the trajectory QP remains one global solve."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

_optimizer = None


def initialize(opt):
    global _optimizer
    _optimizer = opt


def evaluate(payload):
    q, anchors, collisions, frames, trust = payload
    _optimizer.trust_region = trust
    rows = _optimizer.linearize(q, anchors, collisions, frame_indices=frames)
    return (*rows, _optimizer.last_constraints)


def evaluate_forward_worker(payload):
    q, anchors, collisions, frames = payload
    return _optimizer._evaluate_frames_forward(q, anchors, collisions, frames)


def executor(opt, workers):
    return ProcessPoolExecutor(
        max_workers=workers,
        mp_context=get_context("fork"),
        initializer=initialize,
        initargs=(opt,),
    )


def append_rows(target, source):
    shift = target.count
    target.row.extend(r + shift for r in source.row)
    target.col.extend(source.col)
    target.val.extend(source.val)
    target.lower.extend(source.lower)
    target.upper.extend(source.upper)
    target.count += source.count


def combine(opt, q, anchors, collisions, objective, constraints, hard, lower, upper, groups):
    parts = np.array_split(np.arange(opt.n), opt.settings.evaluation_workers)
    payloads = [(q, anchors, collisions, frames, opt.trust_region) for frames in parts if len(frames)]
    for obj, con, local_hard, lo, hi, local_groups in opt.pool.map(evaluate, payloads):
        shift = constraints.count
        for key, indices in local_groups.items():
            groups.setdefault(key, []).extend(i + shift for i in indices)
        for target, source in ((objective, obj), (constraints, con), (hard, local_hard)):
            append_rows(target, source)
        np.maximum(lower, lo, out=lower)
        np.minimum(upper, hi, out=upper)


def combine_forward(opt, q, anchors, collisions):
    parts = np.array_split(np.arange(opt.n), opt.settings.evaluation_workers)
    payloads = [(q, anchors, collisions, frames) for frames in parts if len(frames)]
    total_obj_sq = 0.0
    con_chunks = []
    centers_chunks = []
    for obj_sq, con_v, centers_part in opt.pool.map(evaluate_forward_worker, payloads):
        total_obj_sq += float(obj_sq)
        if len(con_v):
            con_chunks.append(con_v)
        centers_chunks.append(centers_part)
    all_con = np.concatenate(con_chunks) if con_chunks else np.empty(0, dtype=np.float64)
    all_centers = np.vstack(centers_chunks)
    return total_obj_sq, all_con, all_centers
