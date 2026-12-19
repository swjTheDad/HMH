"""Model-independent correction protocol and bounded local response probing.

Plugins are trusted Python, not a catalogue of semantic action names. A plugin
chooses controls and a fixed-size residual; the backend owns physical checks.
Task plugins (local residual subclasses under <TASK_DIR>/extensions) extend
VisualCorrection and are loaded with load_plugin.
"""
from dataclasses import dataclass
import hashlib
import importlib.util
from pathlib import Path
import sys
from typing import Callable
import time

import numpy as np
from scipy.optimize import least_squares


@dataclass(frozen=True)
class Control:
    name: str
    apply: Callable
    # Backend parameter indices the callback may edit; checked independently.
    scope: tuple
    extent: float
    unit: str = 'degrees'


class VisualCorrection:
    def controls(self, context, observation):
        raise NotImplementedError

    def residual(self, state, observation):
        raise NotImplementedError

    def initial_proposals(self, context, observation, count):
        return [np.zeros(count)]


def vector(value, name, size=None):
    result = np.asarray(value, float)
    if result.ndim != 1 or not len(result) or not np.isfinite(result).all():
        raise ValueError(name + ' must be a finite, nonempty vector')
    if size is not None and len(result) != size:
        raise ValueError(name + ' changed size')
    return result


def solve(context, correction, observation, *, max_evaluations=240,
          max_steps=24, probe=.04, regularization=.015, keep=2, linear_seed=True,
          candidate_priority=None):
    """Calibrate signed response, solve in normalized bounds, then apply gates.

    Positive/negative probes are actual evaluations, not predicted directions.
    max_evaluations bounds expensive backend calls, including finite differences.
    The solver's finite difference is explicit: float32 FK cannot resolve SciPy's
    default near-machine-epsilon perturbation. No visual acceptance is emitted.
    """
    if not 0 < probe < .5 or max_steps < 1 or max_evaluations < 1 or keep < 1 or regularization < 0:
        raise ValueError('Invalid local solve budget')
    started = time.monotonic()
    controls = list(correction.controls(context, observation))
    if not controls or len({c.name for c in controls}) != len(controls):
        raise ValueError('Need distinct controls')
    if any(not c.scope or not np.isfinite(c.extent) or c.extent <= 0 for c in controls):
        raise ValueError('Controls need explicit scope and positive extent')
    context.bind(controls)
    cache = {}; trace = []; size = None; guard_size = None

    class BudgetReached(Exception):
        pass

    def evaluate(x):
        nonlocal size, guard_size
        x = vector(x, 'parameters', len(controls))
        if np.max(np.abs(x)) > 1 + 1e-9:
            raise ValueError('Control outside declared bound')
        key = tuple(np.round(x, 10))
        if key in cache:
            return cache[key]
        if len(cache) >= max_evaluations:
            raise BudgetReached
        state = context.evaluate(x)
        visual = vector(correction.residual(state, observation), 'plugin residual', size)
        guard = vector(context.penalty(state), 'physical residual', guard_size)
        size, guard_size = len(visual), len(guard)
        residual = np.r_[visual, guard, np.sqrt(regularization)*x]
        row = dict(x=x.copy(), state=state, residual=residual,
                   objective=float(visual@visual), cost=float(residual@residual))
        cache[key] = row
        trace.append(dict(x=x.tolist(), objective=row['objective'], cost=row['cost']))
        return row

    baseline = evaluate(np.zeros(len(controls)))
    probes = []
    budget_exhausted = False
    try:
        for i, control in enumerate(controls):
            delta = np.zeros(len(controls)); delta[i] = probe
            minus, plus = evaluate(-delta), evaluate(delta)
            probes.append(dict(control=control.name, displacement=probe*control.extent,
                unit=control.unit, minus_delta=(minus['residual'][:size]-baseline['residual'][:size]).tolist(),
                plus_delta=(plus['residual'][:size]-baseline['residual'][:size]).tolist(),
                slope=((plus['residual'][:size]-minus['residual'][:size])/(2*probe)).tolist()))

        def fun(x):
            return evaluate(x)['residual']

        def jac(x):
            columns = []
            for i in range(len(x)):
                lo, hi = x.copy(), x.copy()
                lo[i] = max(-1., x[i]-probe/2)
                hi[i] = min(1., x[i]+probe/2)
                columns.append((fun(hi)-fun(lo))/(hi[i]-lo[i]))
            return np.stack(columns, axis=1)

        seeds = list(correction.initial_proposals(context, observation, len(controls)))
        if linear_seed:
            # A larger direction proposal from the measured visual response can
            # cross a poor initial contact basin. It receives the same physical
            # penalties and final gates as every other proposal.
            response = np.asarray([p['slope'] for p in probes]).T
            step = np.linalg.lstsq(np.r_[response, np.eye(len(controls))*.1],
                                  np.r_[-baseline['residual'][:size], np.zeros(len(controls))], rcond=None)[0]
            step = np.clip(step, -.9, .9)
            if np.linalg.norm(step) > .1:
                seeds.insert(0, step)
        for seed in seeds:
            seed = vector(seed, 'initial proposal', len(controls))
            if np.max(np.abs(seed)) > 1:
                raise ValueError('Initial proposal outside bounds')
            least_squares(fun, seed, jac=jac, bounds=(-1., 1.), max_nfev=max_steps,
                          ftol=.002, xtol=.002, gtol=.002, x_scale='jac')
    except BudgetReached:
        budget_exhausted = True

    # Keep a few different, improving endpoints. Baseline is never a "repair".
    candidates = []
    # An adapter may retain feasible intermediates before truncating this pool.
    # Sorting by loss alone can discard every safe endpoint before final audit.
    # Priority never changes residuals, gates or visual acceptance.
    def candidate_order(row):
        prefix=tuple(candidate_priority(row['state'])) if candidate_priority else ()
        return (*prefix,row['cost'])
    for row in sorted(cache.values(), key=candidate_order):
        priority_improved = (candidate_priority is not None and
                             tuple(candidate_priority(row['state'])) < tuple(candidate_priority(baseline['state'])))
        if row['objective'] >= baseline['objective']-1e-8 and not priority_improved:
            continue
        if any(np.linalg.norm(row['x']-r['x']) < .12 for r in candidates):
            continue
        candidates.append(row)
        if len(candidates) >= keep:
            break
    for row in candidates:
        row['gates'] = context.audit(row['state'])
        row['status'] = 'needs_visual_review' if all(row['gates'].values()) else 'needs_physical_repair'
    return dict(baseline=baseline, candidates=candidates, probes=probes, trace=trace,
        evaluations=len(cache), budget_exhausted=budget_exhausted,
        seconds=time.monotonic()-started, visual_acceptance=False,
        status='proposals' if candidates else 'no_local_improvement')


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def load_plugin(spec):
    """Execute explicit trusted local code. This is not a security sandbox."""
    path = Path(spec['path']).resolve()
    digest = sha256(path)
    if spec.get('sha256', digest) != digest:
        raise ValueError('Plugin changed')
    module_spec = importlib.util.spec_from_file_location('visual_correction_' + digest[:16], path)
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[module_spec.name] = module
    module_spec.loader.exec_module(module)
    cls = getattr(module, spec['class'])
    if not isinstance(cls, type) or not issubclass(cls, VisualCorrection):
        raise ValueError('Plugin class must extend VisualCorrection')
    return cls(), dict(path=str(path), sha256=digest, class_name=spec['class'], source=path.read_text())
