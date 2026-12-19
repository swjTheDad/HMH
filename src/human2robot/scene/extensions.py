"""Opt-in linearized inequalities. Baseline behavior is exact with no plugins."""

import mujoco
import numpy as np

_REGISTRY = {}


def register_constraint(name):
    def decorate(factory):
        if name in _REGISTRY:
            raise ValueError("Duplicate constraint " + name)
        _REGISTRY[name] = factory
        return factory

    return decorate


@register_constraint("body_height")
class BodyHeight:
    """World-space body z interval, in meters. No task-name logic."""

    def __init__(self, model, body, minimum=None, maximum=None):
        self.body = model.body(body).id
        self.minimum = minimum
        self.maximum = maximum
        if minimum is None and maximum is None:
            raise ValueError("Specify at least one height bound")
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError("Invalid height interval")

    def linearize(self, model, data, columns):
        jac = np.zeros((3, model.nv))
        mujoco.mj_jacBody(model, data, jac, None, self.body)
        z = data.xpos[self.body, 2]
        rows = []
        lower = []
        if self.minimum is not None:
            rows.append(jac[2, columns])
            lower.append(self.minimum - z)
        if self.maximum is not None:
            rows.append(-jac[2, columns])
            lower.append(z - self.maximum)
        return np.asarray(rows), np.asarray(lower)


class ExtendedConstraints:
    def __init__(self, base, specifications):
        self.base = base
        self.extensions = []
        for item in specifications:
            if not item.get("reason"):
                raise ValueError("Each optional constraint needs a reason")
            if item["kind"] not in _REGISTRY:
                raise ValueError("Unregistered constraint " + item["kind"])
            self.extensions.append(_REGISTRY[item["kind"]](base.policy.model, **item.get("params", {})))

    def __getattr__(self, name):
        return getattr(self.base, name)

    def linearize(self, qpos, dofs):
        rows, lower = self.base.linearize(qpos, dofs)
        columns = [self.base.dof_map[int(k)] for k in dofs]
        for extension in self.extensions:
            r, bound = extension.linearize(self.base.policy.model, self.base.policy.data, columns)
            rows = np.vstack((rows, r))
            lower = np.r_[lower, bound]
        return rows, lower

    def measure(self, qpos):
        report = self.base.measure(qpos)
        values = []
        for extension in self.extensions:
            _, lower = extension.linearize(self.base.policy.model, self.base.policy.data, [])
            values.extend(lower)
        violation = max(0.0, max(values, default=0.0))
        report["extension_violation_m"] = violation
        report["maximum_violation_m"] = max(report["maximum_violation_m"], violation)
        return report
