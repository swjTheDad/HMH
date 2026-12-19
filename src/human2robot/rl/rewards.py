"""Explicit reward registry and immutable tray-baseline expansion.

A term returns an unweighted reward rate [N]. MJLab applies its configured
weight and the control dt once. New terms are normal reviewed Python functions.
"""

from __future__ import annotations

import copy
import inspect
import json
import math
from importlib import import_module, resources

from mjlab.managers.manager_term_config import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

_REGISTRY = {}
MODULE_MAP = {
    "mjlab.tasks.chair_tracking.mdp.rewards": "human2robot.rl.mdp.object_rewards",
    "mjlab.tasks.kettle_tracking.mdp.rewards": "human2robot.rl.mdp.hand_rewards",
    "mjlab.tasks.wheelbarrow_tracking_v10.mdp.rewards": "human2robot.rl.mdp.contact_rewards",
    "mjlab.tasks.wheelbarrow_tracking_physical.mdp.rewards": "human2robot.rl.mdp.feet_rewards",
    "mjlab.tasks.tray_transport.mdp": "human2robot.rl.mdp.scene_signals",
}


def register_reward(name, *, description, unit):
    """Register an extension without changing the environment or PPO runner."""

    def decorate(function):
        if name in _REGISTRY:
            raise ValueError(f"Duplicate reward {name}")
        _REGISTRY[name] = (function, description, unit)
        return function

    return decorate


def baseline():
    return json.loads(
        resources.files("human2robot").joinpath("configs/tray_reward_baseline.json").read_text()
    )


def _parameter(value):
    if isinstance(value, dict) and "name" in value and "preserve_order" in value:
        fields = {k: v for k, v in value.items() if not k.endswith("_ids") and v is not None}
        for key in list(fields):
            if isinstance(fields[key], list):
                fields[key] = tuple(fields[key])
        return SceneEntityCfg(**fields)
    if isinstance(value, list):
        return tuple(_parameter(x) for x in value)
    if isinstance(value, dict):
        return {k: _parameter(v) for k, v in value.items()}
    return value


def resolve_rewards(task):
    """Resolve semantic bindings and explicit edits; preserve all baseline numbers."""
    if task.training.reward_profile != "tray_v1":
        raise ValueError("Unknown baseline reward profile")
    terms = baseline()
    hand_sensor = "hand_" + task.object.name + "_contact"
    for name in [
        "active_hand_object_contact",
        "bimanual_wheelbarrow_contact",
        "wheelbarrow_handle_contact_topology",
    ]:
        terms[name]["params"]["sensor_name"] = hand_sensor
    topology = terms["wheelbarrow_handle_contact_topology"]["params"]
    have_regions = all(side in task.contact_regions for side in ("left", "right"))
    if have_regions:
        for side in ("left", "right"):
            topology[side + "_handle_center_obj"] = task.contact_regions[side]["center"]
        radii = [task.contact_regions[side]["radius"] for side in ("left", "right")]
        if radii[0] != radii[1] or radii[0] <= 0:
            raise ValueError("Baseline topology requires one positive shared radius")
        topology["handle_radius_m"] = radii[0]
    terms["body_table_contact"]["params"]["sensor_names"] = [
        e.body_contact_sensor or f"body_{e.name}_contact" for e in task.environment if e.protect_robot_body
    ]
    edits = []
    for change in task.training.reward_changes:
        if set(change) - {"name", "operation", "function", "weight", "params", "reason", "phases"}:
            raise ValueError("Unknown reward change field")
        if not change.get("reason"):
            raise ValueError("Every reward change needs a reason")
        name = change["name"]
        operation = change["operation"]
        before = copy.deepcopy(terms.get(name))
        if operation == "remove":
            if name not in terms:
                raise ValueError("Cannot remove unknown reward " + name)
            del terms[name]
        elif operation in ("replace", "add"):
            if (operation == "add") == (name in terms):
                raise ValueError("Reward operation does not match existing term " + name)
            terms[name] = {
                "func": change.get("function", before["func"] if before else None),
                "weight": change["weight"],
                "params": change.get("params", before["params"] if before else {}),
            }
            if not terms[name]["func"]:
                raise ValueError("New reward requires a registered function")
            if change.get("phases"):
                terms[name]["phases"] = change["phases"]
        else:
            raise ValueError("Unknown reward operation " + operation)
        edits.append({"name": name, "before": before, "after": terms.get(name), "reason": change["reason"]})
    topology_term = terms.get("wheelbarrow_handle_contact_topology")
    if (
        topology_term
        and topology_term["weight"]
        and topology_term["func"] == baseline()["wheelbarrow_handle_contact_topology"]["func"]
        and not have_regions
    ):
        raise ValueError("Enabled baseline topology requires explicit object-local contact_regions")
    return terms, edits


def build_rewards(task):
    from human2robot.extensions import load_plugins

    load_plugins(task)
    terms, edits = resolve_rewards(task)
    result = {}
    for name, spec in terms.items():
        if not math.isfinite(spec["weight"]):
            raise ValueError("Nonfinite reward weight")
        identifier = spec["func"]
        if identifier in _REGISTRY:
            function = _REGISTRY[identifier][0]
        else:
            module, fn = identifier.rsplit(".", 1)
            if module not in MODULE_MAP and module not in [
                "mjlab.tasks.tracking.mdp.rewards",
                "mjlab.envs.mdp.rewards",
            ]:
                raise ValueError("Reward function is not registered: " + identifier)
            function = getattr(import_module(MODULE_MAP.get(module, module)), fn)
        params = {k: _parameter(v) for k, v in spec["params"].items()}
        inspect.signature(function).bind(None, **params)
        if "phases" in spec:
            params = {"function": function, "function_params": params, "intervals": spec["phases"]}
            function = phase_reward
        result[name] = RewardTermCfg(func=function, weight=spec["weight"], params=params)
    return result


def phase_reward(env, function, function_params, intervals):
    """Intervals are explicit seconds in the reference timeline; no hidden timing."""
    import torch

    c = env.command_manager.get_term("motion")
    seconds = c.time_steps * env.step_dt
    mask = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for start, end in intervals:
        mask |= (seconds >= start) & (seconds < end)
    return function(env, **function_params) * mask
