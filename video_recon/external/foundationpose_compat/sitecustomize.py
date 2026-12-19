"""Runtime compatibility hooks for the pinned CARI4D subprocesses."""
import inspect
import importlib.machinery
import sys
import types
import numpy as np

for _name, _type in (("bool", bool), ("int", int), ("float", float), ("complex", complex), ("object", object), ("unicode", str), ("str", str)):
    if _name not in np.__dict__:
        setattr(np, _name, _type)

if not hasattr(inspect, "getargspec"):
    inspect.getargspec = inspect.getfullargspec

# UniDepth imports wandb only from visualization helpers during inference.
# Avoid initializing the telemetry client in an offline reconstruction run.
if "wandb" not in sys.modules:
    _wandb = types.ModuleType("wandb")
    _wandb.__spec__ = importlib.machinery.ModuleSpec("wandb", loader=None)
    _wandb.Image = object
    sys.modules["wandb"] = _wandb
