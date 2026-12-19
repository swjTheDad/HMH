"""Load explicitly named, trusted Python plugins; model JSON never executes code."""

from importlib import import_module


def load_plugins(task):
    for name in task.plugin_modules:
        if not name or any(not part.isidentifier() for part in name.split(".")):
            raise ValueError("Plugin must be an importable Python module name")
        import_module(name)
