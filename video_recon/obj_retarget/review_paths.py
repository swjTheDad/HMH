"""Canonical paths for visual review artifacts.

Runs created by older versions kept ``reviews`` directly below the run root,
while the current object visual stage stores it below ``object/refined``.
This module is deliberately small so readers and writers agree on either
layout without changing any numerical inputs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping


def run_root(value: str | Path | Mapping[str, Any]) -> Path:
    """Return the top-level run directory for a run or visual config."""
    raw = value.get("run_dir") if isinstance(value, Mapping) else value
    if raw is None:
        raise ValueError("A run_dir is required")
    path = Path(raw).expanduser().resolve()
    # A visual config points at object/refined; callers passing the top-level
    # run directory should still resolve to that same run root.
    if path.name == "refined" and path.parent.name == "object":
        return path.parent.parent
    if path.name == "reviews":
        path = path.parent
        if path.name == "refined" and path.parent.name == "object":
            return path.parent.parent
    return path


def review_root(value: str | Path | Mapping[str, Any]) -> Path:
    """Return the existing or canonical review directory for a run.

    Existing nested layouts win; otherwise an existing legacy flat directory
    is retained.  New visual configs pointing at ``object/refined`` naturally
    use the nested location.
    """
    root = run_root(value)
    raw = value.get("run_dir") if isinstance(value, Mapping) else value
    configured = Path(raw).expanduser().resolve() if raw is not None else root
    nested = root / "object" / "refined" / "reviews"
    flat = root / "reviews"
    if configured == nested.parent:
        return nested
    if nested.is_dir() and any(nested.iterdir()):
        return nested
    if flat.is_dir():
        return flat
    return nested if nested.parent.is_dir() else flat


def path_in_run(value: str | Path | Mapping[str, Any], path: str | Path) -> Path:
    """Resolve a stored artifact path against the run and review roots."""
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate.resolve()
    root = run_root(value)
    options = [root / candidate, review_root(value) / candidate]
    for option in options:
        if option.exists():
            return option.resolve()
    return options[0].resolve()


def relative_to_run(value: str | Path | Mapping[str, Any], path: str | Path) -> str:
    """Serialize a path relative to the top-level run when possible."""
    root = run_root(value)
    resolved = Path(path).expanduser().resolve()
    try:
        return str(resolved.relative_to(root))
    except ValueError:
        return str(resolved)
