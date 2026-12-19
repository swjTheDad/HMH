"""Single entry point for loading MuJoCo models from `.xml`, `.zip` scene archives, or `.mjb`.

`.mjb` is a version-specific binary cache: a file written by another MuJoCo release fails to load.
XML and zip archives are the canonical, portable artifacts, so a failed `.mjb` falls back to the
sibling `.xml` or `.zip` with the same stem.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import mujoco

from .archive import load_scene_spec


class ModelLoadError(RuntimeError):
    """Raised when no loadable representation of a model exists."""


def load_model(path: str | Path, asset_dirs: Sequence[str | Path] = ()) -> mujoco.MjModel:
    """Load an `MjModel`.

    Args:
        path: `.xml`, `.zip` (scene archive written by `MjSpec.to_zip`) or `.mjb`.
        asset_dirs: extra directories searched for mesh/texture files that a scene archive
            references but does not bundle (robot-specific adapters pass their mesh directory).
    """
    p = Path(path)
    if p.suffix == ".zip":
        return load_scene_spec(p, asset_dirs=asset_dirs).compile()
    if p.suffix != ".mjb":
        return mujoco.MjModel.from_xml_path(str(p))
    try:
        return mujoco.MjModel.from_binary_path(str(p))
    except ValueError as error:
        for sibling in (p.with_suffix(".xml"), p.with_suffix(".zip")):
            if sibling.is_file():
                return load_model(sibling, asset_dirs)
        raise ModelLoadError(
            f"{p} was written by an incompatible MuJoCo version and has no .xml/.zip sibling"
        ) from error
