"""Canonical RobotEra XHAND1 v1.3 assets used by the local pipeline.

The official package lives under ``${HMH_DATA_ROOT}/assets/g1_xhand`` (or ``H2R_XHAND_PACKAGE``)
so the model, URDFs, meshes, and provenance stay together.  The coordinate matrices below
convert the legacy research-hand local frame used by older cached trajectories
to the official v1.3 hand-link frame.  They are only used to initialize the
retarget solver; the v1.3 URDF remains the source of truth for FK and limits.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

_DEFAULT_DATA_ROOT = Path(os.environ.get("HMH_DATA_ROOT", str(Path(__file__).resolve().parents[3] / "data")))
OFFICIAL_PACKAGE_ROOT = (
    Path(os.environ.get("H2R_XHAND_PACKAGE", str(_DEFAULT_DATA_ROOT / "assets/g1_xhand"))).expanduser().resolve()
)
OFFICIAL_XHAND_LEFT_URDF = OFFICIAL_PACKAGE_ROOT / "urdf/xhand_left.urdf"
OFFICIAL_XHAND_RIGHT_URDF = OFFICIAL_PACKAGE_ROOT / "urdf/xhand_right.urdf"
OFFICIAL_G1_XHAND_XML = OFFICIAL_PACKAGE_ROOT / "model/g1_29dof_xhand.xml"
OFFICIAL_XHAND_LAYOUT = OFFICIAL_PACKAGE_ROOT / "model/joint_layout.json"
OFFICIAL_XHAND_VERSION = "RobotEra XHAND1 standard v1.3"

# p_official = A * p_legacy for the hand-link local coordinates.  This is the
# rotation documented by the v1.3 coordinate update and verified from the
# joint origins/axes; it is not a free optimization parameter.
LEGACY_TO_OFFICIAL_FRAME = {
    "left": np.asarray(
        [[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]],
        dtype=np.float64,
    ),
    "right": np.asarray(
        [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]],
        dtype=np.float64,
    ),
}


def require_official_assets() -> None:
    """Raise a useful error when a source checkout lacks the official package."""

    missing = [
        str(path)
        for path in (
            OFFICIAL_XHAND_LEFT_URDF,
            OFFICIAL_XHAND_RIGHT_URDF,
            OFFICIAL_G1_XHAND_XML,
        )
        if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError("Official XHAND1 v1.3 package is incomplete; missing: " + ", ".join(missing))
