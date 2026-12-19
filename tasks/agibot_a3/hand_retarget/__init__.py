"""Clean, contact-topology-aware bimanual OmniHand retargeting package for AgiBot A3."""

from .config import FINGER_NAMES, NUM_PATCHES, PATCH_NAMES, HandRetargetConfig
from .types import (
    BimanualTrajectoryResult,
    HandSequenceEvidence,
    ObjectSurfaceOracle,
    PalmarPadSpec,
)

__all__ = [
    "BimanualTrajectoryResult",
    "FINGER_NAMES",
    "HandRetargetConfig",
    "HandSequenceEvidence",
    "NUM_PATCHES",
    "ObjectSurfaceOracle",
    "PATCH_NAMES",
    "PalmarPadSpec",
]
