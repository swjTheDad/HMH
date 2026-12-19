"""Where a clip can start: one rule for packaging, retargeting and training.

A motion can be started from rest where nothing has to be assumed about what came before: the object
lies on its support or is verifiably in the hand, both feet stand, and the pose is one a robot can be
placed in (upright enough, slow enough, balanced). The rule returns the earliest such frame. If there
is none, the clip needs a lead-in synthesised from a balanced stand, and the rule says so instead of
picking a frame anyway.

Resting contact is contact within a tolerance. A sole or an object that the reconstruction left a
millimetre inside or above its support is supported; demanding an exact zero rejects most real data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LeadInConfig:
    contact_tolerance_m: float = 0.002
    """Distance to the support, either way, within which a sole or the object counts as resting on it."""
    max_torso_tilt_rad: float = 0.52  # 30 deg
    max_pelvis_roll_rad: float = 0.21  # 12 deg
    max_speed_m_s: float = 0.25
    """Speed of the pelvis above which the pose is part of a motion, not a place to start."""
    min_balance_margin_m: float = 0.0
    """Margin of the centre of mass inside the support polygon."""


@dataclass(frozen=True)
class LeadInSignals:
    """Per-frame facts about a clip, in metres, radians and metres per second."""

    object_gap: np.ndarray  # (T,) signed distance of the object to its support (negative: inside it)
    object_held: np.ndarray  # (T,) bool: a hand verifiably holds the object
    foot_gap: np.ndarray  # (T, 2) signed distance of each sole to the floor
    torso_tilt: np.ndarray  # (T,)
    pelvis_roll: np.ndarray  # (T,)
    speed: np.ndarray  # (T,)
    balance_margin: np.ndarray  # (T,)

    gravity_supported: np.ndarray | None = None  # independently verified free settling onto a support


@dataclass(frozen=True)
class LeadIn:
    start: int | None
    """Earliest admissible frame, or ``None`` when the clip needs a synthesised lead-in."""
    admissible: np.ndarray  # (T,) bool
    blocked_by: dict[str, np.ndarray]
    """Per requirement, the frames in which it is not met (for reports)."""

    @property
    def synthesise(self) -> bool:
        return self.start is None


def earliest_start(signals: LeadInSignals, config: LeadInConfig = LeadInConfig()) -> LeadIn:
    """Earliest frame from which the clip can be started at rest."""
    tolerance = config.contact_tolerance_m
    supported = np.abs(signals.object_gap) <= tolerance
    if signals.gravity_supported is not None:
        supported = np.asarray(signals.gravity_supported, dtype=bool) & (signals.object_gap >= -tolerance)
    blocked = {
        "object": ~(supported | np.asarray(signals.object_held, dtype=bool)),
        "feet": ~np.all(np.abs(signals.foot_gap) <= tolerance, axis=1),
        "torso_tilt": np.abs(signals.torso_tilt) > config.max_torso_tilt_rad,
        "pelvis_roll": np.abs(signals.pelvis_roll) > config.max_pelvis_roll_rad,
        "speed": signals.speed > config.max_speed_m_s,
        "balance": signals.balance_margin < config.min_balance_margin_m,
    }
    admissible = ~np.any(list(blocked.values()), axis=0)
    frames = np.flatnonzero(admissible)
    return LeadIn(int(frames[0]) if len(frames) else None, admissible, blocked)
