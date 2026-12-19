"""OmniHand palmar contact sites, differential kinematics, and grasp seeds."""

from __future__ import annotations

import mujoco
import numpy as np

from ..hand_model import MANO_MCP, MANO_PIP, HandModel, skew
from .config import FINGER_NAMES, PATCH_NAMES
from .types import PalmarPadSpec


def _human_flexion(joints: np.ndarray, tips: np.ndarray) -> tuple[np.ndarray, float]:
    """Measure successive bone bends and the thumb's sweep across the palm."""
    mcp, pip = joints[list(MANO_MCP)], joints[list(MANO_PIP)]
    metacarpals, proximal, distal = mcp - joints[0], pip - mcp, tips - pip

    def bend(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), np.einsum("ij,ij->i", a, b))

    curls = np.clip((bend(metacarpals, proximal) + bend(proximal, distal)) / np.pi, 0.0, 1.0)
    across, thumb = mcp[-1] - mcp[1], tips[0] - mcp[0]
    cosine = (across @ thumb) / max(np.linalg.norm(across) * np.linalg.norm(thumb), 1e-12)
    return curls, float(np.clip(0.5 * (1.0 + cosine), 0.0, 1.0))


class HandPalmarAnatomy:
    """The twelve palmar contact sites in the pinned A3 hand body frames."""

    def __init__(self, hand: HandModel) -> None:
        self.hand = hand
        self.wrist_body_id = int(hand.model.body(f"{hand.side}_wrist_yaw_link").id)
        side_y = -1.0 if hand.side == "left" else 1.0
        pads: list[PalmarPadSpec] = []

        def add(
            body_id: int,
            pos: tuple[float, float, float] | np.ndarray,
            normal: tuple[float, float, float],
            opposition: float,
        ) -> None:
            index = len(pads)
            unit = np.asarray(normal, dtype=np.float64)
            pads.append(
                PalmarPadSpec(
                    PATCH_NAMES[index],
                    index,
                    int(body_id),
                    hand.model.body(body_id).name,
                    np.array(pos, dtype=np.float64),
                    unit / np.linalg.norm(unit),
                    opposition,
                )
            )

        for x, z in ((0.122, 0.018), (0.120, -0.018)):
            add(self.wrist_body_id, (x, side_y * 0.020, z), (0, side_y, 0), 0.60)
        for finger in FINGER_NAMES:
            body_id = hand.model.body(f"{hand.prefix}{finger}_pip_link").id
            if finger == "thumb":
                add(body_id, (0, side_y * 0.012, 0.008), (0, 0, 1), -1.0)
            else:
                add(body_id, (0.010, 0, 0.018), (1, 0, 0), 0.20)
        # Preserve the URDF tip sites. The four non-thumb sites extend 3.410 mm past their DIP cylinders.
        for finger, (body_id, pos) in zip(FINGER_NAMES, hand.tips, strict=True):
            normal = (0, 0, 1) if finger == "thumb" else (0.85, 0, 0.52678269)
            add(body_id, pos, normal, -1.0 if finger == "thumb" else 0.15)
        self.pads: tuple[PalmarPadSpec, ...] = tuple(pads)

        # Physical collision-surface contact pads for object-contact seating & palmar opposition.
        # Unlike URDF tip sites (which lie 3.41 mm past the DIP cylinder caps on the dorsal side,
        # and on the dorsal/nail corner of the thumb DIP), these sit directly on the native MuJoCo
        # DIP/PIP collision surfaces so contact seating places actual robot collision geometry on
        # narrow object features (bottle necks/caps, handles, rims) with zero thin-air gap.
        contact_pads: list[PalmarPadSpec] = list(pads[:7])
        # Replace thumb_pip (idx 2) normal with true palmar-facing surface normal:
        tp_old = contact_pads[2]
        tp_n = np.array([0.0, side_y * 0.10, 0.99498744], dtype=np.float64)
        contact_pads[2] = PalmarPadSpec(
            tp_old.name, tp_old.patch_index, tp_old.body_id, tp_old.body_name,
            np.array([0.0, side_y * 0.012, 0.008], dtype=np.float64), tp_n / np.linalg.norm(tp_n), 0.10,
        )
        for idx_offset, (finger, (body_id, _)) in enumerate(zip(FINGER_NAMES, hand.tips, strict=True)):
            p_idx = 7 + idx_offset
            if finger == "thumb":
                c_pos = np.array([0.0, side_y * 0.017, 0.008], dtype=np.float64)
                c_norm = np.array([0.0, side_y * 0.226, 0.97412730], dtype=np.float64)
                c_opp = 0.20
            else:
                c_pos = np.array([0.007, 0.0, 0.026], dtype=np.float64)
                c_norm = np.array([0.85, 0.0, 0.52678269], dtype=np.float64)
                c_opp = 0.20
            contact_pads.append(
                PalmarPadSpec(
                    PATCH_NAMES[p_idx],
                    p_idx,
                    int(body_id),
                    hand.model.body(body_id).name,
                    c_pos,
                    c_norm / np.linalg.norm(c_norm),
                    c_opp,
                )
            )
        self.contact_pads: tuple[PalmarPadSpec, ...] = tuple(contact_pads)

    def _body_jacobians(self, body_id: int) -> tuple[np.ndarray, np.ndarray]:
        hand = self.hand
        jp, jr = np.empty((2, 3, hand.model.nv))
        mujoco.mj_jacBody(hand.model, hand.data, jp, jr, body_id)
        return jp @ hand.mapping, jr @ hand.mapping

    def _eval_pads_kinematics(
        self, pads: tuple[PalmarPadSpec, ...]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        data = self.hand.data
        cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        pos = np.empty((len(pads), 3))
        normal = np.empty_like(pos)
        pos_jac = np.empty((*pos.shape, self.hand.mapping.shape[1]))
        normal_jac = np.empty_like(pos_jac)
        for i, pad in enumerate(pads):
            bid = pad.body_id
            if bid not in cache:
                cache[bid] = self._body_jacobians(bid)
            jp, jr = cache[bid]
            rotation = data.xmat[bid].reshape(3, 3)
            offset = rotation @ pad.local_pos
            pos[i] = data.xpos[bid] + offset
            normal[i] = rotation @ pad.local_normal
            pos_jac[i] = jp - skew(offset) @ jr
            normal_jac[i] = -skew(normal[i]) @ jr
        return pos, pos_jac, normal, normal_jac

    def pads_kinematics(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (positions, position Jacobians, unit normals, normal Jacobians) after FK.

        Positions and normals have shape (12, 3) in the current FK frame. The
        Jacobians have a final axis for wrist translation, rotation vector, and active joints.
        """
        return self._eval_pads_kinematics(self.pads)

    def contact_pads_kinematics(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return kinematics for the 12 physical collision-surface palmar contact pads."""
        return self._eval_pads_kinematics(self.contact_pads)

    def finger_order_barrier(
        self, pad_pos: np.ndarray, pad_pos_jac: np.ndarray, margin_m: float = 0.004
    ) -> tuple[np.ndarray, np.ndarray]:
        """Hinge violations and derivatives for six radial-to-ulnar gaps in the moving wrist frame."""
        radial = np.array([3, 4, 5, 8, 9, 10])
        delta = pad_pos[radial] - pad_pos[radial + 1]
        delta_jac = pad_pos_jac[radial] - pad_pos_jac[radial + 1]
        axis = self.hand.data.xmat[self.wrist_body_id].reshape(3, 3)[:, 2]
        _, wrist_jr = self._body_jacobians(self.wrist_body_id)
        axis_jac = -skew(axis) @ wrist_jr
        violation = np.maximum(0.0, margin_m - delta @ axis)
        gap_jac = np.einsum("i,pij->pj", axis, delta_jac) + delta @ axis_jac
        return violation, np.where(violation[:, None] > 0.0, -gap_jac, 0.0)

    def anatomical_seed_bank(
        self,
        origin: np.ndarray,
        human_joints_obj: np.ndarray | None = None,
        human_tips_obj: np.ndarray | None = None,
        pos_bound_m: float = 0.12,
        rot_bound_rad: float = 0.58,
    ) -> list[np.ndarray]:
        """Keep the wrist centered and seed finger joints strictly inside their coupled bounds.

        A measured or relaxed posture comes first, followed by the open, flat, medium wrap,
        power wrap, and precision pinch postures.
        """
        hand = self.hand
        if pos_bound_m < 0 or rot_bound_rad < 0:
            raise ValueError("Wrist pose bounds must be nonnegative")
        source = (np.full(5, 0.32), 0.40)
        if human_joints_obj is not None and human_tips_obj is not None:
            source = _human_flexion(human_joints_obj, human_tips_obj)
        archetypes = [
            source,
            (np.full(5, 0.12), 0.20),  # Open pre-grasp
            (np.full(5, 0.04), 0.04),  # Flat palmar clamp
            (np.full(5, 0.52), 0.70),  # Cylindrical wrap
            (np.full(5, 0.82), 0.92),  # Power wrap
            (np.array([0.60, 0.50, 0.50, 0.32, 0.32]), 0.82),  # Precision pinch
        ]
        # On each native axis, excursion away from neutral has the larger absolute limit.
        # This handles the mirrored thumb roll, ab/adduction, and MCP signs on the right.
        high_excursion = np.abs(hand.high) > np.abs(hand.low)
        seeds = []
        for curls, opposition in archetypes:
            fractions = {f"{hand.prefix}{f}_pip_joint": c for f, c in zip(FINGER_NAMES[1:], curls[1:])}
            fractions.update(
                {
                    f"{hand.prefix}thumb_roll_joint": opposition,
                    f"{hand.prefix}thumb_abad_joint": opposition,
                    f"{hand.prefix}thumb_mcp_joint": curls[0],
                }
            )
            # Give the non-thumb abduction joints a small neutral splay.
            fraction = np.array([fractions.get(name, 0.10) for name in hand.active])
            q = hand.low + np.where(high_excursion, fraction, 1.0 - fraction) * (hand.high - hand.low)
            seeds.append(np.r_[origin, np.zeros(3), np.clip(q, hand.low + 1e-5, hand.high - 1e-5)])
        return seeds
