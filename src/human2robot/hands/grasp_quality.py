"""Per-hand grasp quality metrics and success filter.

Metrics: closest fingertip→surface distance, number of tips within a contact
band, 5-tip bbox / object-bbox ratio, fraction of hand verts penetrating the
(watertight) object. Idle hands don't count against success.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import trimesh

from .collision_proxy import collision_meshes_from_object
from .geom import sample_points, signed_union_inside_depths


@dataclass(frozen=True)
class Thresholds:
    min_tip_mm: float
    close_thresh_mm: float
    min_close_tips: int
    max_spread_ratio: float
    # Penetration is only scored for watertight objects; for open meshes the
    # sign of the face normal is unreliable so we skip it.
    max_penetration_frac: float
    max_penetration_depth_mm: float = 3.0
    require_watertight: bool = False


DEFAULT = Thresholds(
    min_tip_mm=10.0, close_thresh_mm=25.0, min_close_tips=2, max_spread_ratio=1.00, max_penetration_frac=0.05
)
STRICT = Thresholds(
    min_tip_mm=3.0,
    close_thresh_mm=8.0,
    min_close_tips=3,
    max_spread_ratio=0.85,
    max_penetration_frac=0.0,
    max_penetration_depth_mm=0.5,
    require_watertight=True,
)
FIVE_FINGER = Thresholds(
    min_tip_mm=8.0,
    close_thresh_mm=18.0,
    min_close_tips=5,
    max_spread_ratio=1.05,
    max_penetration_frac=0.0,
    max_penetration_depth_mm=0.5,
    require_watertight=True,
)

PEN_DEPTH_MM = 3.0  # hand vertex counts as penetrating beyond this depth

PRESETS = {"default": DEFAULT, "strict": STRICT, "five_finger": FIVE_FINGER}


@dataclass
class HandQuality:
    active: bool
    success: bool
    min_tip_mm: float
    n_tips_close: int
    spread_ratio: float
    penetration_frac: float
    penetration_verifiable: bool
    penetration_max_mm: float
    penetration_p95_mm: float
    tip_dists_mm: list

    def reason(self, th: Thresholds) -> Optional[str]:
        if not self.active or self.success:
            return None
        bad = []
        if self.min_tip_mm >= th.min_tip_mm:
            bad.append(f"min_tip={self.min_tip_mm:.1f}mm")
        if self.n_tips_close < th.min_close_tips:
            bad.append(f"n_close={self.n_tips_close}")
        if self.spread_ratio >= th.max_spread_ratio:
            bad.append(f"spread={self.spread_ratio:.2f}")
        if th.require_watertight and not self.penetration_verifiable:
            bad.append("non_watertight")
        if self.penetration_frac > th.max_penetration_frac:
            bad.append(f"pen_frac={self.penetration_frac * 100:.1f}%")
        if self.penetration_verifiable and self.penetration_max_mm > th.max_penetration_depth_mm:
            bad.append(f"pen_max={self.penetration_max_mm:.1f}mm")
        return ",".join(bad)


_MAX_PEN_SAMPLES = 1200


def _penetration_metrics(
    hand_verts: np.ndarray,
    collision_meshes: tuple[trimesh.Trimesh, ...],
) -> tuple[float, float, float]:
    if len(hand_verts) == 0:
        return 0.0, 0.0, 0.0
    query = sample_points(hand_verts, _MAX_PEN_SAMPLES)
    inside_depth_mm = signed_union_inside_depths(query, collision_meshes) * 1000.0
    return (
        float((inside_depth_mm > PEN_DEPTH_MM).mean()),
        float(inside_depth_mm.max(initial=0.0)),
        float(np.percentile(inside_depth_mm, 95.0)) if len(inside_depth_mm) else 0.0,
    )


def _score_side(
    tip_dists: np.ndarray,
    tips: np.ndarray,
    hand_verts: np.ndarray,
    obj_diag_m: float,
    collision_meshes: tuple[trimesh.Trimesh, ...],
    active: bool,
    penetration_verifiable: bool,
    th: Thresholds,
) -> HandQuality:
    pen_frac, pen_max_mm, pen_p95_mm = (
        _penetration_metrics(hand_verts, collision_meshes) if penetration_verifiable else (0.0, 0.0, 0.0)
    )
    if not active:
        return HandQuality(
            False,
            True,
            0.0,
            0,
            0.0,
            pen_frac,
            penetration_verifiable,
            pen_max_mm,
            pen_p95_mm,
            [],
        )
    tip_dists_mm = tip_dists * 1000.0
    min_tip_mm = float(tip_dists_mm.min())
    n_close = int((tip_dists_mm < th.close_thresh_mm).sum())
    spread_m = float(np.linalg.norm(tips.max(0) - tips.min(0)))
    spread_ratio = spread_m / max(obj_diag_m, 1e-6)
    success = (
        min_tip_mm < th.min_tip_mm
        and n_close >= th.min_close_tips
        and spread_ratio < th.max_spread_ratio
        and (not th.require_watertight or penetration_verifiable)
        and pen_frac <= th.max_penetration_frac
        and (not penetration_verifiable or pen_max_mm <= th.max_penetration_depth_mm)
    )
    return HandQuality(
        True,
        success,
        min_tip_mm,
        n_close,
        spread_ratio,
        pen_frac,
        penetration_verifiable,
        pen_max_mm,
        pen_p95_mm,
        tip_dists_mm.round(2).tolist(),
    )


def evaluate(work_dir: Path, thresholds: Thresholds = DEFAULT) -> Dict:
    work_dir = Path(work_dir)
    with np.load(work_dir / "object.npz", allow_pickle=False) as z:
        object_data = {key: np.asarray(z[key]) for key in z.files}
        obj_v = np.asarray(z["obj_world_vertices"], dtype=np.float64)
        obj_f = np.asarray(z["obj_faces"], dtype=np.int64)
        obj_diag = float(np.linalg.norm(obj_v.max(0) - obj_v.min(0)))
    source_mesh = trimesh.Trimesh(vertices=obj_v, faces=obj_f, process=True)
    source_watertight = bool(source_mesh.is_watertight)
    collision_meshes, penetration_mesh_source = collision_meshes_from_object(object_data)
    penetration_verifiable = bool(collision_meshes)
    with np.load(work_dir / "xhand_grasp.npz") as g:
        sides = {
            side: _score_side(
                g[f"{side}_contact_distance"].astype(np.float64),
                g[f"{side}_tip_world"].astype(np.float64),
                np.asarray(g[f"{side}_mesh_verts"], dtype=np.float64),
                obj_diag,
                collision_meshes,
                bool(int(g[f"{side}_active"])),
                penetration_verifiable,
                thresholds,
            )
            for side in ("left", "right")
        }

    success = all(s.success for s in sides.values())
    result = {
        "success": success,
        "object_diag_m": obj_diag,
        "object_watertight": source_watertight,
        "penetration_verifiable": penetration_verifiable,
        "penetration_mesh_source": penetration_mesh_source,
        "collision_proxy_part_count": len(collision_meshes),
        "thresholds": asdict(thresholds),
        "left": asdict(sides["left"]),
        "right": asdict(sides["right"]),
        "reason": "; ".join(f"{s}: {q.reason(thresholds)}" for s, q in sides.items() if q.reason(thresholds)),
    }
    (work_dir / "grasp_quality.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--work_dir", required=True)
    p.add_argument("--preset", choices=list(PRESETS), default="default")
    args = p.parse_args()
    r = evaluate(Path(args.work_dir), thresholds=PRESETS[args.preset])
    print(json.dumps(r, indent=2))
