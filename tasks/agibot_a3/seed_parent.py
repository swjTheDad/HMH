"""Seed a body continuation with collision-free arm/waist joints from ``repair_arm_reach``.

Why: a gradient-based continuation cannot pull an elbow that is embedded in a handle (or
in the other hand) through to the other side; it needs a starting trajectory on a
feasible arm branch. ``repair_arm_reach`` solves exactly that branch per frame.

What: copies PARENT (a completed body dir) to OUTPUT and, inside each solved range of the
arm-reach report, replaces the arm + waist columns of ``gait/partial.npz`` (the state a
``run --continue-from`` starts from) with the repair's IK joints, blended to the parent
with a raised cosine over ``--blend`` frames on both sides. The source-driven
``initial/`` data, the stance anchors, root, legs and every other column are unchanged;
the continuation re-imposes all whole-body constraints.
Usage: python -m tasks.agibot_a3.seed_parent PARENT ARM_REACH_REPORT OUTPUT [--blend 8]
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from human2robot.data.contracts import load_task
from human2robot.scene.constraints import load_model

from .assets import save
from .repair_handle_regrasp import raised_cosine


def seed(parent: Path, report_path: Path, output: Path, blend: int = 8) -> dict:
  report = json.loads(report_path.read_text())
  task = load_task(parent / "task.json")
  model = load_model(task.inputs.source_scene)
  cand = np.load(parent / "gait/candidate.npz")
  partial = dict(np.load(parent / "gait/partial.npz"))
  body = partial["body_qpos"].copy()
  # body_qpos column of each repaired joint, matched by identical trajectories
  columns = []
  for name in report["joints"]:
    adr = model.joint(name).qposadr[0]
    hits = [c for c in range(cand["body_qpos"].shape[1]) if np.array_equal(cand["body_qpos"][:, c], cand["qpos"][:, adr])]
    if len(hits) != 1:
      raise ValueError(f"cannot map {name} to a unique body_qpos column: {hits}")
    columns.append(hits[0])
  count = len(body)
  summary = []
  for win in report["windows"]:
    frames = {f["frame"]: np.asarray(f["q"]) for f in win["frames"]}
    a, b = win["solved_range"]
    target = body.copy()
    for t, q in frames.items():
      target[t, columns] = q
    weight = np.zeros(count)
    for t in range(count):
      if a <= t <= b:
        weight[t] = 1.0
      else:
        weight[t] = raised_cosine(min(abs(t - a), abs(t - b)), blend)
      if not (a <= t <= b) and weight[t] > 0:
        edge = frames[a] if t < a else frames[b]
        target[t, columns] = edge
    change = (target[:, columns] - body[:, columns]) * weight[:, None]
    body[:, columns] += change
    summary.append({"window": win["window"], "solved_range": [a, b], "blend_frames": blend,
                    "max_joint_change_rad": float(np.abs(change).max())})
  if output.exists():
    raise FileExistsError(output)
  shutil.copytree(parent, output)
  np.savez_compressed(output / "gait/partial.npz", body_qpos=body, anchors=partial["anchors"])
  lineage = json.loads((parent / "lineage.json").read_text())
  lineage["seeded_continuation_state"] = {"parent": str(parent), "arm_reach_report": str(report_path),
                                          "columns": dict(zip(report["joints"], columns)), "windows": summary}
  save(output / "lineage.json", lineage)
  save(output / "status.json", {"status": "seed_for_continuation", "parent": str(parent)})
  return {"windows": summary}


if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("parent", type=Path)
  p.add_argument("report", type=Path)
  p.add_argument("output", type=Path)
  p.add_argument("--blend", type=int, default=8)
  a = p.parse_args()
  print(json.dumps(seed(a.parent, a.report, a.output, a.blend)), flush=True)
