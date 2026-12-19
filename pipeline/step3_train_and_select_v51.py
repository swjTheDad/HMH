#!/usr/bin/env python3
"""Stage B.2: Train SuperMimic-ObjWM-A3 v5.1 across multi-GPU suites with:
  - SE(2) local GenCoord representation + Dynamics.proc 0.98 soft-limit alignment
  - Gentle per-clip stratified ReturnSampler (6% start + 44% uniform + 50% hazard)
  - Polyak Actor EMA (ema_decay = 0.997) + EmpiricalNormalization sync
  - Mandatory 15-minute Pilot Gate (anchor_pos < 0.05, error_anchor_pos < 0.15 m, ep_len > 90/220)
  - Suite-wide S1=1 (64 worlds/clip) live vs EMA sweep + 30-min low-LR stratified Polish
"""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

from e2e_paths import PIPELINE_DIR, SM_PYTHON, supermimic_env


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work-root", type=Path, default=Path(os.environ["A3_E2E_WORK_ROOT"]),
                   help="Workspace containing clips/ packaged by step2_prepare_and_gate_stage_b.py")
    p.add_argument("--phase1-minutes", type=float, default=80.0)
    p.add_argument("--polish-minutes", type=float, default=30.0)
    p.add_argument("--pilot-only", action="store_true", help="Finish the pilot rollouts and render their contact sheets")
    a = p.parse_args()
    if not a.work_root.resolve().is_relative_to(Path(os.environ["A3_E2E_WORK_ROOT"]).resolve()):
        p.error("Work root must stay under A3_E2E_WORK_ROOT")

    env = supermimic_env(a.work_root / "runs")
    env["A3_E2E_WORK_ROOT"] = str(a.work_root.resolve())
    env["A3_PILOT_ONLY"] = "1" if a.pilot_only else "0"
    env["A3_PHASE1_MINUTES"] = str(a.phase1_minutes)
    env["A3_POLISH_MINUTES"] = str(a.polish_minutes)

    runner_script = PIPELINE_DIR / "stage_b_utils" / "run_v51_campaign_core.py"
    subprocess.run([SM_PYTHON, "-B", str(runner_script)], env=env, cwd=str(a.work_root), check=True)


if __name__ == "__main__":
    main()
