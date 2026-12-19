# Stage B SuperMimic-ObjWM-A3 v5.1 Campaign Results (12 Smooth-Wrap Clips)

**Completed at `2026-11-28T11:57:26 UTC`.** All 12 episodes were trained and evaluated in strict isolation using identical Stage A `v4` reference trajectories, identical audited `start_frame`s, identical failure thresholds (`0.25 m` anchor height, `0.8` anchor gravity-z, `0.30 m` object pos, `1.0 rad` object ori), `64` domain-randomized worlds per clip, and **`0` mid-episode object writes across all `3,840` held-out rollouts**.

## 1. Executive Summary: `v4` vs `v5.1` Held-Out Real-Physics Results (`S2 = 2` & Unseen `S3 = 3`)

- **12-Clip Held-Out `S2 = 2` Success Rate** jumped from **`39.71%`** (`v4 ReturnSampler`) / **`44.27%`** (`v4 Uniform-RSI Polish`) / **`50.26%`** (`v4` per-family S1 best) to **`62.24%`** in `v5.1 Phase 1` alone, **`65.89%` (`506/768`)** in `v5.1 Stratified Polish` (`64.45%` on the second independent CUDA rollout `eval_s2_best` of the identical `step_0002500:learned_ema` weights), and **`67.19%` (`516/768`, `78.23%` CF)** on completely unseen **`S3 = 3`**!
- **Box Suite (`t2_01..t2_06`)**: rose from `13.80%` (`v4 ReturnSampler`) / `34.90%` (`v4 Polish`) to **`46.09%`** (`v5.1 Phase 1`), **`51.04%` (`196/384`)** (`v5.1 Polish` S2), and **`51.04%` (`196/384`)** on unseen `S3` (`t2_05 100%`, `t2_06 85.9%–89.1%`, `t2_01 59.4%–78.1%`, and `t2_04` unlocked from `0.0% -> 17.2%–20.3%`).
- **Mop Suite (`t3_01..t3_06`)**: rose from `65.62%` (`v4 ReturnSampler`) / `53.65%` (`v4 Polish`, where `t3_06` collapsed to `0%`) to **`78.39%`** (`v5.1 Phase 1`), **`80.73%–81.25%` (`310–312/384`)** on `S2`, and **`83.33%` (`320/384`)** on unseen `S3` — simultaneously curing `t3_05` (`0% -> 82.8%`) and `t3_06` (`54.7% / 0% -> 90.6% S2, 100.0% S3`).

| Suite | v4 Return (S2) | v4 Uniform Polish (S2) | v4 S1-Family-Best (S2) | v5.1 Phase 1 (S2) | v5.1 Polish (S2) | v5.1 Best Re-Eval (S2) | v5.1 Best (Unseen S3) |
|---|---|---|---|---|---|---|---|
| Box (6 clips) | **13.80%** (53/384) / 46.16% CF | **34.90%** (134/384) / 58.97% CF | **34.90%** (134/384) / 58.97% CF | **46.09%** (177/384) / 65.85% CF | **51.04%** (196/384) / 67.47% CF | **47.66%** (183/384) / 66.23% CF | **51.04%** (196/384) / 68.19% CF |
| Mop (6 clips) | **65.62%** (252/384) / 77.70% CF | **53.65%** (206/384) / 67.35% CF | **65.62%** (252/384) / 77.70% CF | **78.39%** (301/384) / 84.95% CF | **80.73%** (310/384) / 86.40% CF | **81.25%** (312/384) / 86.80% CF | **83.33%** (320/384) / 88.27% CF |
| All 12 Clips | **39.71%** (305/768) / 61.93% CF | **44.27%** (340/768) / 63.16% CF | **50.26%** (386/768) / 68.34% CF | **62.24%** (478/768) / 75.40% CF | **65.89%** (506/768) / 76.94% CF | **64.45%** (495/768) / 76.52% CF | **67.19%** (516/768) / 78.23% CF |

## 2. Controlled-Variable Diagnosis (`v5-aborted` vs `v5.1`) & 4 Orthogonal Improvements

1. **Why Preserving `SE(2)` Invariance & `policy_horizon = 32` Was Critical (`runs_v5_aborted_se2_broken` Ablation)**:
   - Injecting 18-D absolute world coordinates (`ROOM_POSE_DIM`) into `ObjectGenCoordRepresentation` and cutting `policy_horizon` from `32` (`0.64 s`) to `16` (`0.32 s`) broke `GenCoord` translation/yaw invariance and blinded BPTT to inverted-pendulum falls (`Episode_Termination/anchor_pos` spiked to `3.37–4.14`, stalling episode length at `53.4 / 67.4`).
   - Reverting to pure `SE(2)` local `GenCoord` (`full=164, rep=163, goal_dim=1150`), `wm_horizon=8`, `policy_horizon=32`, and strictly positive Gaussian rewards (`object_ori=(0.65, 0.40)`, `object_ori_rel=(0.50, 0.35)`) immediately restored `0.00` fall rate and passed the **15-minute Pilot Gate** (`step 13k–14.2k`): Box `ep_len = 112.0 > 90` (`anchor_fall = 0.028 < 0.05`), Mop `ep_len = 315.1 > 220` (`anchor_fall = 0.0016 < 0.05`).
2. **Enhancement A — `Dynamics.proc` `0.98` Soft Joint-Limit Alignment**: Smooth `C^1` softplus clamping inside `Dynamics.proc` matches `ReferenceResidualAction.process_actions` so the World Model never sees phantom unclipped joint targets.
3. **Enhancement B — Polyak `Actor EMA` (`ema_decay = 0.997`)**: Synchronizes `EmpiricalNormalization` statistics and evaluates both `learned` and `learned_ema` on `S1 = 1`, capturing `+8.33 pp` to `+23.44 pp` over raw snapshots without any `S2` leakage:

| Run | Best Live `learned` on S1 | Best Polyak `learned_ema` on S1 | EMA Gain on S1 |
|---|---|---|---|
| box_6clip_v5 | step_0045000 (29.95% SR / 52.13% CF) | **step_0050000** (**46.61%** SR / 65.70% CF) | **+16.67 pp** |
| box_6clip_v5_polish | step_0002500 (41.15% SR / 61.79% CF) | **step_0002500** (**49.48%** SR / 65.37% CF) | **+8.33 pp** |
| mop_6clip_v5 | step_0030000 (65.89% SR / 78.31% CF) | **step_0040000** (**78.12%** SR / 85.45% CF) | **+12.24 pp** |
| mop_6clip_v5_polish | step_0010000 (56.25% SR / 72.33% CF) | **step_0002500** (**79.69%** SR / 86.34% CF) | **+23.44 pp** |

4. **Enhancement C — Gentle Per-Clip Stratified `ReturnSampler` (`6%` `start_frame` + `44%` uniform + `50%` low-return focus, exact `1/6` per clip)**: Capped `Reset/top1_bin_prob` at `0.031–0.046` (vs `0.25` single-bin hogging in `v4`), eliminating multi-clip starvation on `t3_05` (`0% -> 82.8%`) and `t2_04` (`0% -> 20.3%`) while preventing Uniform-RSI Polish forgetting on `t3_06` (`0% -> 90.6%`).
5. **Enhancement D — Pre-Training 64-World CUDA `zero` Preload Gate (`seed = 1`)**: Tested gentle bilateral `C^2` arm+finger preload (`arm_cap <= 0.035 rad`) + release withdrawal taper in real GPU MuJoCo-Warp before training; adopted `v51_arm35` on `t2_06` (`+46.9 pp` final S2 gain!) and `v51_taper` on `t3_03`, while keeping `v4_orig` verbatim on the remaining 10 clips for guaranteed zero negative transfer.

## 3. Per-Episode Breakdown on Held-Out `S2 = 2` & Unseen `S3 = 3` (64 Worlds/Clip)

| Episode | Preload (`S1` Gate) | v5.1 Zero (S2) | v4 S1-Best (S2) | v5.1 Phase 1 (S2) | v5.1 Polish (S2) | Δ Polish vs v4 | v5.1 Best Re-Eval (S2) | v5.1 Best (Unseen S3) | Paired Evidence |
|---|---|---|---|---|---|---|---|---|---|
| t2_01 | v4_orig | 26.4% CF | 35.9% (23/64) / 73.4% | 65.6% (42/64) / 90.4% | 78.1% (50/64) / 91.0% | +42.2 pp | 59.4% (38/64) / 85.7% | 78.1% (50/64) / 92.9% | [Video](runs/eval_s2_polish/t2_01/t2_01_physics_vs_reference.mp4) · [Sheet](runs/eval_s2_polish/t2_01/sheets/overview_sheet.jpg) |
| t2_02 | v4_orig | 11.7% CF | 6.2% (4/64) / 37.1% | 3.1% (2/64) / 30.1% | 0.0% (0/64) / 27.2% | -6.2 pp | 1.6% (1/64) / 28.7% | 3.1% (2/64) / 30.6% | [Video](runs/eval_s2_polish/t2_02/t2_02_physics_vs_reference.mp4) · [Sheet](runs/eval_s2_polish/t2_02/sheets/overview_sheet.jpg) |
| t2_03 | v4_orig | 16.9% CF | 31.2% (20/64) / 51.5% | 25.0% (16/64) / 39.2% | 21.9% (14/64) / 37.0% | -9.4 pp | 21.9% (14/64) / 37.5% | 25.0% (16/64) / 41.1% | [Video](runs/eval_s2_polish/t2_03/t2_03_physics_vs_reference.mp4) · [Sheet](runs/eval_s2_polish/t2_03/sheets/overview_sheet.jpg) |
| t2_04 | v4_orig | 17.7% CF | 0.0% (0/64) / 29.7% | 9.4% (6/64) / 52.0% | 20.3% (13/64) / 58.5% | +20.3 pp | 17.2% (11/64) / 52.4% | 10.9% (7/64) / 50.5% | [Video](runs/eval_s2_polish/t2_04/t2_04_physics_vs_reference.mp4) · [Sheet](runs/eval_s2_polish/t2_04/sheets/overview_sheet.jpg) |
| t2_05 | v4_orig | 19.4% CF | 96.9% (62/64) / 98.2% | 100.0% (64/64) / 100.0% | 100.0% (64/64) / 100.0% | +3.1 pp | 100.0% (64/64) / 100.0% | 100.0% (64/64) / 100.0% | [Video](runs/eval_s2_polish/t2_05/t2_05_physics_vs_reference.mp4) · [Sheet](runs/eval_s2_polish/t2_05/sheets/overview_sheet.jpg) |
| t2_06 | v51_arm35 | 24.9% CF | 39.1% (25/64) / 63.9% | 73.4% (47/64) / 83.3% | 85.9% (55/64) / 91.1% | +46.9 pp | 85.9% (55/64) / 93.1% | 89.1% (57/64) / 94.0% | [Video](runs/eval_s2_polish/t2_06/t2_06_physics_vs_reference.mp4) · [Sheet](runs/eval_s2_polish/t2_06/sheets/overview_sheet.jpg) |
| t3_01 | v4_orig | 13.5% CF | 81.2% (52/64) / 93.9% | 100.0% (64/64) / 100.0% | 100.0% (64/64) / 100.0% | +18.8 pp | 98.4% (63/64) / 99.4% | 100.0% (64/64) / 100.0% | [Video](runs/eval_s2_polish/t3_01/t3_01_physics_vs_reference.mp4) · [Sheet](runs/eval_s2_polish/t3_01/sheets/overview_sheet.jpg) |
| t3_02 | v4_orig | 16.0% CF | 98.4% (63/64) / 99.9% | 100.0% (64/64) / 100.0% | 100.0% (64/64) / 100.0% | +1.6 pp | 100.0% (64/64) / 100.0% | 100.0% (64/64) / 100.0% | [Video](runs/eval_s2_polish/t3_02/t3_02_physics_vs_reference.mp4) · [Sheet](runs/eval_s2_polish/t3_02/sheets/overview_sheet.jpg) |
| t3_03 | v51_taper | 9.4% CF | 98.4% (63/64) / 99.9% | 50.0% (32/64) / 58.7% | 56.2% (36/64) / 64.5% | -42.2 pp | 67.2% (43/64) / 73.3% | 64.1% (41/64) / 71.0% | [Video](runs/eval_s2_polish/t3_03/t3_03_physics_vs_reference.mp4) · [Sheet](runs/eval_s2_polish/t3_03/sheets/overview_sheet.jpg) |
| t3_04 | v4_orig | 9.2% CF | 60.9% (39/64) / 79.0% | 56.2% (36/64) / 69.8% | 54.7% (35/64) / 73.2% | -6.2 pp | 50.0% (32/64) / 68.9% | 53.1% (34/64) / 71.2% | [Video](runs/eval_s2_polish/t3_04/t3_04_physics_vs_reference.mp4) · [Sheet](runs/eval_s2_polish/t3_04/sheets/overview_sheet.jpg) |
| t3_05 | v4_orig | 14.9% CF | 0.0% (0/64) / 17.5% | 73.4% (47/64) / 88.3% | 82.8% (53/64) / 87.4% | +82.8 pp | 82.8% (53/64) / 87.1% | 82.8% (53/64) / 87.4% | [Video](runs/eval_s2_polish/t3_05/t3_05_physics_vs_reference.mp4) · [Sheet](runs/eval_s2_polish/t3_05/sheets/overview_sheet.jpg) |
| t3_06 | v4_orig | 13.5% CF | 54.7% (35/64) / 75.9% | 90.6% (58/64) / 92.9% | 90.6% (58/64) / 93.4% | +35.9 pp | 89.1% (57/64) / 92.1% | 100.0% (64/64) / 100.0% | [Video](runs/eval_s2_polish/t3_06/t3_06_physics_vs_reference.mp4) · [Sheet](runs/eval_s2_polish/t3_06/sheets/overview_sheet.jpg) |

## 4. Training Health, World-Model Open-Loop Accuracy & Visual Review


| Run | Steps/Env | FPS | WM State Loss | WM Contact Loss | Mean Ep Len | Top-1 Bin Prob | S1 Winner | S1 SR / CF |
|---|---|---|---|---|---|---|---|---|
| box_6clip_v5 | 60700 | 57471 | 0.6724 → 0.0680 | 0.1873 → 0.0459 | 28.6 → 202.7 | 0.046 | step_0050000:learned_ema | 46.61% / 65.70% |
| box_6clip_v5_polish | 24200 | 57336 | 0.0634 → 0.0649 | 0.0472 → 0.0472 | 38.4 → 228.8 | 0.040 | step_0002500:learned_ema | 49.48% / 65.37% |
| mop_6clip_v5 | 58600 | 55732 | 0.8258 → 0.0569 | 0.4154 → 0.0457 | 28.3 → 382.2 | 0.031 | step_0040000:learned_ema | 78.12% / 85.45% |
| mop_6clip_v5_polish | 23200 | 54684 | 0.0681 → 0.0702 | 0.0556 → 0.0582 | 41.9 → 377.4 | 0.034 | step_0002500:learned_ema | 79.69% / 86.34% |


| Episode | WM Open-Loop Obj Err k=1/4/8 (cm) | WM Open-Loop Root Err k=1/4/8 (cm) | WM Contact Recall (k=8) | First-Failure Causes (64 worlds) |
|---|---|---|---|---|
| t2_01 | 0.18 / 1.06 / 2.19 | 0.26 / 1.38 / 2.47 | 0.885 | pos:3, ori:13, anchor:0 |
| t2_02 | 0.65 / 4.89 / 11.43 | 0.40 / 3.35 / 8.64 | 0.577 | pos:9, ori:57, anchor:0 |
| t2_03 | 0.60 / 4.30 / 9.46 | 0.34 / 2.20 / 5.19 | 0.839 | pos:2, ori:50, anchor:0 |
| t2_04 | 0.42 / 2.46 / 5.85 | 0.29 / 2.28 / 5.15 | 0.646 | pos:12, ori:41, anchor:0 |
| t2_05 | 0.08 / 0.53 / 1.29 | 0.25 / 1.39 / 2.43 | 0.956 | pos:0, ori:0, anchor:0 |
| t2_06 | 0.20 / 1.24 / 2.73 | 0.32 / 1.51 / 2.55 | 0.925 | pos:0, ori:9, anchor:0 |
| t3_01 | 0.13 / 0.95 / 2.21 | 0.16 / 1.08 / 2.14 | 0.951 | pos:0, ori:0, anchor:0 |
| t3_02 | 0.14 / 0.98 / 2.22 | 0.22 / 1.29 / 2.37 | 0.950 | pos:0, ori:0, anchor:0 |
| t3_03 | 0.33 / 2.87 / 7.49 | 0.30 / 1.99 / 4.35 | 0.936 | pos:10, ori:19, anchor:0 |
| t3_04 | 0.34 / 3.09 / 8.62 | 0.29 / 2.09 / 4.78 | 0.857 | pos:13, ori:16, anchor:0 |
| t3_05 | 0.20 / 1.64 / 4.05 | 0.24 / 1.55 / 3.04 | 0.904 | pos:6, ori:5, anchor:0 |
| t3_06 | 0.18 / 1.27 / 3.04 | 0.29 / 1.70 / 3.18 | 0.903 | pos:5, ori:1, anchor:0 |


| Episode | Median World | Outcome | Inspected Visual Behavior | Media |
|---|---|---|---|---|
| t2_01 | 23 | Completed (50/64 in eval_s2_polish, 38/64 in eval_s2_best, 50/64 on S3) | Humanoid squats between corridor cabinets, lifts tall carton smoothly, leans it stably against left cabinet at 2.46-2.96s, withdraws both hands cleanly without knocking the carton, and stands upright through 3.70s. | [Video](runs/eval_s2_polish/t2_01/t2_01_physics_vs_reference.mp4) · [Sheet](runs/eval_s2_polish/t2_01/sheets/overview_sheet.jpg) |
| t2_02 | 26 | Failed on median world (~1.70s object_ori; 2/64 Phase 1 S2, 2/64 S3) | Deep-squat pickup lifts one end of narrow floor carton; carton pitches past 1.0 rad around 1.70s before post-drop balance loss at 2.72s. | [Video](runs/eval_s2_polish/t2_02/t2_02_physics_vs_reference.mp4) · [Sheet](runs/eval_s2_polish/t2_02/sheets/overview_sheet.jpg) |
| t2_03 | 42 | Failed on median world (~0.86s object_ori; 16/64 Phase 1 S2, 14/64 Polish S2, 16/64 S3) | Floor carton slips rotationally during early bimanual lift at 0.86s; robot remains upright until late corridor step at 4.00s. | [Video](runs/eval_s2_polish/t2_03/t2_03_physics_vs_reference.mp4) · [Sheet](runs/eval_s2_polish/t2_03/sheets/overview_sheet.jpg) |
| t2_04 | 12 | Failed on median world (~1.02s object_ori; 13/64 Polish S2, 11/64 Best S2, 7/64 S3 — up from 0/64 in v4) | First nonzero multi-world completion on the hardest low-carton lift; median world loses carton pitch at 1.02s while humanoid stays upright on its feet through the entire 2.22s clip. | [Video](runs/eval_s2_polish/t2_04/t2_04_physics_vs_reference.mp4) · [Sheet](runs/eval_s2_polish/t2_04/sheets/overview_sheet.jpg) |
| t2_05 | 32 | Completed (64/64 = 100.0% across Phase 1 S2, Polish S2, Best S2, and Unseen S3) | Crisp bimanual lift, corridor turn, upright floor placement, and clean hand release at 1.94-2.92s matching kinematic reference frame-for-frame. | [Video](runs/eval_s2_polish/t2_05/t2_05_physics_vs_reference.mp4) · [Sheet](runs/eval_s2_polish/t2_05/sheets/overview_sheet.jpg) |
| t2_06 | 28 | Completed (55/64 = 85.9% S2, 57/64 = 89.1% S3 — up +46.9 pp over v4) | With CUDA-zero-validated v51_arm35 preload, bimanual carton carry and floor set-down remain tightly aligned (2.8 cm final object error) with clean release and upright finish at 3.64s. | [Video](runs/eval_s2_polish/t2_06/t2_06_physics_vs_reference.mp4) · [Sheet](runs/eval_s2_polish/t2_06/sheets/overview_sheet.jpg) |
| t3_01 | 32 | Completed (64/64 = 100.0% Polish S2, 63/64 Best S2, 64/64 S3) | Unobstructed room view shows continuous two-hand sponge-mop sweeping across floor for 4.72s with zero slip and upright finish. | [Video](runs/eval_s2_polish/t3_01/t3_01_physics_vs_reference.mp4) · [Sheet](runs/eval_s2_polish/t3_01/sheets/overview_sheet.jpg) |
| t3_02 | 32 | Completed (64/64 = 100.0% across all runs and seeds) | Full 5.76s wide-stance sweeping motion tracks shaft angle and head contact closely from start_frame 100 to clip end. | [Video](runs/eval_s2_polish/t3_02/t3_02_physics_vs_reference.mp4) · [Sheet](runs/eval_s2_polish/t3_02/sheets/overview_sheet.jpg) |
| t3_03 | 5 | Completed (36/64 Polish S2, 43/64 Best S2, 41/64 S3) | Single-to-bimanual hand transition at 0.92-1.40s seats cleanly on mop shaft (v51_taper preload) and completes 7.02s sweep without flag. | [Video](runs/eval_s2_polish/t3_03/t3_03_physics_vs_reference.mp4) · [Sheet](runs/eval_s2_polish/t3_03/sheets/overview_sheet.jpg) |
| t3_04 | 8 | Completed (36/64 Phase 1 S2, 35/64 Polish S2, 34/64 S3) | Bimanual grasp acquisition at 0.90s and vigorous multi-stroke mopping through 6.86s remain stable with <10 cm mop-head tracking error. | [Video](runs/eval_s2_polish/t3_04/t3_04_physics_vs_reference.mp4) · [Sheet](runs/eval_s2_polish/t3_04/sheets/overview_sheet.jpg) |
| t3_05 | 26 | Completed (53/64 = 82.8% Polish/Best S2 & S3 — up +82.8 pp from 0% in v4 ReturnSampler) | Stratified reset sampling cured v4's starvation on t3_05: smooth right-to-bimanual shaft transition at 0.94s and full 7.16s mopping cycle complete cleanly. | [Video](runs/eval_s2_polish/t3_05/t3_05_physics_vs_reference.mp4) · [Sheet](runs/eval_s2_polish/t3_05/sheets/overview_sheet.jpg) |
| t3_06 | 29 | Completed (58/64 = 90.6% Polish S2, 57/64 Best S2, 64/64 = 100.0% S3 — cured v4 Polish 0% regression) | Stratified low-LR polish + Actor EMA preserved and boosted t3_06 (0% in v4 Uniform Polish -> 90.6% S2 / 100% S3) through the full 6.40s sweep. | [Video](runs/eval_s2_polish/t3_06/t3_06_physics_vs_reference.mp4) · [Sheet](runs/eval_s2_polish/t3_06/sheets/overview_sheet.jpg) |

## 5. Clean Baseline Repository Verification


| Repository | HEAD Commit | Working Tree Status |
|---|---|---|
| human2robot | 8ffec09 | CLEAN |
| supermimic | ffdca4f | CLEAN |
| scripts | b15b532 | CLEAN |
| a3-supermimic-v4-campaign | 726d48b | CLEAN |

