# Automatic FP + SAM3 feedback

`obj_retarget.workflow.fp` uses automatic closed-loop SAM feedback by default.
Omitting `config.fp_tracking` or its `mode` selects `sam_closed_loop_v1`.
The equivalent explicit configuration is:

```json
{
  "fp_tracking": {
    "mode": "sam_closed_loop_v1"
  }
}
```

To explicitly use the original registration, initial SAM candidate ranking,
and FoundationPose tracking, set:

```json
{
  "fp_tracking": {
    "mode": "legacy"
  }
}
```

The existing workflow backend passes this configuration through unchanged.
The default applies when the `fp_sam` stage runs new inference. Previously
completed or imported trajectories are retained and are not automatically
recomputed.
Run through the configured FoundationPose Python, working directory and
PYTHONPATH, inside the conversation's GPU lease.

The automatic mode uses the same prepared observations and fixed asset:

1. Register with FP and compare a small set of distinct orientation candidates
   over the current frame and up to two neighboring frames.
2. Predict the next pose with FP. Fit visible SAM boundary correspondences with
   the existing bounded rigid-pose solver. Reliable monocular depth is a weak
   term; it cannot override the contour fit.
3. Accept only updates supported by a fresh mesh render. A camera-transported
   previous pose can provide an alternative local optimization seed when the
   prediction jumps or fits poorly.
4. Write the selected pose back into FP's internal centered-mesh coordinates,
   so the correction influences the next prediction.
5. After persistent mismatch in observed frames, re-register and compare the
   candidates with continuation over the short neighboring sequence. Apply a
   cooldown to avoid registering on every poor frame.

No Chat decisions, static intervals, contact labels, environment supports or
authored pose keys are required. Input mesh, object scale, cameras and SAM masks
remain fixed. SAM masks are reused; this mode does not rerun the segmentation
network.

`poses.npz` keeps the existing camera/world pose contract. The additional
`tracking_diagnostics.json` separates observation confidence from fit quality
and records candidate scores, recovery events and unobserved/poor-fit frames.
The output remains an initial estimate for the later visual refinement stage.
A silhouette score cannot resolve every axial rotation, shape mismatch,
occlusion or monocular depth ambiguity. Numerical completion is not visual
acceptance.

## Alike poses of a near-symmetric object

A near-symmetric object has alike poses: turns of the mesh that map its surface
onto itself (`object_refinement.audit.symmetries`). They include the half turns
of a box. They also include the quarter rolls of a box whose cross-section is
nearly square. All of them draw one outline, so registration and tracking take
any of them. The tracker can also slide from one to another over a few frames
of fast motion.

After tracking, `object_refinement/branches.py` runs by default. It supplements
the established turns with frames derived from mesh normals, so candidate
angles are not restricted to axis permutations. Colours (`mesh_colors`) and
normal maps are used when available:

- For each turn it scores representative frames by independent visible image
  evidence, retaining the raw scores and missing observations.
- It selects a consistent correction sequence. The input object's own motion
  is never penalized; only changes of correction branch cost more.
- It writes:
  - `alike_turns.json`: candidates, runs, score margins, decision margins,
    evidence coverage and per-channel scores.
  - `alike_turns.jpg`: source, input, best and runner-up material branches at
    representative frames, including both ends of the sequence.
  - `poses_tracked.npz`: the tracker's poses before any turn.

**The proposal is a hint.**

- The asset colours are painted from a few frames fitted one by one, and those
  frames can sit on different alike poses. Colours can then be on the wrong
  face and still give a confident score.
- Judge a material branch by visible structure and marks as well as paint.
- The default `config.fp_alike_turns: "auto"` combines visible shape, depth,
  colour and available normal maps. It records per-run margins, independent
  evidence conflicts and split stability. Clear choices are refitted; ambiguous
  or unidentifiable shots retain the tracker. This also runs without colours.
  Evidence partitions alternate measured observations rather than frame-number
  parity, so a sampling stride cannot put all evidence into one partition.
- `"propose"` keeps the tracker's poses and only reports; `"apply"` is accepted
  as an alias of the same guarded automatic choice, without bypassing ambiguity.
- `false` skips the step.

A wrong alike pose belongs to that video's refinement (identity, repair view and
keys). It is not an asset error.

For a fixed-input source-timed comparison, use the existing Blender MCP
environment and:

```bash
python -m obj_retarget.workflow.fp_preview \
  --request <TASK_DIR>/fp/request.json \
  --baseline ${HMH_DATA_ROOT}/BASELINE/poses.npz \
  --output <TASK_DIR>/comparison
```

This reuses the existing calibrated Blender renderer, checks frozen fields and
rigid transforms, and verifies every MP4 timestamp and decoded packet against
the source. It also generates contact sheets chosen from uniform samples,
poor-fit frames and recovery events. `--preview-only` renders those samples
first; a subsequent full call reuses their exact-pose render cache.
