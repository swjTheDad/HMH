# `humanfit` Local Audit Metrics

`humanfit review OUT` reuses the saved motion, schedule, and current source evidence to recompute `rows`, `audit`, and diagnostic `boards` without re-fitting the body or altering shared object/scale/camera assets (copy the run directory first when comparing against older versions).

## Per-Joint `pulled_joint` (Shoulder, Elbow, Wrist)

Alongside whole-body median `pulled`, per-joint observation error, body-only error, delta, and detector confidence are stored for left/right shoulders, elbows, and wrists. A `pulled_joint` finding triggers when single-joint confidence >= `0.7`, error increases over body-only by more than `max(6 * img_height / 360, 0.04 * median_human_mask_height)`, across >= `3` consecutive valid frames (never bridging low-confidence or below-threshold gaps). Overlapping shoulder/elbow/wrist segments on the same arm merge into one finding (`joints` lists involved joints; `joint` names the worst peak). With the object fixed, fixes target grasp interval/grip; if both are correct, the residual reflects fixed-object vs. image disagreement and is kept with a board (`evidence` tier).

`grip` and `reach` findings are measured strictly on frames where the hand actually engages the object (semantic hold or active hand-track contact with positive weight). Free-hand frames (`{side}_free`) route to local repair (`humanfit_local`: `free_hand`, `follow alone`, or `ignore + bridge` for bad detections).

## Object-Occluded Keypoints and Visible Limbs (`limb_off`)

When a keypoint falls on object pixels rather than human pixels and fewer than 25% of pixels in a small neighborhood (`1.5%` person height) belong to the person, the joint is behind the object (`fit.hidden_keypoints`). The audit excludes hidden keypoints from `keypoint_px`, `pulled*`, and `limb_off` (`{side}_{joint}_hidden = 1`, error = `NaN`), reporting measured vs. hidden ratios in `audit.visibility`.

`limb_off` (`body` tier) fires on visible arms (shoulder/elbow/wrist) or legs (hip/knee/ankle) when absolute 2D keypoint error exceeds `1.5×` the `pulled_joint` threshold for >= `3` consecutive frames at confidence >= `0.7` (excluding frames already covered by `pulled_joint` / `pulled_leg`). Each finding also reports `clip_offset_px` (median clear-frame body-only offset) to distinguish systematic detector-vs-SMPL-X joint-definition offsets (e.g., hip) from genuine pose errors.

## Unobserved Limb Drift (`unobserved_limb_drift`)

`limb_drift.py` audits elbows/wrists when detector confidence `< 0.3` (or non-finite/hidden) and no active contact exists, locating nearest clear 3-frame anchors (`confidence >= 0.5`, in-frame, unoccluded, within `limb_off` tolerance) within the same contactless interval. Measured in the torso frame (shoulders + hips) normalized by arm length, a `body` finding fires if deviation from both clear endpoints exceeds `0.5` arm length for >= `5` consecutive frames. Always confirm in source video before repairing via `humanfit_local` (`ignore + bridge` / `free_hand`).

Bone penetration, hand penetration, and wrist-limit violations route to `humanfit_repair` first (local hand repair keeping timing/contact fixed), falling back to `handseq`/grip revision if rejected.

## Finding Merging & Hand-Sequence Findings

`audit.merge` merges multiple segments of the same check, side, and tier (`soft`, `body`, `evidence`, `depth`) into one summary finding while preserving per-segment `parts` (`audit.expand` reverses it). `contact` and `hand` tiers are never merged so every contact/hand error is inspected individually.

Three hand-sequence findings report issues without silently altering hands:
- `track_failed` (`contact`): Registered hand sequence failed strict checks on listed frames (inspect and fix via `humanfit_repair` or `handseq`).
- `track_unverified` (`evidence`): No frames failed, but a check had insufficient evidence across all frames.
- `hold_undeclared` (`contact`): Semantic hold frames lack both a hand sequence and a workbench (`key_hands`) selection; body fitting does not silently fall back to legacy grip search unless explicitly requested via `{"uncovered_holds": "grips"}`.

## Fingertip Interface Coverage & Region Contacts

Any valid frame with `schedule weight >= 1` and zero positive-weight fingertip anchors emits `tips_uncovered` (`evidence` tier). Minimum unsigned distances to the object surface are recorded per palm and phalanx (`contact_mm = 4` tolerance, excluding deep negative penetrations). Fix interface representation when palm/phalanges contact without fingertip anchors; check semantics/grasp first when no region contacts occur.

## Wrist & Finger Timing Kinematics

Real timestamps come from `source_pts`/`source_time_base` or `ffprobe` (never silently defaulting to 30 fps). Neighbor-frame angular speeds (SO(3) angle / `dt`) are checked for world wrist orientation, local wrist rotation, and 15 local finger joints against an engineering review threshold of `600°/s` (>= 2 consecutive edges, or `isolated_extreme` when an edge exceeds `600°/s` and rotates >= `30°` wrist / `20°` finger).

## Finger Joint Limits

Uses `body.HandAnatomy.axes` and `body.LIMITS` across all 15 joints × 3 axes per frame, flagging any excursion beyond `10°` tolerance (`20°` for approximate thumb axes) grouped by digit.

## Next-Step Routing

Routes inspect source images / accepted keys first, then localize whether deviation entered at key/grip, schedule/track, or final fit. Boards paginate at <= 6 rows per sheet (`board_frames`), and `video_task next` lists summary, audit, rows, and board paths directly.
