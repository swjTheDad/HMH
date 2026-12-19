# humanfit: the whole SMPL-X person on an accepted object

From an accepted object trajectory to a complete SMPL-X motion (body, both hands and
fingers): the `humanfit` stage of a video_task session (docs/VIDEO_TASK.md), followed by
`render` (the result video) and `delivery`. The hand evidence comes from the session's
earlier stages: the clear references with their AnyHand estimates (`anyhand`) and the
contact estimates on the active anchors become the hand keys. Object, mesh, camera and
scene never change.

## Units, time and the camera (`units.py`)

Every tolerance of the person is declared in the person's own units and in real time, and converted in one place:

- **Length**: millimetres or centimetres of the body model's metres (`Clip.metres(size)` gives the scene units of one).
  The distance grid the fit reads the object from is laid out so too: `grid_step_mm` (2.5) a cell and `grid_margin_mm`
  (100) round the object, at most `grid_cells` (64 million) cells; an object too large for that gets the finest step that
  fits, and `summary.json.grid` says the step used. `grid_step` / `grid_margin` in scene units are used only where the
  options give them (a run recorded with them is rebuilt as it was). An asset whose openings were carved for a finer
  grid says so in the handoff (`asset.body_grid_step_mm`, written by `asset_fit opening`): the run then takes that
  step unless the options give `grid_step_mm` themselves, since a coarser grid would blur the opening's lip.
- **Time**: a "frame" in a tolerance is a reference frame of 1/30 s. Speeds, accelerations and durations (the fit's
  `smooth_cm` and `turn_deg`, the feet's `still` and run lengths, the audit's `*_frames`, Track's `smooth_*` and `slip_*`,
  the sequence hands' per-frame options, the schedule's easing lengths) are converted to the clip's frame rate by
  `units.at_rate`, and measured rows (`acceleration_cm`) are normalised to reference frames, so one table reads every
  frame rate. At 30 fps every factor is 1. In a clip of more than 30 frames a second the fit's corrections have one
  unknown per reference frame, linear between them (`units.knots`): the unknowns a second, and their conditioning
  against the smoothness tolerances, do not grow with the frame rate.
- **Frame**: what must stay still (a planted foot) or move smoothly (the joints, a sequence hand) is measured in a frame
  fixed in the world (`units.steady`: each camera to the first frame's camera through the world), not in a camera that
  may move; whether a foot is planted is read from its ankle keypoint with the camera's own image motion taken out
  (`units.View`). A camera's path is an estimate, and one on a tripod reads a path that jitters about one place
  (millimetres a frame, single frames centimetres off, a slow drift): `units.camera` smooths the path over half a second
  and takes a camera that stays within 50 mm (of the person) and 1 degree of its start for **at rest**: nothing is
  transformed, and the clip's numbers are exactly what they are in the camera. A camera that moves keeps its path
  frame by frame, single-frame spikes removed. `summary.json` `clip.camera` says which, with the drift and the jitter
  measured; `{"camera": "at_rest"}` or `{"camera": "moving"}` decides it where the agent sees the path's reading is
  wrong (a hand-held camera that barely moves, a tripod whose estimate wanders), and a finished run is audited and
  repaired as it was fitted.

`tests/workflow/test_humanfit_invariance.py` holds this: one synthetic clip at four times the scene scale, twice the
frame rate and under a moving camera gives the same terms, the same planted feet, the same audit rows and the same
fitted body in the world. A new term that measures in the camera, per frame or in scene units fails it.

## HandTrack v1 input

The sequence hands (docs/HANDSEQ.md: both hands over a clip from the agent's lines) write these files; inside a
video_task session that is the way the hands are decided (docs/VIDEO_TASK.md, humanfit step 1).
`humanfit run` accepts `--options '{"hand_tracks": ["/abs/path/hand.npz"]}'`;
`hand_tracks` may also be a directory of track files. Each NPZ has a same-stem JSON
with `version: "handtrack-v1"`, anatomical `side`, `scale_s`, `object_mesh`,
`object_scale`, `solved`, `contacts`, `anchors`, `spec` and `solver`. Use
`obj_retarget.humanfit.handtrack.HandTrack.load(path)` to validate it before a run.
The loader checks dtypes, shapes, contiguous source decode indices, proper rotations,
positive uncertainties, contact references and nonoverlapping valid coverage.
The mesh, object scale and person scale must match the session/body-only result;
with tracks the scale pass keeps that established person scale fixed.
V1 uses a fixed rigid mesh. If the legacy parts loader replaces it with a rigid
submesh and deforming straps, the run rejects tracks to avoid changing region names;
`parts:false` is appropriate only when the entire object should remain rigid.

NPZ targets are `frame_ids [T] int64`, `valid [T] bool`, `rotation [T,3,3]`,
`position [T,3]`, `rows [T,15,3]`, `contact_active [T,K] bool`,
`sigma_position_mm [T]`, `sigma_rotation_deg [T]`, `sigma_rows_deg [T,15]`;
all numeric targets/uncertainties are float32. Positions use the scaled object's
scene frame, rows use HandAnatomy's local axis-angle radians, uncertainties use
person millimetres/degrees. Fill invalid rows with finite placeholders; those rows
retain the old path. Valid frames skip grip fitting, phase stops and aperture logic
for that hand. Existing approach/release windows blend into the track.

What the fit does with a track follows the strict check's three-tier verdict the track carries (`verdict` and
`coverage` in its JSON; a file written before the tiers carries its solver's assessment, graded again;
`handtrack.disposition`), and `summary.json.hand_tracks` says it per track:

| the track | action | what happens |
|---|---|---|
| `verdict: pass` (`solved:true`) | `final` | the fit follows it as it is |
| `verdict: insufficient` | `kept_unverified` | followed as it is; finding `track_unverified` |
| `verdict: fail` | `kept_failed` | followed as it is; finding `track_failed` names the frames and what fails. The agent decides: `humanfit_repair`, keep it with the reason, or other lines |
| no verdict, `solved:false` | `refine` | an initial guess: Track solves it with the declared contacts (`track:false` is incompatible) |

A finished hand is never solved again behind the agent's back: a hidden frame is not a failure, and a failure is
reported, not repaired silently. With hand tracks, frames the semantics say a hand holds that no track covers are not
handed to the old grip search either, unless the agent chose that hold's grip on the keys bench (`key_hands`, a hold
with a choice in its `holds.json`: a declared contact): elsewhere they have no declared contact, the fit holds the hand
to nothing there, and the finding `hold_undeclared` asks for the line (`summary.json.undeclared_holds`);
`{"uncovered_holds": "grips"}` lets the old search fit them instead. A Track whose solve leaves the hand deeper in the object than the track it started
from, by more than skin gives (5 mm) and past 5 mm, hands on that start instead (`kept_start` in the report: one clip's
continuation went 1.0 -> 19.9 mm, fingers through a thin edge, while its shared energy went down). The fit can correct covered finger joints using
`Q_target Exp(delta)` with the supplied per-joint uncertainty. Coverage, holding
state and target confidence are separate schedule fields.

Covered finger corrections also have anatomical and temporal priors in the fit:

- `handtrack_limits` measures **composed** rows with `HandAnatomy.components/limits`,
  the same excess used by the audit. The audit's 10-degree allowance (20 for thumb)
  is unchanged. The soft penalty starts 2 degrees inside that allowance, uses a
  1-degree residual scale, sums joints/axes per covered frame, and has weight 1000.
  This margin and stiffness let an incompatible contact remain displaced instead
  of buying a finger-limit violation. The term is soft, not a hard projection.
- `handtrack_smooth` penalizes each actual correction's acceleration, not the
  upstream target's motion. It uses source presentation timestamps for video
  clips (explicit uniform fps for programmatic clips), including unequal intervals.
  Default scale is 900 deg/s² (one degree of second difference at 30 fps), weight 10.
  Only triples of valid covered frames participate; gaps split the stencil and
  spans shorter than three frames have no acceleration term. Uncovered rows stay
  on the old path and never receive correction gradients.
- For `solved:true`, a smooth radial cap limits each joint's correction norm to
  3 times its `sigma_rows_deg`. The sigma prior and acceleration both measure
  this actual correction. Unsolved targets have no cap. This caps neither wrist
  targets nor upstream finger motion.

Fit options are `handtrack_limit_margin_deg`, `handtrack_limit_sigma_deg`,
`handtrack_accel_deg_s2`, and `handtrack_correction_sigma` (0 disables the sigma
cap). The two new weights are `fit.weights.handtrack_limits` and
`fit.weights.handtrack_smooth`; their separate values appear in fit logs/reports.
These priors operate on fitting variables, not as an export-time repair, so the
contact evaluator and final SMPL-X skin use the same corrected rows.

Upstream solvers should import `patches(hand)`, `ContactPlan` and `CONTACT` from
`handtrack.py`. Patches use 32 deterministic rest-area samples with fixed barycentric
coordinates, reusable on the final SMPL-X skin. `palm`, `<digit>.pad.<k>` and
`<digit>.pad.<a>-<b>` use rest normals whose dot with the palm normal exceeds 0.3.
Digit ownership uses summed finger skinning influence; segments use the nearest
rest bone within that digit, excluding skin behind the basal joint. This avoids
empty basal patches caused by dominant-joint ownership. `<digit>.side.<k>` selects
both lateral sides (absolute normal dot lateral axis > 0.3); `.back.<k>` selects
dorsal normals (palm dot < -0.3). An empty anatomical patch is an explicit error.

`surface` follows the nearest point of its named region and permits sliding; a
surface patch touches where its nearest quarter of samples does (`CONTACT.touch_share`):
its gap is the 8th-nearest sample's distance (`patch_gap`) and its energy pulls only
those samples (`nearest_share`), the rest kept out by the penetration terms. A palm
across a pole touches along a strip; pulling every sample flush pressed it in. One
definition for the sequence hands (their health and checks measure a track with
`handseq/measure.py`: this plan, the skin's depth, `audit.inside_one`), Track, the fit
and its audit (`track_surface`).
`attach` retains 32 object-frame anchors in the patch's sample order (every sample
keeps its anchor); `free` has no attraction. Use a new contact id for a new attachment with different anchors.
`oppose` references two active surface/attach ids; it is never inferred for a push
or support. Contact gap is 3 mm, opposition kappa is 0.3, skin/flesh penetration
tolerances are 1/4 mm. The same residuals run upstream, in Track and on the final
body skin. Nearest triangles/normals refresh outside autograd; opposition uses their
local tangent projection for its derivative. Region bands/edges clip triangles,
so sampled object points do not pin a sliding hand tangentially.

Review `track_surface`, `track_attach` (accumulated slip) and `track_oppose` findings
and the hand boards. `schedule.npz` retains the contact plan and per-frame activity
for re-audit. `anchors.npz` keeps named patch samples, final-skin gaps, mode-specific
targets and activity in scene units; delivery's `contact_targets.npz` keeps
`patch_points_obj`/`patch_targets_obj` in object mesh units. Its five-tip adapter
only represents nearby distal pad contacts and includes an explicit coverage note;
consumers needing palm or middle-segment contact must read the patch arrays.

## Why it is built this way

For an already fitted run with supported contact timing and grip targets, use
`humanfit repair RUN NEW` to try local bone-path and wrist repairs. NEW must be
empty. It preserves the schedule, contact declarations, object, scene and image
inputs, retains rejected proposals in `separation.json`, and runs every body,
hand and support audit and its boards again. Inspect those boards before using
the new motion. This does not choose a new grip or invent a supporting hand.
When no proposal is taken the motion is the source run's, and so is its review
when that is known to be the one this run would get (made of the same motion by
the same review code from the same handoff: `summary.json` `review`): the
audit, rows, anchors, feasibility and boards are copied (`repair.review` says
which happened). A proposal's motion differs from the run's on its own frames
only, so its path is certified again on those frames and two either side and
joined to the rest of the clip's (`hand_path.changed_path`); a wrist proposal
whose compensated wrist still exceeds its range is recorded as rejected without
the further checks (`screened`).
In a video_task session use `{"op":"humanfit_repair","options":{"run":"RUN"}}` instead;
optional `settings` carries the same separation options as the CLI's `--options`.
It creates an unreviewed candidate under the operation's `run/`, binds the saved
input files and current stage dependencies, and returns the usual summary,
findings, boards, `repair` provenance and `separation.json` path. Inspect source
and side views, then record stage humanfit with the new run and every finding's
disposition. Repeating the same operation reuses it only while its inputs and
outputs stay unchanged. `video_task next` lists repair runs too.

The repair checks shortest-arc SMPL-X local joint rotations, world root/object
SE(3) interpolation, full fingertip skinning and pose correctives. Adaptive
signed-distance bounds either certify clearance, locate a bone/time witness,
or abstain when the subdivision budget runs out. Located witnesses enter the
local optimization and its acceptance check; integer-frame success alone is
insufficient. The feasibility report names this playback convention explicitly;
a consumer using another interpolation needs its own path check. The shared
object support residual also enters the final feasibility gate; a small contact
gap cannot certify load bearing.
Opposition uses the audit's `1e-4` energy tolerance. `CONTACT.kappa` is the normal
margin inside that energy, not the residual's acceptance threshold.

The wrist repair moves axial rotation into the forearm and counter-rotates the
local wrist, preserving the wrist position and global hand orientation. It only
changes wrists exceeding the existing allowance, rechecks receiving skin,
contacts, bone paths and shared support, and retains the original when those
guards reject it. An incompatible fixed grip can remain unresolved.

`repair --options` accepts the separation options, including `audit_contacts`
(contacts may use their original audit allowance rather than being pinned to a
smaller old residual) and `wrist` (forearm compensation); both default true for
this command. The regular fit's numerical defaults remain unchanged. To opt in
during fitting, set `separation: {"audit_contacts": true, "wrist": true}`.

After the object stage the camera, the scene and the object's motion are fixed. What is
left is one person (one body shape and size for the clip) and their pose in each frame:

- the image agrees: body keypoints and the person's silhouette;
- basic physics holds: planted feet on the floor without sliding, nothing inside the floor
  or the object, a holding hand wraps the object with its fingers on the surface;
- motion is smooth.

The floor is where the scene says the person stands (`person_support`, docs/SCENE.md), not
where the object rests. When no surface under their feet is in the scene (a person behind a
table seen from the hips up), the fit has no floor, penetration or balance terms (planted feet
still keep still), the boards draw no floor, the audit reports the feet's height and balance as
unknown, and the legs are a completion of what the image shows, not a measurement. What the
object rests on (its stability and a strap's slack) is the scene's goal support.

Human3R finds people by the head: with the head out of frame (a person at a table framed from
the shoulders down) it reads nothing, though the arms and hands are there. The fit covers those
frames too (`recover`, on by default): every frame with the person in the mask and at least two
keypoints scored 0.5, once the baseline has a start somewhere in the clip. Their start is carried
from the frames with one (between two of them, slerped joint by joint and interpolated; past the
ends, the nearest), the image then fits what it shows and the rest stays as carried. The motion
marks them (`human_recovered`), the overview labels them `carried`. Frames without the person stay
out. Admitted to the fit is not fitted right: judge these frames on the source like any other.

Legs nothing shows (`complete_legs`, on by default, only without a floor the person stands on): in
the frames where no knee or ankle is seen (scored and on the person's own pixels, or scored 0.7
anywhere: the detector also scores knees it guesses under a table in front of the person, far
lower), the legs are completed: from the nearest frame that shows them when the clip shows them in
at least one frame (a person seen seated stays seated where the table hides the legs), otherwise
standing, each thigh along gravity and the knees and ankles straight, instead of Human3R's guess
(which can bend them under or behind the body). The pose prior keeps the completion, and those
frames' knee and ankle keypoints, guesses of hidden limbs, do not pull it. It is the commonest case of a person at a
table or a counter; the motion marks those frames (`legs_completed`) and they are a completion, not
a measurement (say so in the report).

While a hand holds the object, its place follows from the object: its image lands on the
object, so a ray through it meets the object's surface (no depth estimate, no manual
registration). How it holds the object (its turn on the object, how far each finger
curls, which digits touch) the geometry does not decide: a hand closed "until the fingers
meet the surface" picks any turn about a pole and leaves the fingers that meet nothing in
whatever curl the rule gives (claw hands, a finger sticking out, a thumb beside the pole).
The image decides it: at keyframes AnyHand estimates the articulation and the orientation,
and the agent may say which digits touch.
The shape comes from the keys, and so does the orientation up to the 15-25° AnyHand misjudges
the tilt out of the image plane by. The depth and the contact come from the object and physics:
the hand is placed where it touches and only the parts that must change are changed. A grip is a hand pose in the object's frame; a grasp
has one (a hand that grasps does not move on the object), the touch keys around it their own, and where the semantics mark the hand
sliding along the object its keys' grips with the hand carried between them. The body has
to reach that hand, so the hands and the body are fitted together.

## Steps (`pipeline.run`)

1. **hand keys** (`hands.py`): every AnyHand prediction of the session's `anyhand` stage
   becomes a key in the person's own SMPL-X hand. Its finger rows are MANO's (mirrored for a
   left hand, which AnyHand sees as a mirrored right hand). Its rotation is in the
   observation camera, turned toward the ray through AnyHand's crop (2–26° on the development clips). Its
   hand keypoints are in observation pixels. The contact estimates (`--contacts`) attach
   to keys by name.
   Dense keys (`dense.py`, on by default) run a hand reader on every source frame's hand box
   (from the 2D wrist and elbow keypoints) and give weak keys. The default reader remains
   `anyhand`; select `hamer` for small, blurred source hands when AnyHand underestimates the
   hand's image size or misplaces it. Check the source projection and clear references before
   trusting either reader; HaMeR's estimated finger angles are still weak evidence.
   - `humanfit body OUT --session SESSION --dense-model hamer` selects HaMeR for the body-only
     pass. The same flag works on `humanfit run`; the JSON equivalent for either command is
     `--options '{"dense":{"model":"hamer"}}'`. `dense:false` still disables dense readings;
     combining it with `--dense-model` is an error. The explicit flag overrides the JSON model.
   - Python: `dense.predict(clip, out, model='hamer', runtime='/abs/runtime.json')`.
     Humanfit accepts that runtime path as `dense.runtime` in `--options`. By default it uses
     `configs/workflow_runtime.json`; the `hamer` section supplies `python`, `repository`,
     `cwd`, `pythonpath`, `checkpoint`, `model_config`, `mano_dir`, `device` and `batch_size`
     (default 16). `configs/runtime.yaml` also provides relocatable HaMeR paths; supply the
     installed interpreter and local model/MANO files before using it. No model is downloaded.
   - Both readers retain `dense/prediction/anyhand_result.json` and the same per-box NPZ fields,
     including crop-to-source camera projection. `model`/`reader` identify the estimator in
     the result, and each item carries `reader`; `summary.json` → `dense.model` records the choice.
     Canonical MANO rotations stay right-handed; left anatomical geometry is reflected in x,
     with the crop camera's x translation reflected before full-image projection and reversed
     triangle winding. Input crop PNGs show what the
     model actually saw. Switching reader invalidates the dense cache even with identical boxes.
     The workbench borrows the dense folder beside its body-only motion, so select the reader
     in that pass (or rerun `dense.predict` on that pass's inputs and output directory).
     `humanfit run` with a `body_only` motion and no `dense` option of its own reads the hands as that
     pass did: same reader and options. It reuses that pass's readings when the hand boxes are the
     same, so there is no second inference. Pass `dense` explicitly to read them differently.
   - Dense finger angles are not trusted in the fit; these keys enter as turn and keypoints.
   - Each weighs 0.3 × wrist score × hand size (a clear key weighs ~0.65). Keys that jump away
     from their neighbours' turn (a flipped hand) are dropped.
   - They add evidence between the strong keys: in the track while the hand holds, and in the
     fit while it is free.
   - `summary.json` → `dense` reports how they agree with the strong keys in this video.
2. **scale**: the body on the image (Sapiens keypoints, person mask), the floor (planted feet
   from the semantics and still ankles) and the object (a holding hand's palm at its surface),
   with one free size for the clip (prior ±8 % about where it starts). One body shape (median Human3R betas).
   **Size**: it starts at the size the body-only pass found (below), which searched for it; without that pass it
   searches here (`fit.size_search`). One pass moves the size little from where it starts, because the pose takes up the
   difference first: a body too large leans toward the camera to put its joints on the keypoints, its outline wider than
   the person round the head, shoulders and back, its IoU and keypoint error hardly worse. The search runs a short pass
   from 0.7-1.2 of the baseline's size (the body scaled about itself, where the floor and the object put it) and keeps
   the start whose evidence (every term but the size prior) ends lowest; the pass then refines it. On one clip the
   person started at 0.9 of the Human3R size stayed at 0.83 without it (keypoints 6 px, outline 16 % past the person);
   searched from 0.9 and from 1.0 both ended at 0.73-0.74 (keypoints 3.4 px, 6 %). The baseline's multiplier is a
   start, not a judgement by eye. The audit's `spill` finding (below) shows a body that still came out too large.
   The nose and eyes count as far as the current face turns toward the camera (full within
   100°, none past 120°): Sapiens still scores them 0.5-1 on the back of a head, and the fit
   turned the face up to 55° to meet them (walking away). There the nose is
   smoothed with the head, as nothing else holds the head's turn (it nodded 28° in two frames);
   only there, so a body whose face shows is fitted as before. The same holds in the fit pass
   and the body-only pass.
   **Keypoints the object hides** (`fit.hidden_keypoints`, every pass: body-only, scale, fit): where the image shows
   the object at a keypoint's pixel, not the person, and the person covers less than a quarter of a small disc about it
   (1.5 % of the person's height), the joint is behind the object and the detector's point is a guess (it still scores
   0.8-0.9: legs behind a box carried in front of them, a shoulder behind a lifted crate). It weighs `hidden_weight`
   (0.15) of its score: a prior the clear frames on either side, the floor and the body outweigh. A limb in front of
   the object keeps its own pixels round its keypoint and counts in full. The audit does not count hidden keypoints as
   measurements either (HUMANFIT_AUDIT.md).
3. **grasp** (`grasp.py`): per holding interval and hand, a grip per group of its keys
   (`pipeline.hold_groups`), each over the frames nearest its keys (or one grip without keys). The
   hand is the person's own SMPL-X hand (hand-only skinning of the SMPL-X model).
   - Groups: a grasp (a run of grasping frames, apart from those the semantics mark `slide`) is
     one group, whatever its keys' differences: a hand that grasps does not move on the object,
     and the differences come from the reconstruction (a key placed off along the line of sight,
     the object's pose there). one clip's two grasp keys sat 12 cm apart on the box, 99% of it
     along the camera ray and 8 px apart in the image, while the hand never left the box's top;
     grouped by their differences they made a regrip the hand slid through. Keys on slide frames,
     and on the touch frames before the first grasp or after the last, are grouped as their turns
     agree (30°) and their palms land within 5 cm. A grasp's grip holds still over its frames
     (`still`); without keys an interval's one grip does unless it slides.
   - A grasp with several keys takes the hand of the key that serves them all best: each key's
     hand (as an agent left it on the workbench, else as the touch-up places it) is scored on
     every key's image (the median keypoint distance in the key's tolerance) and turn (in 30°),
     weighted by the keys' confidence, plus how far beyond the arm's reach (the scale pass's
     shoulder) its wrist goes over the grasp (3% of the arm weighs as one tolerance). Where each
     other key's own hand sits from it (`key_agree`: cm, the share along its camera ray, turn,
     and the chosen hand's image error at that key) goes into the grip's metrics; the audit
     reports a key 5 cm or 30° apart (`grip_conflict`).
   - The grip's contact skin: up to 48 hand vertices on the surface (within 4 mm, or in it),
     spread over it, and where they touch the object. Over a still grip's frames the track and
     the fit keep them there (`stay`).
   - Anchor: the object point nearest the ray through the key's palm (else the median over
     the rays through the hand in a spread of frames).
   - With keys, the grip is the hand as the keys read it, touched up the way a modeler poses a hand
     on an object (`touchup.py`): changed only where it must be.
     - Start: AnyHand's own hand (MANO) as the key read it, scaled to the person's
       hand and turned into the key frame's camera. It slides along the ray through its palm
       keypoints to the depth where the digits the agent saw touching meet the object without
       entering it, and without the object hiding the hand the image shows (the person's pixels
       near the key's keypoints, checked by rays from the camera). The depths searched lie within
       30 cm of where the ray first meets the object: a reading tilted 20° touches with a part
       ~15 cm from its palm, and the anchor of a ray through the object lies inside it (one left-hand
       key's anchor sat 9 cm behind the face it pressed).
     - Place: the whole hand turns about its palm and moves (six numbers, the shape untouched) so
       the named parts rest on the surface, the palm and those digits stay out of the object, the
       palm keypoints stay on the image, and it moves as little as it can.
     - Fingers: one digit at a time, only its own joints, and only a digit that fails a check:
       inside the object, the object in its flesh, a named digit off the surface, a digit seen off
       it on it, or a joint past its range (body.LIMITS) where the audit flags it (beyond 10°, the
       thumb's rough axes 20°). The other digits stay as read. A joint flagged comes into its range;
       one within the allowance goes no further past: one clip's right thumbs (17° past, under the
       palm in the image) brought into the range came out above the index finger. Of the
       digit as it is, its smallest turn within its range, the digit taken out and put
       back, that with the smallest turn, and the smallest turn free of the range (the touch-up
       before ranges), the best is kept, contact first: not through the object, still on it when it
       was, no deeper in it or in its flesh, then the fewest checks failed.
     - Taken out and put back: of poses spread over the digit's range (its base joint's curl,
       spread and twist; the other joints' curl as read, half open, open), those clear of the
       object, the one nearest its four keypoints (the image shows which way it came out), curled
       joint by joint, proximal first, up to the surface. No gradient: from a digit stuck in the
       object a local step only twists it further (left thumb, read 12° past its range,
       came out 43° past). An agent's hand from an older touch-up gets this for each digit past
       its range.
     - Open: where the hand's placement leaves a digit no room, a digit alone cannot be put right; it
       goes through the object or stands off it. one clip's left pinky started 9 mm inside the pole:
       curled like the ring finger it goes through, and every pose clear of it stands out of the fist
       (25° at its base). The thumbs of two clips' left hands are the same case: every
       pose that would hide one clip's thumb behind the box's edge goes deeper into the box.
     - The two alternate twice: with its fingers fixed, the hand may settle further.
     - The person's own SMPL-X hand then takes the same joint turns and wrist turn (hands.py's
       conventions) and settles the same way once, for the few millimetres the two hands differ by.
       Every part the bench hand touches is a part the person's hand must touch: the settling brings them all to the
       surface, and a part still further than contact_mm makes the verdict FIX (`lost` in the own hand's measure: one
       key's palm and thumb, touching on the bench, landed 36/20 mm off and were called OK).
       Where it then holds worse than the touch-up's hand (a digit through the object, the verdict
       FIX, fewer parts on it: a few millimetres decide round a thin handle), the key is touched up
       again as before ranges, and that hand is kept when the person's holds better from it
       (`touchup.holds` up to the verdict; `fallback` in the grip's metrics): contact before the
       range, the range before millimetres. one clip's left hook: within its range the ring finger
       went through the handle on the person's hand (65 frames crossing); as before, 1.
     - There is no search over placements and no digit count. The digits that touch are those the
       evidence brings to the surface, and the grip's min_digits (what tracking keeps on the object)
       drops to their number. A palm on a face, fingers hooked over an edge, a fist round a pole and
       a pinch are one problem.
     - On one clip's four box keys (review JPGs in validation/hands_evidence_first_20261031):
       - the reading as placed touched with 1-3 parts, its fingers up to 9 cm off the face, or 9.6 mm
         into the box;
       - after the touch-up every named part touched, at most 0.9 mm inside;
       - the whole hand turned 5-24° and moved 0.7-5 cm, and one to three digits turned 2-30°;
       - every palm faced the box, and the image stayed within 3-5 px of the keypoints.
     - The placement search this replaces turned three of the four 150-165° from the image. It
       closed the fingers into the faces first, set the keys aside for touching nothing, and fitted
       the hands from the geometry alone.
     - A global objective tried in between (the evidence weighted by AnyHand's uncertainty) bent
       every finger 7-24°. Inside humanfit, with the distance grid around the anchor, it let hands
       through the box.
   - Without a key:
     - Placements: open hands with the palm on the surface, on up to 8 sides of the object
       near the anchor (a hand may hold it from behind), 24 turns, tilts, gaps and shifts,
       pruned by the wrist keypoints and the forearm.
     - Fingers: they curl proximal joint first toward the joint limit until they meet the
       surface (a hand that wraps the object ranks first). In the grip finally chosen, a digit
       that touches nothing is then closed again from open only as far as it comes nearest the
       surface (curled on to the limit, two clips' left thumbs made a ring in the air beside
       the pole; searched with the digits closed nearest instead, one clip's right hand swapped
       two turns 176° apart on 0.4 cm of start pose). The placement and the digits on the object
       stay as chosen.
     - A thin part (a pole, a handle: the surface within 5 cm of the anchor at least twice as
       long as wide) runs across the fingers: the knuckle line (index to pinky) within 30° of the
       part's axis, as in a power or hook grasp. With one clip's misread left-hand keys left out,
       the grip of the hold went from the pole along the index finger (73°, an odd straight
       index) to a wrap (29°, five digits, the object 0.6 mm into the hand instead of 2.9). A key
       wins over this: its reading was checked against its reference (video_task anyhand), and a
       top grip with the index along the pole is a real grip.
     - Ranking: holding comes first, meaning ≥ 3 digits touching, or fewer when the contact
       estimate sees the other digits off the object (a `contact` list names the digits seen
       touching, not all of them). The best few candidates that differ (by more than 15° or 1 cm)
       are polished.
   - The keyless objective: penetration, contact, the object inside the hand's flesh, the wrist
     keypoints, the forearm (length, bend, kept clear of the object) and joint limits.
   - **conform** (`conform.py`, option `conform`: true or its settings): each holding grip seated on the object and
     closed onto it. A grip starts where its evidence put it (an agent's key, a reading placed on the object: the prior
     where the image shows the hand), and its fingers come from that reading. A reading of a blurry fist is a fist round
     nothing: placed on a pole it touches with its fingertips, the finger bases 1-3 cm off (3-8 of the 12 finger
     segments on the object over 29 reviewed holds, poles and boxes alike): a hand resting on the object, not holding
     it. Conformed:
     - the engaged digits (named on the object by the agent, else within 15 mm of it; a digit set free stays off) are
       straightened, and the hand's base (palm, the fingers' first segments) is moved along the palm's normal until it
       rests on the object; every digit that went in is opened out of it;
     - each engaged digit curls from the base until anything past each joint meets the surface (1 mm in at most); a
       finger that meets nothing (it reaches past the object) curls as its neighbours that met it do;
     - the start and its neighbours (2 cm along the hand, 20° about the palm's normal, 15° about the hand's axis) are
       conformed alike, and by a thin part (pole, handle, strap) also the hand turned so that the part runs across the
       palm, the thumb toward either end (a wrap needs it across the palm; along the fingers they hang beside it);
     - kept is the one with the most segments, palm and thumb on the object, less a segment per pixel its wrist moves
       away from the image over the hold and per 5° its wrist bends past its range against the scale pass's forearm (the
       hold's worst tenth), with the skin no more than 1 mm in and the object no more than 4 mm into the flesh (the
       audit's object_in_hand).
     On a pole this gives a wrap, on a face a hand flat on it, over an edge fingers round it: one rule, the object's
     shape deciding. The hand-only skinning it works on sits 3-5 mm from the body model's hand. grips.json keeps each
     grip's `named`/`free` parts and `metrics.conform`.
4. **track** (`track.py`): a holding interval with its approach and release, per hand.
   Every frame's hand in the object frame (wrist turn and place, finger angles) is solved
   together over time (L-BFGS, all frames at once).
   - Grips (step 3): a grasp is one grip. Where the semantics mark the hand sliding, a group of
     keys whose one grip misses a key (turned beyond the tolerance, or a digit's curl more
     than 60° off) is split into a grip per key, but only where a key's own grip serves it
     clearly better (its worst digit by 30°, or its turn by 10°): AnyHand's finger curls are
     noisy, and a split that gains little only adds regrips (one right hand lost its
     contacts in two needless regrips when one digit crossed 60° by 2). Between grips there
     is a regrip (the hand carried along the object, or into a touch key).
   - Still (`stay`): over a still grip's frames its contact skin stays within 5 mm of where it
     touches the object. `slip` prices each step, and a hand drifted centimetres over many
     small ones while the image pulled it: one clip's right hand 2.5-3.7 cm off its grip over
     17 frames, each step within 0.15 cm. The hand may still turn about where it touches.
   - Holding: the regions touching at the grips keep touching, and the hand touches with at
     least as many digits as its grip needs (any of them, the palm counting as one; `touch`),
     in a regrip too: a hand that holds does not let go between its grips. The hand does not
     slip on the object between consecutive frames (0.15 cm, 1°, 1.5° of finger per frame),
     except in a regrip; nor from the last approach frame into the hold or out of it into the
     first release frame: it comes to rest on the object as it grasps and leaves from rest.
   - Touch (the semantics' touch frames at either end of a holding interval: on the object, not
     yet or no longer grasping it): the hand sits at the grip and does not slip, and its fingers
     close from the aperture into the grip by the first grasping frame (open after the last).
     The digits it needs touching grow from one to the grip's, the grip's touching regions as
     far as the fingers have closed. The approach before it only opens the hand. An interval of
     touch alone (a push, a tap) needs one digit on the object.
   - Approach and release (the semantics' approach/release states next to the hold): the
     hand comes from the scale pass's wrist (the image and the body) to the grip.
     - It stays clear of the object, by up to 1.5 cm far from the hold and nothing at its
       edge.
     - Its fingers open from the free hand to 35 % of the grip's flexion, then close onto
       the grip (touch frames close it instead); a hand key inside the window wins over that.
     - It starts from the turn the hand shows apart from the object (the nearest key or dense
       key of a frame it does not hold, else the scale pass's wrist) and turns into the grip's
       as it nears the hold; far from the hold its fingers keep the schedule's (the free
       hand's). From the grip's own turn the hand snapped round as an approach began (one clip's
       right wrist 158° in a frame), and dense keys bent the fingers inside the window only.
     - Far from the hold it keeps that turn too (`approach`, 20°), so the window ends where the
       free hand goes on: smoothness alone held one clip's right hand at its grip's turn to the
       window's end, 58° from the hand seen there, and the wrist turned 40° in the next frame.
       The free turn is one per approach (release), the mean of the hand shown at its outer
       edge, and the hand turns evenly from it into the grip: per frame the dense keys jitter
       5-37°, and held to them the track turned the rest in three frames (34° a frame).
       Off the object, approach and release frames may accelerate up to 4 times as much as a
       holding hand (`moving_smooth`), the farther from the hold the more: freed alike right at
       the hold, one clip's left hand turned 41° in the frame after it let go.
     - The three free frames on either side of the window move their fingers between the
       window's edge and the free hand: a release opens the hand to leave the object, and the
       free hand after it can be more curled than the grip (the fingers snapped 30° there).
     - A hand that lets go and takes hold again with no free frame between (a release straight
       into the next approach) has two windows sharing those frames: each keeps its own track,
       and the shared frames go evenly from the earlier one's to the later one's
       (`pipeline.crossfade`). The later approach had replaced the earlier release: one clip's
       wrist turned 78° in the frame after its grasp; split in two, the windows met 40° apart.
     - The wrist target eases out of the window too, over 8 free frames, as at a HandTrack
       coverage edge (`handtrack_schedule.eased`: the window edge's correction carried on the
       scale pass's own motion, fading): the fit left a release's end for the image in one frame
       (a right wrist, 27°); now the turn spreads over the following frames.
     - Off the object (approach, release and free frames) a finger joint turns at most 360°/s
       (`FINGER_SPEED`, at the clip's frame rate, each angle); where frames held on the object
       or at keys are too close for that, it takes the even ramp between them. A three-frame
       release snapped two clips' left thumbs 28° in a frame (now 17°).
     - A hand key inside the window (an approach seen clearly) holds the hand's turn and
       keypoints there, weighed against the object. The fit then follows the tracked hand
       (weight 0.6, evenly to the window's end, which the track turns to the free hand) and
       leaves that key to the track: when both pulled, the fit dragged the hand onto the key's
       place through the pole (one clip's hand 11 mm into it). Eased off toward the window's end, the
       fit left the track's path round the pole (the pole 11 mm into the flesh).
     - Finger joints stay in their range (body.LIMITS): a key bent past it (AnyHand's twisted
       pinky) comes in clamped, the touch-up keeps the digits within it (above), and the track bends
       no finger past it further than the schedule had it (it had no limits: one clip's right pinky
       twisted 27° beyond). A grip the touch-up left outside the range (its fallback) stays as it
       is (pulled back to it, one clip's right hand
       stood one finger 128° out from its neighbours).
   - Every frame:
     - no penetration;
     - nothing of the object inside the hand's flesh (`swallow`);
     - the wrist on its Sapiens keypoint, and the forearm reaching its elbow and clear of
       the object;
     - weak dense keys, and smooth accelerations.
   - The `swallow` term follows OmniHOI-diffopt's swallowed-surface idea. The flesh is
     capsules about the hand's bones; their radii are the 10th percentile of each bone's
     skin, so they lie inside the flesh. Object surface samples inside a capsule (beyond
     2 mm) cost. This catches a pole end in the palm, which the skin's samples miss.
   - On the development clips: the old interpolation put fingers through the pole on approach
     and slid the hand 4-7 cm along the pole while holding. Now approach and
     release do not penetrate (0 mm), and slip stays under 0.4-0.7 cm per frame.
   - Against the first tracked version (keys5, audited with today's checks), the final
     person (keys10): no finger through the pole (9 and 7 frames before), the
     object at most 3.5 mm inside a hand (12.8 before), approach and release at most
     2.2 mm into the object (11.5 before), the object always carried by the hands and
     the floor. Before, a hand on approach had already closed round the pole and held it
     through the release.
   - Takes about 10 s per interval. `track: false` keeps the schedule.
5. **fit**: the whole person again, size fixed.
   - Holding hands: each wrist sits on its tracked grip. Approach and release frames follow
     the grip at a lower weight. Fingers come from the track; hand and forearm are kept out
     of the object. Over a still grip's frames its contact skin stays within 5 mm of where it
     touches the object on the person's own skin (`stay`): the full SMPL-X skin sits 2-5 mm off
     the hand model the grips and the track use, at the same pose.
   - Free hands: fingers come from the free keys, linear between them (a relaxed hand
     without keys). At a free key, the wrist turns as the key shows and the hand joints
     sit on the key's keypoints (a key inside a tracked approach or release is the track's).

The whole body, in every pass (scale, fit and the body-only pass):
- Balance (`balance.py`): the centre of mass (segment masses, de Leva) stays over the feet on
  the floor, within 5 cm of the hull of their heel and toe points with both feet down and 8 cm
  on one foot (a step carries it from one foot to the other). The camera does not see how far a
  body leans toward or away from it. Without this, one clip's person walked in tilted back, its centre of
  mass 18-26 cm behind its feet; now 5-8 cm (p90 over the clip 17.5 → 8.7 cm; another clip 11 → 6.6).
  A 15 cm one-foot margin let the tilt come back (16 cm).
- Hinges (`limits`): knees and elbows bend about their axis. Sideways bend (knee 5°, elbow 10°),
  knee twist (20°) and overextension (5°) cost beyond those. The start pose prior alone let the
  knees bend 15-17° sideways and the elbows 33-41° (p95 now 5° and 10°).
- Wrists (`wrist`, as strong as the hinges): flexion 75°, extension 70°, deviation 30° either way,
  the wrist's own twist 30° and the forearm's at the elbow 90° (body.WRIST_LIMITS) cost beyond
  them. A holding wrist is measured with its grip's turn against the forearm, and only the arm
  gives way (collar, shoulder, elbow), not the hand on its grip and not the trunk: measured at the
  hand's own turn, the hand turned on its grip instead (right hand 12 mm into the object).
  How far the arm can turn toward the range is settled before the fit, as the arms are placed on
  their grips (place_arms, a second pass): the elbow swings round the line from shoulder to wrist
  and the forearm turns, with the shoulders and elbows moving only along the camera's line of
  sight, which the image does not see. The fit presses the wrist that far and no further: what is
  left is the grip's (its turn, from its key, is what is wrong), and the audit says so
  (`wrist_range`). Pressed further, a grip out of reach dragged the elbow off its keypoint and the
  trunk round after it (the right elbow 23 to 37 px off, the trunk 18-31° off the person
  alone, IoU 0.78 to 0.75). Before, holding hands bent one clip's right wrist up to 39° past its range
  (48 frames) and another left 21-26° past for a whole hold.
- Posture (`posture`, scale and fit passes): the trunk (pelvis to neck) within 12° of the person
  fitted alone (body_only; Human3R's start without it), costing beyond: a safety net against
  holding hands dragging the body over (none of the four test clips reaches it). Not the shoulder
  line: the person alone turns it in depth as the image allows, and held to that, one clip's right
  hand left its grip by 0.9 cm and the silhouette fit worse (IoU 0.747 to 0.736).
- Foot states are checked against the image (`humanfit/feet.py`): a pivot holds a foot only where
  its ankle keypoint stays put, as a planted foot does. 33 frames of one clip were reviewed as pivots while
  the ankles took two walking steps; holding them crossed the legs (keypoints 5.7 → 3.1 px).
- Occlusion: body surface behind something the depth map shows in front of it (15 % nearer) is
  not held to the person mask, and the audit's IoU counts only what the camera sees. Both clips
  start with the person behind a near cabinet. The source overlays draw such parts faintly. Only
  pixels off the person's mask can hide them: on the person's own pixels the map shows the person,
  however far off its depth reads (a person close to the camera lost both legs to that).
- Keypoints where the person is hard to see (both clips' first frames, walking out from behind the
  cabinet):
  - the detector's left and right limbs are kept on the same limb over time
    (`humanfit.keypoints.consistent_sides`, one choice per frame for the whole clip by dynamic
    programming): in side views it swapped the legs for a few frames (the planted
    front foot named right, then left), and the fit crossed the legs following it;
  - when both of a pair (ankles, knees, wrists, elbows) sit on one pixel, the detector has drawn a
    hidden limb on the seen one; the lower-scored keeps a tenth of its weight;
  - a keypoint on the visible background behind the person keeps a fifth (were the limb there,
    the camera would see it);
  - limb keypoints pull from far in the first iterations and turn robust by 60 % of them: the
    start pose left the back leg 30-60 px off, beyond the robust reach.
- Smoothness allows each joint the acceleration it has: trunk and head 1x, knees, elbows and wrists
  2x, ankles, feet, toes and heels 4x. One tolerance for all held the swinging foot back and the
  legs stiff (keypoints 2.8 → 2.4 px on a body-only pass); at 4x the wrists followed noisy
  hand evidence. Planted foot anchors split by drift leave 2 frames between them for the foot to move.

Depth of the person: the floor anchors it (planted feet on the scene floor: the ray through a
foot meets the floor once), the holding hands tie it to the object, and Human3R only starts it.
The observed depth (MoGe scaled onto the scene, from the object session's observations) enters
both passes as `body_depth`: at the visible body surface (hands excluded, eroded person mask, not
the object), each frame's log offset removed, so it mainly says which part is in front of which;
`body_offset` weakly pulls that offset toward zero (8 %), since monocular depth of a person is off
as a whole. On the two development clips it lowered keypoint error (3.56 → 3.49 px, 5.54 → 5.04 px) and the
relative depth spread (3.31 → 3.21 cm, 5.21 → 4.94 cm), with grips and feet unchanged.
5b. **separation** (`separation.py`, on by default; `separation: false` turns it off, an object overrides
   `separation.DEFAULTS`): the finished fit repaired locally where a hand goes through the object. Exact-mesh bone
   crossings (20 points per bone) and object-in-hand depth beyond the audit tolerance select temporal windows; bounded
   shoulder, elbow, wrist and finger corrections (L-BFGS with line search, exact mesh distances) move the bones out.
   Every proposal is measured again per frame and contact: patch gap, attach anchors, opposition, skin and flesh depth,
   joint range and object support must hold, else the window keeps its original motion; outside the windows the motion
   is copied exactly. Inactive contacts exert no attraction, surface contacts stay free to slide, no opposing contact or
   filled collision proxy is added. `separation.json` records every proposal (rejected ones too) with its measurements.
   One clip's palm through a table's thin edge (3 frames crossing, the object 7.2 mm in the flesh) came out at 0 and
   4.6 mm; a held-out clip's one crossing frame went too; two clean clips were left unchanged to the last value. Hands
   with HandTrack coverage only; not continuous collision between frames, and no replacement for looking at the source.

6. **audit** (`audit.py`): per-frame checks, and findings for stretches past a tolerance. Each finding
   has a tier (`TIERS`). Contact findings (the hands on the object: contact, grip, hand penetration,
   object in the hand, finger crossing, reach, support, pulled) and hand findings (finger bend, odd
   finger) are looked at first, since contact and hand shape are what this data is for. A real contact
   error or a wrong hand shape is fixed, or escalated to a person when it cannot be. One the boards show
   to be a measurement artifact, or a few frames and millimetres of no consequence, is kept with the
   reason. Body, evidence and depth findings are fixed or kept with reasons. The numbers point at what
   to look at; the agent decides (AGENTS.md). `audit.json` lists the findings tier by tier (contact, soft, hand, body,
   then evidence and depth), each tier in frame order, and the finding boards are numbered in that order: what changes
   how the result looks comes first.
   - Soft contact: the hand up to 10 mm into the object, or the object up to 10 mm into its flesh
     (`deep_mm`), is shown and kept (`soft`). Skin gives a few millimetres on a firm grip (up to 5 mm
     is no finding at all), and the robot hand that takes the motion settles its own contact
     (human2robot's `physics/hand_repair.py`, the palm not required). Deeper, or a finger whose bones
     go in and out of the object, stays in the contact tier.
   - Body and contact: keypoints, silhouette, grip, hand penetration, contact (fingertips on
     their grip's anchors), stay (a grasp's contact skin, the 90th percentile of its points, over
     10 mm from where its grip touches the object: the track and the fit keep it within 5 mm, so
     they could not), reach, floor, slide, body inside the object, jumps.
   - `pulled` (with the body-only pass, option `body_only`; the video_task op passes the current
     one): the body misses the image keypoints by over 2 px (observation pixels, median over the
     keypoints) more than the person fitted alone, for 5 frames. Holding the object drags the body
     off the image there: the object's place, the holding interval or the grip. On one clip's last
     frames the fit missed by 4-6 px (the holding shoulder by 20) against 1-2 px alone, while the
     image check (12 px) saw nothing; its board marks the source keypoints green, the person alone
     yellow and the fit red.
   - `spill` (body tier): over 15 % of the body's outline outside the person and the object, for 3 frames. A body
     too large keeps its joints on the keypoints and its IoU by leaning toward the camera; its outline then spills round
     the head, shoulders and back, which IoU hardly sees: one clip's person at 1.12 times its size had IoU .78 like the
     right size, and spilled 11 % in the median and 15-18 % on 20 frames, against 4-5 % (at most 12 %). Look at the
     source overlay over the whole clip and at the body-only pass's `size_search`.
   - `balance`: the centre of mass beyond the feet on the floor, past 10 cm with both feet
     down or 20 cm on one foot, for 5 frames; `joint_limit`: a knee or elbow 10° past its hinge.
   - Depth against the depth map is compared on surfaces the camera sees (one render of the
     body and the object per frame), like with like:
     - `hand_object_depth`: the hand against the part of the object it holds, beyond the
       clip's own median of that (the depth map reads a hand on a thin handle 5-13 cm off it
       in every clip). The tolerance is 15 cm: against 10 cm without the median, 20 windows
       of the five test clips were only that, and 2 remain (left hand, where the
       held part also sat 30 cm off the torso).
     - `held_depth`: that part of the object against the torso, beyond what this clip's
       free hands show against the torso (the depth map flattens a person). The tolerance
       is 15 cm.
     - The first points at the grip or the object's pose there. The second points at the
       object and body relation (the object stage, or the body-only hands).
     - On the development clips the hands agree with what they hold (median |local| ≤ 10 cm). The held
       part sits −11 cm and +15 cm (left hand) off the torso.
   - Hand shape: finger bend over 115°, and an odd finger: one finger ≥ 120° unlike both
     neighbours and ≥ 40° beyond what the keys show there (keys interpolated in time, as
     the fingers are). A finger lying along the object in the reference is not flagged.
   - Stability (`stability.py`, quasi-static, friction, no dynamics):
     - each holding hand's grasp quality: Ferrari-Canny epsilon of its contacts' friction
       cones (mu .6), 0 when the hand alone resists nothing;
     - whether all contacts (both hands, and the floor under the object) can carry the
       object's weight: the NNLS residual of the cone edges against gravity at the centre
       of mass; above .2 over a stretch is a `support` finding.
   - Near the object (holding, approach, release):
     - how deep the object enters the hand's flesh (capsules; over 4 mm is a finding);
     - finger crossing: a finger whose bones from the wrist to the tip go in and out of the
       object, or whose tip ends more than 2 mm inside. This is OmniHOI-diffopt's crossing
       classification, done with the object's distance field.
   - Contact (`anchors.py`) is what a robot hand takes from the motion. human2robot's X-Hand
     takes the hand's joints, fingertips and skin as its posture and, per fingertip, an anchor on
     the object's surface with a weight; it solves its own hand onto the anchors and settles the
     contact itself (its palm and fingertips touch). Each grip's fingertips within 12 mm of the
     surface are anchored at their nearest surface point and hold there over the grip's frames; a
     regrip, approach and release carry none. A holding hand keeps its contact while enough of its
     anchored fingertips stay where its grip has them: within 12 mm while it grasps, 30 mm while it
     only touches, as many as its grip's digits needed there with the palm counted as one (at most
     the anchored ones). Measured from the grip's tips, not the anchors: a fingertip draped over an
     edge is anchored up to 12 mm off the surface. This catches fingertips wandering from where the
     grip touches (a track or fit moving the hand on the object, a hand stuck inside it; one clip's
     track slid a holding hand 2.5-3.7 cm off its grip, frame by frame within the track's slip
     tolerance, while it still touched), not the skin's last millimetres: the
     full-body skin sits about 3 mm (up to 8) off the hand-only model the grips are fitted with
     (SMPL-X's pose correctives, from the shoulder and elbow as much as the fingers). The digits
     within 4 mm stay in the rows and on the boards. The run writes `anchors.npz`, and the delivery
     exports the anchors for human2robot.
   - Hand keys (one finding per key frame): turn from the key over 45°, the worst digit's
     curl gap over 45° (named), keypoint error over 3 key tolerances. A digit that stays
     far from its key while the hand holds it as the key shows is a real conflict: either
     the key or the object's pose there is off.
   - `grip_conflict` (one per key, evidence tier): a grasp key whose own hand sits 5 cm or 30°
     from the grip held through the grasp. When the held grip shows in the key's frame as the
     key does (its image error within the key's tolerance), the key's placement is off in depth:
     keep it with that reason, or fix the key on the workbench. Otherwise the object's pose there,
     the key, or a hand that really moves: the semantics mark sliding frames `slide`, and split
     the interval where the hand lets go and takes hold again. Its board marks the key's own
     fingertips (magenta) against the held hand.
   - Rows also carry the body's depth offset and relative spread against the depth map.
7. **boards** (`boards.py`):
   - `overview.jpg`: source overlay and side view of 12 frames.
   - `hands.jpg`: one row per key and two per grip without a key. Each row shows the source
     crop, the clear reference with the AnyHand keypoints, the fit over the source (key
     keypoints green, fitted hand orange) and two close views, labelled with a holding hand's
     contact: the anchored fingertips kept where the grip has them against those needed and how
     far they moved (the camera view), the digits within 4 mm, penetration and grasp
     quality (the side view).
   - `timeline.jpg`: every audited quantity over the clip, the finding windows shaded.
   - `finding_NN.jpg`: one per check and hand, covering all of its findings (each finding's
     `board` names it): one window at its ends and middle, several at their middles (the four
     worst), each frame with the source, a side view and, for a hand, its close view.

## Holds (`holds.py`)

A hand's grip is decided once for each hold: a run of frames over which the hand grasps the object without sliding (the
semantics), or a key outside every such run. A hand does not move on the object while it holds it, so every frame of a
hold shows the same grip from where the object then is. One generated clear reference is therefore not trusted alone.
One generated reference showed an index finger stretched along a pole; the source frames, read by AnyHand, WiLoR and
HaMeR, showed a fist (validation/hand_estimators_20261102). The three models agree with each other on one image
(median 24° at the worst digit); readings of the source and of the reference differ more (28°, up to 60-100°).

- Candidates: the hold's keys as left on the bench, and readings borrowed from its other frames (the body-only pass's
  AnyHand on the source frames): the most confident, then those apart from every candidate taken, by 25° in turn on
  the object or 40° in a digit's curl, up to three. Each is placed by the touch-up and kept as a bench entry
  (BENCH/NAME/key.json, state.json), editable like a key.
- Evidence: the readings of the hand on the object. A holding hand is where the object is in the image, so a reading
  more than half a hand from the object's projection is of the other hand or of nothing. The body keypoints that
  place the boxes swap sides when the person turns: a right hand was read at the left hip for twenty frames, and
  scoring against those made every grip look wrong.
- Judged over the hold: carried with the object to its frames (up to 40), each candidate's keypoints against the
  reading there (`image`: the median distance in hand sizes; `explains`: the share of frames within a quarter hand),
  and how it holds (the touch-up's measure: through, verdict, parts touching, grasp quality, thumb against fingers).
- Order (`rank`): sound first (nothing through the object, no FIX, the audit's min_digits on it, and the hold's relation
  kept where an agent wrote one). Of the sound ones,
  those the image cannot tell apart (within 0.3 hand sizes, about the readings' own uncertainty) by grasp quality in
  steps of 10, then the image. On one pole hold the image put a hand touching with one edge first (grasp 5);
  0.25 hand sizes behind it was a fist round the pole's end with the thumb opposed (grasp 35).
- One board per hold (BENCH/holds/HOLD.jpg). Per candidate: its numbers, its digits from the camera, end-on along the
  object, and its outline carried over four other frames of the hold. The first is the default; an agent decides
  (`humanfit hold BENCH HOLD --choose NAME --why`). A choice is refused while a candidate was edited after the board was
  drawn (its state.json newer than the board): `humanfit holds BENCH` redraws it first. A run with `key_hands: BENCH` takes each hold's decision for the
  grips over its frames (`Grip.hold_choice`). Those grips are not checked or split again (KEY_CHECK, misses).

## Time, regions and relations: how an agent fixes any hold

Blurry hands are 17-38 px tall in the source; their fingers cannot be measured there, only inferred
(validation/hand_evidence_20261103). Readings of one hold, turned into the object's frame, spread 10-73 deg in their turn
and 20-50 deg in a digit's curl; generated clear references invent fingers that cannot be checked. What an agent can
tell from the source and its knowledge of the world is coarser and sounder: which hand it is, which part of the hand
lies on which part of the object, which digit is hidden and by what, and that the contact seen while the hand took
hold lasts until it lets go. The tools below take that from the agent and do the rest: name the places, solve the hand
to the relation, check it over the whole hold. The same for any object; no rule for one.

What goes wrong without them, in general terms: a hand takes a box with its thumb on the top face (in sight) and its
fingers down the side; the box is lifted and turned, the top face goes to the back, and from then on only the fingers
show. Read frame by frame, those frames are a flat hand on one face. A geometric search whose fingers close toward the
palm has no thumb on another face at all, and a rank by one rigid grip over the hold (the median image fit, then
grasp quality) picks a late hand with the thumb in front, where the source shows none.

- **Timeline** (`timeline.py`, `humanfit timeline BENCH`): each hold from the approach to the release, every frame
  cropped round the hand where the body-only pass puts it (the person's own left or right: two hands on one object are
  read for each other), enlarged without new detail, with its state; below, frames round the person with both arms
  drawn from the shoulder (L yellow, R blue). Follow each arm to its hand before reading a hand: a hand behind the object is
  easily taken for the other hand lying on its front face, and its borrowed readings may be of that other hand. A tile marked L=R? is a frame whose left and right readings lie on one hand (one of them is the other hand's);
  where the body-only pass puts both wrists on one arm (a side view), the arms show it too.
- **Regions** (`regions.py`, `humanfit regions BENCH`: regions.jpg, regions.json): names for the surface that belong to
  the object, not to the camera. Faces F1.. are the flat sides of the convex hull the object's own surface covers and
  which are at least min_width_cm wide (a box has six; a smooth pole none), largest first; edges Fa/Fb are two
  neighbouring faces' strips along their shared edge; bands B1-B10 are tenths along the longest axis (B10 at the end
  where more of the object lies); parts P1.. are the asset's. `&` intersects, `,` unites: 'F3&B8-B10'.
- **Relations** (`humanfit relate BENCH HOLD --relation JSON`, holds.relate): the agent's record of a hold: parts
  (thumb, index, middle, ring, pinky, fingers, palm -> a region or "free"), what hides which part (object, other hand,
  body, blur, frame; only what the object hides is behind it), the basis (seen on these frames, propagated from frames
  that showed it, inferred from common sense alone: never mixed), the evidence frames, the reason and the alternatives
  it ruled out. Candidates are judged against it (holds.related: each part's gap to its region, the share of frames the
  object hides the parts it says it hides) and rank after those that keep it.
- **Relate** (KeyHand.relate, the bench op `{"op": "relate", "parts": {...}, "wrap": bool, "frames": [...]}`): the
  whole hand and its digits solved together so that each part's skin rests on its region near the hand, the rest out
  of the object and its flesh, every joint within its range, the free parts off the surface, the object inside the
  hand with wrap; the wrist and knuckles on this frame's image and on `frames`' (other frames of the stretch, where the
  same hand on the object lands: their readings within 0.6 hand sizes of it count, weighted by their confidence).
  One solve for every way of holding; which one, the regions say. It refines, it does not turn a hand over: from a
  reading with its palm away from the object every solve leaves a finger or the palm in it (a fist on a
  pole); turn it first (`orbit` round a pole or a handle, `turn` otherwise) until the palm faces its region, then
  relate. Penetration counts per part as well as over the hand, and each digit still through the object is fixed on
  its own afterwards, as settle does. The wrist stays within its range (body.WRIST_LIMITS: flexion -70..75, deviation
  ±30) against the forearm of the person fitted alone at that frame: the image shows the forearm where the hand is a
  blur, and which way round a pole the palm can face, the forearm decides. Every bench board says the hand's flexion and
  deviation against that forearm and whether it is past the range; a hand past it no arm can hold so, and the fit then
  bends the wrist past its range or pulls the elbow off the image (one clip's left fist, turned -90 deg round the pole by
  hand and then related, lay 89 deg in deviation: the fit's wrist went past its range for most of the hold; related
  with the range it closed round the pole within it). Hold candidates report the same over the hold
  (`wrist_past_deg`, the median against each frame's forearm), and among those the image cannot tell apart, the ones an
  arm can hold rank first. The grips' search and the track keep the wrist within the same range (a cone of 55 deg about
  the forearm before let grips bend 80-95 deg).
- **Keyframes** (keys.derive, `humanfit keyframe BENCH FROM FRAME [--name]`): a bench hand (a key, a borrowed reading)
  carried with the object to any frame: the same hand on the object, its reading's camera turn carried with the object,
  judged against that frame's image (its reading of this hand where one lies on it, else where the hand lands). Where
  the hand is clearest is often no key; and where a carried hand drifts, the hand moved there.
- **Carry** (`carry.py`, `humanfit carry BENCH NAME [--frames A B] [--compare N2,N3]`): a bench hand carried over its
  hold, per frame the source, what the camera sees of the object and the hand (the object hides what is behind it),
  and the hand alone (x-ray), with its distance from the frame's reading and the share of each digit the object hides;
  curves for several hands. a hand carried from where it took hold can show its thumb hidden behind the turned box, as
  the source shows, and drift where the hand later turned on the face.
- **Phases** (`humanfit hold BENCH HOLD --choose NAME --phases N1@A-B,N2@C-D --why`): a hold whose hand turns or shifts
  on the object while its contact stays is decided in phases: each entry holds still over its frames, the hand carried
  from one to the next in the frames between (pipeline.decided_phases makes a grip per phase; the schedule turns one
  into the next, the track follows). A change of contact is a regrip: split the hold in the semantics instead.

## Keys the hand cannot hold (`pipeline.KEY_CHECK`)

A key is checked when its grip leaves a finger curled unlike both neighbours (the audit's odd finger), touches with
too few digits, keeps the digits the agent saw touching more than 10 mm off the surface, or keeps a digit more than
60° off the key's curl. A keyed grip holds with the digits its evidence brings to the surface, so for it "too few
digits" means touching nothing. The same part is then gripped without it.
- If that grip has none of these faults and puts the wrist at most 5 px further from its keypoint, the key is
  **set aside** for an odd finger, too few digits or digits off the surface. The interval is fitted again without it.
- For a curl alone the key is **kept and shown**: AnyHand's curls are noisy, and dropping a right key let one clip's arm
  twist off the image (2.1 → 3.0 px).
- Either way the audit adds an evidence finding (`key_set_aside`, `key_conflict`) and `boards/key_check.jpg`: the
  reading, the grip that follows the key and the grip without it, each from the camera and from the side.

AnyHand reads a fist round a pole with its knuckles on the middle joints in 11 of 43 keys of the 2026-10-28 tests, and
the original WiLoR reads them the same. A grip that follows such a key runs the pole along the fingers. In one retest
clip this ran for 120 frames; the check sets that key aside, and the fit wraps the pole.

## Straps (`strap.py`, asset parts)

An asset may name non-rigid parts (`obj_retarget.asset_parts`, `parts/parts.json` next to its mesh, or the option
`parts`). A **strap** is a flexible member fixed at both ends, such as a bag's soft handle. Held as a rigid arch, the
hand cannot carry by it: on a bag clip the hand rested on the bag, and the bag's support residual was ~1 for the
whole hold. For each holding interval:

- The hand holds a strap when the strap reaches the camera ray through the hand. That is, the strap needed to reach
  the ray is at most 1.5 times the asset's.
  - The image places the hand; where along the ray is for the object to say. The body-only pass's depth was 8-18 cm off.
  - A strap the hands show to be longer than the asset's is lengthened for the clip. Image-to-3D makes thin soft parts
    short: one clip's handle needed 17-18 cm, against the asset's 13.
- The hand hooks it. Its fingers are curled round the strap: from a key in the hold whose four fingers curl
  (90-250° each), else a hook (45°, 85°, 45° per finger, the thumb loose).
- The strap runs through each finger's crook, index to pinky. A soft strap follows their different lengths. Each
  point clears that finger's flesh capsules by the strap's thickness.
- There is no grip search and no track; the strap conforms to the hand. The fit holds the hand by the strap's length
  (`rope`):
  - the strap from one end across the crooks to the other is no longer than the strap;
  - while the object hangs (more than 1 cm off the floor), it is exactly as long: taut;
  - the hook opens away from the pull;
  - nothing of the hand enters the object (summed over its vertices).
- After the fit, each strap is bent through the fitted hands per frame. The result is in `parts_motion.npz`: the
  centreline and the strap's vertices in the object's frame, and their ids in the mesh. The boards, the result video and
  the delivery (`object_parts`) use it.
- The audit measures contact, penetration, the object in the hand, crossings and support against the bent strap. It
  reports `strap` (contact tier) where the hand's crooks are more than 2 cm off the strap's length: stretched, or slack
  while carrying.

## The body-only pass (`body`)

The person alone, with no object: one size, the image (keypoints, silhouette, the hand keys),
the floor and the depth map. Its holding hands are independent evidence of where the object is
held.
- It writes `hands.npz` (per frame and hand: the held point, which is the middle of the palmar
  surfaces and sits inside a grasp, holding flags and wrist support) and `held_points.npz` (the
  object stage's request field `held_points`; gap 3 cm, sigma 6 cm, mostly along the camera ray).
- The object stage may solve with them (a second run, compared with the default one by the agent: VIDEO_TASK object
  step 3) and audits against them (`audit ... --held`): where the object still passes beyond them, the audit records
  a limitation with a board and no candidate. Once the object is recorded it stays and the person adapts to it; the
  fit's held_depth and pulled checks show what that costs the body. In a video_task session the object is recorded
  only after its selected run was audited against the held points of a body-only pass on the current semantics and
  baseline, when the hands hold or touch it.
- On one development clip, the body-only left hand sits a median 18 cm nearer than the
  pole. The depth map independently put that part of the pole 15 cm deeper than the torso. Two
  sources agree on a pole lean the object stage left open.
- It searches the body's size first (`fit.size_search`, see step 2's Size) and reports the starts it tried and
  where each ended in `summary.json` → `size_search`; humanfit and the keys bench take its size. With the search it
  takes about 5-9 minutes, once per baseline.

## Local repair (`local.py`)

A finished run can be repaired on windows of frames without fitting the whole clip again. The agent names the frames,
the parts that may move there, and what was wrong with what the fit followed there. Only those parts on those frames
move (and `margin`, 4 frames, on either side, where they ease into the frames kept); every other number of the motion
stays as it was (`kept_frames_max_shift_m` in local.json checks it). The new run is audited again and compared with the
one it repairs.

    $PY -B -m obj_retarget.humanfit local RUN NEW --edits '[{"frames": [120, 126], "move": ["right_arm"], "free_hand": "right", "why": "..."}]'

Each edit: `frames` [first, last], `move` (parts), `why` (what the boards show), and at least one of:
- `move`: `left_arm`, `right_arm` (collar, shoulder, elbow, wrist), `left_leg`, `right_leg` (hip, knee, ankle, foot),
  `spine`, `head`, `root` (the body's turn and position). The hand's fingers stay as they were.
- `free_hand`: `left` or `right`. The hand's schedule targets are dropped on the window's free frames (the semantics
  free, no contact of its track active). Use it for a free arm pulled off the image by the end of a hand track or its
  easing out, or by a track's free frames that miss the image. Frames where the hand holds or touches keep their
  targets (`kept_holding` in local.json): contact is changed in the semantics and the hand lines, never here.
- `ignore`: image keypoints that are wrong there (occluded, swapped onto the other limb, on the object), left out of the
  fit on the window's frames.
- `follow`: `alone`. The moved parts take the pose the person fitted alone gives them (`follow_cm` 2), on the window's
  frames: each joint measured from its anchor (an arm and the head from the chest, a leg, the spine and the whole body
  from the pelvis), as that pass's body may stand a few cm elsewhere (followed by place, a repaired arm's shoulder moved
  4 px off the image while its elbow and wrist came onto it). It weighs per frame and joint as the clip's other terms
  do, so it is a prior: the image outweighs it where it shows the limb, and it carries the limb where the image is
  missing or ignored. For a free arm dragged by a target, `free_hand` is the repair (on one clip: the wrist 12 → 2.2 px
  with it alone, 3.2 px with follow added); follow is for where no target explains the pull, or with `ignore`.
- `bridge`: true. The moved parts start from their turns carried across the window from the nearest valid frames on
  either side (spherical interpolation): use time where the window's own evidence is missing or wrong (with `ignore`).

The fit pass runs again from the run's own motion (300 iterations, no arm placement first) with only those parameters
free. On frames where a hand keeps its target (it holds or touches the object, or no `free_hand` released it), `follow`
and `bridge` leave that hand's arm alone (`follow_skipped`, `bridge_skipped` in local.json): the fit's own evidence
alone moves it there, and the hand stays on the object. (Followed toward a person fitted alone whose hand is elsewhere,
a holding arm left its grip by 5 cm and went 11 mm into the object.) A target a `free_hand`
edit released is saved in the new run's schedule, so its audit (and any replay) sees the hand free there. The
comparison (`local.json`, per edit) covers every frame that moved (the window and its margins):
- each moved part's keypoints over the window (`per_keypoint`: median and worst, before, after, and for the person
  alone), measured only where they are measurements: keypoints the object hides and those the edit `ignore`s are not
  scored (how far the fit sits from an ignored reading is shown apart, `ignored`);
- the contact rows per hand, frame by frame (tips, stay, penetration, object in hand, crossing, grip, and the track's
  surface, attach and oppose): `worse_frames` names the frames that got worse, so a frame 2 → 9 mm counts even where
  another frame of the window was deeper before and after;
- the findings touching those frames: gone, kept (`heavier` when its worst grew by a fifth or more), new;
- what changed per dimension (`because`): contact, hand, body (the body in the object, a jump, a joint past its
  range, a limb off the image) and image (the moved parts' keypoints), each `better` (a finding gone or lighter by a
  fifth, keypoints closer by 1 px) or `worse` (new or heavier, further), and any other finding gone;
- a verdict from those: `regressed` when contact got worse on some frame or a contact finding is new or heavier (contact
  first, whatever else got better), else `mixed` (one dimension better, another worse: a collision shortened and a new
  limb flag), `regressed` (only worse), `improved` (only better) or `unchanged`. The verdict is a hint.

`boards/local_NN.jpg` shows the window's first, worst and last frames, and the frames where a new or heavier finding
or a worse contact frame lies: before and after over the source, zoomed on the moved parts (green the source
keypoints, yellow the person alone, blue before, red after), after over the whole person, and after from the side.

In a video_task session it is op `humanfit_local` with options `{"run": RUN, "edits": [...]}`. Its run is recorded like
any humanfit run, with every local board bound. A run with straps is not repaired here, because its strap holds are not
rebuilt: run humanfit again instead. A free hand's easing out after its track ends is itself an offset that fades
(`handtrack_schedule.eased`): the track's correction at its edge carried on the free hand's own motion, not the
place on the object where the track left it.

## Commands

In a video_task session use its operations (they bind the current object and baseline and
keep every run): `op:humanfit` (options as below), `op:humanfit_review` (`{"run": RUN}`:
audit and boards again in a copy), `op:humanfit_local` (`{"run": RUN, "edits": [...]}`: Local repair above),
`op:humanfit_repair` (`{"run": RUN, "settings": {...}}`: fixed-grip repair above),
`op:humanfit_body` (the person alone), `op:render`.
The module's own CLI, for experiments outside a session:

    PY=python      # repository root, the conversation's GPU
    $PY -B -m obj_retarget.humanfit body OUT --session SESSION [--depth OBS] [--contacts JSON]   # the person alone
    $PY -B -m obj_retarget.humanfit run OUT --session SESSION --object MOTION [--contacts JSON] [--options JSON]
    $PY -B -m obj_retarget.humanfit review OUT      # audit and boards again
    $PY -B -m obj_retarget.humanfit video OUT OUT.mp4 [--frames A B]   # the result video
    $PY -B -m obj_retarget.humanfit status OUT

SESSION is a video_task session with `semantics` and `baseline` recorded (hand phases, foot
states, Human3R start). Its `active` and `anyhand` stages, when recorded, give the hand keys;
without them the hands are fitted from the geometry alone, as before.

CONTACTS is optional and holds the contact estimates per key name:
`{"keys": {"left_000104": {"contact": ["thumb", "index"], "free": ["pinky"]}}}`. Entries are
digits (`thumb` .. `pinky`, `palm`) or regions (`index2`). MOTION is the accepted object trajectory: a run's `object_motion.npz`
or a delivery's `object_motion_source.npz`; its own object session supplies the mesh, the
scene and the depth map used by the hand-depth check. A run takes about two minutes for 250
frames (Sapiens keypoints are cached in OUT after the first run).

Options (JSON): `scale`, `fit` (sections of `fit.DEFAULTS`: tolerances, weights, iterations),
`grip` (`grasp.DEFAULTS`), `track` (`track.DEFAULTS`, or false), `dense` (`dense.DEFAULTS`, or
false), `contacts` (as `--contacts`), `keys` (false: the hands from the geometry alone, for
comparisons), and `depth` (observations with another depth map, such as a `scene_depth` output, for
the fit, the audit and the boards instead of the object session's).

Contact estimates come from two places. The agent writes them on its anchors in the active
readings (`contact` and `free` lists of digits, docs/ACTIVE_HAND_VISION.txt). `--contacts`
overrides them by key name.

## Outputs (OUT)

- `summary.json`: read first. The passes' terms, the fitted size, one line per grip (digits
  touching, penetration, wrist keypoint error, forearm bend, the anchor's spread along the
  object), the audit status and findings, the boards.
- `feasibility.json`: the same strict hand acceptance used by conversion and HandSeq,
  evaluated on the actual final SMPL-X skin and joints. It retains individual
  contact, bone-path, wrist-range and image failures, including isolated frames.
  Its verdict has three tiers, and `summary.json` begins with it (`feasibility`: verdict,
  coverage, failing frames per hand): `fail` (some frame fails a check), `pass` (no frame
  fails and every check was measured somewhere; `coverage` gives the share of valid frames
  each check was measured on, and `coverage_parts` each part of the image evidence) and
  `insufficient` (nothing fails, but a check was measured nowhere, or a held frame has no
  declared contact). `solved` is the middle tier. Existing audit findings remain intact.
  Image checks include the arm's pixel residuals and the hand keypoint residual
  in its existing source-tolerance units; a frame passes on the parts measured there, and
  the coverage says how rarely the fingers themselves were read.
- `motion.npz`: rotvec (n,53,3), shape, expression, camera_root_translation,
  reference_head_center_local, global_scale, vertices_camera, joints_camera, faces,
  left/right_hand_pose, frame_ids, fps, human_valid. Placement:
  x = (x_local − c) R_rootᵀ · global_scale + t.
- `keys.json`: the hand keys used.
- `grips.json`: the grips (step 3), each with its keys and `key_frames`, its `span` and
  `stops` (the frames it holds still at), `still` (a grasp's frames), its contact skin
  (`contact_ids`: hand vertices, `contact_points`: object frame) and metrics (`key_turn_deg`,
  `key_px`, `key_flexion_deg`; for a grasp with several keys `chosen` and `key_agree`).
- `schedule.npz`: per frame and hand, the finger rows and grip targets (object frame) after
  tracking, and a still grip's contact skin (`stay`, `stay_ids`, `stay_points`). `review`
  reads it.
- `scale.npz`, `fit.npz`, `audit.json`, `rows.npz` (per-frame checks), `boards/`.
- `anchors.npz`: per hand and frame the fingertip anchors (thumb to pinky, object frame in scene units), the grip's
  fingertips they come from, their weights and the owning grip (-1: none), the object's scale (mesh units to scene) and
  the hand's skin (vertex ids and faces).
  The video task's render exports them as human2robot's `contact_targets.npz` (anchors in the mesh's own coordinates)
  and `human_hands.npz` (the 16 MANO-order joints, fingertips and skin in the source world).
- `parts_motion.npz` (with straps): per strap its centreline and bent vertices per frame (object frame, NaN where it
  rests), the vertex ids in the asset's mesh, and per hand how far its crooks are off the strap's length.

## What the agent does

Per hold, the loop of "Time, regions and relations" above: read the timeline (which hand, where it is clearest, what
turns and hides it later); write the relation in the object's names (relate, with its basis); solve a hand to it at
the clearest frame (keyframe there if no key is, then the relate op with the stretch's frames); carry it over the hold
and look where it drifts; add a keyframe with the same relation where it does; decide (hold --choose, --phases).

0. With hand keys, first the keys workbench (`keys.py`): every key that holds gets its hand placed and
   settled automatically, and a board.

       $PY -B -m obj_retarget.humanfit keys BENCH --session SESSION --object MOTION --body-only BODY [--contacts JSON]
       $PY -B -m obj_retarget.humanfit key BENCH KEY --ops '[{"op": "bend", "digit": "middle", "deg": 0, "spread_deg": -20}, {"op": "snap", "digits": ["middle"]}]'

   Look at each `BENCH/KEY/board.jpg` before and after every edit. Row 1: the source with the key's
   keypoints, the clear reference, the hand over the source (palm side pale), the numbers; row 2: five
   3D views coloured by the distance to the object (green touching, red inside). The first line is the
   audit's verdict on this hand once it holds over its grip (`touchup.verdict`): OK up to 5 mm inside
   (or the object in the flesh), SOFT to 10 mm, FIX beyond or for a digit whose bones go through the
   object. A key accepted with a finger through the pole (3 mm in, 6.6 mm in
   the flesh) put that finger through it for the whole hold; spreading the finger 20° and
   snapping it took it out. The second line lists the parts barely touching (2-4 mm): over a long hold
   they slip past the 4 mm the hold counts (right hand lost two digits for 60 frames).
   Judge with common sense from the 3D views, not the camera view alone. A hand that overlaps the
   object in the image need not hold it: one left-hand key sat beside the pole, touching it with
   its little-finger side, where the reference shows the pole through the fist.
   - Where the object lies in the hand: in the fist, under the palm, between the fingers, as in the
     reference.
   - Which parts touch it, as in the reference.
   - Where the digits the image cannot see go: behind the object, or under the hand. Never where the
     camera would see them while the image shows none.
   - Nothing anatomically impossible.
   The verdict is a hint. A FIX is looked at hard and fixed when real. A measurement artifact may be
   accepted with the reason: `{"op": "accept", "why": ...}`.
   Edits (`KeyHand.apply`): move, turn, slide (along the object), bend, snap, free, contact, wrap,
   settle, reset; then accept, or conflict with why (the image and the object disagree beyond what an
   edit fixes). A hand beside what it holds takes contact with the parts that touch, then wrap; then
   wrap off lets it ease out of the object and keep round it. A reading the image contradicts (a blurred
   frame with its keypoints on the forearm) is a conflict; the hand's other keys hold it.
   `run` with option `key_hands: BENCH` takes those hands as the keys' grips and leaves the conflicts out.
1. `run`; read `summary.json`.
2. Open `boards/overview.jpg`, `boards/hands.jpg` and each `boards/finding_NN.jpg`.
   On the hand board, compare the reference with the fit: the hand's turn, which fingers
   wrap the object, and whether a finger sticks out.
   - When the reference itself is wrong (AnyHand on a bad reference), the key is wrong:
     drop it or fix its contact estimate.
   - When the object forces the hand away from its key (a large keypoint error at a
     holding key), the object or the holding interval is wrong.
3. A finding names frames, numbers and what to look at. Upstream causes go back to their stage
   (an object pose the image contradicts, a wrong hand phase in the semantics); a hand that
   slides along the object needs its holding interval split in the semantics.

## Nearest surfaces for HandTrack

`ContactPlan.evaluate(vertices, active, scale_s)` groups patch samples by region and
queries each region once per call. `RegionSurface.nearest(points)` accepts NumPy
arrays or floating torch tensors of shape `[..., 3]`; tensor outputs keep their
shape, dtype and device, detached from autograd. Every call refreshes exact nearest
points. Contact costs and the local tangent-plane derivative are unchanged.

CUDA queries use float64 point/triangle geometry, spatial leaf AABB lower bounds,
and chunks over both points and triangle leaves. Candidate expansion stops only
when unvisited bounds cannot improve the best faces. There is no centroid-based
approximation, per-clip rule, or reuse of old fitting positions.

At equal distances, trimesh's result depends on NumPy's platform-specific sorting
and its two-face normal rule. These ambiguous points use a small CPU compatibility
kernel with the same candidate order, arithmetic and native NumPy sort. It builds
once with the existing torch extension toolchain (C++ compiler, OpenMP and ninja),
then caches the binary. If unavailable, only these points fall back to trimesh with
a warning. `OBJ_RETARGET_SURFACE_THREADS` limits compatibility workers (default at
most 64 available CPU cores). CUDA compilation and compatibility initialization
make the first query slower; measure warmed, synchronized calls. NumPy input keeps
the original trimesh path. No extra Python acceleration package is required.

A reusable check accepts explicitly supplied assets, compares points **and normals**
to trimesh on patch samples, interior and far points, and prints JSON timings:

```bash
$PY -B -m obj_retarget.humanfit.surface_benchmark --track /abs/hand.npz --model /abs/model.pkl
```

The benchmark places the supplied track on the model's neutral shape. Its patch
count and numerical queries are for timing and parity, not a visual fit audit.
Optional real-asset regression tests read `HANDTRACK_SURFACE_TRACK` and
`HANDTRACK_SURFACE_MODEL`; no input asset or expected semantic answer is embedded
in the repository.

## Regression (`regress.py`)

Fixed cases run with the current code and compared with an earlier run of them, before a change
to humanfit is committed. The cases (five videos of the 2026-10-28 tests: sessions, accepted
object motions, body-only passes, cached keypoints) are in
${HMH_DATA_ROOT}-tasks/regression/humanfit_cases.json; a case takes about five minutes.

    $PY -B -m obj_retarget.humanfit.regress run CASES OUT --gpus 1,4,5 [--cases A,B] [--code CHECKOUT]
    $PY -B -m obj_retarget.humanfit.regress compare OUT BASELINE

Two more case files cover what the five do not: humanfit_cases_allkeys.json (the same with every AnyHand key, and the
key check's retest) and humanfit_cases_straps.json (the dorm bag clips with their soft handle as a strap,
asset parts ${HMH_DATA_ROOT}-tasks/assets_parts/dorm_bag_v002).

The comparison puts contact first: holding frames short of their digits, fingers through the
object, the object in the hand, the wrist off its grip, a free wrist's largest turn in a frame and
a finger joint's (a hand snapping shut); then findings added and removed and the image numbers.
`--code` runs another checkout (a baseline commit in a git worktree). Open the boards of what
moved before taking a change.

## Not yet

- Bones kept out of the object in the solvers (`handtrack.crossing_energy`: each digit's bones and the points halfway
  between frames; the track's `crossing`, the body fit's `bone_crossing`, the sequence hands' `w_cross`) and the skin's
  deepest point past the audit's tolerance (`ContactConfig.worst`) exist but are off: on two clips they left the hands
  deeper elsewhere and off their surfaces (16 -> 66 findings, a clean hold 5.3 -> 9.4 mm). A finger through a thin
  part is found by the audit (`finger_crossing`), not prevented.

- Between strong keys only the dense keys' turn and keypoints guide the hand. Its fingers
  follow the strong keys (interpolated, then tracked on the object).
- AnyHand's depth and position are not used, and its MANO shape is not carried (the hand's
  size follows the body's betas).
- The result video uses the boards' renderer (PyTorch3D), not Blender.

### Optional Perception Adapters

Both `body` and `humanfit` accept `perception: [<abs_path>, ...]`. Each JSON declares `schema="rigid-interaction-perception/v1"`, `provider`, `video_sha256`, `kind`, `space`, and `artifact` (`path`, `sha256`). Numeric NPZ artifacts supply `frame_ids`, `names`, `points[T,J,D]`, `confidence[T,J]`, and `sigma` (pixels or meters, scalar or `T×J`; 2D also declares source `image_size`). `joint_map` maps external names to SMPL-X joint names (reporting unmapped counts). `landmarks_2d` supports variable point sets (e.g., Sapiens including toes, heels, and wrists). `body_joints_3d` and `hand_joints_3d` accept registered `camera_metres` or `world_metres` (the latter bound with `camera_to_world_sha256` from `object_refinement.storage.arrays_key` on `float64` `Clip.c2w`; hands also specify `side`). Predictions from providers such as UniCon3R, DanceHMR, HaWoR, or Hand3R must export these coordinates, joints, and uncertainties. `rigid_mesh` artifacts (e.g., from TRELLIS.2, Hunyuan3D, or PartCrafter) support meshes with open faces, holes, or static sub-parts (`rigid=true`), with `inspect` returning the mesh path for `pipeline init --mesh`.

Inspection CLI: `python -m obj_retarget.adapters.perception inspect MANIFEST`. Configure external providers via `perception.providers.NAME.argv` (with `{request}` and `{output}` placeholders) in `runtime.yaml`, and execute via `python -m obj_retarget.adapters.perception run NAME REQUEST OUTPUT`, allowing each model to keep isolated dependencies and checkpoints.
