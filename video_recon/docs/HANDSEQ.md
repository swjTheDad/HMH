# handseq: both hands over a clip, from the agent's lines

Per-frame hand readers fail exactly where a video needs them most: small, blurred hands, hands behind the object, a
hand that turns while it carries. Someone who watches the clip over time still knows when each hand touches the object,
where on it, how it moves there and which side of the hand the camera sees. The agent writes that down, one line per
span and hand; the sequence solver (`obj_retarget/humanfit/handseq/`) turns the lines into both hands over every frame:
fitted to the image readings where the hand is seen, carried from the seen frames into the hidden ones, on the object's
surface where the line says, smooth in time. A check then sets the solution against the image over time and flags what
the agent should look at again. The agent decides; the solver fits; the flags are hints, not verdicts.

The result is one HandTrack v1 file per hand (docs/HUMANFIT.md, HandTrack v1 input) for the whole-body fit.

## Inputs

- A keys bench: `python -B -m obj_retarget.humanfit.handseq bench BENCH --session SESSION --object MOTION --body-only BODY`
  makes a bare one; inside a video_task session the op `handseq` makes it (BENCH = the op's `bench/`).
- Dense hand readings next to the body-only motion (BODY's folder `dense/prediction/anyhand_result.json`). Run the body-only
  pass with `{"dense": {"model": "hamer"}}`: HaMeR reads small and blurred hands steadier than AnyHand (the solver was
  tuned and tested on its readings). `solve --readings FILE` takes another reader's file in the same format.
- The object's named regions: BENCH/regions.jpg and regions.json (`python -B -m obj_retarget.humanfit regions BENCH`):
  faces F1.. (largest first), edges Fa/Fb, ten bands B1–B10 along the long axis (B10 at the heavier end), asset parts P1...

## Steps

### Compare competing contact plans

Use the ordinary line array for a single interpretation. Its free-text
`alternatives` remain notes. When source evidence permits materially different
actions, put the baseline array in `lines` and describe each alternative
explicitly. Each candidate replaces one inclusive interval for one or both
hands. All omitted hands keep their baseline lines. The named hands are free
in gaps inside the replacement interval. Outside it the baseline lines remain.
Adjacent hold lines are separate holds.

```json
{
  "lines": [
    {"hand": "left", "span": [1, 6], "contact": "palm @ F1", "motion": "hold"},
    {"hand": "right", "span": [1, 6], "contact": "palm @ F2", "motion": "surface"}
  ],
  "candidates": [
    {
      "id": "receiving_hand",
      "span": [1, 6],
      "hands": {
        "left": [{"span": [1, 3], "contact": "palm @ F1", "motion": "hold"}],
        "right": [{"span": [3, 6], "contact": "palm @ F2", "motion": "hold"}]
      },
      "evidence": {
        "source_frames": [2, 4, 6],
        "observed": "The receiving forearm rises while the object stays level.",
        "inferred": "The receiving palm takes the load before the other hand leaves.",
        "unknown": "The finger pads and the exact instant of transfer are hidden."
      }
    }
  ]
}
```

Name that file in `video_task run SESSION REQUEST`. Use `op: handseq_plan`
with `options.lines` for the CPU preview. Review its compiled spans, patches,
regions, `motion`, opposition and facing before submitting
`op: handseq_solve` with `options.bench`, `options.lines` and the existing
`options.source_annotation` and optional `options.source_region_map`.
An empty replacement array for a hand makes it explicitly free over the event.
Use `surface` where motion on the object is possible, `hold` for one held
layout and `attach` for anchored patches. An independently seen slide also
checks the finished track for relative motion.

A verified opposing hold with a visible wrist conflict automatically gets
a bounded search over one object-frame place and turn, with its finger
rows fixed. The receipt records the old and new evidence, including contact,
bone path and motion at the interval edges. A replay remains a measurement
unless explicitly asked to search. The regular full-body fit also checks
the actual SMPL-X mesh for an isolated skin penetration on a verified hold
and can correct it by a small wrist turn followed by the same checks.

Use `thumb.pad.2 @ F1 <-> index.pad.2 @ F2` when the two patches must touch
different surfaces. `thumb.pad <-> index/middle.pad @ B2` requires two pairs,
thumb against index and thumb against middle. When the source cannot distinguish
which fingers oppose, give separate plausible contact plans and record what
remains hidden. In the fit and the HandTrack, check each declared pair as well
as its gaps.

The baseline runs first when the independent observations permit it.
`max_candidates` and `extra_hand_solves` cap additional plans and distinct new
hand problems, both defaulting to two. Put the most informative plans first.
Unchanged sides share the bench's numerical cache. A union of regions and a
wrist screen stay inside that plan's native solve. The comparison receipt links
the compiled lines, strict checks, source evidence and comparative boards. Its
`hand_compute_seconds` sums new hands' solve wall times. Use the batch GPU
sampler for device activity.

Independent conflicts in contact state, mapped region, facing or occlusion
order veto a plan or finished geometry. The receipt reports source
discrimination and finished geometry separately even when all plans fail.
Read the coverage and unknowns.
Feasible plans are ranked on common visible forearm samples and wrist
continuity. If the source permits multiple feasible plans, the receipt retains
them and reports the ambiguity. A shortlist can be empty while one wrist seed
still runs through refinement. Only finished strict checks establish geometric
feasibility. `hand_tracks` is populated for a feasible recommended plan. If
the only remaining failure is a dense hand-image disagreement on an opposing
hold with confirmed wrist evidence, one complete plan can be nominated with
`pending_final_mesh_review`. Review its source and boards, then fit it once
with the same `body_only`. `final_mesh_review.json` measures those same pixels
and tolerances on the exported joints and fingertip vertices. A remaining
disagreement stays in the findings even when the standard body check passes.
`diagnostic_tracks` gives the finished alternatives for inspection, including
failed tracks. Use a complete plan directory for fitting and keep its
`handseq_plan.json`. The fit checks its object and body-only inputs.
The fixed-object body fit checks the articulated path before local separation
when it receives HandTracks. It keeps a repair only after checking the path,
contact gaps, declared opposition and support again. The fit and track
receipts retain pass counts and failure frames for each declared pair.

Use the existing handseq `check` and `review` with the selected plan's resolved
`lines.json` to extend the comparison near a change or an unresolved window.
Review the complete source and relevant side views before recording a body fit.
During this review, the comparison receipt offers a report-only `handseq_review`
operation. When resuming, use the `frame_review.request` in `video_task next`
for the latest completed comparison, including a cached one. Give the request
a new operation `id` and run it with `video_task run`. Open
the source and the existing boards it lists. Use `handseq review` for additional
frames of a cached track when needed. With another new operation ID, attach a
`review` object or JSON path in `options`. Include the request's `comparison`
and `source` bindings, `actually_viewed: true`, `reviewer`, `notes` and the
`images` you viewed as path and SHA-256 bindings. Each entry in `findings` gives
`candidate`, `hand`, inclusive `span`, the cited `source_frames`, `visible_part`,
`object_part`, `source_motion`, `candidate_motion` and `conclusion`. Use
`visible_conflict`, `visible_compatible` or `undetermined`. The operation
saves `frame_review.json` alongside its operation receipt. Selection and
fitting inputs continue to come from the original candidate comparison.

For a reviewed hand projected over known background, fix the source witness
before looking at any edit. The explicit `handseq_occlusion_repair` operation
takes `options.bench` and `options.evidence` (an absolute path). The evidence
uses schema `source-background-evidence/v1` with the review's `source` binding,
the `review` path and SHA-256, a zero-based `finding_index`, inclusive `window`,
and `protect_frames` bracketing the conflict. Each `frames` row names a source
`frame`, a `background` polygon in original pixels and, when visible, two
`visible_arm` endpoints of the exposed forearm. Compare the fixed object-only
projection to the source before proposing an edit.

The operation returns `repair.json` and diagnostic HandTracks. It uses a
tapered object-frame rigid correction with the finger rows fixed. The receipt
keeps exact background pixel counts, forearm error, native geometry and swept
bone checks before and after. A proposal requires an image and side-view
review. Existing candidate scores, stage records and fitting inputs are
maintained by the ordinary workflow.

If repeated edits expose a common depth conflict on a source-reviewed unsupported
hold, use the existing `humanfit` joint-object proposal and object-stage
comparison. After adopting a different object trajectory, rebuild the bench
and solve on that registered trajectory before fitting the final body.

Before writing lines, have a fresh model instance (a new context: a non-fork subagent in
Claude Code, a new `codex exec` in Codex) annotate the source-only packet
returned by the handseq operation (docs/CONTACT_AUDIT.md). Solve with
`--source-annotation ANNOTATION` and a reviewed `--source-region-map MAP` where the
source identifies the region. New sessions require this independent check. Resolve
contradictions with line edits or evidence-bound adjudication before fitting.

1. **Read the clip over time.** `handseq strips BENCH OUT` draws each hand at 28 frames over the whole clip (source crops,
   with the solved hand below once OUT has one); `--first A --last B` zooms to 14 frames of a range, `--hand` one hand.
   For each hand note when it reaches, touches, holds, lets go and takes hold again; which part touches where; whether it
   holds still on the object or slides; which side of the hand the camera sees. Use time both ways: a blurred or hidden
   frame takes what its neighbours show, and a contact stays as it was seen until a frame shows it change.
2. **Write the lines** (LINES.json, a list; grammar in `handseq/spec.py`):

       {"span": [a, b], "hand": "left", "contact": "palm <-> fingers.pad @ B8-B9; thumb.pad @ B8-B9",
        "motion": "hold", "facing": "back", "why": "f40-52 wraps the pole, thumb over it; hidden f60-80, same grip after"}

   - `contact`: `<parts> @ <region>` clauses joined by `;`. `<->` between two groups makes them press from opposite sides
     (holding something between them: name only parts that really face each other across the object; on a big object
     the palm and the fingers wrap it rather than squeeze it, and a squeeze the image does not allow is not forced, it
     is flagged `line_off_image`); leave it out for a push, a press or a support (`palm @ F2`,
     `index/middle.back @ F1`). Parts: `palm`, `<digit>.pad|side|back[.k|.a-b]`, digits joined by `/`, `fingers` for
     the four fingers. Region `*` (anywhere on the object) only when the image cannot tell.
   - How a part lies on its region, when you see it: `palm:flat @ F2` means over the part. Each quarter of the palm
     touches, as a palm or straight fingers lying on a face do. `palm:strip @ B3` means along it, as a palm across a
     pole or an edge does. Nothing (or `:point`) means somewhere on the part: a fingertip, or not seen.
     - Without a spread, one touching spot anywhere on the part meets the contact, so a palm said to lie on a face can
       hang off it by centimetres everywhere else. Write `:flat` when the image shows it flat.
     - A spread says where the part touches, never that the whole skin is pressed flush. Real grasps touch with small
       areas.
     - Do not declare `:flat` on a curved or thin region: the palm cannot lie flat there, and the check will flag it.
     - A spread goes on one-sided skin only (`palm`, `.pad`, `.back`): a `.side` patch holds both sides of the finger.
     - A strip may run any way across the part (a pole crossing the palm at any angle), and a flat's quarters may turn.
       The gap is the true distance of the farthest part's touching spot. Each part needs at least one touching sample,
       so a flat palm needs four of its 32 (about 4 cm2).
   - `motion`: `hold` (the grip stays: one grip for the whole line, the hand's place and turn on the object shared by
     every frame with only a small smooth give, the fingers free to adjust; a reader's palm/back flip inside it does not
     turn the hand; where the image keeps the hand off that one grip it is flagged `hold_strained`, never widened to
     fit), `surface` (it may slide or turn on it), `attach` (each patch stays where it took hold, on the surface). A hand
     that slides while it turns the object (standing a box up) is surface there, not hold; a regrip is a new line.
   - `facing` (`palm`/`back`): only when you see it; it settles in front of / behind the object.
   - `why` (what you saw, at which frames), and any of `confidence`, `alternatives`: kept in the timeline as yours.
   - One line per unchanged contact. Split where the layout changes (a regrip, another face, a hand joins or leaves),
     where the hand starts or stops sliding, or where the side seen changes. A span runs from the first touch to the
     let-go; frames between lines are free (the readings alone).
3. **Solve** (a background job: about a minute per hand per hundred frames on one card; with lines for both hands and
   another card of the batch idle, the second hand is solved beside the first on that card, the same files either way):
   `handseq solve BENCH LINES OUT`. OUT/left.npz and right.npz (HandTrack v1), OUT/report.json: per hand the
   front/behind decision, the hidden stretches carried from the seen frames (with any that put the wrist beyond the
   arm's reach), and per line, by the whole-body audit's own ruler (measure.py on the exported track): each contact
   part's gap to its region (the patch's nearest quarter, median over the frames) and the worst frames' (gap_p90), the
   skin's deepest point in the object (deepest_mm), the object in the flesh (flesh_mm), the frames with a finger
   through it, the opposition met and the image residual (share of the hand's size). What the health shows is what
   the audit will find if the whole-body fit keeps the hand, but for one known offset: the sequence hands' hand model
   and the final SMPL-X skin differ by about 2-3 mm for one pose (p95 4-5 mm), so the audit reads the skin about 3 mm
   deeper in the object than deepest_mm.
   The solver keeps the arm possible: the wrist within reach of the body's shoulder (the person's own upper arm and
   forearm, a few centimetres of slack for a lean), and the wrist's range judged on the forearm from the shoulder to
   the solved wrist (not on the body-only wrist, which can lie decimetres off a hand it never saw).
   Confident visible source wrists constrain image position during placement and finger fitting. If the wrist is hidden,
   an exposed forearm provides a widening corridor. Ambiguous limb identity contributes no wrist constraint. When the
   entire window lacks dense hand readings, a complete start or the body-only hand can initialize a candidate. The
   timeline flags the missing finger evidence, and image coverage remains unknown in feasibility.
   After full-body fitting the source-digit audit compares the final SMPL-X tip and distal joint of each finger with
   the cleaned source reader, relative to the wrist. It retains frames with identifiable wrists and source-mask
   support for both joints. A sustained discrepancy opens a close-up of the original hand and the fitted hand
   together so the reviewer can judge the reading, occlusion and finger shape.
4. **Check and look**: `handseq check BENCH LINES OUT` writes OUT/timeline.json (per line: the evidence over time and
   flags) and OUT/check/signals_<side>.jpg; `handseq review BENCH OUT` draws each distinct open agent window in
   OUT/review/: three whole frames with both hands boxed (left blue, right red) and the object outlined, then six crops of
   the flagged hand, plain and solved. When a source wrist is visible, the whole frame marks it with a yellow circle.
   The plain and solved crops include both that source location and the fitted hand. Look at the whole frames first
   (which hand is where, which side of the body faces
   the camera), then the crops. Answer each flag: edit the line (span, region, split, facing) or list the flag in the
   line's `confirmed` and say why in `why`. `handseq review BENCH OUT --hand left --first A --last B` draws a board for
   any range you want to look at. The video task writes `OUT/review/index.json` with all open questions, their roles,
   original spans and associated images. Review a shared image once and give a separate decision for each question.
5. **Again**: edited lines go into a new file and a new OUT (lines_v002.json, hands_v002/): solve, check, review, until
   no agent flag is open. A hand is solved once per problem: the solver reads a line's span, contact, motion and
   facing, so a round that only confirms flags or rewords a why, or that edits the other hand's lines, takes that
   hand's earlier solution in seconds (`reused_from` in report.json; `--options '{"reuse": false}'` solves regardless).
   Change every line you are sure of in one round: each new problem is minutes of solving. Then `handseq strips BENCH OUT --lines LINES --first A --last B` over each line with the solved
   hands, and look at every line once more.

   **When the hand is turned wrong on the object.** Sometimes no line edit can set which way the hand is turned on the
   object: a palm flat on a face, a hidden hand, a reading mirrored over a stretch (for example, the wrist comes in
   from above where the source shows it from below). Turn it yourself:

       handseq turn BENCH OUT OUT_TURNED --hand SIDE --first A --last B --deg D [--about surface|camera]

   - OUT's hand is turned D degrees about its palm over frames A..B. Positive D is clockwise as the camera sees it.
   - The axis is the normal of the face under the palm (`surface`, the default; one axis on the object, from the
     frame where the palm lies closest), so the palm stays on that face. With `camera` it is the camera's ray through
     the palm.
   - Look at `handseq review BENCH OUT_TURNED --hand SIDE --first A --last B`, and turn again until it matches the
     source.
   - Then `handseq solve BENCH LINES OUT2 --start SIDE=OUT_TURNED/SIDE.npz --mode refine`. The lines, contacts and
     checks are unchanged, and the solve starts from your turn instead of the readings.
6. **Fit the person**: `humanfit` with `{"hand_tracks": OUT}` (OUT holds only the two tracks' npz). A hand's track is
   one file from half a second before its first line to half a second after its last: valid on every frame of a line
   and on every other frame in between that has a reading of the hand. On its valid frames the fit follows the track
   (free frames between two lines included); elsewhere it uses its own hand keys. A held frame no track covers is
   reported (`hold_undeclared`), not fitted by the old grip search.

### Start from a reviewed workbench hand

`handseq import-key BENCH KEY OUT --first A --last B [--fallback SMPLX_NPZ]`
converts the saved workbench state, reattaches its declared contacts on SMPL-X,
and writes a native `OUT/SIDE.npz` initializer. Use it with
`handseq solve BENCH LINES NEW --start SIDE=OUT/SIDE.npz --mode refine`.
The initializer holds a constant pose on the object; it is explicitly unsolved,
not a claim that the key explains the entire interval. A failed conversion is
kept in `OUT/candidates/` with its diagnostics in `import.json`. A supplied
fallback is checked against the current geometry, contacts, wrist and image.

Candidate selection, conversion and the final body use
`humanfit.hand_feasibility.verify`. Its `assessment` has per-check frame results
(`pass/fail/unknown`), located conflicts, a three-tier `verdict`, `coverage`,
`solved`, and a fallback recommendation. The tiers: `fail` (a single failing frame
fails acceptance), `pass` (no frame fails and every check was measured somewhere;
a frame where the hand is hidden lowers the coverage, nothing else) and
`insufficient` (no failure, but a check was measured nowhere). Only explicitly
declared opposition is required. A refined candidate that worsens the starting
assessment is retained as a diagnostic and the start is restored (`kept_start`).
The HandTrack file carries the verdict and the coverage; `solved` is true for
`pass`. The whole-body fit follows the hand as written whatever the verdict: it
reports a failing one (`track_failed`) and one with insufficient evidence
(`track_unverified`) and solves neither again (docs/HUMANFIT.md, HandTrack v1 input).

The bone-path result states its interpolation: `linear_joint_object` certifies
the bilinear sweep of each bone between adjacent object-frame joint samples.
Adaptive distance bounds either certify clearance, locate penetration, or
report unresolved cells. This does not certify another playback interpolation;
sparse or invalid frame gaps remain unknown.
An articulated path checker can supply its located result via `verify(path=...)`
using the same status/failures/unresolved contract; acceptance and fallback do
not need a second set of thresholds.

## Flags (timeline.json)

| flag | who | what it says | what to do |
|---|---|---|---|
| hidden_long | agent | the hand is out of sight 15+ frames inside a line | confirm the grip carried from the seen frames either side, or split where it changed |
| shown_but_unread | agent | the solved hand is in view, no reading linked to it | is the hand really there (the reader missed it) or misplaced (wrong side, wrong span)? |
| side_weak | agent | in front of / behind the object barely decided | say `facing`, or name the face the hand is on |
| early_start / late_end | agent | the span starts 15+ frames before the object moves / ends 15+ after it rests | is the hand on the object then (a support or a reach is still a contact) or not yet / no longer? |
| conflict | agent | a carried grip puts the wrist beyond the arm's reach | the grip changed while hidden: split the line or change the region |
| out_of_reach | agent | the solved wrist lies beyond the arm's reach from the shoulder for a while | the line puts the hand where no arm reaches: region, face, span, or a regrip |
| hold_off_image | agent | a hold/attach line keeps the hand where it holds, and there it lies half a hand or more off its readings | the hand slid or took hold again there (split the line, or make that stretch surface), or the readings are the other hand's |
| jitter_on_object, drift_on_object, off_named_region | solver | a hold moves on the object frame to frame or creeps away from its place over the hold, or the palm leaves the region its line names | the solver's issue: record it (issue), do not bend the line to hide it |
| off_surface, skin_in_object, object_in_flesh, finger_through | solver | by the whole-body audit's ruler and limits: a contact patch off its region, the skin in the object, the object in the flesh, a finger through it | as above: the audit would find the same |
| forearm_conflict | agent | the solved wrist lies where the forearm seen in the image cannot put it (the visible forearm line or wrist point, handseq.forearm) | is the face or region right, did the grip change while hidden, or are these this hand's readings? |
| contact_refused | agent | required contacts stayed off their region because reaching them would bend the wrist past its range, or carry the hand away from where the image shows it (contact_image_hands; the held contacts back off there) | the line and the arm or the image disagree: another face, edge or grip, or split where the grip changed |
| line_off_image | agent | the close stage (the line's contacts, oppositions, hold) carried the hand 0.15+ hand sizes further off its readings than the image put it, for 5+ frames | an opposition the hand does not make there (a big object is held by the palm and fingers wrapping, not squeezed across), the wrong parts or region, or readings of the other hand |
| hold_incompatible | agent | over time the image moves the palm on the object in a way one grip cannot (a steady drift, or away and back), judged on the readings alone with a fixed palm (hold_consistency) | a slide, a regrip, the wrong parts, or the readings or object pose are off there: split the line or make it surface where the hand really moves |
| hold_strained | agent | with one grip per hold (w_template), the image keeps the hand 2+ sigmas (template_deg / template_mm) off that grip for 5+ frames: the solver reports it, it never widens the grip to fit | a slide, a regrip, or the wrong parts or region: split the line there, or make it surface |
| strict_fail | agent | the strict hand check (the whole-body fit's) fails on frames of this line; the flag lists what fails and on how many frames (a part off its region, the skin in the object, the image) | is a part, the region or the facing off (change the line), or is the hand right and the contact only nearly met (confirm; decide after the fit, which follows the hand as written and reports it)? |
| no_feasible_branch | agent | every alternative of the line's union region (`F2...,F4...` solved one at a time, and as written) fails the checks; the record names the one solved on | name the face the hand is on, or another contact; look at the frames the forearm contradicts |

A union region (`F2&B3-B6,F4&B3-B6`) is solved as written and on each alternative in turn (the same choice through
every line naming it); the feasible one with the fewest failing and forearm-contradicted frames is kept, then the one
the image fits best (report.json `branches`, `branch`). Write a union only where the image cannot tell the faces apart.

Every flag carries its frames and a question (`ask`). A flag listed in the line's `confirmed` stays in the timeline,
marked, and gets no board.

## Outputs (OUT)

    OUT/left.npz, left.json, right.npz, right.json   HandTrack v1 (the json's solver.record holds the decisions)
    OUT/report.json                                  per hand: chosen side, carried stretches, health per line, readings used
    OUT/candidates/<side>@<front|behind>.npz         every finished candidate (for the check)
    OUT/timeline.json, OUT/check/signals_<side>.*    the structured timeline and its per-frame signals
    OUT/review/*.jpg, OUT/strips/*.jpg               boards

## A second agent (optional)

Where the clip is hard, a second agent writes its own lines from the strips without seeing the first's. Compare line by
line (span ends within five frames, regions, facing, opposition) and look at a review board wherever they differ. A
difference neither can settle from the images is an ambiguity of the clip: keep the likelier line and write the other in
`alternatives`.

## Not yet

- Tested on grasps and carries of rigid objects by one person. Pushes, presses and supports compile (no opposition)
  but are untested; hand-overs, tools, two people and deformable objects are not covered.
- On small blurred hands the fingers come mostly from the line, not the image.
- The object is fixed: a wrong object pose shows as hands that cannot fit both the image and the surface; take it back
  to the object stage.

### Specifying Contacts From Source Frames

`humanfit regions BENCH --reference-frame FRAME` generates a source-pixel numbered overlay. Contact lines accept `pin(frame,u,v,r_cm)` or `anchor(frame,number,r_cm)` (radius in human-normalized cm). Pick clearly visible object surfaces and verify in both source and side views. Regions attach to the first-hit connected surface and compose with `F`/`B`/`P` region names (falling back to the raw mesh when collision proxies seal real openings). Each hold screens 9 wrist seeds in parallel by default; when candidates tie on physical and image residuals, inspect `wrist_seeds` and multi-view panels in `report.json`, pin selections via `grip_choices`, and adjudicate delivery using standard finger/wrist audits.

When only the approximate 2D finger location is visible and contact depth is occluded, use `image_disk(frame,u,v,r_px)` or `image_disk(frame,number,r_px)` with radius in source pixels covering the supported image range. All raw-mesh depth layers inside the projected disk participate in solving (the center pixel may fall on the hand). Record which fingers, layers, and start/end frames remain unknown; fall back to `*` when even image location is unclear.
