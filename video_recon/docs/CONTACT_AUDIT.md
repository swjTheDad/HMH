# Independent source contact audit

Run at the handseq entrance and again before delivery. Contact semantics are checked
against source pixels independently of the labels used to fit the person. Geometric
feasibility alone cannot establish anatomical hand, touched region or event time.
No new contact optimizer or generated reference is involved.

Use the batch's run.sh for short commands and job.sh for slow commands. Keep all
packets, annotations, correspondences, mutations and reports in the task directory.
Below are Python arguments to those launchers; use absolute paths.

## Source-only task

The video_task handseq operation returns independent_contact.packet. Give ONLY
that packet to a fresh model instance without conversation history. Do not pass the
handoff, semantic timeline, hand lines, fitted motion, generated references or prior
diagnoses. The packet contains full-clip sparse context and dense local source crops,
the target object (its name in manifest.json and target.jpg: one source frame with the
object's own mask outlined, which says which thing is meant and nothing about where or
when it is touched), a template, annotation.schema.json with the native field names/enums,
and instructions. The fresh instance opens the target outline and the context before crops, one
image at a time, and writes a new annotation file. Record instance identity, actual
image refs, elapsed time and model calls outside the repository. The declaration
is auditable provenance, not technical proof of an empty context.

A fresh instance is a new model context, never a continuation of yours. Claude Code: a new
subagent through the Agent tool (not a fork, which carries your whole conversation); its
agent id is the instance identity. Codex: a new `codex exec` process (no resume); its
thread id is the instance identity. Either way pass only the packet's paths and this section.
For every new Codex process, also pass `-c features.memories=false -c memories.use_memories=false
-c memories.generate_memories=false -c features.external_agent_memory_import=false` (docs/BATCH.md).
For a standalone Claude process, set `CLAUDE_CODE_DISABLE_AUTO_MEMORY=1`; the pipeline already sets it.
Neither annotator may read or write personal memories, supervisor handovers, other session histories,
other tasks' results or evaluation ground truth, even if a generic instruction links to them.
Record the launch settings with the instance identity. Disabling automatic memory and declaring
allowed inputs does not enforce filesystem access restrictions; do not report it as a hard sandbox.

Standalone preparation:

    python -B -m obj_retarget.contact_audit screen OBSERVATIONS READINGS SIGNALS --source-size WIDTH,HEIGHT
    python -B -m obj_retarget.contact_audit prepare CONFIG OUT
    python -B -m obj_retarget.contact_audit validate ANNOTATION

CONFIG: `{video, signals?, bbox_xyxy?, overview_count?, uniform?, per_signal?,
radius_seconds?, crop_width?}`. The crop is fixed in original source pixels and
must come from source localization, retaining wrist and object context. Source
reading confidence and projected boxes are screening cues, never contact truth.
Screening NPZ fields: increasing frame_ids, relative_motion (frames, hands),
finger_open (frames, hands[, digits]), visibility (frames, hands), anatomical
left then right. Missing values stay NaN. Each signal family contributes separated
change maxima. Uniform windows and both endpoints are added even without a system
flag. Reasons and raw signals remain OUT/selection.json, outside the annotator's
packet. All source frames use obj_retarget.video_frames.

Annotation events have id, side, span, state, target, type, body_parts, region, fingers,
visibility, source_frames, unknowns and notes. target says WHAT the hand touches:
object (the packet's target object, also when the hand touches something else as
well), self (the person's own body or clothing), scene (floor, walls, furniture),
other (another thing or person) or unknown. Only target=object is evidence of
hand-object contact: a contact with self, scene or other is the hand seen off the
object in those frames (it agrees with a delivery that has the hand free of the
object and contradicts one that has it holding the object), and unknown measures
nothing. An annotation written before this field existed is not accepted: annotate
a new packet. The regions dictionary maps the
annotator's own IDs to source descriptions; it contains no fitted mesh IDs. Every
digit is open, curled or unknown. Optional start_range/end_range bound uncertain
transitions within the event span. Comparisons count only cited source samples,
never all frames of a sparsely observed span. Occlusion is unknown; a continued
hold may be described as inference, without claiming hidden fingers or faces were
measured. Sliding and regrips remain separate phases. Unsampled short events can
still be missed; use denser source-only packets where that matters.

## Compare and repair

Before solving a hand plan:

    python -B -m obj_retarget.contact_audit plan ANNOTATION LINES OUT
    python -B -m obj_retarget.humanfit.handseq solve BENCH LINES OUT --source-annotation ANNOTATION --source-region-map MAP

The standalone plan command checks timing, anatomical side and sliding versus a
locked grip. The solve hook also uses BENCH's native region geometry. New sessions
require the independent annotation; contradictions stop before optimization and
leave a source_comparison report. Edit span, region, facing or split a regrip with
existing tools. If the source is ambiguous or a measurement wrong, adjudicate
that exact report and pass --source-adjudication RECEIPT. A known delivery error
cannot be waived. Use a new output directory for another attempt.

Only AFTER blind annotation, the reviewing agent maps source-described regions to
native mesh regions. MAP is `{annotation:{path,sha256}, regions:{source_id:
[native_expression,...]}, review:{actually_viewed,reviewer,notes,images}}`. Inspect
source and native region boards and bind them. Wildcards and missing or unsupported
correspondences remain unassessed. No language guess silently equates a source face
with a mesh ID.

Inspect explicit native expressions with source, overlay and opposite views:

    python -B -m obj_retarget.contact_audit regions SNAPSHOT OUT --expressions EXPRESSIONS --frame FRAME

EXPRESSIONS are separated by semicolons; --bbox can restrict the source-pixel crop.
The same named body part must touch the observed region. Another digit on that
region cannot validate a fingertip on its opposite face. A plan lists positive
constraints; an unlisted skin patch is not implicitly separated. The final skin
uses explicit measured separation and leaves the uncertain distance band unknown.

Before delivery:

    python -B -m obj_retarget.contact_audit snapshot SESSION OUT --run FINAL_RUN
    python -B -m obj_retarget.contact_audit compare ANNOTATION SNAPSHOT OUT --region-map MAP
    python -B -m obj_retarget.contact_audit boards COMPARISON OUT/boards
    python -B -m obj_retarget.contact_audit adjudicate REQUEST RECEIPT

The snapshot reads native semantics and the HandTrack plan actually used. It measures
final SMPL-X skin over ALL frames, including semantically free frames, without gating
on contact targets or anchor weights. Existing patch-area and distance tolerances
define geometric contact candidates with an uncertain band; deep penetration is not
contact. Digit shape comes from internal phalange bends independent of wrist turn.
Open/curled/unknown bands and the static-shape threshold are recorded. These coarse
screening measures need source visibility and agent inspection for adjudication.

comparison.json separates semantics, handseq and final skin contradictions, sample
IDs, interval envelopes, routes, effective coverage and unknown fields. Its status
no_measured_contradiction never means passed.

Coverage is read from the delivery's side, not only from the frames the annotation
cites. For the layers that declare contact (semantics, handseq), every delivered
contact interval needs a measured source sample inside it, and each of its starts
and stops (not the clip's own first or last frame) one within boundary_seconds
(0.5 s; boundary_window_frames in the report). What has none is listed in unassessed
with field coverage (kind contact_interval, start or stop, its interval), counted in
coverage.LAYER.delivered, and must be named in the adjudication's and the delivery's
limitations; where it matters, have a fresh instance annotate a denser packet there.
A comparison that measured no contact sample at all has status not_assessed: adjudicate
refuses it, so there is no receipt. If the hands truly cannot be seen anywhere in the
clip, deliver with review.contact_source_unassessed:{comparison:{path,sha256}, why}
instead of a receipt: the delivery limitations must say the contacts were not checked
independently, and the delivery's status is needs_review (a person looks at it).

Boards show original and overlay in
the same source crop/scale and a non-source view retaining full meshes. Inspect and
bind every contradiction board. Fix with existing lines/workbench/keys/local repair,
then compare the new result. Receipts allow source_ambiguous, measurement_error or
delivery_error with reasons; delivery_error leaves needs_revision. Unknown coverage
requires scoped limitations. Reuse annotations only for the exact source hash.

Add review.contact_source_audit:{path,sha256}, pointing to the receipt, in the normal
finalize request. New sessions require it. It must bind the current final motion,
all three layers and exact current native inputs; changed inputs invalidate it.
Existing sessions without this requirement remain callable for regression and are
explicitly unassessed when no receipt is supplied.

## Validation

    python -B -m pytest -q tests/workflow/test_contact_audit.py tests/workflow/test_blind_repo.py

Tests exercise anatomical swaps, disjoint faces, timing, frozen digits, sliding,
uncertain boundaries, occlusion, provenance, stale inputs, what is touched (a hand on
the person's own clothing), coverage read from the delivery and an annotation that
measured nothing. Evaluate real delivered
trajectories and explicit mutations separately. Report detectable, detected, false
positive and unassessed counts per error; a hidden finger or unmapped face is not a
true negative. Keep reserved acceptance videos sealed until code and thresholds freeze.
