# asset_fit: a generated mesh fitted to its source videos

Input: a generated mesh of one rigid object (generation is a separate module) and
any number of source videos with prepared observations (object masks, person
masks, depth, intrinsics). Output: an immutable asset version whose part
proportions agree with the videos, plus one scale per video.

Nothing here reads an object trajectory, a physical measurement, a category size
prior or a human/hand model. The evidence is the object's own pixels in sharp
frames: where it rests untouched, and where it moves or is held. Different videos,
different rests and the turns it makes in the hands show it from different sides,
like a turntable. Each view is a *set*: a rest (several frames of one pose, to
average noise) or a single sharp frame (kind `frame`). An object is usually put
down the way it is carried, so the rests of every video can show the same sides;
the frames in between show the others.

    PY=python      # from the repo root
    $PY -B -m obj_retarget.asset_fit init      TASK.json OUT
    $PY -B -m obj_retarget.asset_fit survey    OUT
    $PY -B -m obj_retarget.asset_fit poses     OUT SELECTION.json [--name poses_v001]
    $PY -B -m obj_retarget.asset_fit plan      OUT
    $PY -B -m obj_retarget.asset_fit calibrate OUT POSES_REVIEW.json PLAN.json [--name calibration_v001] [--from-generated]
    $PY -B -m obj_retarget.asset_fit scene-fit OUT POSES_REVIEW.json PLAN.json SCENE.json [--name scene_fit_v001] [--options JSON]
    $PY -B -m obj_retarget.asset_fit colors    CALIBRATION.json COLORS_OUT [--parts auto|K] [--partition MATERIALS.json]
    $PY -B -m obj_retarget.asset_fit publish   OUT REVIEW.json ASSET_DIR [--shared-scale] [--colors COLORS_REVIEW.json]
    $PY -B -m obj_retarget.asset_fit rebase    ASSET_DIR SOURCE_ID DEFINITION.json OUT [--mesh-colors MATERIALS.json]
    $PY -B -m obj_retarget.asset_fit onto      OUT HANDOFF.json NEW_HANDOFF.json
    $PY -B -m obj_retarget.asset_fit static-poses ASSET_DIR SOURCE_ID SEED.npz SCENE.json OUT.json
    $PY -B -m obj_retarget.asset_fit joint     DEFINITION.json PLAN.json JOINT_OUT [--mesh MESH] [--options JSON]
    $PY -B -m obj_retarget.asset_fit rescale   ASSET_DIR DECISIONS.json NEW_ASSET_DIR
    $PY -B -m obj_retarget.asset_fit scale-request ASSET_DIR ENVIRONMENT.json REQUEST_DIR --support BOX [--contact BOX] [--far-point] [--holdout ID...] [--add-sets SET...]
    $PY -B -m obj_retarget.asset_fit share     ASSET_DIR SHARED_SCALE.json NEW_ASSET_DIR [--draft]
    $PY -B -m obj_retarget.asset_fit audit     ASSET_DIR AUDIT_OUT [--scale-audit AUDIT.json] [--no-stability] [--limitations LIMITS.json]

Steps marked **(judge)** are the agent's: open the images and decide. Tools never
fill visual answers, and every review names the boards it opened (`viewed_images`
must cover every board of the record, and the record must be unchanged since its
template was written).

## Workflow

1. **TASK.json** (`asset-fit-task/v1`, absolute paths):

       {"object": "short concept name", "mesh": "/abs/generated.obj|glb",
        "sources": [{"id": "v01", "video": "/abs/source.mp4", "observations": "/abs/observations.npz",
                     "registration": "/abs/registration.json"}, ...],
        "reference": "v01"}

   - `observations.npz` needs `rgb, masks, people, depth, reliable, K, frame_ids`
     (the observation-preparation format).
   - `registration`: the video's registration to the shared scene (the scene stage's
     registration.json, built from the static scene, never from the object or the
     actor). `scene-fit` needs it for every source; without a shared scene it is optional
     and checks that the per-video scales agree.
   - `normals` (optional): the video's normal maps (a `moge3-index/v1` index: per frame a
     MoGe prediction with `normal`, camera frame, facing the camera). Without it they are
     taken from the index the observations were prepared from (`request.json` next to
     them); a source without any is fitted on outlines alone.
   - `canonical_rotation` (optional) overrides the canonical axes.
2. **init** copies the mesh and puts it in the canonical frame:
   - The axes of its minimum-volume box: z longest, x middle, y shortest.
   - The wider end is at negative z.
   - Snapped to the mesh's own axes when every axis is within 10°.
   - Centred on the bounding box.
   - It also writes `profile/profile.jpg`, a 0–1 ruler along z with both side
     silhouettes.

   **(judge)** z must run along the object's length. Otherwise init a new
   folder with `canonical_rotation`.
3. **survey** finds the sets and the contact frames in every video, and shows the
   whole video:
   - Static sets are runs of frames whose object mask stays within IoU 0.93
     of the run's first frame, touches no border and has no person pixel
     within 6 px.
   - Moving frames (kind `frame`, `use: false` until kept) are single frames
     outside the rests: whole in the image, the mask overlapping both
     neighbours by at least 0.8 (little motion blur) and at least 0.6 as sharp
     as the video's rests; the sharpest, 8 frames apart, 6 per video. A hand
     may touch them.
   - Contact frames have person pixels next to the object.
   - A frame is offered only where it can be posed: the pose search places the
     object at the depth map's value on its reliable pixels, so a frame with
     fewer than 8 of them is never a set's representative or a moving frame
     (`survey.json` lists them per video as `without_depth`).
   - Durations (a rest's 5 frames, the 8 frames between moving frames) are
     reference frames of 1/30 s: they follow the video's frame rate and the
     observations' stride (`asset_fit/timing.py`).

   It writes `survey/timeline_<video>.jpg` (every few frames of the whole video,
   green = object, red = person), `survey/survey_NN.jpg` (crops of the sets and
   contact frames) and `selection.template.json`.

   **(judge)** First the timelines: write in `timeline` what happens in every
   video (`[{"frames": [a, b], "what": ...}]`: at rest on what, held, one end on
   a surface, turning to show which side, blurred, cut by the image). Then the
   sets:
   - Choose them so every direction the plan measures is seen side-on in
     several videos. Keep `use: true` where the object is sharp and whole in
     the image; a hand may cover a little of it (poses and measurements leave
     out what a person hides).
   - Keep the moving frames that show sides the rests do not, and add frames of
     your own from the timeline the same way: `{"id", "source", "kind": "frame",
     "frames": [f], "representative": f, "use": true, "role": "fit", "why"}`.
     Motion blur widens the mask along the motion: leave out frames where the
     object's edges are soft.
   - Mark whole videos `role: "holdout"` (2–3 of them, different views). They
     are posed and checked but never measured.
   - Look at the contact frames: they show which parts hands (and the
     support) touch.
4. **poses** proposes pose hypotheses per visibility set with the generated mesh, on the sharpest
   frame of the set:
   - Elongated objects start from mask-axis hypotheses (both ends, 7 depth
     tilts, 12 spins about the axis). Others start from SO(3) samples. With
     normal maps, also from the rotations that turn the mesh's main face
     directions onto the faces the map shows (an object seen end-on or from a
     corner is far from every sampled rotation). Each start is sized to the
     mask box at the observed depth.
   - The loss is the symmetric mean distance between the rendered and the
     observed silhouette contours, in observation pixels. A rod counts by its
     length and a wide part by its perimeter, so a part that is too big shows as a
     few pixels of excess instead of moving the pose (an area loss lets the
     biggest part decide).
   - The outline cannot tell which faces of a box-like object face the camera,
     or which end shows: such poses fit it equally well. With normal maps the
     loss adds 4 x the share of the object's pixels (inside the mask by 2 px,
     away from people) that the mesh leaves uncovered or covers with a normal
     more than 35° from the map's (`faces`). The maps blur edges and are rough
     on details, so nearer normals do not count; a face turned the wrong way is
     tens of degrees off over its whole area.
   - The best 4 starts, plus the best start of each lean (towards, level,
     away from the camera) of an elongated object and the best start from the
     normal map, are refined by the shared local search. Unrefined tilted
     starts score worse, so the best 4 alone can all share one lean.
   - Refined poses within 1.3 x the best loss that place the mesh differently
     (not just a symmetry of the mesh) are kept as alternatives, at most two
     per set.
   - One scale per video makes the rendered depth agree with the video's
     depth on reliable object pixels. Scaling about the camera centre leaves
     every projection unchanged. Depth is not in the loss: on thin objects it
     flipped correct poses.

   It writes `poses_NN.jpg`: large crops at the object's own aspect, green =
   mask, magenta = mesh, contour distance, IoU and the share on a wrong face
   per set, and with normal maps the faces panel: the video's normals | the
   mesh's at the pose, in the same colours (the same colour is the same
   direction). Sets with alternatives are also on `alternatives_NN.jpg`:
   `choice 0` (the chosen pose) next to `choice 1`, `choice 2`, each with its
   lean (degrees the +z end tilts away from the camera).

   **(judge)** For each set:
   - `ok: false` where the pose is wrong: wrong end, mirrored side, wrong
     spin (a wide part seen edge-on but drawn face-on), or leaning the wrong
     way. The faces panel shows it directly: a face of another colour, or in
     another place, than in the video's half is a wrong face; a pose can fit
     the outline well and still show the wrong faces. A wrong lean shows as a part drawn from above or below as a
     parallelogram. Thin objects give near-ties between the two leans: the
     lowest contour distance does not settle them (in the mop's repro run it
     picked the wrong lean on three videos).
   - Where alternatives are shown, set `choice` to the one whose wide part
     slants like the source; `ok: false` if none fits.
   - A mismatch that comes from the shape (one part too big or small) is not
     a pose error. Keep those sets: they are the evidence.
   - Spin about a long axis is the least certain part of a set pose (a box
     part seen near face-on changes little when spun). It only shifts the
     viewing angle of rod samples, so do not reject sets for small spin
     doubts.
5. **plan** writes `plan.template.json` from the profile:
   - Rods are long runs of constant small section.
   - Blocks are much wider runs.

   **(judge)** Write `PLAN.json` (`asset-fit-plan/v1`):

       {"axis": 2, "parts": [
          {"name": "handle", "range": [A, B], "measure": "rod", "span": [A2, B2], "section": "fit",
           "interaction": true},
          {"name": "blade", "range": [C, D], "measure": "chords", "directions": [0, 1],
           "anchor": [.5, .5, 0], "unmeasured": "keep", "interaction": true}],
        "gates": {}}

   - Name the parts. Set `interaction: true` on the parts hands or the
     support touch, from the contact frames.
   - Give each rod a `span` clear of attachments, holes and caps.
   - `section: "fit"` fits an elliptic section; use `"round"` only when the
     videos show it round.
   - Chord `directions` are the canonical axes across the length (never the
     axis itself). `anchor` holds a point of the part's box fixed, e.g.
     `[.5, .5, 0]` keeps the floor contact.
   - Thin parts are rods, however few pixels wide: a rod is measured at full
     video resolution from the colours across it (a pole of 5 px is fine). A
     stretch thicker or thinner than the rod next to it (a grip or cap on a
     pole) is its own rod part with its own `span`.
   - Leave out only parts that cannot be measured: open frames whose holes a
     centre chord would cross, wide parts whose chords are under ~16 px in the
     observations. Put them under `omitted` with `interaction` and the reason;
     the audit measures omitted interaction parts anyway.
6. **calibrate** (sources not registered to one scene; otherwise `scene-fit`, below) measures every part in every fit set (all member frames)
   at the reviewed poses, gates the results and applies the edits (edit
   pass). It then poses every set again with the edited mesh (local search
   from the reviewed poses) and measures again without editing (verify pass).
   A part the verify pass would still change is reported `unsettled`; a part
   whose measured change the gates refused (outside `bounds`) is reported
   `blocked`, never settled. `verify` gives every part's verdict: change,
   outside_bounds, disagree, not_significant, below_min_change or insufficient.
   Re-posing moves every video's measurements together a little, so chasing
   that drifts. A further change goes through a new round with a fresh pose
   review (see below).
   - **Rods**: colour profiles across the projected rod, at full video
     resolution, give diameter / object length per set. A profile whose rod
     halves look like the background on the far side is rejected: next to another
     edge (a door frame) the background strip in between would pass as the rod's
     shaded half and double the width. The viewing angle φ
     around the rod is known from the set pose. The section is the ellipse
     whose width `2√((a cos φ)² + (b sin φ)²)` fits the sets.
   - An axis never seen within 30° of side-on keeps the mesh's aspect (the
     reason says which). Every video's median residual against the adopted
     section must agree.
   - **Chords**: the mask chord through the part centre along each direction,
     over the same chord of the mesh silhouette at the same pose. Frames are
     skipped where the direction is foreshortened (< 0.75 across the ray),
     the chord is under 16 px, a person touches it or the border cuts it.
     Per set, then per video, then the median over videos.
   - **Gates** (defaults: `min_sources` 3, `min_sets` 4, `max_spread` .1,
     `min_change` .03, `interaction_min_change` .02, `bounds` [.7, 1.3]):
     - Evidence: at least `min_sets` sets from `min_sources` videos.
     - Agreement: videos further than `max_spread` from the value are
       outliers, and more than a third of outliers leaves the part unchanged.
       Outliers never shape the value: a rod section is fit again without them
       (`outliers_left_out` in the record); a chord part takes the median over videos.
     - Significance: the 5–95 % interval of the value over videos resampled
       with replacement must exclude no change. Re-posing after an edit moves
       the measurements by a few percent, so later iterations stop once what
       is left is within that noise.
     - Change: at least `min_change`, and within `bounds`. Interaction parts
       use the smaller threshold, because hands meet them.
     - A part may carry its own `"gates"` in the plan, overriding these, with
       its reason in the part's `why`. Example: a bound refused a change that
       the boards clearly support.
   - Edits keep topology, vertex order and the canonical frame (shape_patch
     `radial` / `scale`).

   It writes:
   - `calibration.json`: every set's numbers, per-video values and residuals,
     the reason for each edit or keep per iteration, the scales, each set's
     contour distance and IoU for the generated mesh (reviewed poses) vs the
     calibrated mesh (re-posed), and the registered-size consistency;
   - `shape.jpg`: generated (magenta) vs calibrated (blue) silhouettes from
     one origin, with the part decisions and the fit/holdout contour
     distance and IoU;
   - `poses_NN.jpg` (whole object, contour distance before → after) and
     `part_<name>_NN.jpg` (crops on each part);
   - `rod_<name>_NN.jpg`: zoomed source pixels, measured edges green, mesh
     edges magenta;
   - `section_<name>.jpg`: diameter over φ per set, with the generated,
     fitted and adopted sections;
   - `review.template.json`.

   **(judge)**
   - Open every board.
   - For every part, `agree`: do the boards support its decision (edit or
     keep)? Interaction parts need a note on what you saw.
   - For an `unsettled` part, compare its verify numbers with the rod/part
     boards. A small systematic remainder can be accepted with a note. A
     large one means the evidence for that part is weak (wrong span, samples
     straddling a boundary, poses): change the plan, or go to a next round.
   - A gate can refuse a change the boards clearly support (for example a
     bound; such a part is listed in `blocked`). Then disagree, give that part
     its own `gates` in a new plan with the reason, and calibrate again.
   - `poses_ok`: the calibrated outlines sit on the object in every set.
   - `decision`.
   - If you disagree, record that in the review (`decision: reject`), change
     the plan and calibrate into a new `--name`. Never edit numbers by hand.
   - **Next round** (recommended when the pose review dropped sets): pose all
     selected sets again from scratch with the calibrated mesh
     (`poses OUT SELECTION --mesh OUT/calibration_vNNN/mesh_centered.obj
     --name poses_vMMM`), and review them. Sets that the generated mesh posed
     wrongly often pose correctly once the parts are right, which is itself
     evidence for the calibration. A part that was too big makes the fit spin
     or tilt the whole object to hide the excess, and the viewing angles
     inherit that error.
   - **Final pass**: `calibrate OUT POSES_REVIEW_OF_THAT_ROUND PLAN
     --from-generated --name calibration_vKKK`. It edits the generated mesh
     in one pass with the best reviewed poses (poses are rigid transforms in
     the same canonical frame). Nothing an earlier round inferred from worse
     poses carries over, for example a section axis that only seemed visible
     because some spins were off. Review it and publish it.
7. **colors** (judge) gives the accepted calibration mesh part colours, so the
   tracker and every later board see a coloured object instead of a grey one
   (one asset, one set of colours, for every video of the task):
   - Each member frame of each accepted set is ray cast at video resolution at
     its final pose. Pixels inside the object mask and the rendered silhouette
     (away from both edges, people and edge-on faces) colour the face they hit;
     a face takes the median of its samples.
   - Without `--partition`, faces cluster into part colours (CIELAB, lightness
     down-weighted; `--parts auto` keeps the most clearly distinct ones) and a
     smoothness pass over face adjacency fills faces no view saw. Thin parts
     carry few interior pixels, and open or holed structures whose mesh shape
     is approximate collect background through the holes and come out as a
     muddy extra colour: treat the automatic parts as a proposal.
   - `--partition MATERIALS.json` keeps the face parts, labels and palette of an
     existing manifest of the same topology (for example authored part
     colours). The videos are still sampled, and each part's measured colour is
     recorded and shown next to its palette colour, which checks the partition.
   - Open `colors.jpg` and every `frames_NN.jpg`. Accept only if each colour sits
     on its part in every video (source / parts / overlay), and name the colours
     in `labels`. Otherwise run again into a new folder.
8. **publish** writes `ASSET_DIR/object/{mesh_centered.obj, asset.json,
   asset.npz}` and the evidence in `ASSET_DIR/fit/`:
   - The mesh is in the generated mesh's canonical frame and units.
   - `asset.json` `source_scale` gives every video's scale (video units per
     canonical unit, as `object_motion_source` `scale`).
   - `--shared-scale` replaces the scales of registered videos with the
     median registered size divided by each registration scale.
   - `--colors COLORS_REVIEW.json` adds the accepted colours:
     `object/materials.json` + `face_ids.npy` (bound to the published mesh),
     `object/mesh_colored.ply` (vertex colours, for viewing) and `colors/`.
9. **rebase** (per video, after publishing) prepares the object trajectory
   stage (docs/OBJECT_REFINEMENT_COLDSTART.txt) on the new asset from an
   existing object session of the same video (its `definition.json`):
   - FoundationPose + SAM3 tracks the video again with the asset mesh at that
     video's `source_scale` (the workflow `fp_sam` stage, closed-loop mode by
     default, on the visible GPU; a few minutes), rendering the mesh in the
     asset's part colours. An earlier trajectory is never the seed: the asset
     has its own frame and scale.
   - The session's video evidence is carried over: states, environment priors
     and part colours with their mesh binding rewritten (vertex groups and face
     colours need the same topology), registration, scene and observations.
     The observations must be the ones the scale was measured in.
   - Part colours: the asset's own (`publish --colors`); `--mesh-colors
     MATERIALS.json` overrides them (same topology, bound to the session mesh
     or the asset mesh); the session's colours are the last resort. The
     handoff (`asset.mesh_colors`) and the object session carry the same ones.
   - `OUT/init.json` is ready for `object_refinement init`; `OUT/rebase.json`
     records the seed and, for an earlier mesh of the same topology, the
     linear map that places it in the asset frame (for comparisons only).
   - Every small input `init.json` names lies in `OUT`: the states and the
     registration are byte copies (`rebase.json` `carried` gives each one's
     source and sha256), so an agent limited to the new folder can check them.
     Only the video, observations and scene stay at their paths. No earlier
     trajectory or review is copied.
   - An asset with a shared size (`share`) also gives `OUT/static_poses.json`,
     named in `init.json`: the shared-size stage's pose of this video's sample
     frame and every scene face it touches there (vertex groups). The object
     stage starts the static interval holding that frame from this pose and
     keeps those contacts during it: the size was measured in that pose, and a
     pole standing free beside the wall it leans on is not that pose. Held
     samples (moving frames) measured the size but are no rest: they are left out.
    A video with no earlier object session (a new video of the task, prepared by the main
    workflow with this asset's shared size) gets the same file from `static-poses` (its
    handoff's `object_seed` and source scene); pass it with the asset's `materials.json` as
    the video_task `object_init` options `static_poses` and `mesh_colors`.
10. **onto** (hand stages, after the new object trajectory is accepted) writes
    a video_task handoff for a new session: the full handoff of an earlier
    session of the same video (same video, observations and scene) with the
    asset, scale, colours and seed of `OUT`. In that session record semantics
    (environment priors from `OUT`), the new object stage, and reuse the earlier
    active / references / anyhand / baseline records; humanfit is run again (it
    places the hands on the object; docs/HUMANFIT.md).

## A few-frame correction (`correct`)

    python -m obj_retarget.asset_fit correct OUT SCENE [--plan PLAN] [--name correct_v001]

The generated mesh has the right parts; what it gets wrong are their proportions (a single front view hides the
depth) and the size. A few numbers fix those and a few views measure them; per-frame object poses are each video's
own later work. `correct` chooses the frames, poses them and fits, with no review in between:
- frames: every video's static sets and sharp moving frames from the survey, one frame each; videos take turns
  (every video gives a view before any gives a second), rests first up to `rests` (10: the size comes from
  rests touching the scene), then the frames that turn the object most against what that video gave (mask angle,
  elongation), up to `fit_frames` (16); `holdout_videos` (3) whole videos are posed and checked only.
  A batch too small to spare whole videos holds out frames instead: `holdout_frames` (1) per video, its clearest
  moving frame, with its candidates within `holdout_gap` (10 reference frames: a third of a second) left out of the
  fit (never a rest; two candidates stay for the fit). With nothing held out, the correction is `unverified`: a shape
  check that never ran is not a pass;
- poses: the pose search with the generated mesh and the normal maps; a frame whose outline is off by more than
  `max_contour` (1.25 %) of its mask's diagonal plus `contour_floor_px` (0.5: a binary mask's outline is traced to
  about half a pixel whatever the object's size), or that shows other faces (more than 25 % of the object), is left
  out (`frames.json` records each frame's diagonal and limit). The gate is a share of the object's size in the
  image, so a large object and a small one, a near one and a far one, are held to the same standard (3 px on an
  object 200 px across, 1.75 px on one 100 px across); `max_contour_px` (a number of pixels) takes its place only
  where a request gives it. When every frame is left out for its outline (a thin or curved object the generated mesh
  cannot match that closely), the best one against its own limit, a rest first, still fits the size;
- fit: `scene-fit` on those frames (below), written to `OUT/NAME/fit` with its boards.
- acceptance (`acceptance.json`): `accept` when the corrected shape fits the held-out frames no worse and enough
  videos were measured (min_sources, 3, or every video of a smaller batch). A correction its checks do not accept
  (`reject` or `unverified`, kept as `acceptance_correction.json`) is not published: the size alone is fitted again
  on the same frames (`fit_size_only`) and the acceptance says `uncorrected`, with why. `accept` and `uncorrected`
  are published; the seeds review sees which, and an uncorrected asset keeps the generated proportions.
- the size is judged apart from the shape: `size_basis` in the calibration record and the acceptance (below, "What
  the size rests on"), and `checks.unverified_proportions` lists the sections the fit would change but could not
  verify, with the factor the images asked for.
Without `--plan` the object is one part whose two section directions are measured. About two minutes of poses and
two of fitting per object.

## One object in the shared scene (`scene-fit`)

When every source has a registration to one scene (batch_environment: the shared scene.json and each video's
registration), use `scene-fit` instead of `calibrate`. The object is the same in every video, so it has one shape
and one size in that scene; only the views differ. It reads the reviewed sets and poses (any calibration mesh of
this folder, as a start), the plan and the scene, and writes OUT/NAME with `calibration.json` (the fields colors and
publish read), `mesh_centered.obj` (the decided shape at the generated length), boards and `review.template.json`.

- Size: each rest, at its image pose, implies the size at which it touches its support (the scene surface below
  it). A video's median is its size. A video more than `max_spread` from the others disagrees with the scene (its
  registration or its sets): it is named in `size.disagree` and left out, and the object does not change for it.
  Every video's scale is then the shared size over its registration scale. When no fitted set touches a surface
  from a view that sizes it, nothing sizes the object: the size stays the depth map's and is **not fitted** (only the
  one-sided "no penetration" term and noise would move it), and the record says so.
- What the size rests on (`size_basis`, asset-size-basis/v1, `asset_fit/size_basis.py`): per fitted set that has a
  support, the size it implies, its gap and depth, whether it ends on its support and whether the image confirms its
  pose (IoU at least 2/3, or its outline within the audit's 5 %), and one of three verdicts: `verified` (a fitted
  contact the image confirms sizes the object, and the videos agree), `unverified` (no fitted frame touches a known
  surface: `source` depth; or the frames that touch one do not fit the image: the size-only fallback's frame, a rest
  posed wrong), `conflict` (the videos' rests imply sizes more than `max_spread` apart with no majority:
  `no_consensus`). A reviewed solution's poses (`--solution`) were chosen by a review from the object's structure:
  `source` reviewed, its contacts count, and the silhouette's numbers are recorded without overruling it. An unverified size is not wrong, it is not measured: the asset is published as what it is, the
  acceptance, `object/asset.json`, the shared-size export (per video `evidence`: sampled, registration_only or
  unverified; the first limitation) and every handoff carry the verdict, and the audit raises it with what to do.
  Each finite support records whether the bearing vertices, edges or faces project onto its top. A bearing face can
  span a narrow top even when every vertex falls outside. A disjoint footprint excludes the sample from the size
  evidence. An older record with every named bearing component outside needs its edge or face coverage checked.
- Poses: per set, in the camera of its first frame; the size scales the object about that camera (same image).
  Rests touch their support, and the nearest other surface when they could not stand on their own; nothing goes
  through a surface. Contacts place and size the object; only the images shape it.
- Images: the rendered silhouette against the object mask where no person can hide the object; projected
  points may fall on person pixels; every visible object pixel must be covered. All views count, oblique ones
  and those a hand partly covers included. With normal maps, the faces term (weight `faces`) keeps every pose on
  the faces the video shows: at sampled object pixels, a rendered normal more than 35° from the map's (or a pixel
  left uncovered) costs, nearer ones do not. A set whose settled pose still has more than `faces_wrong` (25 %)
  of its object pixels on a wrong face shows other faces than the video and would measure the wrong sections: it
  is named in `misfaced` and left out (an audit finding), and the poses and the size settle again without it.
- Mask edges: a mask whose boundary lies outside the object's colour edge makes every section that much too
  wide on each side (two pixels of 25 are 8 %). `mask_edges.py` measures, on the measured parts' boundary, where
  the outermost clear colour step lies relative to the mask's boundary (the measurement is good to about
  0.15 px). Every mask is corrected when the median over videos is at least `edge_min` (0.3 px); a video far
  from the others is named (`mask_edges.odd`, an audit finding).
- Shape: the sections of the plan's parts in their `directions` (lengths along the axis keep their proportions;
  `sections` in the record says why each other section keeps its generated proportion). Sections under
  `min_px` mask pixels seen side-on are not measured; rod parts get theirs from `rods.py` first, at full
  resolution, with their own gates. The free sections then move together with the poses and the size (a weak
  prior, `shape_sigma`, holds what no image sees), once with every video and again without about a third of them
  each time (`joint`: `resamples` fits of `iterations` steps, `leave_out`; every subset when there are few videos).
  A batch of fewer than min_sources videos (a single video is the common case) leaves out **views** instead: the
  fitted poses grouped by the side of the object they show (the direction it is seen from, in its own frame; poses
  within `distinct_deg`, 15°, are one view, since the same rest seen again by the same camera measures nothing new).
  Three distinct views at least; with fewer, nothing can be left out and the verdict is `insufficient`. Leaving out
  views measures how far a wanted change depends on one view; it is not an independent check, because the views of
  one video share their masks, depth and camera and can share a bias. A change only views support is `unverified`:
  never applied, reported with its value and spread for the review.
  Where the images pin a section loosely a fit drifts along it, so the value is the median of the fits. A section
  changes when the value moves by min_change at least, within the plan's bounds, every fit moves it the same way,
  and the fits spread by no more than `stability` (10 %) of it, half their range; otherwise it stays as generated
  and its verdict says why (`below_min_change`, `outside_bounds`, `not_significant`: a fit keeps it as generated,
  `unstable`: the fits spread more, `insufficient`: too few videos or views to fit without a part of them,
  `unverified`: only views of too few videos agree on it). The spread is the value's uncertainty (`fits` in
  `decisions`; `by` says whether videos or views were left out). A section whose fit asked for a change it could not
  verify keeps its generated size and is reported with the factor (audit finding `proportion-unverified:<section>`),
  not dropped.
- Boards: `decisions.jpg` (each section with every video and without a part of them, the size each video's rests
  imply), `shape.jpg`, and
  `poses_NN.jpg` (generated in magenta, decided in blue, IoU and the share on a wrong face per set, the faces
  panel at the decided shape).

**(judge)** Open every board. In `decisions.jpg` a change is evidence when the fits without a part of the videos
sit close around it; a wide spread says the views do not pin that section. A video named in `size.disagree` is a registration or
set problem to report (or to send back to the scene stage), not a reason to change the object. In the pose boards
the blue outline must sit on the object wherever it is not hidden, and the faces panel must show the video's faces:
a set whose outline is off or whose faces differ (a face turned the wrong way, a lean mirrored) is a pose problem;
pose it again or leave it out of the review, and run again.

## Joint fit with a trajectory (`joint`)

A static view pins little along the object's axis and nothing about a depth no view
sees side-on. A trajectory shows the object from many sides while it moves, so `joint`
fits one accepted object trajectory of one video (the object_refinement delivery
`definition.json`) and the part sizes of its mesh together, on the visible GPU
(a few minutes for 250 frames):

- one rigid world pose per frame (one per reviewed static interval);
- per part of the plan, measured and omitted parts alike, three log factors: its
  section along the two other canonical axes (about the part's own centre line) and
  its length along the plan axis (geometry beyond a part moves rigidly with its end),
  with a weak prior;
- sizes narrower than `min_px` (12) observation pixels at the starting trajectory
  share one factor instead of their own (`held` and `part_pixels` in the record): one
  pixel of mask bias is too large a share of them, and masks of thin parts are often
  a pixel or two too wide;
- a change of all parts together is the video's scale, not a change of the asset
  (the exported mesh keeps the proportions, `trajectory.npz` the video's new scale).

Evidence, the same in every frame:
- the object mask: the rendered silhouette against the mask wherever no person can
  hide the object, projected surface points inside object or person pixels, and every
  mask pixel covered;
- the depth map on the visible object interior (no edge or person-adjacent pixels),
  first put in the units of the fixed environment (its reviewed planes away from the
  object and the person; `depth_units` in the record);
- the reviewed environment relations and scene boxes (as object_refinement scores
  them), and smooth motion.

Depth: by default only the depth profile along the object counts in each frame
(`"depth": "relative"`), weighted by the map's own spread along the object in this
video (`"depth_sigma": "auto"`, at least 3 %). Monocular depth can pull a small object
towards the camera by an amount that changes from frame to frame; `contact_depth` per
frame measures it where the object rests on a reviewed support (depth map / model
depth at the contact pixels, 1 = agree). `"depth": "absolute"` also fits the distance;
use it only when that check agrees over the video. The overall size then comes from
the contacts: without contacts or absolute depth it is not observable.

`"depth_source": "/abs/moge3/prediction"` replaces the observations' depth map by
per-frame MoGe predictions (adapters/moge3.py, one `NNNNNN.npz` per source frame), each
scaled onto the reviewed fixed planes around the object (MoGe estimates every frame on
its own scale; cameras and scene stay). The record keeps the per-frame scales
(`depth_source`). A thin part right in front of a surface can still read too close to
that surface: compare the absolute fit's IoU with the relative one before trusting it.

Poses settle first, then the sizes join. Options (`--options`, see `joint.DEFAULTS`):
`free_shape` / `free_scale`, `fixed` (`"part"` or `"part.x"` held at 1), the weights,
`depth`, `iterations`. The fitted trajectory is seated on its contacts and barriers
(translation only, as object_refinement seats candidates).

Outputs in JOINT_OUT: `joint.json` (inputs and hashes, options, `depth_units`, scale
before/after, per part `factors` (proportions of the asset), `scene_factors` (size in
this video's scene) and extents, per-frame numbers before/after, history),
`mesh_centered.obj` (same topology and canonical frame, proportions only),
`trajectory.npz` (object_motion_source convention, with this video's new scale),
`plan.json` (part ranges after the length changes) and `boards/`:
- `frames.jpg` and `part_<name>.jpg` (interaction parts): source crops, green = mask,
  magenta = before, blue = after;
- `depth_profile.jpg`: model vs depth map along the object, before | after;
- `timeline.jpg`: IoU, depth offset and profile spread, contact depth per frame;
- `shape.jpg`: the object before/after in scene units, with the part factors.

**(judge)** Open every board. A size change is evidence only where the outlines sit
better on the object in the frames that show that part (part boards), not because a
number improved. Thin parts a few pixels wide in the observations, parts hidden in a
hand and depths no frame shows stay uncertain whatever their factor says.

**Poses only or the scale only:** `{"free_shape": false, "free_scale": false}` refits the
poses with the same evidence (the baseline to compare a joint fit with);
`{"free_shape": false}` also fits the video's scale.

**A cluster of videos:** fit the trajectory that shows the object from the most sides,
with contacts that pin its size, jointly. For every other video, run `joint` on its
own accepted trajectory with `--mesh JOINT_OUT/mesh_centered.obj`, the joint
`plan.json` and `{"free_shape": false}` (poses and that video's scale), and the same
command on the current mesh. The new proportions transfer when no video gets worse
(IoU, contacts, boards). Fit a second video jointly as well and carry its shape back
to the first: proportions that both videos agree on, and that improve each other, are
the evidence; a part they disagree on is not measured (one video's mask quirks fit
into its own shape). Compare a joint fit with `{"free_shape": false}` on the same
video too: most of a gain can be the scale alone.

## One physical size in every video (`share`)

When the videos are registered to one shared environment (batch_environment), the object
has one size there. Measure it once for all videos with `shared_object_scale`
(docs/SHARED_OBJECT_SCALE_COLDSTART.txt): frames where the object surely touches known
surfaces (a rest on them, or a held moment with one end on the floor or against a wall), the
asset mesh, the registered cameras. Fit on most videos,
hold some out, audit, render and review. `share` then writes a new asset version with
every video's scale = shared size / that video's registration scale; videos are matched to
the asset's sources by the registration's `video_sha256`. A draft export needs `--draft`
(recorded). Mesh and colours are unchanged; the previous scales are recorded.

Prefer this over per-video scales whenever the environment is shared: videos registered to
one scene agree on one size far more closely than their own depth-based scales do (a
single video's scale can be tens of percent off), and a per-video `rescale` from two
trajectory fits can move a video the wrong way. Images alone do not fix it
either: an object leaning on a wall looks the same leaning towards the camera, and the
size trades off against that lean, so a fit on images alone can lean samples the wrong way
and land a few percent off. Declare what each sample rests on (support and contacts).

`scale-request` writes the request from a published asset: for every video of the
environment file (`shared-environment-inputs/v1` with `source_id`, or a `batch-environment/v1`
manifest matched by video path) the sharpest accepted set, its representative frame and
mask, and its verify-pass pose scaled to keep its pixels at the start size (median over the
fit videos of asset scale x registration scale). `--support` names the scene box the object
rests on (support pixel: middle of the mask's bottom edge); `--contact` a box every sample
also leans on, such as a wall (contact pixel: the mask pixel farthest from the support
pixel). `--add-sets` adds accepted sets you found touching a surface in the timeline (moving
frames too): each rests on `--support` only (add contacts by hand), and where people are next
to the object it is `held` (the person may hold it, so it need not rest) with their pixels as
its `occluder_mask` (the model may lie behind them). A video left without a sample is listed in
`registered_only` (it takes the size through its registration); replace its `why` with the
reason. **(judge)** Look at the frames: what does the object rest on in each video? A thin
object leaning against a wall looks the same leaning towards the camera, and its size
trades off against that lean; only the contact decides it. Check both points on the prepare
source boards and edit the request where a video rests differently. Holdout videos default
to those of the asset_fit holdout sets. `--far-point` also asks the fit to meet the contact
pixel with the model's far end (an image point feature): the image then fixes that end, which
helps where the audit finds a sample off its image. The request names the asset's part colours
(`mesh_colors`), so the renders show them.

## Audit (`audit`)

A published asset is ready for the trajectory stage when its audit is clean, or every
remaining finding is recorded as a limitation with its evidence. The audit answers, with
measurements and the plan's gates rather than a look at boards:

- coverage: interaction parts the plan left out, and stretches of the axis no part covers,
  are measured at the published mesh and the verify-pass poses (rods where thin, on their
  steadiest span; chords where wide). A change the gates would make is a finding, with the
  plan entry to add (`plan_entry`) and the rod boards of the measurement.
- settled: no planned part is unsettled or blocked in the verify pass, and each was measured
  there: a part the videos disagree on, or without enough evidence, keeps its generated size.
- evidence: every direction of an interaction part was seen side-on by some set; a direction
  no set sees keeps its generated size. A scene fit's: sections it did not decide, videos
  whose masks or size disagree, and sets whose poses show other faces than the video's normal
  maps (`faces:<set>`: left out of the fit, or still on wrong faces at its end).
- scale (an asset with a shared size): the shared_object_scale audit of the export's result
  (statics, lean, evidence, stability; see SHARED_OBJECT_SCALE_COLDSTART.txt), run here
  unless `--scale-audit` gives one.
- size (a scene fit): what the one size rests on (`size_basis`, judged again here with the
  outline misfits measured on the published mesh). `size-basis`: no fitted frame touches a
  known surface, the size is the depth map's. Route: a calibration edit whose request names,
  in `rests`, frames where the source shows the object standing on a scene surface (a hand
  may be on it): a segment the survey did not sample gets a contact frame of its own
  (`fixed-shape`); when it never touches a known surface, record the limitation.
  `size-basis-image`: the frames that touch a surface do not fit the image (the size-only
  fallback's frame, a rest posed wrong): fix the pose or the shape, or record the limitation.
  `size-no-consensus`: the videos' rests imply different sizes with no majority: a
  registration or a rest pose is off; never average them.
- proportions (a scene fit): `proportion-unverified:<section>` names a section the fit would
  change, with the factor and its spread, that could not be verified (too few videos, so that
  only views of one or two support it or nothing could be left out at all; fits that spread;
  a change outside the bounds). It keeps its generated size; the review decides with
  decisions.jpg and the pose boards.

`covered` in audit.json says what each check looked at (the size's verdict, each section's
verdict and how it was resampled, the sections not measured and why, the still sets checked,
the outline sets, the held-out sets): a check with nothing to look at returns no finding, and
"clean" must not be read as if it had passed.

Each finding has an `id`, the parts or samples, the numbers and a `route`: the change to
make. Make it (a new plan and calibration, contacts in a new scale request), publish or
share a new version and audit that. A finding the asset cannot fix (a part no video measures;
a video whose registration disagrees with the scene, once the scale audit's multistart and an
endpoint point have not brought its sample onto the image) is
recorded in `--limitations` as `{finding id: reason and evidence}`; the status is then
`clean_with_limitations`, and the report says so. When an agent or a person finds a problem the audit
missed, the way they found it becomes a new check here, not a one-off fix.

## Correcting a video's scale (`rescale`)

A video's scale comes from asset_fit poses (the object's depth at rest). To check it, fit
one accepted trajectory of that video twice with `joint` and fixed sizes, from evidence the
two fits do not share:
- contacts alone: `{"free_shape": false, "weights": {"depth": 0}}`;
- depth alone: `{"free_shape": false, "depth": "absolute", "weights": {"environment": 0}}`,
  on depth scaled onto the scene (`"depth_source"` or scene_depth observations).

**(judge)** Open both fits' boards. Without contacts the depth-only poses can drift in
some frames: only its scale counts. When the two scales agree (within 3 %), write
DECISIONS.json (`asset-fit-rescale/v1`): per video, `factor` = their mean, `evidence` =
both records, and a `note` on what the boards show; `reviewer`, `actually_viewed: true`.
`rescale` checks that the evidence is independent, agrees, starts from this asset's mesh
and scale, and is from that video. It then writes a new asset version with only those
scales changed (mesh, colours and other videos as they were). When the two disagree,
look for the cause (often a part of the wrong size) before changing anything.
Two trajectory fits of one video can share a bias (a part of the wrong size seen from the
same side, a hidden end): their agreement does not prove the scale. With a shared
environment use `share` instead; keep `rescale` for videos without one.

## Openings the mesh lacks (`opening`)

A generated mesh can draw a real opening as paint on a closed surface, or as a dent a few millimetres deep: a box's
hand hole, a crate's handle slot. Fingers that go into it on the video then have nowhere to go on the mesh, and the
contact is wrong whatever the hand solver does. `opening` carves one opening into the **same** mesh: an entrance in
one of the object's flat faces and, when asked, a wider space behind it, so the entrance keeps a lip whose back
fingers hook. The object stays one loosely rigid mesh: no parts that move, no hidden collision body. Everything away
from the cut stays as it was, and so do the canonical frame and the scale.

1. **(judge)** The source decides, not the mesh or a hand that went through it. Look at frames that show the opening
   from more than one side: background or the inside seen through it, a hand going in and out. A dark printed mark is
   not an opening. Write down what the source shows and what it hides (the depth of a box's inside is never seen).
2. `opening-faces ASSET OUT` draws every flat face from outside, with u (right) and v (up). The asset's colours
   come from the videos, so a hole they saw shows as a dark patch; a generated dent shows as a shaded outline.
3. Write REQUEST (`asset-opening-request/v1`; fields in `opening.py`). Sizes are shares of the object, as one judges
   them by eye: the face, the entrance's centre and size on it (shares of the face's extent along u and v), its
   corner rounding, how deep the entrance goes, and the space behind it (wider by shares of the entrance, its depth).
   The entrance depth is the lip's thickness. Copy the face's `u` from faces.json into `"frame": {"u": ...}`, so
   the shares mean what the board showed. Also give `metre` (mesh units per metre of the person, from a video's person
   scale and its object scale) when there is one, and the evidence frames.
   - Without a space behind, the opening is a pocket with a floor. That is right for a recess with a floor.
   - With a space behind, it is a hole into the object's inside. Choose this when fingers hook the edge.
   - Hidden depths are a working value: the simplest that fits what the source shows, not one dug to fit a hand.
4. `opening ASSET REQUEST OUT` writes OUT, a new asset version in the base's layout. It refuses an opening that
   leaves its face's own surface, reaches through the object or repeats one, and it publishes nothing unless every
   check passes:
   - local: faces away from the cut keep their vertices, parts and colours;
   - on_face: the old surface the cut changed lies on the face;
   - closed: one closed piece, with no new tunnel;
   - removed: the cut took material away (deepening a dent counts; a request inside a space already there does not);
   - empty / solid: probes in the entrance and the space are empty, and the lip and the wall beyond are solid;
   - parts: every new part has surface to name;
   - grid: humanfit's body distance grid resolves the entrance and the lip in every video;
   - fingers: with a metre, the entrance is wider than a finger;
   - bearing: a calibration's load-bearing and excluded regions (vertex ids of the mesh before the cut) are mapped
     onto the new mesh by coordinates and written to the new version's `fit/calibration.json` (`vertex_ids`); a cut
     that removes the bearing region is refused.

   The grid is laid out in the person's millimetres, as humanfit lays it (`grid_step_mm` 2.5 a cell, `grid_margin_mm`
   100 round the object, at most 64 million cells), so the same opening is judged alike at every scene scale. The
   check needs the mesh units of one metre of the person: per video, the asset's `person_scale` (scene units per
   metre of the person; the staged pipeline writes each video's into the task) over its `source_scale`, else the
   request's `metre`; with neither the check is not run and the record says so. A lip thinner than two cells blurs
   into the space. Make the entrance deeper, or carve with a finer step: `--settings '{"grid_step_mm": n}'` (in the
   staged pipeline `"settings": {"grid_step_mm": n}` on the opening edit), n at most the smallest
   `grid_step_mm_needed` in the record. The asset then records the step (`asset.json` `body_grid_step_mm`), the
   handoff carries it (`asset.body_grid_step_mm`) and humanfit lays its grid out as fine unless its options say
   otherwise.
   An asset with openings is touched on its own mesh: humanfit refuses a `contact_mesh` proxy, which would fill them.
5. **(judge)** Open `opening/<name>/board.jpg`: the face from outside before and after, and sections through the
   entrance along u and v, grey before and black after. Accept with a filled copy of `review.template.json` when
   both hold:
   - the entrance and the space match what the source shows;
   - nothing is cut elsewhere.
6. The new faces get parts of their own: `<name> wall`, `lip`, `bottom` or `inside`, with P-names in the record. A
   contact line uses them only where the source shows a hand in the opening, for example
   `index/middle/ring.pad.1-2 @ P8; thumb.pad @ F5`. Carving an opening does not make a contact, and it does not decide
   opposition or the spread.

In the staged pipeline, the seeds review (P9) asks for openings when it sees them: it writes the requests and names
them in its reopen of the asset (`edits`). P7 then applies them to the asset it had, keeping its calibration, and the
next seeds review looks at their boards.

A version with an opening invalidates everything that used the old mesh. That means seeds, regions, handoffs, object
trajectories, hand targets, the whole-body fit and renders; all of them run again on the new version.

## A shape as it is: size and poses only (`fixed-shape`), and what it stands on

`python -m obj_retarget.asset_fit fixed-shape FIT SCENE [--request REQUEST]` keeps the asset's shape (a reviewed shape,
or the generated one) and fits only its one size and the poses: no outline gate (the shape is not on trial) and no
size-only fallback; held-out sets are posed from the image alone. Its acceptance (asset-fit-acceptance/v1, bound to
the calibration record, as the publisher reads it) is `accept` when a fitted still set gives the size a basis: it
rests or leans on a support that sizes it from its view (`implied`: the camera is not in the support's plane, where
the size and the distance trade off) and ends on it (its bearing region within `support_gap_sigma` contact sigmas,
nothing deeper in any surface); `uncorrected` (published with depth size and `size_basis.verdict = "unverified"`,
with zero fake floor rests exported) when an explicit calibration request declares every fitted still set
`suspended` or `held` and passes static checks with no size conflict; `unverified` otherwise (not published). The calibration record's `contacts` say per
set: its support, the size it implies, the gap and depth, the bearing region's heights over the support (min,
median, max) and its tilt. Whether the image confirms the pose that contact was measured in is not a gate here (a
reviewed shape is published with its limits): it is the size basis' own verdict (`size`, `size_basis` and
`checks.image` in the acceptance), and the audit raises `size-basis-image` when no basis sample fits the image.

A still object rests on the part made to bear it (a lamp's base, a table's feet, the face a box lies on), not on its
mesh's lowest point: a cord lying beside the base reaches as low, and an image pose that lays the lamp on its side then
stands it on the cord's end. A calibration request (asset-calibration-request/v1, `asset_fit/support_roles.py`) says,
in the asset's canonical mesh coordinates (the asset's `object/mesh_centered.obj`, named with its sha256):

- `bearing`: the load-bearing region (a box, or vertex ids; optional only when `rests` is non-empty and every entry is `suspended` or `held`) and `exclude`: parts that never bear (a cord, a strap end);
- `rests`: per still segment `{video, frames: [a, b], mode, support, lean}`: rest (stands on its bearing region, flush),
  lean (rests and leans on another surface), held (a hand keeps it still), suspended, unknown; `support` the scene
  surface it stands on as the source shows it; `lean` the one a lean leans on (else the nearest surface any part of
  it reaches: its top on a wall, far from its base). An entry (rest or lean) over frames in which the survey found
  no still set adds a **contact frame** there: the sharpest frame of the range with the object whole in the image
  and reliable depth on it. That is how a size without a basis gets one: the review names frames in which the
  source shows the object standing on a scene surface, at rest in a run too short for the survey or with a hand on
  it. A range in which no frame can be posed is refused, with why.

A resting set then starts from its bearing region turned against the scene's up, every turn about it tried in the
image (a lean is tilted: its image pose starts it); its support contact and the size it implies use that region
alone; a lean touches the surface it leans on with whatever part reaches it; penetration counts every point. A
reviewed rest faces its support squarely (flush, weight `flush`): the region's outward normal against the support's,
in sigmas of its rim off the plane, which a flat base, a table's feet and a curved base share (a ball's cap touches
at its lowest point and is not pressed in). Held, suspended and unknown sets have no support contact and give no
static pose to the object stage; a rest's static pose touches its support with its bearing region only, and the
excluded parts touch nothing. A reviewed rest does not lean because a box centre falls outside its base: a box centre
is no centre of mass (a lamp's heavy base holds its head).
Here `unknown` is the request's support **mode**. Motion evidence `physical_status: unknown` does not remove a
survey rest's support or size basis; it keeps an independent pose until stillness across samples is established.

`--solution SOLUTION` takes a reviewed landmark solution (landmark-solution/v1 on this very mesh, its video one of
the sources, its cameras that video's): the still sets whose runs overlap its solved intervals take its poses and its
size as they are; the scene fit measures them (agreement, contacts, boards) and fits nothing; the other sets are left
out. What the review saw is what is published.

In the staged pipeline these are asset edits (a reopen of the asset): `{"kind": "calibration", "request", "why"}`
keeps the shape and calibrates again (with `"solution"` and its `"solution_sha256"`: a supported variant made under
this very request, published as it is); `{"kind": "shape", "record", "review", "why"}` takes a shape_patch apply record
made on exactly the asset's mesh (about its box centre, the extents' product 1) and a shape-only review of exactly its
candidate (shape-patch-review/v2: scope shape_only, decision accept, actually_viewed, viewed_images, size_policy
refit_shared), optionally followed by a calibration. Not with openings or a plan in the same round; a shape edit on an
asset that has openings is refused (make the shape first, request the openings again on it). The shape edit is
checked again where it is used (the candidate and its review as approved). When an earlier stage is redone and the
asset is computed afresh, its shape and calibration edits are not replayed: they become owed (`dropped_edits`) and the
next seeds review says what becomes of each.

## Shape or pose? Structure points (`landmarks`)

A diagnosis, not a correction: when the visible structure does not line up (a table's top fits and its legs' ends
do not), is the asset's proportion wrong, or its pose? `python -m obj_retarget.asset_fit landmarks REQUEST OUT`
compares two explanations of the same marks with the same pose budget:

- **P**: the asset as it is, each pose group's 6D pose fitted to its fit points (from the motion's pose and a few
  perturbed starts);
- **S**: the same, with one or two stretches along mesh axes, one value for the whole clip, searched over a grid
  (the poses refitted at each value); the value is chosen on the fit points only.

Both are judged on **holdout** points, which never pull a pose: a group's pose comes from its fit points alone
(three or more per group). The request (landmark-pose-shape/v1, see `asset_fit/landmarks.py`) names the mesh, a
motion (its poses start the fit; its cameras and scale stay), the source video for the board, the pixel size of the
marks, and for each landmark its point on the mesh (coordinates or a vertex) and its marks: frame, pixel, radius,
split. Mark only material points the source shows (a corner, an edge's end), in frames whose views differ, and keep
a few aside as holdout; a hidden point is left out, an outline that slides with the view is not a point.

Read `diagnostic_result.json` with `landmarks_board.jpg` (white: the mark and its radius, `*` holdout; red: where P
puts it; green: S): the holdout residuals of P and S, the chosen stretch, its profile (`flat` near zero: these points
cannot tell the proportion; get points whose views differ more), its spread when the marks move within their
radius, and how far each pose moved. A stretch that only wins on its fit points, that the jitter moves a lot, or
that a small camera change could undo is not a measurement. Only proportions are compared, at the motion's scale:
a uniform size trades off with depth in one view. The result is never published (`publish: false`): an edit the
review then writes (a part plan, docs/ASSET_FIT.md `correct`) is what changes the asset, through its own checks.

Optional `--settings '{"focal_scales":[0.9,1.0,1.1]}'` checks camera sensitivity; choose the range from the available
camera evidence, not as a universal correction. It reuses the same marks, starts and support, refits poses at each
focal, and keeps each variant's shape fixed at its original-camera solution. It does not repeat shape grids or
jitter searches. `focal_sensitivity.samples` reports fit/holdout residuals and support reports; `focal_*/` contains
source-point overlay boards when a video is supplied. The original camera and reusable solution files stay at
their original intrinsics. No focal is selected or accepted. Extrinsics and scene remain fixed, so a moving-camera
reconstruction may require a separate registration check. A flat or ambiguous profile calls for better evidence,
not a more precise camera claim. Without this setting the existing diagnostic is unchanged.

The exact fit of each variant stays next to it, so the next check is made on that solution and not on a refit:
`solution_pose.json` / `solution_shape.json` (per group: frames, R, t, K, cost; the scale; the stretch as
`affine` x -> A x + b in mesh units, also as `M` about `centre`; the inputs' sha256; which marks were fit or
holdout), `solution_<variant>_motion.npz` (the request's motion with the solved frames' poses replaced, `solved`
marking them: any tool that reads an object motion takes it, e.g. a support or contact check of exactly this pose)
and the mesh it holds (`solution_shape_mesh.obj`: the stretched asset). `mesh_board.jpg` draws the whole mesh at
each solution over the marked frames (red: P, green: S): the legs, ends and faces the marks leave free show there.

**Structure against support.** With `support` (an asset-calibration-request/v1 on this mesh, see "A shape as it is"
below) and `scene` (the scene in the motion's world) two more variants run: **P_s** (`pose_supported`) and **S_s**
(`shape_supported`). Each interval the request says rests stands on its support with its bearing region: the
region's outward normal against the support's top, then a yaw about it and a position in the support's plane, its
lowest bearing point on the plane; one size for the whole clip, which the support makes observable (the plane fixes
the depth it trades with); an interval held, hanging or unknown keeps a free pose at that size. So the marks pose the
object only within what its support allows: an explanation that needs the base tilted or sunk to meet them shows as
holdout residuals, never as a tilt. Every variant reports per group, against the support the request names, the
bearing region's tilt and heights over the support (min, median, max), the deepest point inside any scene surface
(excluded parts included) and the size factor (blue: P_s, yellow: S_s on the boards). A free variant's rest also
says where its support would have to face for it to rest flat (`support_up_camera`, in its first frame's camera):
several rests agreeing on it, and the scene's surface some degrees off, is one explanation, the scene's surface tilted
(a plane prior for the scene's fit, docs/BATCH_ENVIRONMENT_COLDSTART.txt); the rests share one mesh, one bearing region
and one camera, so those wrong together read the same way: tell them apart with one test (another bearing region, a
rectangle on the surface, the feet, the focal) before sending the scene back. Mark the interacting and
bearing structure first (what is pressed, gripped or stood on); a decorative feature of a generated mesh may sit
elsewhere than on the object, so check its correspondence before weighing it like a corner. A supported solution the
review accepts is what a calibration edit publishes (`solution` below).

The supported variants also keep the object out of the scene: no point of its surface (area-weighted samples, not
only its corners: a wall can cross a face between them) may pass into a scene surface (a mat on the table, a wall, a
shelf: finite obstacles as much as the support), and the report checks each box's own points against the object (a
thin mat under its bottom, a wall through it: `inside_object`); the excluded parts' approximate shape is reported
(`penetration_by_surface`) but pulls nothing. The calibration's contacts check the same, and a rest that holds part of
a scene box gives the size no basis. When the marks and the obstacles cannot both hold with the
shape as it is, the generated layout of the part itself is off (a button set too far in on its base, a base too
wide): a `shape` entry may then be a **local edit** of that part, a shape_patch op with `"k"` where the value goes,
e.g. a base scaled in its plane about the pressed point
`{"name": "base", "op": {"op": "scale", "axis": 2, "range": [0, .1], "factors": ["k", "k", 1], "anchor": [.3, .5, 0]}, "range": [.8, 1.1]}`.
Its candidate is normalised as a shape edit wants it (box centred, the extents' product kept; shape_patch op
`normalize`) and written with its shape_patch record (`solution_<variant>_patch_record.json`): a shape edit of that
record and its shape-only review, then a calibration with the same solution (it was solved on that candidate) and
the same calibration request, publish the pair as the review saw it. The request stays drawn on the base mesh: the
asset stage records the shape's source, and its regions are read on the base and bear on the same vertices of the
candidate (same count and order).

## Physical still groups (P1 to scene-fit)

A survey `static` set is a mask-stable **measurement sample**, not proof of a
stationary object. A hand hiding part of an object can split that sample while
the object stays in one pose. Conversely a slow supported push can keep adjacent
masks almost identical. `correct`, `fixed-shape` and `scene-fit` therefore check
physical groups before their joint fit.

Pass each source's accepted P1 decision as `timeline` (frozen by `init`); the
staged pipeline passes it automatically. Contiguous `rest` / supported `contact`
segments on the same surface propose a group, including across person/visibility
changes. `motion: moving` excludes a segment; `motion: static` can propose a
still held segment. Legacy `supported` intervals can propose hypotheses, but do
not establish stillness themselves.

The check tracks visible material points forward and backward, transfers them
with each frame's K, camera and source depth, and compares with nearby static
scene tracks. Long baselines test cumulative motion. Person pixels are excluded.
No current mesh/pose enters this evidence. Insufficient tracks, noisy scene
compensation or a fully occluded gap stays `unknown`; measured motion vetoes a
join. A static prefix can survive motion before the next P1 boundary. Slow
sliding from the beginning vetoes the whole proposed interval. Motion elsewhere
in that proposal does not establish motion inside a survey sample's own run:
without an internal motion observation that sample stays `unknown`, retaining
its previous static pose/support behavior. Only measured motion inside a sample
demotes it into independent frames. Evidenced splits can recover later groups.

    $PY -B -m obj_retarget.asset_fit static-groups FIT GROUP_OUT [--edits EDITS.json]
    $PY -B -m obj_retarget.asset_fit correct FIT SCENE --options '{"static_groups":"/abs/GROUP_OUT/groups.json"}'

`EDITS.json` maps source ids to operations. Each operation needs `why` and
`evidence: [{path, sha256}]`, checked again when the edit runs:

- `{"op":"split", "at":f, ...}` splits before a source frame.
- `{"op":"join", "frames":[a,b], ...}` joins complete adjacent intervals;
  the tool checks the combined hypothesis again.
- `{"op":"review", "frames":[a,b], "verified_static":true, ...}` records
  an agent's actual image inspection of missing-track windows in one interval.
  The same flag on a join can bridge missing measurements. It never overrules
  measured motion. Uncovered windows remain in the report.

Each confirmed group has one world pose. The existing silhouette, visible-normal,
bearing and scene-contact objective sees every fit sample through its own camera.
Per-sample hypotheses and their perturbations compete on the **whole group**;
rotations are never averaged. Frame weights are normalized within a group, with
duplicate-frame multiplicity removed. Holdout frames sharing the group never
refine it or choose a start. Near ties that move material points (including
geometric symmetries) remain `ambiguous`. P7 publishes the best branch with this
status intact; the asset audit raises a P9 finding with the alternative boards
and a landmarks -> supported solution / calibration edit route. Ambiguity alone
does not fail P7 or disable the ordinary correction fallback. Static export gives
an ambiguous group no static pose: only that group is left out, the export names it
(`skipped`, with what resolves it), and the other groups and the other videos export
as usual; a video whose every rest is ambiguous is refused with that reason. Use
material correspondences when silhouettes cannot distinguish faces.

Outputs under the calibration: `static_groups/groups.json` (input hashes,
camera-compensated tracks, coverage, uncovered/vetoed intervals and edits), motion
boards, and `static_pose_audit.json` (fit/holdout residuals for **all available
frames** of each confirmed interval, coverage, support checks, hypotheses and
input/image hashes). Open its first/last/worst source-overlay-mesh boards,
canonical-coordinate alternative boards and independent 3D views. Canonical
colors illustrate identity, not measured video color. A successful command is
not a visual review. Unknown survey rests retain independent per-sample static
poses and support constraints, and are listed as audit findings; they acquire no
cross-sample pose tie or certified physical interval. Moving samples are expanded
to independent frames and produce no static seeds. Verified-group samples carry
their certified interval; object initialization refuses an authored static state
that extends it into a motion-vetoed or unchecked interval. Split those object
states with the existing state tools and the motion evidence.

Limits: sparse tracks can need an agent review; monocular depth/camera errors and
textureless symmetric faces can remain ambiguous. Coverage is at the motion
sampling interval (`step`, four reference frames of 1/30 s, converted to observation
rows at the video's frame rate and the observations' stride; a link between
neighbouring samples always counts, however sparse the observations), not a claim of
observing hidden motion between samples. This is a P7 prototype, not a new continuous
trajectory solver or an automatic recovery of all later rests in a moving span.

### Local outline misfit (a finding for P9)

`asset_fit audit` also renders the published mesh at each posed set's first frame and compares it with the object
mask, people (dilated) and the image border left out (`outline/outline.json`, `outline.py`): how far the mesh sticks
out of the mask and the mask out of the mesh (99th percentile, px) as a share of the mask's diagonal. The contour fit
tolerates a wrong part size by design and a whole-silhouette IoU hides a part off by a few percent, so a generated
layout that is wrong (legs too long, a back joined at the wrong height) passes every whole-silhouette check and
surfaces only later, from structure points. A wrong layout shows in every view: the median share over the sets of
5 % or more (the tolerance one still interval's samples agree within) is the finding `outline-misfit`, with the worst
set's board (the image's outline green, the mesh's red, the mesh out of the mask tinted red, object it misses blue).
The threshold is not tuned per object: wrong generated layouts measure above it, and the same objects below it once
fixed. The review decides what is wrong there: the mask, the pose, or a part's size or place.

### Published static-pose checks (findings for P9)

`asset_fit audit` measures the exact published scales, cameras, poses and complete
mesh, including unknown survey rests. `static_physics/static_physics.json` and its
source/support-profile boards report signed height over the finite support top,
penetration relative to object extent, and how far the exported contact points
lie above the mesh minimum. Vertices plus deterministic area samples check face
interiors; geometry below the top but outside the support footprint is excluded.
Complete-vertex top constraints apply only to designated bearing supports; other
scene boxes and unsupported/moving sets retain their existing hull and surface-sample
collision objective. Legacy shared-size static exports without a named support select
the finite top from gravity and scene geometry, preserving solid-face export when
neither gravity nor a support role is recorded.
This complements solid obstacle distance: a mesh can have passed below a thin slab while
its middle touches the slab and appears to have zero gap.

The review thresholds reuse the static export's one-percent contact band: more
than one band of penetration, or two bands between contact and minimum, raises a
finding. A rest sampled several times is one rest: samples of one video that share a
verified still group, or whose posed meshes coincide within the contact band, give
one finding that names them all (`sets`) and one board. The bearing and excluded
vertex ids are read for the mesh being checked (`vertex_ids`): ids written for
another mesh are refused, with the reason. Without a bearing request, a hull minimum
proves neither the intended bearing region nor contact of each leg/base. A separate absolute holdout finding
uses visible IoU < 2/3: over one third of the visible union is unmatched, regardless
of improvement over initialization. Every static rest is remeasured at acceptance
and publication, including held-out rests and the size-only fallback. Results and
`static_failures` are recorded in the acceptance checks and static export; these
findings do not change decisions or block automatic stages. P9 receives the high
support findings, routes and audit boards, and decides whether to repair them with
the existing tools or document an evidenced limitation. Source/occlusion/structure
inspection is still required.

## Limits (say them in the report when they apply)

- Proportions along the length (where one part ends and the next starts) are
  not measured. They stay as generated. A rod `span` placed where the mesh puts
  a part can therefore straddle a boundary in the video, for example a part
  that is really shorter or longer than in the mesh. The rod boards show
  which material the samples landed on: check them before trusting a short
  part.
- Chords measure only across the axis. A part's height along the axis, and a
  depth that no view sees side-on, stay as generated (say so if the boards
  show them off).
- A rod section axis that no view sees side-on stays at the generated aspect.
- On synthetic shaded rods the rod-width fit reads 2–10 % narrow. A rod change
  close to that size needs the zoomed rod boards to agree.
- Every scale is in its own video's depth units. Only registrations make them
  comparable.
- The module needs sharp views of the object in some of the videos, at rest or
  moving. Without sets there is no trajectory-free evidence: report it and stop.
  Do not fall back to poses from an earlier mesh.
- Original meshes, observations and earlier runs are never modified; every
  run goes into a new folder or `--name`.

### Local settling and support evidence

After the ordinary image fit, `scene-fit` compares nearby lower-hull bearing
planes at fixed shape and shared size (`stability.enabled`, default true;
`stability.candidates`, default four). The angular neighborhood is the existing
`group_search.turn_deg`. Explicit `lean`, `held`, `suspended` and `unknown` requests
are unchanged, as are automatically detected wall contacts. The image-fit state
is retained as the first baseline. Candidate selection reuses the image search's
tie band and the existing holdout IoU, outline and penetration limits; contact
loss may not increase. Every member image of a fitted physical group participates.
Separate holdout-only poses can settle only when `holdout_contact` is enabled.

`contacts.*.stability` and the independent publication/static-export checks report
signed support-polygon margin, the mass proxy used, and the minimum height and
contact status of each connected low piece. Low hull patches are geometric
hypotheses, not semantic recognition of intended feet, wheels or a base. Closed
meshes use uniform volume; other meshes use surface area. Neither measures mass.
Component contact and the support polygon use one band: the static export's contact
band (one percent of the object's extent), the same the audit allows below the top. A
low piece the export calls in contact is not reported as off the ground: a generated
mesh's feet are seldom level to a finer share, and a tighter band reported every still
sample of a sound four-legged rest while pieces a few percent off are still found.
Point and line support can be neutral. An uncertain mass centre never authorizes
a large rotation or overrides a reviewed support mode.

Unresolved support or an image/geometry conflict is a P9 finding, not a new
acceptance gate. `contacts.*.stability_search` preserves the original and candidate
poses, per-view image scores and rejection reasons. `support_stability/` contains
same-camera source/outline comparisons, two independent support profiles and the
contact polygons. Open these and the ordinary source boards before choosing a
bearing-region request or recording an evidenced limitation. A candidate outside
the local neighborhood remains a manual pose-review task; no shape, camera or
scene change is implied by the finding.
