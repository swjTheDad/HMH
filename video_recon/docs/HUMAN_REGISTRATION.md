# Human scene registration

The original Human3R SMPL-X parameters and camera files remain byte-identical in
`human/raw`. Registration creates a separate camera translation per frame and
one global depth scale in `human/scene_mapping`. It does not optimize body shape,
articulation, root rotation, expression, camera intrinsics, or DA3 camera poses.

The default `human3r_projection_v1` preserves the original behavior: adapt the
human translation to reproduce Human3R projections using DA3 intrinsics, then
estimate one sequence-wide scale from rendered human depth inside reliable SAM3
person pixels. Its small projection residual measures agreement with Human3R's
own predictions, not agreement with independently observed human keypoints.

Human3R's overlay is not always the size of the person in the image: on three
clips with ground truth it was drawn 11-13% too big (its own focal estimate was
31% too long, and its depth only partly made up for it). The depth scale is a
scaling about the camera, which keeps the projection, so that error went straight
into the person's 3-D size: the person came out about 20% too big against the
scene, with the feet 20-30 cm under the floor. So, unless the workflow config
sets `"human_keypoint_size": false`, the human stage reads 2-D body keypoints
(Sapiens COCO-17, `humanfit/keypoints.py`, on the source frames and person masks)
and fits one factor per video, before the depth scale (`obj_retarget/human_keypoints.py`).
Per frame, it finds the 2-D scale that maps the body's projected joints
(shoulders, elbows, wrists, hips, knees, ankles) onto the keypoints. Every frame
then moves along the ray through its body centre by the median of those scales.
On the same clips the true body fitted the keypoints at 0.99-1.01. With the
factor, the person against the floor went from 1.23-1.31 to 1.08-1.17 times true
(the rest is Human3R's longer legs), and the feet came up from 20-30 to 7-18 cm
under the floor. Per-frame factors, even smoothed over 61 frames, made the body's
track worse. `human_registration.json` records the factor, its spread over the
frames, and the keypoint shape residual before and after under `image_size`.

For a fully visible person, an explicit job setting enables registration to the
source person's observed image extent:

```yaml
human:
  registration_mode: person_bbox_translation_v1
```

This mode fits only the derived camera translation to the four bounds of the
SAM3 person mask, then applies the existing global person-depth calibration over
all frames. Missing masks and masks touching the image border are rejected; the
mode never silently falls back. Body pose errors and occluded silhouette details
remain limitations of a bounding-box observation. No manipulated-object pose,
contact target, or ground plane is used to fit this registration.

Create a new run for a different mode and reuse the same source model outputs.
The effective human configuration and model hash are bound into the run manifest
and human-scene cache. Historical manifests without this field are interpreted
from their saved legacy configuration. Verified legacy mappings remain reusable
when their source, observations, body model, and effective configuration match.

`human_registration.json` records the mode, target, per-frame box residuals,
person silhouette IoUs, depth scale ratios, and differences from the original
Human3R projections. Review actual source/mesh overlays and independent ground
consistency before accepting a robot reference. A depth-derived scale does not
constitute measured metric calibration.

For independently observed per-frame depth jitter, a **new** job can instead use
an explicit sequence prior:

```yaml
human:
  registration_mode: person_bbox_temporal_v1
  temporal_acceleration_sigma: 6.0
  temporal_max_nfev: 200
```

This first performs the same person-bounds fit and sequence-wide person-depth
calibration. It then optimizes only derived camera translation, keeping the
initial global scale fixed. The data term remains exactly
`soft_l1((bbox - observed_bbox) / 5)`; a separate quadratic term penalizes
world-space head acceleration divided by `temporal_acceleration_sigma`, in
SMPL-X model units per second squared. A smaller sigma is a stronger temporal
prior, not a measured acceleration limit. Frame IDs and FPS determine actual
sample times. Camera motion is included when computing world acceleration;
the camera poses/intrinsics themselves are never smoothed or optimized.

All body articulation, root rotation, shape, expression and original files remain
fixed. Vertices and joints receive the same translation per frame. No object,
support plane, contact or obstacle enters this optimization. The mode does not
repair body articulation, camera errors, foot sliding or grasp feasibility.

The final mesh is rendered again to report silhouette IoU and person-depth
overlap. `temporal_registration` stores the initial depth calibration, before/after
bounds errors, head speed/acceleration, translation changes, convergence details
and the final diagnostic depth-ratio median. That median does **not** replace the
fixed initial global scale. Failed convergence or invalid/behind-camera geometry
raises an error without falling back. Both existing modes remain unchanged.

Temporal regularity alone is not acceptance. Review original/derived overlays,
floor consistency and all downstream object, grasp and robot contacts in the
new run; never reuse the old run's visual decisions for a changed human mapping.

## Reviewed floor contact

If source footage shows standing/walking on one observed floor but the derived
person floats or sinks, a new job can opt into
`person_bbox_floor_temporal_v1`. It keeps the same fixed scene scale, body
articulation and camera parameters, and adds a foot-floor residual to the
translation-only bounds/temporal objective:

```yaml
human:
  registration_mode: person_bbox_floor_temporal_v1
  temporal_acceleration_sigma: 6.0
  temporal_max_nfev: 200
  floor_contact: ${HMH_DATA_ROOT}/task/human_floor_contact.json
  floor_sigma_model_units: 0.015
  foot_lbs_weight_threshold: 0.5
```

The contact JSON uses `schema_version: obj-retarget-human-floor-contact/v1`,
`status: reviewed`, a real `reviewer`, `source_video: {path, sha256}`,
`floor_report: {path, sha256}`, `frame_count`, `fps`, and explicit `segments`.
Each segment supplies closed source-frame `start`/`end`,
`contact: at_least_one_foot`, actually reviewed `source_frames` and a concrete
`rationale`. Frames outside the declared intervals have no floor residual.
The floor report must describe `ground_plane_source.normal` and `offset` in
the original DA3 world and identify the same source video/depth reconstruction.
Changing that evidence invalidates the registration binding.

The foot subset comes from SMPL-X ankle/foot skinning weights, not per-video
vertex numbers. Its minimum height is evaluated against the independent plane;
only derived translation can change. `floor_sigma_model_units` expresses an
optimization tolerance in SMPL-X model units, not a measured physical accuracy.
This is an at-least-one-foot contact hypothesis: it does not decide left/right
stance phases, lock foot positions, solve sliding or fix articulated pose errors.
Do not apply it automatically to jumps, stairs, invisible support or every new
video. Review source overlays, bounds errors, temporal motion and independent
foot/floor residuals before accepting the new registration.

## Explicit static-scene hypotheses

For a new floor-registration job whose approximately fixed body intersects an
observed static obstacle, optionally add the existing source scene as a
nonpenetration hypothesis. This does not require or invent final scene acceptance:
the reviewer explicitly acknowledges its inferred dimensions and uncertainties.

```yaml
environment_scene: ${HMH_DATA_ROOT}/task/environment/scene.json
human:
  registration_mode: person_bbox_floor_temporal_v1
  floor_contact: ${HMH_DATA_ROOT}/task/human_floor_contact.json
  static_sigma_model_units: 0.01
  fixed_body_max_arm_hand_weight: 0.05
  static_scene_constraint:
    scene:
      path: ${HMH_DATA_ROOT}/task/environment/scene.json
      scene_sha256: <obj_retarget.scene.scene_sha256 of this scene>
    floor_report:
      path: ${HMH_DATA_ROOT}/task/environment/geometry_report.json
      sha256: <exact SHA-256 of the floor report already bound by floor_contact>
    reviewer: assistant_visual
    acknowledge_inferred_geometry: true
    object_names: [table_obstacle]
    rationale: Source evidence supports this static geometry hypothesis; dimensions remain inferred.
```

The scene path must match the actual pipeline `environment_scene`; its source
video, frame count/FPS, DA3 world and up direction must match the floor inputs.
`scene_sha256` follows the existing scene convention and excludes only `review`.
Updating a formal review alone is allowed; changing geometry, source, coordinates
or other scene evidence invalidates the binding. No metric transform is applied:
OBBs remain in the original DA3 source world. The shared human scale converts
their distances to SMPL-X model units exactly once. The floor, scene geometry
and original human files remain fixed during optimization.

The selection uses all SMPL-X vertices whose summed shoulder, elbow, wrist and
finger LBS influence is strictly below `fixed_body_max_arm_hand_weight`.
These vertices are approximately fixed in the later arm/hand stage. Arms are
deliberately excluded; no per-video vertex numbers or contact phases are assumed.
The existing box/table collision geometry is reused, including separate table
legs. Each frame and each OBB contributes one residual:
`min(0, minimum_selected_vertex_box_sdf) / static_sigma_model_units`.
This penalizes penetration only, without positive-clearance rewards or a change
to the original bounds, floor or acceleration weights. Exact signed box distances
and a piecewise analytic sparse Jacobian update only derived translation. At
face/vertex ties the derivative uses a deterministic one-sided choice.

`temporal_registration.static_scene` records the binding, selected vertices,
before/after per-frame OBB distances, worst penetration and camera-depth changes.
The existing floor, independent person-box, rendered IoU/depth and world-motion
diagnostics remain available. Translation may move significantly along camera
depth to balance these terms; do not describe every correction as a vertical
foot adjustment. Vertex-to-OBB checks do not certify full mesh nonintersection,
movable-arm clearance or physical support, and uncertain obstacle dimensions can
conflict with source silhouettes. Review that compromise before freezing the
human. Omitting `static_scene_constraint` leaves every prior mode, including the
floor-only objective, unchanged. Actual reruns require a new stage dispatch.
