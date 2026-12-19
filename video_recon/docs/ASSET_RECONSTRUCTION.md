# Hunyuan3D-2mv manipulated-object assets

New manipulated-object assets use this sequence before object trajectory fitting.
The earlier hand-authored rounded box and assembled chair are historical assets,
not replacements for this workflow. Necessary static environment geometry remains
governed by [SCENE.md](SCENE.md).

## 1. Source views, completion and cutouts

**Prioritize clear, complete, minimally occluded source views.** Search the video
for views with a sharp object outline and visible structural details before
choosing modeling references. Prefer an unobstructed view over an evenly spaced
timestamp. Fully occluded frames provide no object-shape evidence; heavily
occluded, blurred or border-clipped frames must not serve as the primary reference
when clearer frames exist. Partial views may supplement visible details, but
their missing geometry remains unknown until explicitly inferred and reviewed.

Distinguish timeline overviews from approved generation inputs. The pipeline's
default six `references/frame_*.png` images are uniformly sampled previews, not
frames selected for clarity or visibility. Likewise,
`scripts/prepare_asset_references.py --frames ...` crops caller-selected frames;
it does not assess their suitability. A preview, nonempty mask or valid RGBA file
does not constitute approval. Only the explicit views that have passed actual
image review after any necessary completion, viewpoint normalization and cutout
preparation may enter the Hunyuan generation request. Record selected and rejected
source frames with reasons. If a direction lacks adequate evidence, use a supported
subset or an explicitly inferred and reviewed completion; do not fill a view slot
with an unreviewed occluded image or an arbitrary direction label.

Inspect original frames across the object's visible rotations and occlusions.
Use `scripts/prepare_asset_references.py` to extract source RGB and observed mask
crops. Keep frame IDs, video hash, crop coordinates and original files. If a mask
only covers a visible fragment, use a larger source crop so the completion has
enough context; never call an occluded fragment the full object silhouette.

The installed `external/hunyuan2mv/hy3dgen/shapegen/preprocessors.py` defines
`MVImageProcessorV2`: `front=0`, `left=1`, `back=2`, `right=3`, with quarter-turn
view ordering. Consult the pinned processor and its example images when assigning
directions, rather than anatomical left/right or arbitrary diagonal frame labels.
The [official example](https://github.com/Tencent-Hunyuan/Hunyuan3D-2/blob/main/examples/shape_gen_multiview.py)
passes explicit front/left/back RGBA views; supported subsets are possible.

Complete occlusions and normalize necessary viewpoints with image editing while
preserving the same object's proportions, topology, parts and distinctive edges.
Keep original, completed and transparent images separately. Mark novel viewpoints
and hidden geometry as inferred. Do not create or erase grasp-related undercuts,
handles or supports merely to simplify reconstruction. A prompt is not proof of
view consistency: inspect the actual result before model inference.

Use `scripts/sam3_asset_cutouts.py` in the isolated SAM3 environment for alpha masks
of the repaired reference images (from the repository root:
`environments/sam3/.venv/bin/python scripts/sam3_asset_cutouts.py --input DIR --output NEW_DIR
--checkpoint ${HMH_DATA_ROOT}/models/sam3/sam3.pt --prompt "short object concept"`). Verify the whole intended object is retained,
background/person fragments are absent, and openings between parts remain open.
If generated alpha is already correct, preserve it and record its origin. The
cutout's alpha must be nonempty with transparent background. Never measure scene
size from these completed/novel images.

Use a short object-concept prompt, such as `orange equipment case` or
`wooden chair`; describe only attributes needed to select the object. Action and
grasp relationships belong in task reasoning, not this prompt. An image-worker
highest-confidence match must still be visually checked, including thin parts
and openings. The original-video worker tracks one instance from its strongest
match through the whole video (or from explicit sam3_anchors), so check on the
review timeline that it follows the intended object, whole, before accepting those masks.

Record a view manifest with exact labels and paths, original frame provenance,
completion prompts/outputs, which geometry is inferred, image checksums and actual
review before the next stage.

## 2. Generate and inspect the raw mesh

Run the existing `obj-retarget-hunyuan2mv` command or
`python -m obj_retarget.frontend.hunyuan` with the runtime and explicit views JSON.
The isolated worker uses `tencent/Hunyuan3D-2mv`, subfolder
`hunyuan3d-dit-v2-mv`, and verifies `MVImageProcessorV2`. Model files remain under
`/data`; worker/environment/code remain under `/root`.

Preserve `mesh_raw.glb`, `mesh_raw.obj`, request, model/input hashes and parameters.
Inspect multiple rendered views, proportions, canonical axes and the actual
surfaces/edges needed for grasping. Orient to explicitly reviewed object axes with
a proper rotation, then center a separate derived mesh. Do not guess generated
axes from file names or use an object's near-symmetry as evidence of direction.

Mesh cleanup/LOD must retain required components and contact geometry. In
particular, blindly retaining the largest connected component can delete valid
chair legs or handles; inspect components before using that operation. Preserve
all raw geometry and record any derived operation. Rendering geometry is not
automatically suitable collision geometry.

## 3. Calibrate proportions and one scale using original SAM3 + DA3

For an optional lightweight single-reference candidate before any trajectory, see
[MoGe depth/outline pre-calibration](ASSET_DEPTH_SCALE.txt). It uses reviewed coarse
mesh/image correspondences, a bounded aspect correction and an independent MoGe
depth gauge. Its report is not a replacement for the multi-frame binding below;
conversion into the downstream scene's scale and actual visual review remain necessary.

Use masks, depth/confidence, camera matrices and frame mapping from the original
video. Select clear, informative frames distributed over orientation/time and
record the source-image review. Exclude border-clipped/occluded object masks and
unreliable depth; a partial visible mask cannot constrain the full bounding box.
Do not substitute human-hand coordinates or completed-image silhouettes. Small
hand overlaps may be declared `slight_contact_occlusion` only when the overall
object contour is visible, with `outer_contour_visible: true` and an actual
source-image rationale; the numerical objective masks person-only overlap. This
does not permit treating a cabinet-obscured fragment as a complete object.

Estimate one positive XYZ correction across these frames, with per-frame pose
estimates only as nuisance variables. Separate the correction into dimensionless
aspect factors with product one and one positive scalar scale. Bake only aspect
factors into a new mesh in the reviewed canonical frame; keep scalar scale
separate. The ratio correction applies to all vertices, with topology preserved.
The original Hunyuan mesh remains immutable. Later pose fitting uses the reviewed
derived mesh and exactly that scalar; it must not silently re-estimate or multiply
the scale twice. `source_to_canonical_rotation` remains a proper rotation.

Record exact original observation/video/mesh hashes, selected/rejected frames,
canonical axes, search bounds, aspect factors, scalar, before/after projections,
depth residuals and weakly constrained directions. DA3 provides a monocular scene
gauge, not independently measured meters. If an axis is weakly observed, state
its uncertainty; do not present inferred precision as a measured length.

Review the resulting mesh and its calibration projections against the selected
original RGB/depth/masks. Then hand off the immutable mesh, calibration and one
scale for full trajectory fitting. Nuisance poses used here do not count as an
accepted complete trajectory. Follow [AGENT_WORKFLOW.md](AGENT_WORKFLOW.md) and
the normal object → frozen object → contact reasoning → hand fitting order.

The existing calibration entrypoint accepts the pipeline's original observation
cache (including its sibling `inputs.json`) and a source-image review:

```bash
.venv/bin/python -m obj_retarget.asset_calibration \
  --mesh ${HMH_DATA_ROOT}/task/asset/mesh_lod.obj \
  --observations ${HMH_DATA_ROOT}/task/cache/observations/KEY/observations.npz \
  --review ${HMH_DATA_ROOT}/task/asset/source_review.json \
  --config /root/task/asset_calibration.yaml \
  --output ${HMH_DATA_ROOT}/task/asset/calibration_v1
```

The review schema is `obj-retarget-asset-calibration-review/v1`, with `reviewer`,
`source_video_sha256` and `frames` entries containing `frame_id`, `visibility`
and `rationale`. At least three actually reviewed frames must pass mask/depth
checks. Configuration accepts a proper `source_to_canonical_rotation`, bounded
`ratio_bounds`/`scalar_bounds`, and initializer/nuisance-pose settings. Default
search uses at most six frames and a finite local search; report weak axes or
boundary solutions. Use source-supported orientation seeds when uniform SO(3)
sampling could confuse upright and upside-down geometry.

Outputs are `calibrated_mesh.obj`, `asset.calibration.json` and
`nuisance_poses.npz`. The mesh contains only canonical rotation, centering and
aspect correction; the JSON binds one separate scalar. The numerical status
`needs_asset_review` requires actual projection/geometry review. Attach the mesh
and JSON to the pending pipeline job as `asset.mesh` and `asset.calibration`;
use an identity profile rotation. The pipeline verifies source hashes and
observation contents and freezes the calibrated scalar for trajectory fitting.
Do not combine this with `object_seed` or `support_ray_gauge` scale routes.
