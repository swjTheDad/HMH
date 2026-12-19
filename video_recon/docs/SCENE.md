# Task environment completion

The environment contains static objects required by the action: the two tables
supporting a carried tray, a shelf receiving a box, or a relevant obstacle. The
manipulated tray/box remains in the existing object trajectory. An assistant
interprets actual video evidence. The Python commands validate and export that
interpretation; they do not perform multimodal inference or claim a visual review.

## Coordinate and review contract

`task-scene/v1` is JSON. Unknown fields are rejected to catch misspelled geometry
or calibration. All positions, local mesh vertices and dimensions remain in the
same **source-world units** as the human/object reconstruction. Quaternion order
is **w, x, y, z** and maps object-local axes to source-world axes.

```json
{
  "schema_version": "task-scene/v1",
  "coordinates": {
    "world_frame": "da3_world",
    "units": "uncalibrated",
    "meters_per_unit": null,
    "scale_status": "unknown",
    "calibration": "No metric length has been measured",
    "up_axis": [0, 0, 1]
  },
  "objects": [],
  "goal_support": null,
  "review": {"status": "needs_scene_review"}
}
```

`up_axis` is an observed/estimated unit vector in the actual source world; the
example's +Z is illustrative, not the DA3 default. Before metric robot export,
provide a positive `meters_per_unit`, a truthful `scale_status` (`assumed` or
`calibrated`), a description in `calibration`, and
`coordinates.metric_from_source`:

```json
{
  "rotation": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
  "translation_m": [0, 0, 0]
}
```

The rotation must be SO(3) and map source `up_axis` to metric +Z. The conversion
is `p_metric = meters_per_unit * rotation @ p_source + translation_m`. Human,
manipulated object, environment and camera world poses all use this same
conversion. Translation is **already in meters**. Object-local mesh vertices
only receive the positive uniform scale. Identity conversion is implicit only
when source `units` is `m`, `meters_per_unit` is 1 and source up is exactly +Z.
Unknown scale or an unresolved axis conversion blocks metric export. A declared
assumption is not a measured metric calibration.

Each object contains:

| Field | Contract |
|---|---|
| `name` | Unique XML-safe identifier, e.g. `destination_table` |
| `role` | `support`, `obstacle` or `support_obstacle`; never the manipulated target |
| `kind` | `table` or `box` |
| `position`, `quaternion_wxyz` | Static object-local to source-world pose |
| `geometry.half_size` | Three positive half-extents; for a table, the tabletop |
| `geometry.top_z` | Tabletop top measured from the table's local floor origin |
| `geometry.leg_half_width`, `geometry.leg_edge_inset` | Table legs; inset is the distance from top edge to leg center |
| `friction` | Three nonnegative MuJoCo sliding/torsional/rolling coefficients; a declared modeling assumption |
| `provenance.evidence` | `{frame_id, observation, visibility}` records; visibility is `observed` or `inferred` |
| `provenance.assumptions` | Text describing occluded dimensions, support or material assumptions |
| `visual_mesh` | Optional `{path, sha256}` for a standalone OBJ/STL in the object's local frame and source units |
| `rgba` | Optional four values in [0,1] |
| `protect_robot_body` | Optional boolean, defaults to downstream protection policy |

Boxes are centered at their local origin. A table has its floor at local z=0;
its top geom center is `top_z - half_size[2]`. Four legs touch the top's underside
and the local floor. The collision geometry uses these same boxes in preview
and downstream simulation. A custom/Hunyuan3D-2mv visual mesh does **not** replace
these explicit, reviewed collision boxes. More complex collision assemblies
require a versioned schema extension rather than silently approximating them.

`goal_support` is an object's name, not the `/top` surface ID. Support surfaces
are computed from the actual geometry and pose; the exported `bundle.json`
contains their source-world centers, normals, half-extents and orientation.
No independent editable top-height field can drift away from the collision top.

`person_support` (optional) names the support the person stands on, or is `null`
when no surface under their feet is in the scene: a person behind a table seen
only from the hips up. It is separate from `goal_support`, where the object rests:
a lamp on a tabletop does not put the person on the tabletop. The body fit stands
the person on this support (planted feet, no feet below it, balance over the feet);
with `null` it has no floor terms and the legs are a completion, not a measurement.
A scene without the field is an older one, whose person stood on the goal support.

Optional `source` fields are `video`, `video_sha256`, `frame_count`, `fps`, and
`trajectory_sha256`. Video and evidence image references are portable relative
paths under the scene directory. A video path requires `video_sha256`; an evidence
`image` requires `image_sha256`. To bind a video stored outside the scene package
without duplicating it during preview, record only `video_sha256`. Every referenced
file is verified and copied on bundle export. Symlinks escaping the scene directory
and parent-directory traversal are rejected. Optional `provenance.authoring_script`
is descriptive provenance for code kept under `/root`, not a bundled asset.

## Plane check: is a surface where the image says it is?

When an object will not stand on a surface the way the source shows it (its base tilted against the table, its feet
off the floor), the surface itself may be off, or the object. `python -m obj_retarget.plane_check REQUEST OUT` tells
them apart from the image alone: mark the four corners of a rectangle lying on the surface (a mat, a sheet of paper,
a floor tile, a book, a rug) in order around it; its two pairs of opposite edges meet at two vanishing points, and
with the video's cameras those give the surface's normal in the scene's world. The request (plane-check/v1, see
`obj_retarget/plane_check.py`) names the cameras (an object motion or cameras file with `camera_to_world`,
`intrinsics`, `frame_ids`), the scene in that world, the video, the marks' pixel size and per feature the surface,
frame, corners and their radius. The result gives the angle between the image's normal and the scene surface's, its
spread when every corner moves within its radius (one rectangle tells degrees, not tenths), and `edges_dot` (near
zero: the marks and the camera agree that the edges are perpendicular); `board.jpg` draws the scene's surface as a
grid over the frame. A surface within the spread is not what tilts the object (look at the object's shape and pose);
a large angle with perpendicular edges says the scene's surface or camera is off, which no change of the object
fixes.

## Static occlusion during object fitting

The object solve of the video stage (`object_refinement`: every solve, polish, repair and
audit of a session) uses the session's fixed scene to decide what of the model should
show. A model pixel is hidden by the scene when its camera ray passes right through a
scene box and leaves it before reaching the model's surface there (by more than 2 % of
the object's length): the part of an object behind a table edge or a cabinet door. Such a
pixel is left out of the rendered silhouette, and out of the outline correspondences,
**only where the mask does not show the object**: where the mask does show it, the pixel
stays in the comparison, exactly as with a person in front of the object.

- An object in front of a box remains visible; a box's image footprint is never masked
  out as a whole.
- The scene's boxes are approximate, so they only ever excuse a model pixel the mask does
  not show; they never count a pixel against a pose. A model wrongly put behind a box is
  still wrong where the mask shows the object in the open: those mask pixels have no
  model pixel to meet them.
- A model *inside* a box is not behind it: a pose sunk into the floor or a table keeps its
  sunk part in the comparison (and fails the physical audit and the support check).
- Each frame's row records `scene_hidden`, the number of model pixels excused this way;
  the source cache is bound to the scene file, the mesh and the code.

The earlier fitting path (`refine.py`, config `environment_occlusion`) renders the scene's
depth once per frame and removes every model pixel behind it, also where the mask shows
the object.

This uses the declared scene as a visibility hypothesis and does not confer scene
acceptance. Inferred furniture dimensions can be wrong. Depth masking does not
prevent 3-D intersections, repair human registration or establish grasp support;
actual spatial review and collision checks remain separate requirements.

## Two-stage workflow

1. **Draft and preview.** Inspect the actual video, camera, depth and trajectory.
   Save a draft under `/data` with `review.status: needs_scene_review`. Supply it
   to the normal pipeline/derived scene preview so human, object and environment
   are rendered together in the matching camera. Do not edit source human,
   object, camera or previous run artifacts to make the environment fit.
2. **Review and accept.** Inspect the matching video/render pairs at support,
   pickup, carry, placement and release. Check the table top against the object
   bottom, world-static geometry, depth ordering and penetrations. Record actual
   reviewed frames, observed support and unresolved assumptions. Numerical
   validation alone cannot perform this review or establish force closure.

A synthetic, explicitly unreviewed two-table example is available at
[`examples/task_scene.json`](../examples/task_scene.json). Its
numbers are illustrative, not measurements from a user's video.

```bash
uv run python -m obj_retarget.scene init \
  --output <WORK_DIR>/example/environment/scene.json --up-axis 0 0 1
uv run python -m obj_retarget.scene validate --scene <WORK_DIR>/example/environment/scene.json
uv run python -m obj_retarget.scene export \
  --scene <WORK_DIR>/example/environment/scene.json \
  --output-dir <WORK_DIR>/example/environment/preview-v1
uv run python -m obj_retarget.scene digest --scene <WORK_DIR>/example/environment/scene.json
```

After actual visual review, write `review.json` with the digest printed above:

```json
{
  "status": "accepted",
  "scene_sha256": "REPLACE_WITH_CURRENT_SCENE_DIGEST",
  "reviewer": "assistant_visual",
  "reviewed_frames": [0, 20, 80, 120],
  "notes": "Describe the actual reviewed support/occlusion evidence and limitations."
}
```

This is a format example, not a review result. Every evidence frame must have
been reviewed. Every accepted object needs frame-specific evidence; an accepted
empty environment needs `empty_reason`. Review binds all scene geometry,
calibration, source metadata and provenance. Changing any of them invalidates it.

```bash
uv run python -m obj_retarget.scene apply-review \
  --scene <WORK_DIR>/example/environment/scene.json \
  --record <WORK_DIR>/example/environment/review.json \
  --output <WORK_DIR>/example/environment/scene-reviewed.json
uv run python -m obj_retarget.scene validate \
  --scene <WORK_DIR>/example/environment/scene-reviewed.json \
  --require-review --require-metric
```

`apply-review` stores a new file beside the original so relative asset paths stay
valid. It verifies the supplied record; it does not supply a reviewer decision.

## Export and Python integration

`export --require-review` rejects unreviewed scenes. Export never overwrites a
previous directory. It atomically publishes:

```text
scene.json                     Original scene content, including bound review
scene.xml                      Static MuJoCo environment in SOURCE units
assets/<name>_collision.obj     Deterministic tabletop/leg or box triangle mesh
<original relative references> Optional visual meshes, video and evidence images
bundle.json                    File SHA-256s, coordinates, derived support surfaces
```

The collision OBJ is useful for interchange and inspection; `scene.xml` retains
the individual box geoms, preserving table clearance instead of using one convex
hull around the whole table. A standalone scene XML contains no animated human or
manipulated object. Metric robot export belongs to the transfer adapter, which
must require accepted review and apply the shared metric transform.

The module uses only the Python standard library:

```python
from obj_retarget.scene import (
    load_scene, scene_sha256, metric_transform, support_surfaces,
    geometry_boxes, mujoco_fragments, body_transforms, export_bundle,
)
scene = load_scene("<WORK_DIR>/example/environment/scene.json")
assets, bodies = mujoco_fragments(scene, base_dir="<WORK_DIR>/example/environment", mocap=True)
# Insert fragments into the established renderer; update mocap bodies each frame:
# body_transforms(scene, world_to_view=inverse(camera_to_world))
```

The module never modifies trajectories or imports/invokes GPU model workers.
