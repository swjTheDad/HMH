# shape_patch: measured part-wise fixes for generated object meshes

A generated mesh (Hunyuan3D etc.) calibrated by one scale, or one XYZ aspect,
can still have wrong part proportions, and geometry the generation views never
showed is the model's guess. Deciding which parts are wrong is the reviewer's
job, from the source videos. This module measures each part in the source videos
at accepted object poses, edits only the parts the evidence supports, checks the
result against the object masks, and publishes a new asset version. Topology, vertex order and the
canonical frame never change (no re-centring), so:
- accepted poses still initialise the new trajectory fit;
- vertex-index support groups and face colours stay valid.

Original meshes, caches and sessions are never modified. No physical
measurement is used: every number comes from the videos.

    PY=python      # from the repo root
    $PY -B -m obj_retarget.shape_patch profile MESH OUT [--axis 2]
    $PY -B -m obj_retarget.shape_patch run     PLAN.json OUT
    $PY -B -m obj_retarget.shape_patch publish REVIEW.json ASSET_DIR
    $PY -B -m obj_retarget.shape_patch rebase  DEFINITION.json NEW_MESH OUT [--seed accepted|original]

## Workflow (any rigid object)

1. **profile**: `profile.jpg` shows the front and side silhouettes with a 0-1
   ruler along `axis`, and `profile.json` lists section extents per 1 %.
   - Rods (pole, handle, leg) are long runs of constant small extent.
   - Heads, blades and boxes are jumps.
   - Pick part ranges from the ruler.
2. **plan.json** (`shape-patch-plan/v1`) lists the canonical mesh, the sources
   (object delivery `definition.json` files or video_task sessions with a
   recorded object stage, all on that mesh), `axis`, the parts and the gates:

       {"mesh": "/abs/mesh_centered.obj", "sources": ["/abs/.../definition.json", ...], "axis": 2,
        "parts": [
          {"name": "handle", "range": [A, B], "measure": "rod", "span": [A2, B2], "round": true},
          {"name": "blade", "range": [C, D], "measure": "chords", "directions": [0, 1],
           "anchor": [.5, .5, 0], "unmeasured": "keep"}],
        "gates": {"min_samples": 40, "min_sources": 3, "max_spread": .1, "min_change": .03, "bounds": [.7, 1.3]}}

   - `rod` parts:
     - Colour profiles across the projected rod in slow, person-free frames
       at full resolution are fit as background / lit half / shaded half /
       background.
     - This gives diameter / length, compared with the mesh's own section in
       the same viewing direction.
     - The result becomes a `radial` edit; `round` makes the section circular.
     - `span` is the clean middle of the rod used for measuring.
   - `chords` parts:
     - The object-mask chord through the part centre along each listed
       canonical direction, divided by the same chord of the mesh silhouette.
     - The result becomes a per-axis `scale` about `anchor` (fractions of the
       part's own box; `[.5, .5, 0]` keeps a floor contact).
     - `unmeasured: "uniform"` applies the mean measured factor to the other
       directions; `"keep"` leaves them.
   - Chords skip frames where the direction is foreshortened (less than 0.75
     of it across the viewing ray) or the chord is under 16 px. Use chords only
     for parts tens of pixels wide in the 640x360 observations; measure thin
     parts as rods or leave them alone.
   - Gates, per part:
     - Value: the median of the per-source medians, over at least `min_sources`
       sources with `min_samples` each.
     - Outliers: sources further than `max_spread` from that value are named
       as outliers.
     - More than a third of outliers leaves the part unchanged.
     - The change must be at least `min_change` (rods: or the section must be
       made round) and within `bounds`.
3. **run**: measures every part in every source, applies the edits that pass
   the gates, and checks object-mask IoU of the original vs patched mesh at
   every accepted pose of every source. It writes:
   - `patch_record.json`: values, per-source numbers, edit or keep with its
     reason, IoU;
   - `rod_*.jpg`: zoomed source pixels with the measured edges (green) vs the
     mesh edges (magenta);
   - `part_*.jpg`: the object mask (green), original mesh (magenta) and
     patched mesh (blue), per source;
   - `review.template.json`.
4. **Review**: open every board (and `patch_record.json`). Fill a copy of the
   template with `actually_viewed`, `reviewer`, `viewed_images` (every board),
   per-part notes and `decision`. Tools never fill visual answers. To drop or
   change a part, write a new plan and run into a new folder.
5. **publish**: writes the new immutable asset version, `ASSET_DIR/object/`
   (`mesh_centered.obj`, `asset.json` with `derived_from`, `asset.npz`) and
   `ASSET_DIR/patch/` (plan, boards, record, review).
6. **rebase**: for each accepted trajectory, writes object_refinement init
   inputs for the new mesh:
   - `handoff.json`, `environment_priors.json` and `materials.json` copies
     with every path/sha256 of the old mesh pointed at the new one;
   - `init.json`, with `workflow` `guided_v2` and the seed (the accepted
     trajectory by default, `--seed original` for the original tracker seed);
   - `rebase.json` (what was rewritten).

   Then run the normal object stage on it (docs/OBJECT_REFINEMENT_COLDSTART.txt):
   `init`, solve, compare/select, review, export, timeline-review.

## Lower-level commands

    measure OUT SOURCE... [--axis 2 --span .35 .85]       rod only, rod.json + rod_samples.jpg
    chords  OUT SOURCE... --span LO HI --direction D      chord ratios only
    apply   MESH PATCH.json OUT                           ops list {"ops": [...]} -> mesh + record
    check   SOURCE PATCHED_MESH OUT                       IoU original vs patched + outlines.jpg

Edit ops (`deform.py`): `radial` (rod about its fitted axis), `scale` (part,
uniform or per axis, about an anchor) and `stretch` (part length along `axis`;
geometry beyond it moves rigidly). All fade over `blend` and keep vertex order.

## Accuracy and limits

- The rod fit reads 2-10 % narrow on synthetic shaded, blurred, 4:2:0-compressed
  rods of 3-6 px (`tests/workflow/test_shape_patch.py`).
- A 4-5 px rod is easy to mis-measure, so look at `rod_*.jpg` before trusting a
  number.
- Everything is measured at the accepted poses. A source whose trajectory depth
  or scale is off shows up as an outlier.
- Parts that are never seen clearly (too thin, occluded, outside the frame)
  are left unchanged; say so in the review.
- The hands follow the object: after a new asset version, re-run the object stage and
  then humanfit (docs/HUMANFIT.md).
