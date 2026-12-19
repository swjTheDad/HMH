# Examples

- `tray.task.json`: Complete example task specification for a bimanual tray transport task with paths parameterized via `${HMH_DATA_ROOT}`. Copy it, set a fresh `output_dir`, and run `prepare` / `review` before re-optimizing so existing runs are never overwritten.
- `wheelbarrow.template.json`: Structural integration template (not a verified run). Replace all `FILL_ME` placeholders with actual XML mass, handle local coordinates, and contact region radii rather than guessing values. For tasks without a terminal table, replace table-placement success thresholds with appropriate resting/support criteria.

Default `body_table_contact` naturally evaluates to `0` when no protected tables are present; `wheel_angular_velocity` defaults to `0` and can be enabled via explicit `reward_changes` with a documented reason and weight. Contact locations are supplied in task JSON with zero task-name branching inside solvers.
