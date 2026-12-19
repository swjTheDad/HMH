"""TensorBoard scalar curves and explicit per-tag summaries."""

from pathlib import Path

from human2robot.data.transforms import save_json


def plot_training(log_dir, output):
    import matplotlib
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    log_dir = Path(log_dir)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if not list(log_dir.glob("events.out.tfevents.*")):
        raise FileNotFoundError("No TensorBoard event files in " + str(log_dir))
    events = EventAccumulator(str(log_dir), size_guidance={"scalars": 0})
    events.Reload()
    tags = events.Tags().get("scalars", [])
    preferred = [
        "Train/mean_reward",
        "Train/mean_episode_length",
        "Metrics/motion/error_object_pos",
        "Metrics/motion/error_object_rot",
        "Metrics/body_table_contact_fraction",
        "Metrics/foot_slip_velocity_mean_mps",
        "Metrics/reference_feet_height_error_mean_m",
        "Metrics/reference_foot_contact_state_accuracy",
        "Loss/value_function",
    ]
    selected = [t for t in preferred if t in tags]
    selected += [t for t in tags if t not in selected and ("Episode_Reward/" in t or "Loss/" in t)][
        : max(0, 9 - len(selected))
    ]
    selected = selected[:9]
    if not selected:
        raise ValueError("No plottable scalar tags in this event file")
    fig, axes = plt.subplots(
        (len(selected) + 2) // 3, 3, figsize=(16, 4 * ((len(selected) + 2) // 3)), squeeze=False
    )
    summary = {}
    for tag in tags:
        values = events.Scalars(tag)
        if values:
            summary[tag] = {
                "samples": len(values),
                "first_step": values[0].step,
                "last_step": values[-1].step,
                "last_value": values[-1].value,
            }
    for ax, tag in zip(axes.flat, selected):
        values = events.Scalars(tag)
        ax.plot([v.step for v in values], [v.value for v in values])
        ax.set_title(tag, fontsize=9)
        ax.set_xlabel("PPO update")
        ax.grid(alpha=0.2)
    for ax in list(axes.flat)[len(selected) :]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(output / "training_curves.png", dpi=130)
    plt.close(fig)
    save_json(output / "scalars.json", summary)
    return {"curves": str(output / "training_curves.png"), "tags": len(tags), "source": str(log_dir)}
