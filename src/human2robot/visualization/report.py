"""Self-contained local HTML index; paths remain relative within the run."""

from html import escape
from pathlib import Path


def build_report(task, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    blocks = [
        f"<h1>{escape(task.name)}</h1><p>{escape(task.intent)}</p>",
        "<p>Human → X-Hand → Omni → temporal gait → physical hand repair → MJLab PPO. Kimodo is not used. Kinematic replay is distinct from policy simulation.</p>",
    ]
    for name in ("acceptance.json", "baseline_parity.json", "artifact_inventory.json"):
        path = output / name
        if path.is_file():
            blocks.append(
                f"<details><summary>{name}</summary><pre>{escape(path.read_text())}</pre></details>"
            )
    for folder in (
        "evidence",
        "hands",
        "omni",
        "gait",
        "reference",
        "validation",
        "evaluation",
        "train",
        "train_smoke_ddp",
        "train_new_reference_smoke",
    ):
        root = output / folder
        if not root.exists():
            continue
        blocks.append(f"<h2>{escape(folder)}</h2>")
        for file in sorted(root.rglob("*")):
            if not file.is_file():
                continue
            rel = escape(file.relative_to(output).as_posix())
            if file.suffix == ".mp4":
                blocks.append(f'<p>{rel}</p><video controls preload="metadata" src="{rel}"></video>')
            elif file.suffix in (".png", ".jpg") and (
                "contact_sheet" in file.name or "gait_" in file.name or "curves" in file.name
            ):
                blocks.append(f'<img src="{rel}" alt="{rel}">')
            elif file.suffix == ".json" and file.name in (
                "metrics.json",
                "validation.json",
                "physical_validation.json",
                "summary.json",
                "gait_comparison.json",
                "lineage.json",
            ):
                blocks.append(
                    f"<details><summary>{rel}</summary><pre>{escape(file.read_text())}</pre></details>"
                )
    html = (
        '<!doctype html><meta charset="utf-8"><title>Human2Robot report</title><style>body{max-width:1100px;margin:auto;padding:24px;font:16px system-ui;background:#111827;color:#e5e7eb}video,img{width:100%;max-width:960px}pre{white-space:pre-wrap}details{margin:16px 0}</style>'
        + "".join(blocks)
    )
    target = output / "index.html"
    target.write_text(html)
    return str(target)
