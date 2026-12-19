"""Export and visualize a numerically checked body result; never starts RL."""

import argparse
import json
import time
from pathlib import Path

from .assets import save
from .reference import export
from .render import run as render


def finish(body, reference, video, wait=False):
    while True:
        status_path = body / "status.json"
        try:
            status = json.loads(status_path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            status = {"status": "pending"}
        if status["status"] not in ("pending", "initializing_full_body", "running"):
            break
        if not wait:
            raise ValueError("Body solve is not complete")
        time.sleep(10)
    if not status.get("body_numerical_passed") or not status.get("fixed_targets_passed"):
        raise ValueError("Body or fixed inputs need restoration before export: " + str(status))
    result = export(body / "task.json", body / "gait/candidate.npz", reference)
    render(body / "task.json", reference, video)
    save(
        reference / "completion.json",
        {
            "kinematic_scene_passed": result["kinematic_scene_passed"],
            "visual_review_required": True,
            "video": str(video / "a3_reference_human.mp4"),
            "training_started": False,
        },
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("body", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("video", type=Path)
    p.add_argument("--wait", action="store_true")
    a = p.parse_args()
    finish(a.body, a.reference, a.video, a.wait)
