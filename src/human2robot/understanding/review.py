"""One cached, evidence-grounded host-model review per task revision.

This module validates artifacts; it does not pretend to call a model. The host
agent views the evidence and writes the review, or a caller supplies a model
adapter implementing the same JSON contract.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import Field

from human2robot.data.contracts import StrictModel
from human2robot.data.transforms import save_json


class ModelReview(StrictModel):
    schema_version: Literal["human2robot-review/v1"] = "human2robot-review/v1"
    task_name: str
    task_signature: str
    author: str
    evidence_ids: list[str]
    observations: list[str]
    uncertain: list[str] = Field(default_factory=list)
    phases: list[dict]
    contacts: list[dict]
    regions: list[dict] = Field(default_factory=list)
    default_clearance_m: float = Field(default=0.003, ge=0)
    reward_baseline: str = "tray_v1"
    reward_changes: list[dict] = Field(default_factory=list)
    reward_reasoning: str
    optional_constraints: list[dict] = Field(default_factory=list)
    success_reasoning: str


def signature(task):
    data = json.loads(task.model_dump_json())
    for key in ("output_dir", "model_review"):
        data.pop(key, None)
    # Preserve the signature of reviewed uniform-density objects packaged before part priors.
    for key in ("part_mass_fractions", "soft_parts"):
        if not data["object"][key]:
            del data["object"][key]
    # Runtime duration/batching do not alter the understood physical task.
    data["training"] = {k: data["training"][k] for k in ("reward_profile", "reward_changes")}
    from human2robot.data.transforms import sha256

    def file_signatures(value):
        if isinstance(value, dict):
            return {k: file_signatures(v) for k, v in value.items()}
        if isinstance(value, list):
            return [file_signatures(v) for v in value]
        if isinstance(value, str) and value.startswith("/") and Path(value).is_file():
            return {"path": value, "content": sha256(Path(value))}
        return value

    return hashlib.sha256(json.dumps(file_signatures(data), sort_keys=True).encode()).hexdigest()


def validate_review(task, evidence_file=None):
    if task.model_review is None or not task.model_review.is_file():
        raise ValueError("Missing model_review: view evidence and complete understanding_prompt.md once")
    review = ModelReview.model_validate_json(task.model_review.read_text())
    if review.task_name != task.name or review.task_signature != signature(task):
        raise ValueError("Review belongs to a different task revision; regenerate evidence and review")
    evidence_file = evidence_file or task.output_dir / "evidence/evidence.json"
    evidence = {x["id"]: x for x in json.loads(Path(evidence_file).read_text())}
    if not review.evidence_ids or any(
        i not in evidence or not Path(evidence[i]["path"]).is_file() for i in review.evidence_ids
    ):
        raise ValueError("Review must cite existing digital-human evidence")
    if (
        review.reward_baseline != task.training.reward_profile
        or review.reward_changes != task.training.reward_changes
    ):
        raise ValueError("Model-reviewed reward specification differs from task")
    import numpy as np

    n = len(np.load(task.inputs.human_motion)["frames"])
    end = 0
    phase_ids = []
    for phase in review.phases:
        if phase["start"] != end or phase["end"] <= end:
            raise ValueError("Phases must cover the timeline without gaps")
        end = phase["end"]
        phase_ids.append(phase["id"])
    if end != n or len(set(phase_ids)) != len(phase_ids):
        raise ValueError("Invalid review phase timeline")
    for rule in review.contacts:
        if rule["mode"] not in ("allow", "avoid", "require"):
            raise ValueError("Unknown contact rule")
        if not set(rule["phases"]) <= set(phase_ids):
            raise ValueError("Unknown phase in contact rule")
        if rule.get("penetration_tolerance_m", 0) < 0 or rule.get("clearance_m", 0) < 0:
            raise ValueError("Negative contact tolerance")
    return review


def prepare_prompt(task, evidence):
    prompt = """# One-time scene and reward review\n\nView evidence/contact_sheet.jpg and the digital-human evidence frames. Read task.resolved.json and reward_baseline.json. Primary evidence is the human+object+environment scene.\n\nWrite model_review.json conforming to human2robot.understanding.review.ModelReview. Cite evidence IDs, separate observed facts from uncertain facts. Identify phases and allowed/required/forbidden contacts; body support is distinct from grasping. CoACD part indices are not semantic regions. Preserve the baseline rewards and all weights unless a task-specific explicit reward change with a reason is needed. The review's reward_changes must match the task. For optional Omni constraints use the constraint registry and enable use_model_constraints explicitly. Never infer fixed root offsets from a specific tray. Do not claim force closure, stable release, or dynamic success from still images.\n\nThe host model may write this artifact directly. No automatic network call is required. This review is mandatory before RL; it is not needed on every frame.\n"""
    task.output_dir.mkdir(parents=True, exist_ok=True)
    (task.output_dir / "understanding_prompt.md").write_text(prompt)
    save_json(task.output_dir / "review_schema.json", ModelReview.model_json_schema())
    save_json(
        task.output_dir / "review_context.json",
        {"task_name": task.name, "task_signature": signature(task), "evidence": evidence},
    )
    from human2robot.data.contracts import write_task

    write_task(task.output_dir / "task.resolved.json", task)
    import importlib.resources

    baseline = importlib.resources.files("human2robot").joinpath("configs/tray_reward_baseline.json")
    (task.output_dir / "reward_baseline.json").write_text(baseline.read_text())
