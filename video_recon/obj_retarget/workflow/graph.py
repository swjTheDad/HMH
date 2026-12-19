"""Main preparation stages per video. Dependencies are preparation barriers, never motion approvals."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Stage:
    name: str
    dependencies: tuple = ()
    main_action: bool = False
    gpu: bool = False


STAGES = (
    Stage("frames"),
    Stage("source_overview", ("frames",), main_action=True),
    Stage("sam3", ("source_overview",), gpu=True),
    Stage("da3", ("frames",), gpu=True),
    Stage("human3r", ("frames",), gpu=True),
    Stage("moge3", ("frames",), gpu=True),
    Stage("mask_gallery", ("sam3", "frames", "source_overview")),
    Stage("mask_review", ("mask_gallery",), main_action=True),
    Stage("asset", ("source_overview",), main_action=True),
    Stage("observations", ("mask_review", "da3", "moge3", "frames")),
    Stage("environment", ("observations",)),
    Stage("human", ("observations", "human3r"), gpu=True),
    Stage("fp_sam", ("observations", "asset"), gpu=True),
    Stage("handoff", ("fp_sam", "human", "human3r", "sam3", "da3", "moge3",
                      "source_overview", "frames", "asset", "observations", "environment")),
)
BY_NAME = {stage.name: stage for stage in STAGES}

INDEPENDENT = 'independent_video_v2'


def stages(config=None):
    return STAGES


def by_name(config=None):
    return BY_NAME


def descendants(name, config=None):
    found = {name}
    while True:
        extra = {s.name for s in STAGES if set(s.dependencies) & found} - found
        if not extra:
            return found
        found |= extra


def ready(records, config=None):
    complete = {k for k, v in records.items() if v.get("status") == "complete"}
    return [s for s in STAGES if s.name not in complete and
            records.get(s.name, {}).get("status") not in ("running", "failed") and
            set(s.dependencies) <= complete]
