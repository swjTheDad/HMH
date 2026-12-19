"""ObjWM presets and explicit CLI overrides shared by training and evaluation."""

import argparse
import json
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

from supermimic.tasks.a3.assets import NUM_HAND_CONTACT_SLOTS, PD_MODES
from supermimic.tasks.a3.joint_groups import NAMED_CONTROL_PROFILES
from supermimic.utils.tracking_reward import SMOOTH_MODES, TRACKING_MODES


@dataclass(frozen=True)
class RewardProfile:
  tracking_mode: str = "dense"
  smooth_mode: str = "none"
  contact_consistency_weight: float = 0.5
  grasp_rel_weight: float = 0.0
  grasp_rel_std: float = 0.06


@dataclass(frozen=True)
class ScheduleProfile:
  replay_ratio: int = 16
  max_iterations: int = 50001
  lr_schedule: str = "constant"
  lr_hold_frac: float = 0.30
  lr_min_ratio: float = 0.20
  mask_clip_end: bool = False
  tail_sample_share: float = 0.0


@dataclass(frozen=True)
class TrainingRecipe:
  name: str
  pd_mode: str
  control_profile_name: str
  action_lpf_alpha: float
  reward: RewardProfile
  schedule: ScheduleProfile

  def flat_args(self) -> dict:
    return {
      "pd_mode": self.pd_mode,
      "action_lpf_profile": self.control_profile_name,
      "action_lpf_alpha": self.action_lpf_alpha,
      **asdict(self.reward),
      **asdict(self.schedule),
    }


RECIPES = {
  recipe.name: recipe
  for recipe in (
    TrainingRecipe("v1_legacy", "default", "none", 1.0, RewardProfile(), ScheduleProfile()),
    TrainingRecipe(
      "universal_v1",
      "damped_tau04",
      "uniform_body",
      0.60,
      RewardProfile(smooth_mode="leg_rate_stab"),
      ScheduleProfile(),
    ),
    TrainingRecipe(
      "universal_v2",
      "body_finger_v2",
      "body_finger_v2",
      1.0,
      RewardProfile(smooth_mode="leg_rate_stab", contact_consistency_weight=1.0, grasp_rel_weight=1.5),
      ScheduleProfile(
        replay_ratio=16,
        max_iterations=35001,
        lr_schedule="policy_hold_cosine",
        lr_hold_frac=0.70,
        lr_min_ratio=0.40,
        mask_clip_end=True,
        tail_sample_share=0.06,
      ),
    ),
    TrainingRecipe(
      "universal_v3",
      "body_finger_v2",
      "body_finger_v2",
      1.0,
      RewardProfile(smooth_mode="leg_rate_stab_flat", contact_consistency_weight=1.0, grasp_rel_weight=1.5),
      ScheduleProfile(
        replay_ratio=16,
        max_iterations=50001,
        lr_schedule="policy_hold_cosine",
        lr_hold_frac=0.70,
        lr_min_ratio=0.40,
        mask_clip_end=True,
        tail_sample_share=0.06,
      ),
    ),
    TrainingRecipe(
      "universal_v3_strict",
      "body_finger_v2",
      "body_finger_v2",
      1.0,
      RewardProfile(smooth_mode="leg_rate_stab_strict", contact_consistency_weight=1.0, grasp_rel_weight=1.5),
      ScheduleProfile(
        replay_ratio=16,
        max_iterations=50001,
        lr_schedule="policy_hold_cosine",
        lr_hold_frac=0.70,
        lr_min_ratio=0.40,
        mask_clip_end=True,
        tail_sample_share=0.06,
      ),
    ),
  )
}


def add_recipe_flags(parser: argparse.ArgumentParser) -> None:
  parser.add_argument("--recipe", choices=tuple(RECIPES))
  group = parser.add_argument_group("recipe overrides")
  for key, choices in (
    ("pd-mode", PD_MODES),
    ("tracking-mode", TRACKING_MODES),
    ("smooth-mode", SMOOTH_MODES),
    ("lr-schedule", ("constant", "hold_cosine", "policy_hold_cosine")),
  ):
    group.add_argument(f"--{key}", choices=choices, default=argparse.SUPPRESS)
  group.add_argument(
    "--action-lpf-profile",
    "--control-profile",
    choices=("none", "uniform_body", *NAMED_CONTROL_PROFILES),
    default=argparse.SUPPRESS,
  )
  for key in (
    "action-lpf-alpha",
    "contact-consistency-weight",
    "grasp-rel-weight",
    "grasp-rel-std",
    "lr-hold-frac",
    "lr-min-ratio",
    "tail-sample-share",
  ):
    group.add_argument(f"--{key}", type=float, default=argparse.SUPPRESS)
  for key in ("replay-ratio", "max-iterations"):
    group.add_argument(f"--{key}", type=int, default=argparse.SUPPRESS)
  group.add_argument(
    "--mask-clip-end", action=argparse.BooleanOptionalAction, default=argparse.SUPPRESS
  )


def _resolve(base: TrainingRecipe, overrides: dict) -> TrainingRecipe:
  values = base.flat_args() | overrides
  if "action_lpf_alpha" in overrides and "action_lpf_profile" not in overrides:
    values["action_lpf_profile"] = "uniform_body" if values["action_lpf_alpha"] < 1 else "none"
  if not 0 < values["action_lpf_alpha"] <= 1:
    raise ValueError("action_lpf_alpha must be in (0, 1]")
  if not values["grasp_rel_std"] > 0:
    raise ValueError("grasp_rel_std must be positive")
  if not 0 <= values["tail_sample_share"] <= 0.44:
    raise ValueError("tail_sample_share must be in [0, 0.44]")
  return TrainingRecipe(
    base.name,
    values["pd_mode"],
    values["action_lpf_profile"],
    values["action_lpf_alpha"],
    RewardProfile(**{f.name: values[f.name] for f in fields(RewardProfile)}),
    ScheduleProfile(**{f.name: values[f.name] for f in fields(ScheduleProfile)}),
  )


def resolve_train_args(args: argparse.Namespace) -> tuple[argparse.Namespace, TrainingRecipe]:
  name = getattr(args, "recipe", None)
  base = RECIPES[name or "v1_legacy"]
  if name is None:
    base = replace(base, schedule=replace(base.schedule, max_iterations=1000000))
  recipe = _resolve(base, vars(args))
  resolved = argparse.Namespace(**(vars(args) | recipe.flat_args()))
  resolved.object_contacts = getattr(args, "object_contacts", NUM_HAND_CONTACT_SLOTS)
  checkpoint = getattr(args, "init_from", None)
  if checkpoint is not None:
    source_run = Path(checkpoint).parent.parent
    if (source_run / "train_config.json").is_file():
      resolved.object_contacts = load_eval_args(source_run).object_contacts
  return resolved, recipe


def load_eval_args(run_dir: Path, overrides: argparse.Namespace | None = None) -> argparse.Namespace:
  config = json.loads((run_dir / "train_config.json").read_text())
  args = config["args"].copy()
  runner = config.get("runner", {})
  args.setdefault("object_contacts", runner.get("object_contacts", NUM_HAND_CONTACT_SLOTS))
  if "representation" in runner:
    args.setdefault("representation", runner["representation"])
  args.setdefault("scene_pose", "on" if runner.get("representation") == "gencoord_object_scene" else "off")
  if "max_iterations" in runner:
    args.setdefault("max_iterations", runner["max_iterations"])
  if "recipe" in config:
    data = config["recipe"]
    base = TrainingRecipe(
      data["name"], data["pd_mode"], data["control_profile_name"], data["action_lpf_alpha"],
      RewardProfile(**data["reward"]), ScheduleProfile(**data["schedule"]),
    )
  else:
    base = _resolve(RECIPES["v1_legacy"], args)
  if overrides is not None:
    if overrides.recipe is not None:
      base = RECIPES[overrides.recipe]
    base = _resolve(base, vars(overrides))
  for key in ("dynamics_hidden", "actor_hidden"):
    if key in args:
      value = args[key]
      args[key] = [int(x) for x in (json.loads(value) if isinstance(value, str) else value)]
  return argparse.Namespace(**(args | base.flat_args() | {"recipe": base.name}))


def env_kwargs(args: argparse.Namespace) -> dict:
  """Parameters used by the simulator for both collection and evaluation."""
  settings = {f.name: getattr(args, f.name) for f in fields(RewardProfile)}
  settings["pd_mode"] = args.pd_mode
  if args.object_contacts == 24:
    settings["archived_room_pose"] = True
  return settings
