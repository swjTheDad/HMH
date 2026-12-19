"""Universal Scene & Aesthetics Agent toolkit for physics-accurate textured MuJoCo rooms."""

from __future__ import annotations

from typing import Any

from .compiler import compile_room_package, dress_scene_spec
from .object_texturing import compile_room_object_texture, unwrap_uvless_obj_bytes
from .schema import (
    CylinderSpec,
    EntitySpec,
    FrustumSpec,
    LightSpec,
    MaterialSpec,
    OrientedBoxSpec,
    PlanarPanelSpec,
    RoomSpec,
    load_room_spec,
    save_room_spec,
)

__all__ = [
    "CylinderSpec",
    "EntitySpec",
    "FrustumSpec",
    "LightSpec",
    "MaterialSpec",
    "OrientedBoxSpec",
    "PlanarPanelSpec",
    "RoomSpec",
    "apply_room_package_to_episodes",
    "audit_episode_clearance",
    "audit_room_package",
    "build_updated_a3_scene_and_policy",
    "compile_room_object_texture",
    "compile_room_package",
    "dress_scene_spec",
    "extract_scene_context",
    "load_room_spec",
    "save_room_spec",
    "unwrap_uvless_obj_bytes",
]


def __getattr__(name: str) -> Any:
    if name in ("apply_room_package_to_episodes", "build_updated_a3_scene_and_policy"):
        from . import apply_room

        return getattr(apply_room, name)
    if name in ("audit_room_package", "audit_episode_clearance"):
        from . import auditor

        return getattr(auditor, name)
    if name == "extract_scene_context":
        from .context_extractor import extract_scene_context

        return extract_scene_context
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
