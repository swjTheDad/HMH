"""Declarative schema for dual-layer (collision + textured visual) room modeling."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class PlanarPanelSpec:
    """Architectural panel defined on its room-facing skin; thickness grows strictly outward (-room_normal)."""

    name: str
    inward_face_center: tuple[float, float, float]
    room_normal: tuple[float, float, float]
    width: float
    height: float
    thickness: float = 0.04
    up_hint: tuple[float, float, float] = (0.0, 0.0, 1.0)
    tangent_u: tuple[float, float, float] | None = None
    role: str = "both"  # "both" | "collision" | "visual"
    material: str = "matte_plaster"
    supports_object_lean: bool | None = None

    def frame_and_center(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(box_center_world, rot_matrix_3x3, half_size_xyz)` with `+Z = room_normal`."""
        n = np.asarray(self.room_normal, dtype=np.float64)
        n_norm = float(np.linalg.norm(n))
        if n_norm < 1e-8:
            raise ValueError(f"Panel {self.name}: zero room_normal")
        n = n / n_norm

        if self.tangent_u is not None:
            u = np.asarray(self.tangent_u, dtype=np.float64)
            u = u - float(u @ n) * n
            if np.linalg.norm(u) < 1e-8:
                raise ValueError(f"Panel {self.name}: tangent_u parallel to room_normal")
            u = u / float(np.linalg.norm(u))
            v = np.cross(n, u)
            v = v / float(np.linalg.norm(v))
        else:
            up = np.asarray(self.up_hint, dtype=np.float64)
            if abs(float(up @ n)) > 0.96 * float(np.linalg.norm(up)):
                up = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            v = up - float(up @ n) * n
            v = v / float(np.linalg.norm(v))
            u = np.cross(v, n)
            u = u / float(np.linalg.norm(u))

        rot = np.column_stack([u, v, n])
        half = np.array([0.5 * self.width, 0.5 * self.height, 0.5 * self.thickness], dtype=np.float64)
        face_c = np.asarray(self.inward_face_center, dtype=np.float64)
        box_center = face_c - half[2] * n
        return box_center, rot, half


@dataclass(frozen=True)
class OrientedBoxSpec:
    """General 3D oriented box primitive for trim, door frames, baseboards, handles, or table legs."""

    name: str
    center: tuple[float, float, float]
    half_size: tuple[float, float, float]
    quat_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    role: str = "visual"  # "both" | "collision" | "visual"
    material: str = "trim_wood"

    def frame_and_center(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        q = np.asarray(self.quat_wxyz, dtype=np.float64)
        q = q / max(float(np.linalg.norm(q)), 1e-12)
        rot = Rotation.from_quat(q, scalar_first=True).as_matrix()
        return (
            np.asarray(self.center, dtype=np.float64),
            rot,
            np.asarray(self.half_size, dtype=np.float64),
        )


@dataclass(frozen=True)
class CylinderSpec:
    """Smooth 3D cylinder, capsule, ellipsoid, or sphere primitive for handles, rods, knobs, legs, or cords."""

    name: str
    shape: str = "cylinder"  # "cylinder" | "capsule" | "ellipsoid" | "sphere"
    from_point: tuple[float, float, float] | None = None
    to_point: tuple[float, float, float] | None = None
    radius: float = 0.015
    center: tuple[float, float, float] = (0.0, 0.0, 0.0)
    size: tuple[float, ...] = (0.015, 0.25)
    quat_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    role: str = "visual"  # "visual" | "both" | "collision"
    material: str = "satin_nickel"


@dataclass(frozen=True)
class FrustumSpec:
    """Smooth 3D circular/elliptical tapered frustum or hollow container (broom skirt, wastebasket, bowl, shade)."""

    name: str
    bottom_center: tuple[float, float, float]
    top_center: tuple[float, float, float]
    bottom_radius: float
    top_radius: float
    bottom_radius_v: float | None = None
    top_radius_v: float | None = None
    tangent_u: tuple[float, float, float] | None = None
    hollow: bool = False
    wall_thickness: float = 0.008
    segments: int = 32
    role: str = "visual"
    material: str = "matte_plastic"


@dataclass(frozen=True)
class EntitySpec:
    """Static rigid room entity exported as `<name>.xml` in `environment.json`."""

    name: str
    friction: tuple[float, float, float] = (0.8, 0.015, 0.001)
    load_bearing_or_lean: bool = False
    panels: tuple[PlanarPanelSpec, ...] = ()
    boxes: tuple[OrientedBoxSpec, ...] = ()
    cylinders: tuple[CylinderSpec, ...] = ()
    frustums: tuple[FrustumSpec, ...] = ()


@dataclass(frozen=True)
class MaterialSpec:
    """Visual material supporting real video homography extraction or procedural PBR synthesis."""

    name: str
    kind: str = "solid_pbr"
    # Supported `kind`:
    #   "video_homography", "procedural_wood_floor", "procedural_tile_floor",
    #   "procedural_plaster", "procedural_wood_grain", "procedural_cardboard",
    #   "procedural_metal", "procedural_sponge", "solid_pbr"
    rgba: tuple[float, float, float, float] = (0.88, 0.87, 0.85, 1.0)
    secondary_rgb: tuple[float, float, float] = (0.74, 0.72, 0.68)
    specular: float = 0.12
    shininess: float = 0.25
    reflectance: float = 0.0
    texrepeat: tuple[float, float] = (1.0, 1.0)
    texuniform: bool = False
    source_episode: str | None = None
    homography_panel: str | None = None  # "<entity_name>/<panel_name>"
    quad_center: tuple[float, float, float] | None = None
    quad_u_vec: tuple[float, float, float] | None = None
    quad_v_vec: tuple[float, float, float] | None = None


@dataclass(frozen=True)
class LightSpec:
    """Indoor directional or positional light specification."""

    name: str
    pos: tuple[float, float, float] = (0.0, 0.0, 2.6)
    dir: tuple[float, float, float] = (0.1, 0.1, -1.0)
    directional: bool = True
    castshadow: bool = True
    diffuse: tuple[float, float, float] = (0.62, 0.60, 0.57)
    specular: tuple[float, float, float] = (0.20, 0.20, 0.20)
    ambient: tuple[float, float, float] = (0.08, 0.08, 0.09)


@dataclass(frozen=True)
class RoomSpec:
    """Complete task-agnostic room geometry, materials, floor, object appearance, and lighting."""

    room_id: str
    description: str
    floor_material: str = "floor_main"
    object_material: str | None = None
    sky_top_rgb: tuple[float, float, float] = (0.94, 0.95, 0.97)
    sky_bottom_rgb: tuple[float, float, float] = (0.78, 0.81, 0.86)
    headlight_ambient: tuple[float, float, float] = (0.30, 0.30, 0.32)
    headlight_diffuse: tuple[float, float, float] = (0.24, 0.24, 0.25)
    headlight_specular: tuple[float, float, float] = (0.06, 0.06, 0.07)
    lights: tuple[LightSpec, ...] = field(
        default_factory=lambda: (
            LightSpec(
                name="key_ceiling",
                pos=(0.2, 0.3, 2.8),
                dir=(-0.22, -0.25, -0.94),
                directional=True,
                castshadow=True,
                diffuse=(0.62, 0.60, 0.56),
                specular=(0.22, 0.22, 0.20),
                ambient=(0.10, 0.10, 0.11),
            ),
            LightSpec(
                name="fill_room",
                pos=(0.8, 0.8, 2.2),
                dir=(-0.45, -0.35, -0.82),
                directional=True,
                castshadow=False,
                diffuse=(0.28, 0.30, 0.34),
                specular=(0.08, 0.08, 0.10),
                ambient=(0.04, 0.04, 0.05),
            ),
        )
    )
    materials: tuple[MaterialSpec, ...] = ()
    entities: tuple[EntitySpec, ...] = ()


def _tuplify(val: Any, length: int | None = None) -> tuple:
    if val is None:
        return ()
    out = tuple(float(x) for x in val)
    if length is not None and len(out) != length:
        raise ValueError(f"Expected length {length}, got {len(out)}: {val}")
    return out


def load_room_spec(path: str | Path) -> RoomSpec:
    raw = json.loads(Path(path).read_text())
    materials = tuple(
        MaterialSpec(
            name=str(m["name"]),
            kind=str(m.get("kind", "solid_pbr")),
            rgba=_tuplify(m.get("rgba", (0.88, 0.87, 0.85, 1.0)), 4),
            secondary_rgb=_tuplify(m.get("secondary_rgb", (0.74, 0.72, 0.68)), 3),
            specular=float(m.get("specular", 0.12)),
            shininess=float(m.get("shininess", 0.25)),
            reflectance=float(m.get("reflectance", 0.0)),
            texrepeat=_tuplify(m.get("texrepeat", (1.0, 1.0)), 2),
            texuniform=bool(m.get("texuniform", False)),
            source_episode=m.get("source_episode"),
            homography_panel=m.get("homography_panel"),
            quad_center=_tuplify(m["quad_center"], 3) if m.get("quad_center") is not None else None,
            quad_u_vec=_tuplify(m["quad_u_vec"], 3) if m.get("quad_u_vec") is not None else None,
            quad_v_vec=_tuplify(m["quad_v_vec"], 3) if m.get("quad_v_vec") is not None else None,
        )
        for m in raw.get("materials", ())
    )
    lights = tuple(
        LightSpec(
            name=str(lg["name"]),
            pos=_tuplify(lg.get("pos", (0.0, 0.0, 2.6)), 3),
            dir=_tuplify(lg.get("dir", (0.1, 0.1, -1.0)), 3),
            directional=bool(lg.get("directional", True)),
            castshadow=bool(lg.get("castshadow", True)),
            diffuse=_tuplify(lg.get("diffuse", (0.62, 0.60, 0.57)), 3),
            specular=_tuplify(lg.get("specular", (0.20, 0.20, 0.20)), 3),
            ambient=_tuplify(lg.get("ambient", (0.08, 0.08, 0.09)), 3),
        )
        for lg in raw.get("lights", ())
    )
    entities = []
    for ent in raw.get("entities", ()):
        panels = tuple(
            PlanarPanelSpec(
                name=str(p["name"]),
                inward_face_center=_tuplify(p["inward_face_center"], 3),
                room_normal=_tuplify(p["room_normal"], 3),
                width=float(p["width"]),
                height=float(p["height"]),
                thickness=float(p.get("thickness", 0.04)),
                up_hint=_tuplify(p.get("up_hint", (0.0, 0.0, 1.0)), 3),
                tangent_u=_tuplify(p["tangent_u"], 3) if p.get("tangent_u") is not None else None,
                role=str(p.get("role", "both")),
                material=str(p.get("material", "matte_plaster")),
                supports_object_lean=(
                    bool(p["supports_object_lean"]) if p.get("supports_object_lean") is not None else None
                ),
            )
            for p in ent.get("panels", ())
        )
        boxes = tuple(
            OrientedBoxSpec(
                name=str(b["name"]),
                center=_tuplify(b["center"], 3),
                half_size=_tuplify(b["half_size"], 3),
                quat_wxyz=_tuplify(b.get("quat_wxyz", (1.0, 0.0, 0.0, 0.0)), 4),
                role=str(b.get("role", "visual")),
                material=str(b.get("material", "trim_wood")),
            )
            for b in ent.get("boxes", ())
        )
        cylinders = tuple(
            CylinderSpec(
                name=str(c["name"]),
                shape=str(c.get("shape", "cylinder")),
                from_point=_tuplify(c["from_point"], 3) if c.get("from_point") is not None else None,
                to_point=_tuplify(c["to_point"], 3) if c.get("to_point") is not None else None,
                radius=float(c.get("radius", 0.015)),
                center=_tuplify(c.get("center", (0.0, 0.0, 0.0)), 3),
                size=_tuplify(c.get("size", (0.015, 0.25))),
                quat_wxyz=_tuplify(c.get("quat_wxyz", (1.0, 0.0, 0.0, 0.0)), 4),
                role=str(c.get("role", "visual")),
                material=str(c.get("material", "satin_nickel")),
            )
            for c in ent.get("cylinders", ())
        )
        frustums = tuple(
            FrustumSpec(
                name=str(f["name"]),
                bottom_center=_tuplify(f["bottom_center"], 3),
                top_center=_tuplify(f["top_center"], 3),
                bottom_radius=float(f["bottom_radius"]),
                top_radius=float(f["top_radius"]),
                bottom_radius_v=float(f["bottom_radius_v"]) if f.get("bottom_radius_v") is not None else None,
                top_radius_v=float(f["top_radius_v"]) if f.get("top_radius_v") is not None else None,
                tangent_u=_tuplify(f["tangent_u"], 3) if f.get("tangent_u") is not None else None,
                hollow=bool(f.get("hollow", False)),
                wall_thickness=float(f.get("wall_thickness", 0.008)),
                segments=max(8, int(f.get("segments", 32))),
                role=str(f.get("role", "visual")),
                material=str(f.get("material", "matte_plastic")),
            )
            for f in ent.get("frustums", ())
        )
        entities.append(
            EntitySpec(
                name=str(ent["name"]),
                friction=_tuplify(ent.get("friction", (0.8, 0.015, 0.001)), 3),
                load_bearing_or_lean=bool(ent.get("load_bearing_or_lean", False)),
                panels=panels,
                boxes=boxes,
                cylinders=cylinders,
                frustums=frustums,
            )
        )
    kwargs: dict[str, Any] = {
        "room_id": str(raw["room_id"]),
        "description": str(raw.get("description", "")),
        "floor_material": str(raw.get("floor_material", "floor_main")),
        "object_material": raw.get("object_material"),
        "sky_top_rgb": _tuplify(raw.get("sky_top_rgb", (0.94, 0.95, 0.97)), 3),
        "sky_bottom_rgb": _tuplify(raw.get("sky_bottom_rgb", (0.78, 0.81, 0.86)), 3),
        "headlight_ambient": _tuplify(raw.get("headlight_ambient", (0.30, 0.30, 0.32)), 3),
        "headlight_diffuse": _tuplify(raw.get("headlight_diffuse", (0.24, 0.24, 0.25)), 3),
        "headlight_specular": _tuplify(raw.get("headlight_specular", (0.06, 0.06, 0.07)), 3),
        "materials": materials,
        "entities": tuple(entities),
    }
    if lights:
        kwargs["lights"] = lights
    return RoomSpec(**kwargs)


def save_room_spec(spec: RoomSpec, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(asdict(spec), indent=2, ensure_ascii=False) + "\n")
