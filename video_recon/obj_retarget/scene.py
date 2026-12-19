"""Portable, evidence-bound static task environments; no inference or rendering imports.

All geometry remains in the source reconstruction's units and world frame.
Metric conversion is explicit and shared with human/object trajectories downstream.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path, PurePosixPath

SCHEMA = "task-scene/v1"
_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_\-]{0,79}$")


def _keys(value, required, optional=(), label="value"):
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    missing = set(required) - value.keys()
    extra = value.keys() - set(required) - set(optional)
    if missing or extra:
        raise ValueError(f"{label}: missing {sorted(missing)}, unknown {sorted(extra)}")


def _number(value, label, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    if positive and value <= 0:
        raise ValueError(f"{label} must be positive")
    return float(value)


def _vector(value, n, label, positive=False):
    if not isinstance(value, (list, tuple)) or len(value) != n:
        raise ValueError(f"{label} must have {n} values")
    return [_number(x, label, positive) for x in value]


def _text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be nonempty text")


def _relative(value):
    _text(value, "asset path")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or "\\" in value or ":" in value:
        raise ValueError("Asset paths must be portable relative POSIX paths without '..'")
    return path


def sha256_file(path):
    from .input_checks import checked_digest
    return checked_digest(path)



def _asset_path(base_dir, relative):
    path = Path(base_dir) / str(_relative(relative))
    if not path.resolve().is_relative_to(Path(base_dir).resolve()):
        raise ValueError("Asset symlink escapes scene directory")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def scene_sha256(scene):
    """Bind the complete scene and evidence, excluding its separately supplied review."""
    payload = {key: value for key, value in scene.items() if key != "review"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _matvec(matrix, vector):
    return [sum(a * b for a, b in zip(row, vector)) for row in matrix]


def _matmul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def _rotation(matrix, label):
    if not isinstance(matrix, (list, tuple)) or len(matrix) != 3:
        raise ValueError(f"{label} must be a 3x3 rotation")
    rows = [_vector(row, 3, label) for row in matrix]
    for i in range(3):
        for j in range(3):
            if abs(sum(rows[i][k] * rows[j][k] for k in range(3)) - (i == j)) > 1e-6:
                raise ValueError(f"{label} is not orthogonal")
    det = sum(rows[0][i] * (rows[1][(i+1)%3] * rows[2][(i+2)%3] -
                           rows[1][(i+2)%3] * rows[2][(i+1)%3]) for i in range(3))
    if abs(det - 1) > 1e-6:
        raise ValueError(f"{label} must have determinant +1")
    return rows


def quaternion_matrix(quaternion):
    w, x, y, z = quaternion
    return [[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
            [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
            [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]


def matrix_quaternion(matrix):
    """Convert an SO(3) rotation to a deterministic scalar-first quaternion."""
    m = matrix
    trace = sum(m[i][i] for i in range(3))
    if trace > 0:
        s = math.sqrt(trace + 1) * 2
        q = [s/4, (m[2][1]-m[1][2])/s, (m[0][2]-m[2][0])/s, (m[1][0]-m[0][1])/s]
    else:
        i = max(range(3), key=lambda k: m[k][k]); j = (i+1) % 3; k = (i+2) % 3
        s = math.sqrt(1 + m[i][i] - m[j][j] - m[k][k]) * 2
        xyz = [0.0]*3
        xyz[i] = s/4; xyz[j] = (m[i][j]+m[j][i])/s; xyz[k] = (m[i][k]+m[k][i])/s
        q = [(m[k][j]-m[j][k])/s, *xyz]
    if q[0] < 0:
        q = [-v for v in q]
    return q


def metric_transform(scene):
    """Return (meters_per_unit, R, t_m), rejecting unresolved source/world calibration."""
    coordinates = scene["coordinates"]
    scale = coordinates["meters_per_unit"]
    if scale is None:
        raise ValueError("Metric export needs an explicit meters_per_unit calibration")
    transform = coordinates.get("metric_from_source")
    if transform is None:
        if coordinates["units"] == "m" and coordinates["up_axis"] == [0, 0, 1]:
            return scale, [[1, 0, 0], [0, 1, 0], [0, 0, 1]], [0, 0, 0]
        raise ValueError("Metric export needs metric_from_source; DA3 world axes cannot be assumed")
    return scale, transform["rotation"], transform["translation_m"]


def validate_scene(scene, *, base_dir=None, require_review=False, require_metric=False):
    """Validate a scene in place without changing it; return it for convenient composition."""
    _keys(scene, ("schema_version", "coordinates", "objects", "goal_support", "review"),
          ("description", "source", "empty_reason", "person_support"), "scene")
    if scene["schema_version"] != SCHEMA:
        raise ValueError(f"Expected {SCHEMA}")
    coordinates = scene["coordinates"]
    _keys(coordinates, ("world_frame", "units", "meters_per_unit", "scale_status", "calibration", "up_axis"),
          ("metric_from_source",), "coordinates")
    _text(coordinates["world_frame"], "world_frame")
    _text(coordinates["calibration"], "calibration")
    if coordinates["units"] not in ("m", "uncalibrated"):
        raise ValueError("units must be m or uncalibrated")
    if coordinates["scale_status"] not in ("unknown", "assumed", "calibrated"):
        raise ValueError("scale_status must be unknown, assumed or calibrated")
    scale = coordinates["meters_per_unit"]
    if scale is not None:
        _number(scale, "meters_per_unit", True)
    if (scale is None) != (coordinates["scale_status"] == "unknown"):
        raise ValueError("unknown scale requires null meters_per_unit; assumed/calibrated requires a value")
    if coordinates["units"] == "m" and scale != 1:
        raise ValueError("Meter geometry requires meters_per_unit = 1")
    up = _vector(coordinates["up_axis"], 3, "up_axis")
    if abs(sum(x*x for x in up) - 1) > 1e-6:
        raise ValueError("up_axis must be a unit vector")
    transform = coordinates.get("metric_from_source")
    if transform is not None:
        _keys(transform, ("rotation", "translation_m"), label="metric_from_source")
        rotation = _rotation(transform["rotation"], "metric_from_source.rotation")
        _vector(transform["translation_m"], 3, "translation_m")
        if max(abs(a-b) for a,b in zip(_matvec(rotation, up), [0,0,1])) > 1e-6:
            raise ValueError("metric_from_source must rotate source up_axis to metric +Z")
    source = scene.get("source")
    if source is not None:
        _keys(source, (), ("video", "video_sha256", "frame_count", "fps", "trajectory_sha256"), "source")
        if "video" in source:
            _relative(source["video"])
            if "video_sha256" not in source:
                raise ValueError("A referenced source video requires video_sha256")
            if base_dir is not None and sha256_file(_asset_path(base_dir, source["video"])) != source["video_sha256"]:
                raise ValueError("Source video checksum mismatch")
        for field in ("video_sha256", "trajectory_sha256"):
            if field in source and not re.fullmatch(r"[0-9a-f]{64}", str(source[field])):
                raise ValueError(f"source.{field} must be a SHA-256 digest")
        if "frame_count" in source and (type(source["frame_count"]) is not int or source["frame_count"] < 1):
            raise ValueError("frame_count must be a positive integer")
        if "fps" in source:
            _number(source["fps"], "fps", True)
    if not isinstance(scene["objects"], list):
        raise ValueError("objects must be a list")
    names = set()
    evidence_frames = set()
    for obj in scene["objects"]:
        _keys(obj, ("name", "role", "kind", "position", "quaternion_wxyz", "geometry", "friction", "provenance"),
              ("visual_mesh", "rgba", "protect_robot_body"), "object")
        name = obj["name"]
        if not isinstance(name, str) or not _NAME.fullmatch(name) or name in names:
            raise ValueError("Object names must be unique, XML-safe identifiers")
        names.add(name)
        if obj["role"] not in ("support", "obstacle", "support_obstacle"):
            raise ValueError("Only non-manipulated support/obstacle roles belong in this scene")
        if obj["kind"] not in ("table", "box"):
            raise ValueError("Environment collision kind must be table or box")
        _vector(obj["position"], 3, "position")
        q = _vector(obj["quaternion_wxyz"], 4, "quaternion_wxyz")
        if abs(sum(x*x for x in q) - 1) > 1e-6:
            raise ValueError("quaternion_wxyz must be normalized")
        geometry = obj["geometry"]
        fields = ("half_size", "top_z", "leg_half_width", "leg_edge_inset") if obj["kind"] == "table" else ("half_size",)
        _keys(geometry, fields, label="geometry")
        half = _vector(geometry["half_size"], 3, "half_size", True)
        if obj["kind"] == "table":
            top = _number(geometry["top_z"], "top_z", True)
            width = _number(geometry["leg_half_width"], "leg_half_width", True)
            inset = _number(geometry["leg_edge_inset"], "leg_edge_inset", True)
            if top <= 2*half[2] or width > inset or inset >= min(half[:2]) or width >= min(half[:2])-inset:
                raise ValueError("Table legs must fit below and inside the top without overlapping")
        friction = _vector(obj["friction"], 3, "friction")
        if any(value < 0 for value in friction):
            raise ValueError("friction must be nonnegative")
        rgba = _vector(obj.get("rgba", [0.55, 0.42, 0.27, 1]), 4, "rgba")
        if any(value < 0 or value > 1 for value in rgba):
            raise ValueError("rgba values must be in [0,1]")
        if "protect_robot_body" in obj and type(obj["protect_robot_body"]) is not bool:
            raise ValueError("protect_robot_body must be boolean")
        provenance = obj["provenance"]
        _keys(provenance, ("evidence", "assumptions"), ("authoring_script", "notes"), "provenance")
        if not isinstance(provenance["evidence"], list) or not isinstance(provenance["assumptions"], list):
            raise ValueError("evidence and assumptions must be lists")
        for assumption in provenance["assumptions"]:
            _text(assumption, "assumption")
        for item in provenance["evidence"]:
            _keys(item, ("frame_id", "observation", "visibility"), ("image", "image_sha256"), "evidence")
            if type(item["frame_id"]) is not int or item["frame_id"] < 0:
                raise ValueError("Evidence frame_id must be a nonnegative integer")
            if source and "frame_count" in source and item["frame_id"] >= source["frame_count"]:
                raise ValueError("Evidence frame_id is outside source video")
            evidence_frames.add(item["frame_id"])
            _text(item["observation"], "observation")
            if item["visibility"] not in ("observed", "inferred"):
                raise ValueError("visibility must be observed or inferred")
            if "image" in item:
                _relative(item["image"])
                if not re.fullmatch(r"[0-9a-f]{64}", str(item.get("image_sha256"))):
                    raise ValueError("A referenced evidence image requires image_sha256")
                if base_dir is not None and sha256_file(_asset_path(base_dir, item["image"])) != item["image_sha256"]:
                    raise ValueError("Evidence image checksum mismatch")
            elif "image_sha256" in item:
                raise ValueError("image_sha256 requires an image path")
        mesh = obj.get("visual_mesh")
        if mesh is not None:
            _keys(mesh, ("path", "sha256"), label="visual_mesh")
            _relative(mesh["path"])
            if Path(mesh["path"]).suffix.lower() not in (".obj", ".stl"):
                raise ValueError("Visual meshes must be standalone OBJ or STL")
            if not re.fullmatch(r"[0-9a-f]{64}", str(mesh["sha256"])):
                raise ValueError("visual_mesh.sha256 must be a SHA-256 digest")
            if base_dir is not None and sha256_file(_asset_path(base_dir, mesh["path"])) != mesh["sha256"]:
                raise ValueError(f"Visual asset checksum mismatch: {name}")
    goal = scene["goal_support"]
    supports = {obj["name"] for obj in scene["objects"] if obj["role"] != "obstacle"}
    if goal is not None and goal not in supports:
        raise ValueError("goal_support must name a support object")
    # Where the person stands: a support object, or null when no surface they stand on is in the scene (a table
    # filmed from above the hips). Absent in older scenes, where the person stood on the goal support.
    person = scene.get("person_support")
    if person is not None and person not in supports:
        raise ValueError("person_support must name a support object, or be null when the person's floor is not in the scene")
    review = scene["review"]
    _keys(review, ("status",), ("scene_sha256", "reviewer", "reviewed_frames", "notes"), "review")
    if review["status"] not in ("needs_scene_review", "accepted"):
        raise ValueError("review.status must be needs_scene_review or accepted")
    if review["status"] == "accepted":
        if review.get("scene_sha256") != scene_sha256(scene):
            raise ValueError("Review is stale: scene content/evidence changed")
        _text(review.get("reviewer"), "reviewer")
        _text(review.get("notes"), "review notes")
        frames = review.get("reviewed_frames")
        if not isinstance(frames, list) or not frames or any(type(v) is not int or v < 0 for v in frames):
            raise ValueError("Accepted review must list actual reviewed frame IDs")
        if source and "frame_count" in source and max(frames) >= source["frame_count"]:
            raise ValueError("Reviewed frame is outside source video")
        if not evidence_frames <= set(frames):
            raise ValueError("Review must cover every cited evidence frame")
        if scene["objects"] and any(not obj["provenance"]["evidence"] for obj in scene["objects"]):
            raise ValueError("Each accepted object needs frame-specific evidence")
        if not scene["objects"]:
            _text(scene.get("empty_reason"), "empty_reason")
    if require_review and review["status"] != "accepted":
        raise ValueError("Scene needs actual matched-frame visual review before downstream acceptance")
    if require_metric:
        metric_transform(scene)
    return scene


def load_scene(path, *, require_review=False, require_metric=False):
    path = Path(path)
    return validate_scene(json.loads(path.read_text()), base_dir=path.parent,
                          require_review=require_review, require_metric=require_metric)


def geometry_boxes(obj):
    """Collision boxes in object-local coordinates, exactly matching tabletop/leg semantics."""
    g = obj["geometry"]
    if obj["kind"] == "box":
        return [{"name": "box", "position": [0, 0, 0], "half_size": list(g["half_size"])}]
    x, y, z = g["half_size"]
    boxes = [{"name": "top", "position": [0, 0, g["top_z"]-z], "half_size": [x, y, z]}]
    height = (g["top_z"]-2*z)/2
    for i, (sx, sy) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1))):
        boxes.append({"name": f"leg_{i}", "position": [sx*(x-g["leg_edge_inset"]), sy*(y-g["leg_edge_inset"]), height],
                      "half_size": [g["leg_half_width"], g["leg_half_width"], height]})
    return boxes


def support_surfaces(scene):
    surfaces = []
    for obj in scene["objects"]:
        if obj["role"] == "obstacle":
            continue
        g = obj["geometry"]
        z = g["top_z"] if obj["kind"] == "table" else g["half_size"][2]
        rotation = quaternion_matrix(obj["quaternion_wxyz"])
        center = [a+b for a,b in zip(obj["position"], _matvec(rotation, [0,0,z]))]
        surfaces.append({"name": obj["name"]+"/top", "object": obj["name"], "center": center,
                         "normal": _matvec(rotation, [0,0,1]), "half_size": g["half_size"][:2],
                         "quaternion_wxyz": list(obj["quaternion_wxyz"])})
    return surfaces


def body_transforms(scene, world_to_view=None, prefix="environment_"):
    """Name -> (position, wxyz), optionally transformed by a source-world-to-camera 4x4 matrix."""
    if world_to_view is None:
        rotation = [[1,0,0], [0,1,0], [0,0,1]]; translation = [0,0,0]
    else:
        rows = [list(row) for row in world_to_view]
        if len(rows) != 4 or any(len(row) != 4 for row in rows):
            raise ValueError("world_to_view must be a rigid 4x4 matrix")
        if max(abs(a-b) for a,b in zip(rows[3], [0,0,0,1])) > 1e-6:
            raise ValueError("world_to_view must be a rigid 4x4 matrix")
        rotation = _rotation([row[:3] for row in rows[:3]], "world_to_view")
        translation = [row[3] for row in rows[:3]]
    return {prefix+obj["name"]: (
        [a+b for a,b in zip(_matvec(rotation, obj["position"]), translation)],
        matrix_quaternion(_matmul(rotation, quaternion_matrix(obj["quaternion_wxyz"]))))
        for obj in scene["objects"]}


def _values(values):
    return " ".join(format(float(v), ".12g") for v in values)


def mujoco_fragments(scene, base_dir=None, *, mocap=False, prefix="environment_"):
    """Return (asset_xml, body_xml) in SOURCE units. Mocap bodies allow per-frame camera views."""
    validate_scene(scene, base_dir=base_dir)
    assets = ET.Element("asset"); bodies = ET.Element("worldbody")
    for obj in scene["objects"]:
        name = prefix+obj["name"]
        body = ET.SubElement(bodies, "body", name=name, pos=_values(obj["position"]), quat=_values(obj["quaternion_wxyz"]))
        if mocap:
            body.set("mocap", "true")
        rgba = obj.get("rgba", [0.55, 0.42, 0.27, 1])
        mesh = obj.get("visual_mesh")
        if mesh:
            path = _asset_path(base_dir, mesh["path"]) if base_dir is not None else Path(mesh["path"])
            ET.SubElement(assets, "mesh", name=name+"_visual", file=str(path.resolve()) if base_dir is not None else path.as_posix())
            ET.SubElement(body, "geom", name=name+"_visual", type="mesh", mesh=name+"_visual", rgba=_values(rgba), contype="0", conaffinity="0", group="2")
        for box in geometry_boxes(obj):
            ET.SubElement(body, "geom", name=name+"_"+box["name"], type="box", pos=_values(box["position"]),
                          size=_values(box["half_size"]), friction=_values(obj["friction"]),
                          rgba=_values([*rgba[:3], 0] if mesh else rgba), group="3" if mesh else "0")
    return ("".join(ET.tostring(x, encoding="unicode") for x in assets),
            "".join(ET.tostring(x, encoding="unicode") for x in bodies))


def _write_obj(path, boxes):
    lines = ["# Deterministic task-scene collision/preview geometry; local source units"]
    signs = [(-1,-1,-1), (1,-1,-1), (1,1,-1), (-1,1,-1), (-1,-1,1), (1,-1,1), (1,1,1), (-1,1,1)]
    # Outward winding; all quads are triangulated for MuJoCo's OBJ loader.
    quads = [(0,3,2,1), (4,5,6,7), (0,1,5,4), (1,2,6,5), (2,3,7,6), (3,0,4,7)]
    for index, box in enumerate(boxes):
        for sign in signs:
            lines.append("v " + _values([p+s*h for p,s,h in zip(box["position"], sign, box["half_size"])]))
        for a,b,c,d in quads:
            lines.append("f " + " ".join(str(index*8+v+1) for v in (a,b,c)))
            lines.append("f " + " ".join(str(index*8+v+1) for v in (a,c,d)))
    path.write_text("\n".join(lines)+"\n")


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+"\n")


def referenced_files(scene):
    """Referenced files with expected SHA-256, relative to the scene manifest."""
    paths = {}
    source = scene.get("source", {})
    if "video" in source:
        paths[source["video"]] = source["video_sha256"]
    for obj in scene["objects"]:
        if obj.get("visual_mesh"):
            mesh = obj["visual_mesh"]
            paths[mesh["path"]] = mesh["sha256"]
        for item in obj["provenance"]["evidence"]:
            if "image" in item:
                paths[item["image"]] = item["image_sha256"]
    return paths


def export_bundle(scene_path, output_dir, *, require_review=False):
    """Export immutable standalone source-unit scene assets, support surfaces and checksums.

    Draft exports are previews, never silently accepted for robot/RL use.
    Return the bundle.json contents. Outputs publish atomically into a NEW directory.
    """
    source = Path(scene_path)
    scene = load_scene(source, require_review=require_review)
    output = Path(output_dir)
    if output.exists():
        raise FileExistsError(f"Use a new output directory: {output}")
    references = referenced_files(scene)
    generated = {"scene.json", "scene.xml", "bundle.json"} | {
        "assets/"+obj["name"]+"_collision.obj" for obj in scene["objects"]}
    conflicts = generated & references.keys()
    if conflicts:
        raise ValueError(f"Referenced paths conflict with generated bundle files: {sorted(conflicts)}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="."+output.name+"-", dir=output.parent) as temporary:
        staging = Path(temporary)/"bundle"
        (staging/"assets").mkdir(parents=True)
        # Preserve the exact reviewed manifest and every declared relative reference.
        for relative in references:
            destination = staging/relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(_asset_path(source.parent, relative), destination)
        _write_json(staging/"scene.json", scene)
        for obj in scene["objects"]:
            _write_obj(staging/"assets"/(obj["name"]+"_collision.obj"), geometry_boxes(obj))
        assets, bodies = mujoco_fragments(scene)
        xml = f'<mujoco model="task_environment"><compiler angle="radian"/><asset>{assets}</asset><worldbody>{bodies}</worldbody></mujoco>\n'
        (staging/"scene.xml").write_text(xml)
        manifest = {"schema_version": "task-scene-bundle/v1", "scene": "scene.json", "scene_sha256": scene_sha256(scene),
                    "status": scene["review"]["status"], "coordinates": scene["coordinates"],
                    "support_surfaces": support_surfaces(scene), "files": {}}
        for path in sorted(staging.rglob("*")):
            if path.is_file():
                manifest["files"][path.relative_to(staging).as_posix()] = sha256_file(path)
        _write_json(staging/"bundle.json", manifest)
        if output.exists():
            raise FileExistsError(output)
        staging.rename(output)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    init = commands.add_parser("init", help="Write an empty unreviewed scene; infer nothing")
    init.add_argument("--output", type=Path, required=True)
    init.add_argument("--world-frame", default="da3_world")
    init.add_argument("--up-axis", type=float, nargs=3, required=True, help="Observed source-world up direction")
    for name in ("validate", "digest", "export", "apply-review"):
        sub = commands.add_parser(name)
        sub.add_argument("--scene", type=Path, required=True)
        if name == "validate":
            sub.add_argument("--require-review", action="store_true")
            sub.add_argument("--require-metric", action="store_true")
        if name == "export":
            sub.add_argument("--output-dir", type=Path, required=True)
            sub.add_argument("--require-review", action="store_true")
        if name == "apply-review":
            sub.add_argument("--record", type=Path, required=True)
            sub.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "init":
        if args.output.exists():
            raise FileExistsError(args.output)
        scene = {"schema_version": SCHEMA, "coordinates": {"world_frame": args.world_frame,
                 "units": "uncalibrated", "meters_per_unit": None, "scale_status": "unknown",
                 "calibration": "Uncalibrated reconstruction; metric dimensions unresolved", "up_axis": args.up_axis},
                 "objects": [], "goal_support": None, "review": {"status": "needs_scene_review"}}
        validate_scene(scene)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        _write_json(args.output, scene)
        print(args.output)
    elif args.command == "export":
        print(json.dumps(export_bundle(args.scene, args.output_dir, require_review=args.require_review), indent=2))
    else:
        scene = load_scene(args.scene)
        if args.command == "digest":
            print(scene_sha256(scene))
        elif args.command == "validate":
            validate_scene(scene, require_review=args.require_review, require_metric=args.require_metric)
            print(json.dumps({"status": scene["review"]["status"], "scene_sha256": scene_sha256(scene),
                              "support_surfaces": support_surfaces(scene)}, indent=2))
        else:
            if args.output.exists():
                raise FileExistsError(args.output)
            if args.output.parent.resolve() != args.scene.parent.resolve():
                raise ValueError("Review output must stay beside the source scene so relative asset paths remain valid")
            scene["review"] = json.loads(args.record.read_text())
            validate_scene(scene, base_dir=args.scene.parent, require_review=True)
            _write_json(args.output, scene)
            print(args.output)


if __name__ == "__main__":
    main()
