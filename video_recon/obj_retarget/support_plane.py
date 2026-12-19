"""Explicit, evidence-bound support hypotheses for visual candidate boards only."""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .common import read_json
from .input_checks import checked_digest as sha256


def _unit_vector(value, name):
    vector = np.asarray(value, dtype=float)
    if (vector.shape != (3,) or not np.isfinite(vector).all()
            or not np.isclose(np.linalg.norm(vector), 1, rtol=0, atol=1e-6)):
        raise ValueError(f"Support plane {name} must be a finite unit 3-vector")
    return vector / np.linalg.norm(vector)


def load_support_plane(path):
    """Resolve provenance once; keep the exact input and floor-report bytes bound."""
    path = Path(path).resolve()
    document = read_json(path)
    if (not isinstance(document, dict) or document.get("schema") != "support-plane/v1"
            or document.get("units") != "source_world"):
        raise ValueError("Expected support-plane/v1 with units: source_world")
    _unit_vector(document.get("normal"), "normal")
    _unit_vector(document.get("canonical_up"), "canonical_up")
    offset = document.get("offset")
    if isinstance(offset, bool) or not isinstance(offset, (int, float)) or not np.isfinite(offset):
        raise ValueError("Support plane offset must be finite in source-world units")
    evidence = document.get("source_evidence", {})
    if not isinstance(evidence, dict):
        raise ValueError("Support plane source_evidence must be an object")
    frames = evidence.get("frame_ids")
    if (not isinstance(frames, list) or not frames
            or any(type(frame) is not int or frame < 0 for frame in frames)
            or len(set(frames)) != len(frames)
            or not isinstance(evidence.get("notes"), str) or not evidence["notes"].strip()):
        raise ValueError("Support plane needs explicit source_evidence frame_ids and visual notes")
    report = document.get("floor_report", {})
    if not isinstance(report, dict) or not isinstance(report.get("path"), str) or not report["path"]:
        raise ValueError("Support plane needs floor_report path and sha256")
    report_path = Path(report["path"])
    if not report_path.is_absolute():
        report_path = path.parent / report_path
    report_path = report_path.resolve()
    actual_hash = sha256(report_path)
    if report.get("sha256") != actual_hash:
        raise ValueError("Support plane floor report SHA256 mismatch")
    return dict(path=str(path), sha256=sha256(path), document=document,
                floor_report=dict(path=str(report_path), sha256=actual_hash))


def validate_support_binding(binding):
    """An old board cannot silently use a revised plane or a changed floor report."""
    try:
        current = load_support_plane(binding["path"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError("Stale support-plane candidates; regenerate after reviewing the evidence") from exc
    if current != binding:
        raise ValueError("Stale support-plane candidates; support declaration or floor report changed")


def _rigid_transform(value, name):
    matrix = np.asarray(value, dtype=float)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1], rtol=0, atol=1e-7)
            or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), rtol=0, atol=1e-6)
            or not np.isclose(np.linalg.det(matrix[:3, :3]), 1, rtol=0, atol=1e-6)):
        raise ValueError(f"Support-plane {name} must be a proper rigid transform")
    return matrix


def support_candidates(pose_camera, camera_to_world, vertices, scale, document):
    """Use the same centered canonical vertices and scalar as the actual renderer.

    The shortest world rotation transports the existing heading without an added
    twist about the plane normal. An exactly inverted up vector has no unique
    shortest arc; use a deterministic existing canonical tangent in that case.
    Translation is only along the unit normal. This is not a support solver and
    does not guarantee multiple feet touch when mesh sole heights differ.
    """
    pose_camera = _rigid_transform(pose_camera, "pose_camera")
    camera_to_world = _rigid_transform(camera_to_world, "camera_to_world")
    vertices = np.asarray(vertices, dtype=float)
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices)
            or not np.isfinite(vertices).all() or not np.isfinite(scale) or scale <= 0):
        raise ValueError("Support-plane candidates need finite centered mesh vertices and positive scale")
    normal = _unit_vector(document["normal"], "normal")
    up = _unit_vector(document["canonical_up"], "canonical_up")
    offset = float(document["offset"])
    world = camera_to_world @ pose_camera
    current_up = world[:3, :3] @ up
    cross = np.cross(current_up, normal)
    dot = float(np.clip(current_up @ normal, -1, 1))
    if np.linalg.norm(cross) < 1e-12:
        if dot > 0:
            alignment = np.eye(3)
        else:
            tangent = np.eye(3)[int(np.argmin(np.abs(up)))]
            tangent -= (tangent @ up) * up
            axis = world[:3, :3] @ (tangent / np.linalg.norm(tangent))
            alignment = Rotation.from_rotvec(np.pi * axis).as_matrix()
    else:
        axis = cross / np.linalg.norm(cross)
        alignment = Rotation.from_rotvec(np.arctan2(np.linalg.norm(cross), dot) * axis).as_matrix()
    level = world.copy()
    level[:3, :3] = alignment @ world[:3, :3]

    def minimum_height(pose):
        points = (vertices * float(scale)) @ pose[:3, :3].T + pose[:3, 3]
        return float(np.min(points @ normal + offset))

    def grounded(pose):
        result = pose.copy()
        result[:3, 3] -= minimum_height(pose) * normal
        return result

    result = {}
    for name, candidate in [("current", world), ("level_to_plane", level),
                            ("translate_to_plane", grounded(world)),
                            ("level_and_ground", grounded(level))]:
        camera = pose_camera.copy() if name == "current" else np.linalg.inv(camera_to_world) @ candidate
        result[name] = dict(pose_camera=camera.tolist(), delta=dict(support_plane=name),
                            minimum_signed_height_source_world=minimum_height(candidate),
                            up_tilt_deg=float(np.rad2deg(np.arccos(np.clip(
                                (candidate[:3, :3] @ up) @ normal, -1, 1)))))
    return result
