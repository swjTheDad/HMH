"""Build and load watertight collision proxies for interaction objects."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import trimesh


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _proxy_matches(path: Path, *, source_sha256: str, params: dict[str, Any]) -> bool:
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as data:
            return (
                str(data["source_mesh_sha256"].item()) == source_sha256
                and json.loads(str(data["params_json"].item())) == params
                and bool(data["all_parts_watertight"].item())
            )
    except (KeyError, OSError, ValueError, json.JSONDecodeError):
        return False


def prepare_coacd_proxy(
    source_mesh: Path,
    output: Path,
    *,
    threshold: float = 0.03,
    max_convex_hull: int = 64,
    preprocess_resolution: int = 100,
    resolution: int = 2000,
    mcts_iterations: int = 100,
    seed: int = 0,
) -> Path:
    """Create one deterministic CoACD cache containing independent convex parts."""

    source_mesh = Path(source_mesh).expanduser().resolve()
    output = Path(output).expanduser().resolve()
    if not source_mesh.is_file():
        raise FileNotFoundError(source_mesh)
    params = {
        "method": "coacd",
        "threshold": float(threshold),
        "max_convex_hull": int(max_convex_hull),
        "preprocess_mode": "auto",
        "preprocess_resolution": int(preprocess_resolution),
        "resolution": int(resolution),
        "mcts_nodes": 20,
        "mcts_iterations": int(mcts_iterations),
        "mcts_max_depth": 3,
        "merge": True,
        "decimate": False,
        "max_ch_vertex": 128,
        "seed": int(seed),
    }
    source_sha256 = _sha256(source_mesh)
    if _proxy_matches(output, source_sha256=source_sha256, params=params):
        return output

    try:
        import coacd
    except ImportError as exc:
        raise RuntimeError(
            "CoACD collision proxies require the xhand-opt dependencies: "
            "use the project optimization environment (.venv)"
        ) from exc

    source = trimesh.load(source_mesh, force="mesh", process=False)
    if not isinstance(source, trimesh.Trimesh):
        raise TypeError(f"Expected a triangle mesh at {source_mesh}, got {type(source)!r}")
    raw_parts = coacd.run_coacd(
        coacd.Mesh(
            np.asarray(source.vertices, dtype=np.float64),
            np.asarray(source.faces, dtype=np.int32),
        ),
        threshold=params["threshold"],
        max_convex_hull=params["max_convex_hull"],
        preprocess_mode=params["preprocess_mode"],
        preprocess_resolution=params["preprocess_resolution"],
        resolution=params["resolution"],
        mcts_nodes=params["mcts_nodes"],
        mcts_iterations=params["mcts_iterations"],
        mcts_max_depth=params["mcts_max_depth"],
        merge=params["merge"],
        decimate=params["decimate"],
        max_ch_vertex=params["max_ch_vertex"],
        seed=params["seed"],
    )
    if not raw_parts:
        raise RuntimeError(f"CoACD produced no convex parts for {source_mesh}")

    vertices: list[np.ndarray] = []
    faces: list[np.ndarray] = []
    vertex_offsets = [0]
    face_offsets = [0]
    part_reports: list[dict[str, Any]] = []
    for index, (part_vertices, part_faces) in enumerate(raw_parts):
        part = trimesh.Trimesh(vertices=part_vertices, faces=part_faces, process=True)
        if not part.is_watertight or not part.is_convex:
            part = part.convex_hull
        if not part.is_watertight or not part.is_convex or part.volume <= 0.0:
            raise RuntimeError(f"Invalid CoACD part {index} for {source_mesh}")
        part_vertices_array = np.asarray(part.vertices, dtype=np.float32)
        part_faces_array = np.asarray(part.faces, dtype=np.int32)
        vertex_start = vertex_offsets[-1]
        vertices.append(part_vertices_array)
        faces.append(part_faces_array + vertex_start)
        vertex_offsets.append(vertex_start + len(part_vertices_array))
        face_offsets.append(face_offsets[-1] + len(part_faces_array))
        part_reports.append(
            {
                "index": index,
                "vertices": len(part_vertices_array),
                "faces": len(part_faces_array),
                "volume_m3": float(part.volume),
                "bounds": np.asarray(part.bounds, dtype=np.float64).tolist(),
            }
        )

    vertices_array = np.concatenate(vertices, axis=0)
    faces_array = np.concatenate(faces, axis=0)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        schema=np.asarray("human-data-gen-coacd-proxy-v1"),
        method=np.asarray("coacd"),
        source_mesh=np.asarray(str(source_mesh)),
        source_mesh_sha256=np.asarray(source_sha256),
        params_json=np.asarray(json.dumps(params, sort_keys=True)),
        vertices_local=vertices_array,
        faces=faces_array,
        part_vertex_offsets=np.asarray(vertex_offsets, dtype=np.int32),
        part_face_offsets=np.asarray(face_offsets, dtype=np.int32),
        all_parts_watertight=np.asarray(True),
    )
    report = {
        "schema": "human-data-gen-coacd-proxy-report-v1",
        "source_mesh": str(source_mesh),
        "source_mesh_sha256": source_sha256,
        "source_watertight": bool(source.is_watertight),
        "params": params,
        "part_count": len(part_reports),
        "all_parts_watertight": True,
        "all_parts_convex": True,
        "combined_vertex_count": len(vertices_array),
        "combined_face_count": len(faces_array),
        "parts": part_reports,
        "output": str(output),
    }
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return output


def load_collision_proxy(path: Path) -> dict[str, Any]:
    """Load a verified collision proxy without pickle-backed arrays."""

    path = Path(path).expanduser().resolve()
    with np.load(path, allow_pickle=False) as data:
        proxy = {key: np.asarray(data[key]) for key in data.files}
    required = {"vertices_local", "faces", "part_vertex_offsets", "part_face_offsets"}
    missing = sorted(required - set(proxy))
    if missing:
        raise ValueError(f"Collision proxy {path} is missing keys: {missing}")
    if not bool(proxy.get("all_parts_watertight", np.asarray(False)).item()):
        raise ValueError(f"Collision proxy is not watertight: {path}")
    return proxy


def collision_meshes_from_object(data: Mapping[str, Any]) -> tuple[tuple[trimesh.Trimesh, ...], str]:
    """Return world-space watertight parts, falling back to a watertight source mesh."""

    proxy_vertices = np.asarray(
        data.get("collision_proxy_world_vertices", np.zeros((0, 3))), dtype=np.float64
    )
    proxy_faces = np.asarray(data.get("collision_proxy_faces", np.zeros((0, 3))), dtype=np.int64)
    vertex_offsets = np.asarray(data.get("collision_proxy_part_vertex_offsets", np.zeros(0)), dtype=np.int64)
    face_offsets = np.asarray(data.get("collision_proxy_part_face_offsets", np.zeros(0)), dtype=np.int64)
    if len(proxy_vertices) and len(vertex_offsets) >= 2 and len(face_offsets) == len(vertex_offsets):
        parts: list[trimesh.Trimesh] = []
        for index in range(len(vertex_offsets) - 1):
            vertex_start, vertex_end = int(vertex_offsets[index]), int(vertex_offsets[index + 1])
            face_start, face_end = int(face_offsets[index]), int(face_offsets[index + 1])
            part = trimesh.Trimesh(
                vertices=proxy_vertices[vertex_start:vertex_end],
                faces=proxy_faces[face_start:face_end] - vertex_start,
                process=True,
            )
            if not part.is_watertight:
                raise ValueError(f"Collision proxy part {index} is not watertight")
            parts.append(part)
        if parts:
            return tuple(parts), str(np.asarray(data.get("collision_proxy_method", "proxy")).item())

    source = trimesh.Trimesh(
        vertices=np.asarray(data["obj_world_vertices"], dtype=np.float64),
        faces=np.asarray(data["obj_faces"], dtype=np.int64),
        process=True,
    )
    return ((source,), "source_mesh") if source.is_watertight else ((), "unavailable")


def hull_concavity_metrics(
    visual_mesh: trimesh.Trimesh,
    hull_parts: list[trimesh.Trimesh] | tuple[trimesh.Trimesh, ...],
    *,
    n_samples: int = 2048,
    seed: int = 42,
) -> dict[str, float]:
    """Measure how deeply visual surface points are buried inside bloated convex collision hulls.

    A genuine local concavity (e.g. a bottle neck/cap overhang, recessed handle, or waist) bridged
    over by a single coarse convex hull buries visual surface vertices several millimetres inside
    the hull volume even when the empty volume fraction of the entire object is small (< 5%).
    """
    from scipy.spatial import ConvexHull

    if not hull_parts or len(visual_mesh.faces) == 0:
        return {"p95_m": 0.0, "p99_m": 0.0, "max_m": 0.0, "frac_gt_3mm": 0.0}
    pts, _ = trimesh.sample.sample_surface(visual_mesh, n_samples, seed=seed)
    pts = np.asarray(pts, dtype=np.float64)
    max_buried = np.full(len(pts), -1e9, dtype=np.float64)
    for part in hull_parts:
        verts = np.asarray(part.vertices, dtype=np.float64)
        if len(verts) < 4:
            continue
        eq = ConvexHull(verts).equations
        sd = (pts @ eq[:, :3].T + eq[:, 3]).max(axis=1)  # <= 0 inside convex hull
        max_buried = np.maximum(max_buried, -sd)
    buried = np.maximum(0.0, max_buried)
    return {
        "p95_m": float(np.percentile(buried, 95)),
        "p99_m": float(np.percentile(buried, 99)),
        "max_m": float(buried.max()),
        "frac_gt_3mm": float((buried > 0.003).mean()),
    }


def single_hull_erases_concavity(
    visual_mesh: trimesh.Trimesh,
    hull_parts: list[trimesh.Trimesh] | tuple[trimesh.Trimesh, ...],
    *,
    p99_threshold_m: float = 0.0035,
    max_threshold_m: float = 0.0050,
) -> tuple[bool, dict[str, float]]:
    """Return True when a non-convex mesh with a significant concavity collapsed to a single hull."""
    if len(hull_parts) != 1:
        return False, {"p95_m": 0.0, "p99_m": 0.0, "max_m": 0.0, "frac_gt_3mm": 0.0}
    metrics = hull_concavity_metrics(visual_mesh, hull_parts)
    triggered = bool(metrics["p99_m"] > p99_threshold_m and metrics["max_m"] > max_threshold_m)
    return triggered, metrics


def _simplify_convex_preserving_support_facets(
    part_mesh: trimesh.Trimesh,
    *,
    max_verts: int = 64,
    min_facet_area_frac: float = 0.04,
    facet_ring_bins: int = 16,
) -> trimesh.Trimesh:
    """Reduce a convex hull to <= max_verts while preserving major flat support facets.

    Generic QEM decimation collapses coplanar flat bases (e.g. bottle/cup/can bottoms) into a few
    skewed off-center vertices, creating artificial tipping torques during rest or elastic impacts.
    Grouping coplanar facets (>= 4% surface area) and retaining an evenly spaced angular polygon
    ring on each major flat facet preserves flat-base symmetry while staying within MuJoCo's
    64-vertex hull budget.
    """
    ch = part_mesh if (part_mesh.is_watertight and part_mesh.is_convex) else part_mesh.convex_hull
    verts = np.asarray(ch.vertices, dtype=np.float64)
    if len(verts) <= max_verts:
        return ch

    fn = np.asarray(ch.face_normals, dtype=np.float64)
    fa = np.asarray(ch.area_faces, dtype=np.float64)
    total_area = float(fa.sum())
    if total_area <= 1e-12:
        return ch

    used = np.zeros(len(fn), dtype=bool)
    keep_idx: set[int] = set()
    cos_tol = float(np.cos(np.radians(3.0)))
    for fi in np.argsort(-fa):
        if used[fi]:
            continue
        n0 = fn[fi]
        same = (~used) & ((fn @ n0) > cos_tol)
        used[same] = True
        if float(fa[same].sum()) < min_facet_area_frac * total_area:
            continue
        p_vidx = np.unique(ch.faces[same].ravel())
        if len(p_vidx) < 3:
            continue
        u = np.array([1.0, 0.0, 0.0]) if abs(n0[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        u = u - float(u @ n0) * n0
        u /= max(float(np.linalg.norm(u)), 1e-12)
        v = np.cross(n0, u)
        pts = verts[p_vidx]
        c = pts.mean(axis=0)
        xy = np.column_stack([(pts - c) @ u, (pts - c) @ v])
        ang = np.arctan2(xy[:, 1], xy[:, 0])
        n_bins = min(int(facet_ring_bins), len(p_vidx))
        edges = np.linspace(-np.pi, np.pi, n_bins + 1)
        for b in range(n_bins):
            mask = (ang >= edges[b]) & (ang <= edges[b + 1] if b == n_bins - 1 else ang < edges[b + 1])
            if np.any(mask):
                cand = p_vidx[mask]
                r2 = np.sum(xy[mask] ** 2, axis=1)
                outer = r2 >= 0.98 * float(r2.max())
                mid_ang = 0.5 * (edges[b] + edges[b + 1])
                ang_diff = np.abs(ang[mask][outer] - mid_ang)
                keep_idx.add(int(cand[outer][int(np.argmin(ang_diff))]))

    selected = sorted(keep_idx) if keep_idx else [int(np.argmin(verts[:, 2]))]
    if len(selected) > max_verts:
        pick = np.linspace(0, len(selected) - 1, max_verts).round().astype(int)
        selected = [selected[i] for i in pick]
    d2 = np.min(np.sum((verts[:, None, :] - verts[selected][None, :, :]) ** 2, axis=-1), axis=1)
    while len(selected) < max_verts:
        nxt = int(np.argmax(d2))
        if d2[nxt] <= 1e-12:
            break
        selected.append(nxt)
        d2 = np.minimum(d2, np.sum((verts - verts[nxt]) ** 2, axis=1))
    out = trimesh.Trimesh(vertices=verts[selected]).convex_hull
    return out if (out.is_watertight and out.is_convex and out.volume > 1e-12) else ch


def refine_concave_hull_parts(
    visual_mesh: trimesh.Trimesh,
    *,
    threshold: float = 0.010,
    resolution: int = 5000,
    mcts_iterations: int = 120,
    max_ch_vertex: int = 64,
    seed: int = 42,
) -> list[trimesh.Trimesh]:
    """Deterministic CoACD refinement preserving local concavities and flat support facets."""
    import coacd

    coacd.set_log_level("warn")
    raw_parts = coacd.run_coacd(
        coacd.Mesh(np.asarray(visual_mesh.vertices, dtype=np.float64), np.asarray(visual_mesh.faces, dtype=np.int32)),
        threshold=float(threshold),
        real_metric=True,
        resolution=int(resolution),
        mcts_iterations=int(mcts_iterations),
        decimate=False,
        seed=int(seed),
    )
    out: list[trimesh.Trimesh] = []
    for verts, faces in raw_parts:
        part = trimesh.Trimesh(verts, faces, process=False)
        if not (part.is_watertight and part.is_convex):
            part = part.convex_hull
        part = _simplify_convex_preserving_support_facets(part, max_verts=int(max_ch_vertex))
        if part.is_watertight and part.is_convex and part.volume > 1e-12:
            out.append(part)
    if not out:
        raise RuntimeError("CoACD refinement produced no valid convex parts")
    return out

