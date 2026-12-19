"""Export validated monocular/multi-video reconstruction deliveries as a unified cluster handoff."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

REQUIRED_EXPORT_KEYS: tuple[str, ...] = (
    "human",
    "object",
    "human_hands",
    "contact_targets",
    "contact_semantics",
    "dynamics",
)


from .common import sha256 as _sha256_file


def validate_delivery_bundle(
    delivery_json: str | Path,
    *,
    expected_mesh_sha256: str | None = None,
) -> dict[str, Any]:
    """Verify a `delivery.json` bundle has all required motion, contact, dynamics, video, mesh, and registration files."""
    dpath = Path(delivery_json).resolve()
    if not dpath.is_file():
        raise FileNotFoundError(f"Missing delivery manifest: {dpath}")
    doc = json.loads(dpath.read_text())

    exports = doc.get("exports") or {}
    missing = [k for k in REQUIRED_EXPORT_KEYS if not exports.get(k, {}).get("path")]
    if missing:
        raise ValueError(f"{dpath}: missing export entries {missing}")
    for key in REQUIRED_EXPORT_KEYS:
        ep_file = Path(exports[key]["path"])
        if not ep_file.is_file():
            raise FileNotFoundError(f"{dpath}: export {key} file not found: {ep_file}")

    res_vid = Path(((doc.get("videos") or {}).get("result") or {}).get("path", ""))
    if not res_vid.is_file():
        raise FileNotFoundError(f"{dpath}: result video file not found: {res_vid}")

    reg_path = Path((doc.get("registration") or {}).get("path", ""))
    if not reg_path.is_file():
        raise FileNotFoundError(f"{dpath}: registration file not found: {reg_path}")

    mesh_path = Path((doc.get("mesh") or {}).get("path", ""))
    if not mesh_path.is_file():
        raise FileNotFoundError(f"{dpath}: object mesh file not found: {mesh_path}")
    if expected_mesh_sha256 and _sha256_file(mesh_path) != expected_mesh_sha256:
        raise ValueError(
            f"{dpath}: canonical mesh sha256 mismatch ({_sha256_file(mesh_path)[:12]} != {expected_mesh_sha256[:12]})"
        )

    src_path = Path((doc.get("source") or {}).get("path", ""))
    if not src_path.is_file():
        raise FileNotFoundError(f"{dpath}: source video file not found: {src_path}")

    return doc


def discover_latest_deliveries(search_roots: list[Path]) -> dict[str, Path]:
    """Discover accepted episode deliveries from batch pipeline state first (handling r2/r3 revisions
    and rejecting superseded/unaccepted attempts), falling back to legacy directory scan."""
    by_ep: dict[str, list[Path]] = {}
    for root in search_roots:
        r = Path(root).resolve()
        if r.is_file() and r.name == "delivery.json":
            ep_id = r.parents[3].name if len(r.parents) >= 4 else r.parent.name
            by_ep.setdefault(ep_id, []).append(r)
            continue
        if not r.is_dir():
            continue
        state_p = r / "pipeline" / "state.json"
        if state_p.is_file() and (r / "batch.json").is_file():
            state = json.loads(state_p.read_text())
            v_items = (state.get("stages") or {}).get("video", {}).get("items") or {}
            for ep_id, rec in sorted(v_items.items()):
                if rec.get("status") != "accepted" or not rec.get("attempts"):
                    continue
                out_p = Path(rec["attempts"][-1]["dir"]) / "outputs.json"
                if not out_p.is_file():
                    continue
                deliv_s = json.loads(out_p.read_text()).get("delivery")
                if deliv_s and Path(deliv_s).is_file():
                    by_ep.setdefault(ep_id, []).append(Path(deliv_s).resolve())
            continue
        for dfile in sorted(r.glob("**/video_task/deliveries/*/delivery.json")):
            parts = dfile.parts
            if "videos" in parts:
                v_idx = parts.index("videos")
                ep_id = parts[v_idx + 1] if v_idx + 1 < len(parts) else dfile.parents[3].name
            else:
                ep_id = dfile.parents[3].name
            by_ep.setdefault(ep_id, []).append(dfile.resolve())
    return {ep: sorted(cands)[-1] for ep, cands in sorted(by_ep.items()) if cands}


def discover_shared_scene(search_roots: list[Path]) -> Path | None:
    """Locate the latest `shared_environment/scene.json` across candidate batch directories."""
    found: list[Path] = []
    for root in search_roots:
        r = Path(root).resolve()
        if r.is_file() and r.name == "scene.json":
            return r
        if r.is_dir():
            found.extend(sorted(r.glob("**/shared_environment/scene.json")))
    if not found:
        return None
    found.sort(key=lambda p: p.stat().st_mtime_ns)
    return found[-1].resolve()


def discover_batch_kinematics(
    search_roots: list[Path],
    deliveries_by_ep: dict[str, str | Path] | None = None,
) -> dict[str, Any] | None:
    """Locate the latest `object-kinematics/v1` record from pipeline seeds outputs, asset sidecar, or delivery mesh."""
    for root in search_roots:
        r = Path(root).resolve()
        if not r.is_dir():
            continue
        state_p = r / "pipeline" / "state.json"
        if state_p.is_file():
            state = json.loads(state_p.read_text())
            s_items = (state.get("stages") or {}).get("seeds", {}).get("items") or {}
            rec = s_items.get("batch") or {}
            attempts = rec.get("attempts") or []
            if attempts:
                out_p = Path(attempts[-1]["dir"]) / "outputs.json"
                if out_p.is_file():
                    kin_p = json.loads(out_p.read_text()).get("kinematics")
                    if kin_p and Path(kin_p).is_file():
                        return json.loads(Path(kin_p).read_text())
        for kf in sorted(r.glob("**/kinematics/kinematics.json")):
            return json.loads(kf.read_text())
    for d_raw in (deliveries_by_ep or {}).values():
        d_path = Path(d_raw).resolve()
        if not d_path.is_file():
            continue
        doc = json.loads(d_path.read_text())
        mesh_p = Path((doc.get("mesh") or {}).get("path", ""))
        sidecar = mesh_p.parent / "kinematics.json"
        if sidecar.is_file():
            return json.loads(sidecar.read_text())
    return None


def export_cluster_handoff(
    out_path: str | Path,
    *,
    task_group: str,
    family: str,
    shared_scene: str | Path,
    deliveries_by_ep: dict[str, str | Path],
    object_name: str | None = None,
    mass_kg: float = 0.80,
    coacd_threshold: float = 0.05,
    intents: dict[str, str] | None = None,
    expected_scene_sha256: str | None = None,
    expected_mesh_sha256: str | None = None,
    kinematics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate all episode deliveries and write a portable `cluster_handoff.json` for downstream control."""
    scene_p = Path(shared_scene).resolve()
    if not scene_p.is_file():
        raise FileNotFoundError(f"Shared environment scene.json not found: {scene_p}")
    if expected_scene_sha256 and _sha256_file(scene_p) != expected_scene_sha256:
        raise ValueError(
            f"Shared scene sha256 mismatch ({_sha256_file(scene_p)[:12]} != {expected_scene_sha256[:12]})"
        )
    if not deliveries_by_ep:
        raise ValueError("No episode deliveries provided for cluster handoff")

    obj_id = object_name or family
    episodes_out: dict[str, dict[str, Any]] = {}
    for ep_id, d_raw in sorted(deliveries_by_ep.items()):
        d_path = Path(d_raw).resolve()
        doc = validate_delivery_bundle(d_path, expected_mesh_sha256=expected_mesh_sha256)
        default_intent = f"Bimanual {obj_id} loco-manipulation episode ({ep_id})."
        ep_intent = (intents or {}).get(ep_id) or doc.get("intent") or default_intent
        episodes_out[ep_id] = {
            "task_group": task_group,
            "delivery_json": str(d_path),
            "deliveries_dir": str(d_path.parent.parent),
            "source_video": str(Path(doc["source"]["path"]).resolve()),
            "intent": str(ep_intent),
        }

    kin_doc = kinematics if kinematics is not None else discover_batch_kinematics([], deliveries_by_ep)
    handoff = {
        "schema": "obj-human-to-robot-cluster/v1",
        "task_group": task_group,
        "family": family,
        "object_name": obj_id,
        "mass_kg": float(mass_kg),
        "coacd_threshold": float(coacd_threshold),
        "shared_scene": str(scene_p),
        **({"kinematics": kin_doc} if kin_doc is not None else {}),
        "episode_count": len(episodes_out),
        "episodes": episodes_out,
    }
    out_p = Path(out_path).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(handoff, ensure_ascii=False, indent=2) + "\n")
    return handoff
