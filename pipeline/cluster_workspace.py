"""Immutable-baseline cluster workspace, asset lock, batch planner, receipts, and atomic release manager.

Supports adopting an existing verified task cluster (e.g., 6 completed Joint V3.1 episodes) into
a frozen read-only baseline (`batch b0000`, `release r0000`), and incrementally expanding it with
new raw `.mp4` videos (`b0001`, `b0002`, ...) with:
  - Content-addressed video deduplication (SHA-256) and deterministic episode ID allocation;
  - Strict frozen-asset locks covering Stage 0a upstream scene/canonical asset, Stage 0b metric
    `room_frame.json` + CoACD hulls, Stage 0c validated `RoomPackage`, physics priors, and
    parent Stage B checkpoint;
  - Per-episode stage receipts & quarantine isolation so one bad clip never blocks siblings;
  - Atomic `CURRENT` release promotion under advisory file locking.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from e2e_paths import REPO_ROOT, read_json, sha256_file, write_json

CLUSTER_SCHEMA = "human-data-gen-cluster/v1"
LOCK_SCHEMA = "human-data-gen-frozen-assets/v1"
BASELINE_SCHEMA = "human-data-gen-baseline/v1"
RELEASE_SCHEMA = "human-data-gen-release/v1"


def sha256_json(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _require_file(path: str | Path, label: str) -> Path:
    p = Path(path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Missing required {label}: {p}")
    return p


def _require_dir(path: str | Path, label: str) -> Path:
    p = Path(path).resolve()
    if not p.is_dir():
        raise FileNotFoundError(f"Missing required {label} directory: {p}")
    return p


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


@dataclass(frozen=True)
class TrainingSpec:
    strategy: str = "sharded_warmstart"  # "sharded_warmstart" | "joint_finetune" | "probe_only"
    max_shard_clips: int = 5
    probe_parent_first: bool = True
    init_actor_from_ema: bool = True
    init_critic: str = "keep"  # "keep" | "reset"
    init_mode: str = "full"  # "full" | "wm_only"
    policy_lr: float = 2e-4
    wm_lr: float = 2e-4
    lr_schedule: str = "policy_hold_cosine"
    lr_hold_frac: float = 0.70
    lr_min_ratio: float = 0.40
    max_iterations: int = 50001
    minutes: float = 120.0
    num_envs: int = 1024
    save_interval: int = 2500
    warmstart_norm_count_cap: float | None = None
    init_from: str | None = None
    min_train_shard_clips: int = 6

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "max_shard_clips": self.max_shard_clips,
            "probe_parent_first": self.probe_parent_first,
            "init_actor_from_ema": self.init_actor_from_ema,
            "init_critic": self.init_critic,
            "init_mode": self.init_mode,
            "policy_lr": self.policy_lr,
            "wm_lr": self.wm_lr,
            "lr_schedule": self.lr_schedule,
            "lr_hold_frac": self.lr_hold_frac,
            "lr_min_ratio": self.lr_min_ratio,
            "max_iterations": self.max_iterations,
            "minutes": self.minutes,
            "num_envs": self.num_envs,
            "save_interval": self.save_interval,
            "warmstart_norm_count_cap": self.warmstart_norm_count_cap,
            "init_from": self.init_from,
            "min_train_shard_clips": self.min_train_shard_clips,
        }


@dataclass(frozen=True)
class BatchRequest:
    batch_id: str
    videos: tuple[Path, ...] = ()
    explicit_inputs: dict[str, Path] = field(default_factory=dict)
    video_backend: str = "codex"
    video_model: str = "gpt-6.2-sol"
    video_effort: str = "max"
    gpus: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7)


class ClusterWorkspace:
    """Manages an immutable-baseline, incrementally expandable task cluster."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()

    @property
    def lock_file(self) -> Path:
        return self.root / ".cluster.lock"

    @property
    def cluster_json_path(self) -> Path:
        return self.root / "cluster.json"

    @property
    def assets_dir(self) -> Path:
        return self.root / "frozen_assets"

    @property
    def asset_lock_path(self) -> Path:
        return self.assets_dir / "lock.json"

    @property
    def current_path(self) -> Path:
        return self.root / "CURRENT"

    @contextlib.contextmanager
    def exclusive_lock(self) -> Iterator[None]:
        self.root.mkdir(parents=True, exist_ok=True)
        with self.lock_file.open("a+") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    @classmethod
    def open(cls, root: str | Path) -> "ClusterWorkspace":
        ws = cls(root)
        if not ws.cluster_json_path.is_file() or not ws.asset_lock_path.is_file():
            raise FileNotFoundError(
                f"Cluster workspace {ws.root} is not initialized; run `adopt` first."
            )
        return ws

    def meta(self) -> dict[str, Any]:
        return read_json(self.cluster_json_path)

    def asset_lock(self) -> dict[str, Any]:
        return read_json(self.asset_lock_path)

    def current_release_id(self) -> str:
        if not self.current_path.is_file():
            raise FileNotFoundError(f"Missing CURRENT release pointer in {self.root}")
        return self.current_path.read_text().strip()

    def current_dataset(self) -> dict[str, Any]:
        rid = self.current_release_id()
        return read_json(self.root / "releases" / rid / "dataset.json")

    def batch_dir(self, batch_id: str) -> Path:
        return self.root / "batches" / batch_id

    # ------------------------------------------------------------------
    # Adopt existing verified baseline (b0000 / r0000)
    # ------------------------------------------------------------------
    @classmethod
    def adopt(cls, root: str | Path, baseline_path: str | Path) -> "ClusterWorkspace":
        ws = cls(root)
        bpath = _require_file(baseline_path, "baseline manifest")
        spec = read_json(bpath)
        if spec.get("schema") != BASELINE_SCHEMA:
            raise ValueError(f"Unsupported baseline schema {spec.get('schema')!r}; expected {BASELINE_SCHEMA!r}")

        with ws.exclusive_lock():
            if ws.cluster_json_path.is_file():
                existing = read_json(ws.cluster_json_path)
                existing_lock = read_json(ws.asset_lock_path)
                if existing.get("baseline_source_sha256") == sha256_file(bpath):
                    ws.verify_frozen_assets(existing_lock)
                    return ws
                raise ValueError(
                    f"Cluster {ws.root} already adopted with a different baseline "
                    f"({existing.get('baseline_source_sha256')[:12]} vs {sha256_file(bpath)[:12]})"
                )

            ws._materialize_adopted_baseline(spec, bpath)
        return ws

    def _materialize_adopted_baseline(self, spec: dict[str, Any], bpath: Path) -> None:
        task_group = str(spec["task_group"])
        family = str(spec["family"])
        object_name = str(spec.get("object_name") or family)
        id_prefix = str(spec.get("id_prefix") or f"{task_group}_")

        # 1. Verify upstream Stage 0a frozen artifacts
        up = spec["upstream"]
        scene_json = _require_file(up["scene_json"], "upstream scene.json")
        scene_def = _require_file(up["scene_definition"], "upstream scene definition.json")
        anchor_manifest = _require_file(up["anchor_manifest"], "upstream anchor batch-environment manifest")
        object_outputs = _require_file(up["object_outputs"], "upstream P1 object outputs.json")
        asset_dir = _require_dir(up["asset_dir"], "upstream canonical asset_v001")
        canon_mesh = _require_file(asset_dir / "object" / "mesh_centered.obj", "canonical mesh_centered.obj")
        canon_asset_json = _require_file(asset_dir / "object" / "asset.json", "canonical asset.json")
        canon_calib = _require_file(asset_dir / "fit" / "calibration.json", "canonical calibration.json")
        canon_review = _require_file(asset_dir / "fit" / "review.json", "canonical review.json")
        shared_scale_json = _require_file(up["shared_scale_json"], "upstream shared_scale.json")

        # 2. Verify & copy Stage 0b frozen metric room_frame + object + CoACD hulls
        met = spec["metric"]
        room_frame_src = _require_file(met["room_frame_json"], "metric room_frame.json")
        rf_doc = read_json(room_frame_src)
        met_src_dir = room_frame_src.parent
        metric_dst = self.assets_dir / "metric"
        shutil.copytree(met_src_dir, metric_dst, dirs_exist_ok=True)
        # Rewrite local XML paths in copied environment.json so frozen_assets/metric is self-contained
        env_json_p = metric_dst / "environment.json"
        if env_json_p.is_file():
            env_entries = read_json(env_json_p)
            for item in env_entries:
                if item.get("xml"):
                    cand = metric_dst / Path(item["xml"]).name
                    if cand.is_file():
                        item["xml"] = str(cand.resolve())
            write_json(env_json_p, env_entries)
        metric_vis = _require_file(metric_dst / "object_visual.obj", "metric object_visual.obj")
        if sha256_file(metric_vis) != rf_doc["visual_sha256"]:
            raise ValueError(f"Metric visual_sha256 mismatch in {metric_dst}")
        hull_hashes = {}
        for pname in rf_doc["collision_part_names"]:
            hp = _require_file(metric_dst / "collision" / pname, f"CoACD hull {pname}")
            hull_hashes[pname] = sha256_file(hp)

        # 3. Verify & copy Stage 0c validated PBR RoomPackage
        room_src = _require_dir(spec["room_pkg_dir"], "validated RoomPackage")
        val_doc = read_json(_require_file(room_src / "room_validation.json", "room_validation.json"))
        if not val_doc.get("all_gates_passed"):
            raise ValueError(f"Refusing to adopt unvalidated RoomPackage {room_src}")
        room_dst = self.assets_dir / "room_pkg"
        shutil.copytree(room_src, room_dst, dirs_exist_ok=True)
        room_env_p = _require_file(room_dst / "environment.json", "room_pkg environment.json")
        room_env = read_json(room_env_p)
        for item in room_env:
            if item.get("xml"):
                cand = room_dst / Path(item["xml"]).name
                if cand.is_file():
                    item["xml"] = str(cand.resolve())
        write_json(room_env_p, room_env)

        # 4. Verify physics priors & base Stage B checkpoint
        priors_path = Path(spec.get("physics_priors") or (REPO_ROOT / "configs" / "visual_physics_priors.json")).resolve()
        _require_file(priors_path, "visual_physics_priors.json")

        base_b = spec["base_stage_b"]
        base_run_dir = _require_dir(base_b["run_dir"], "base Stage B run_dir")
        ckpt_tag = str(base_b["checkpoint"])
        ckpt_dir = _require_dir(base_run_dir / "checkpoints" / ckpt_tag, f"Stage B checkpoint {ckpt_tag}")
        wm_pt = _require_file(ckpt_dir / "world_model.pt", "world_model.pt")
        actor_pt = _require_file(ckpt_dir / "actor.pt", "actor.pt")
        actor_ema_pt = _require_file(ckpt_dir / "actor_ema.pt", "actor_ema.pt")
        critic_pt = ckpt_dir / "critic.pt"
        train_cfg_p = _require_file(base_run_dir / "train_config.json", "base train_config.json")

        # 5. Copy tiny upstream metadata snapshots into frozen_assets/upstream/
        up_dst = self.assets_dir / "upstream"
        up_dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(object_outputs, up_dst / "object_outputs.json")
        shutil.copy2(scene_json, up_dst / "scene.json")
        shutil.copy2(scene_def, up_dst / "definition.json")
        shutil.copy2(anchor_manifest, up_dst / "anchor_manifest.json")
        shutil.copy2(shared_scale_json, up_dst / "shared_scale.json")

        # 6. Verify every adopted baseline episode & build video SHA-256 index
        episodes_in = spec.get("episodes") or {}
        if not episodes_in:
            raise ValueError("Baseline manifest must contain at least one verified episode")

        video_index: dict[str, str] = {}
        adopted_rows: dict[str, dict[str, Any]] = {}
        adopted_vis_names: set[str] = set()
        max_num = 0
        for ep_id, row in sorted(episodes_in.items()):
            vid = _require_file(row["source_video"], f"{ep_id} source_video")
            vsha = sha256_file(vid)
            if vsha in video_index:
                raise ValueError(f"Duplicate source video bytes in baseline: {ep_id} matches {video_index[vsha]}")
            video_index[vsha] = ep_id
            if ep_id.startswith(id_prefix) and ep_id[len(id_prefix):].isdigit():
                max_num = max(max_num, int(ep_id[len(id_prefix):]))

            deliv = _require_file(row["delivery_json"], f"{ep_id} delivery_json")
            task_json = _require_file(row["task_json"], f"{ep_id} task_json")
            sa_rep = _require_file(row["stage_a_report"], f"{ep_id} stage_a_report")
            clip_json = _require_file(row["clip_json"], f"{ep_id} clip_json")
            clip_doc = read_json(clip_json)
            clip_vis = (clip_doc.get("object") or {}).get("visual_mesh")
            if clip_vis:
                adopted_vis_names.add(Path(str(clip_vis)).name)
            eval_s2 = _require_file(row["eval_s2_metrics"], f"{ep_id} eval_s2_metrics")
            eval_s3 = _require_file(row["eval_s3_metrics"], f"{ep_id} eval_s3_metrics")

            adopted_rows[ep_id] = {
                "episode_id": ep_id,
                "batch_id": "b0000",
                "origin": "adopted_baseline",
                "source_video": str(vid),
                "source_video_sha256": vsha,
                "delivery_json": str(deliv),
                "delivery_sha256": sha256_file(deliv),
                "task_json": str(task_json),
                "stage_a_report": str(sa_rep),
                "clip_json": str(clip_json),
                "clip_sha256": sha256_file(clip_json),
                "producer": {
                    "run_dir": str(base_run_dir),
                    "checkpoint": ckpt_tag,
                    "policy": str(base_b.get("policy", "learned_ema")),
                    "recipe": str(base_b.get("recipe", "universal_v3")),
                },
                "eval_evidence": {
                    "s2_metrics": str(eval_s2),
                    "s3_metrics": str(eval_s3),
                    "s2_rollout": str(eval_s2.with_name("rollout.npz")),
                    "s3_rollout": str(eval_s3.with_name("rollout.npz")),
                    "report_6axis": str(Path(base_b["report_6axis"]).resolve()) if base_b.get("report_6axis") else None,
                },
            }

        # Resolve optional UV-baked render visual mesh (must preserve bit-exact plant_fingerprint with adopted clips)
        explicit_vis_name = met.get("visual_mesh_name")
        if explicit_vis_name:
            render_vis = _require_file(metric_dst / str(explicit_vis_name), f"metric visual mesh {explicit_vis_name}")
        elif len(adopted_vis_names) == 1 and (metric_dst / next(iter(adopted_vis_names))).is_file():
            render_vis = (metric_dst / next(iter(adopted_vis_names))).resolve()
        else:
            render_vis = metric_vis

        # 7. Write immutable asset lock
        lock_doc: dict[str, Any] = {
            "schema": LOCK_SCHEMA,
            "created_at": time.time(),
            "task_group": task_group,
            "family": family,
            "object_name": object_name,
            "upstream": {
                "object_outputs": str((up_dst / "object_outputs.json").resolve()),
                "object_outputs_sha256": sha256_file(up_dst / "object_outputs.json"),
                "scene_json": str(scene_json),
                "scene_json_copy": str((up_dst / "scene.json").resolve()),
                "scene_sha256": sha256_file(scene_json),
                "scene_definition": str(scene_def),
                "scene_definition_copy": str((up_dst / "definition.json").resolve()),
                "anchor_manifest": str(anchor_manifest),
                "anchor_manifest_copy": str((up_dst / "anchor_manifest.json").resolve()),
                "asset_dir": str(asset_dir),
                "canonical_mesh": str(canon_mesh),
                "canonical_mesh_sha256": sha256_file(canon_mesh),
                "canonical_asset_json": str(canon_asset_json),
                "canonical_calibration": str(canon_calib),
                "canonical_review": str(canon_review),
                "asset_audit": str((asset_dir.parent / "audit" / "audit.json").resolve()) if (asset_dir.parent / "audit" / "audit.json").is_file() else None,
                "shared_scale_json": str(shared_scale_json),
                "shared_scale_copy": str((up_dst / "shared_scale.json").resolve()),
                "shared_scale_value": float(read_json(canon_calib)["size"]["shared"]),
                "parent_batch_root": str(Path(up["parent_batch_root"]).resolve()) if up.get("parent_batch_root") else None,
            },
            "metric": {
                "shared_dir": str(metric_dst.resolve()),
                "room_frame_json": str((metric_dst / "room_frame.json").resolve()),
                "room_frame_sha256": sha256_file(metric_dst / "room_frame.json"),
                "object_visual_obj": str(metric_vis.resolve()),
                "visual_sha256": sha256_file(metric_vis),
                "render_visual_obj": str(render_vis.resolve()),
                "render_visual_sha256": sha256_file(render_vis),
                "collision_part_names": list(rf_doc["collision_part_names"]),
                "collision_part_sha256": hull_hashes,
                "s_room": float(rf_doc["s_room"]),
                "R_room": rf_doc["R_room"],
                "t_room": rf_doc["t_room"],
                "mesh_metric_scale": float(rf_doc["mesh_metric_scale"]),
                "environment_json": str(env_json_p.resolve()),
            },
            "room_pkg": {
                "room_dir": str(room_dst.resolve()),
                "source_room_dir": str(room_src),
                "environment_json": str(room_env_p.resolve()),
                "aesthetics_json": str((room_dst / "aesthetics.json").resolve()),
                "validation_json": str((room_dst / "room_validation.json").resolve()),
                "validation_sha256": sha256_file(room_dst / "room_validation.json"),
            },
            "physics": {
                "priors_path": str(priors_path),
                "priors_sha256": sha256_file(priors_path),
            },
            "base_stage_b": {
                "run_dir": str(base_run_dir),
                "train_config_json": str(train_cfg_p),
                "checkpoint": ckpt_tag,
                "checkpoint_dir": str(ckpt_dir),
                "policy": str(base_b.get("policy", "learned_ema")),
                "recipe": str(base_b.get("recipe", "universal_v3")),
                "world_model_sha256": sha256_file(wm_pt),
                "actor_sha256": sha256_file(actor_pt),
                "actor_ema_sha256": sha256_file(actor_ema_pt),
                "critic_sha256": sha256_file(critic_pt) if critic_pt.is_file() else None,
            },
        }
        lock_doc["lock_sha256"] = sha256_json(lock_doc)
        write_json(self.asset_lock_path, lock_doc)

        # 8. Write cluster.json, b0000 baseline, r0000 release, and CURRENT pointer
        cluster_doc = {
            "schema": CLUSTER_SCHEMA,
            "created_at": time.time(),
            "cluster_id": str(spec.get("cluster_id") or self.root.name),
            "task_group": task_group,
            "family": family,
            "object_name": object_name,
            "id_prefix": id_prefix,
            "id_width": int(spec.get("id_width", 2)),
            "next_index": max_num + 1,
            "lock_sha256": lock_doc["lock_sha256"],
            "baseline_source": str(bpath),
            "baseline_source_sha256": sha256_file(bpath),
            "video_index": video_index,
            "reserved_ids": {ep_id: vsha for vsha, ep_id in video_index.items()},
        }
        write_json(self.cluster_json_path, cluster_doc)

        b0_dir = self.batch_dir("b0000")
        b0_dir.mkdir(parents=True, exist_ok=True)
        write_json(b0_dir / "baseline.json", spec)

        rel0 = {
            "schema": RELEASE_SCHEMA,
            "release_id": "r0000",
            "parent_release_id": None,
            "batch_id": "b0000",
            "created_at": time.time(),
            "cluster_id": cluster_doc["cluster_id"],
            "task_group": task_group,
            "family": family,
            "lock_sha256": lock_doc["lock_sha256"],
            "episode_count": len(adopted_rows),
            "episodes": adopted_rows,
            "front_view_mp4": str(Path(spec["front_view_mp4"]).resolve()) if spec.get("front_view_mp4") else None,
        }
        write_json(self.root / "releases" / "r0000" / "dataset.json", rel0)
        _atomic_write_text(self.current_path, "r0000\n")

        for d in ("tasks_shared", "stage_a_v3", "clips", "models", "eval"):
            (self.root / d).mkdir(parents=True, exist_ok=True)

    def verify_frozen_assets(self, lock_doc: dict[str, Any] | None = None) -> dict[str, Any]:
        doc = lock_doc or self.asset_lock()
        if not doc.get("lock_sha256"):
            raise ValueError("Frozen lock.json missing required 'lock_sha256' digest")
        expected_lock_h = sha256_json({k: v for k, v in doc.items() if k != "lock_sha256"})
        if doc["lock_sha256"] != expected_lock_h:
            raise ValueError(
                f"Frozen lock.json self-digest mismatch: {str(doc['lock_sha256'])[:12]} != {expected_lock_h[:12]}"
            )
        if self.cluster_json_path.is_file():
            adopted_lock_h = read_json(self.cluster_json_path).get("lock_sha256")
            if adopted_lock_h and doc["lock_sha256"] != adopted_lock_h:
                raise ValueError(
                    f"Frozen lock.json digest {str(doc['lock_sha256'])[:12]} != cluster.json lock_sha256 {str(adopted_lock_h)[:12]}"
                )
        checks = [
            (doc["upstream"]["scene_json"], doc["upstream"]["scene_sha256"], "upstream scene.json"),
            (doc["upstream"]["canonical_mesh"], doc["upstream"]["canonical_mesh_sha256"], "canonical mesh"),
            (doc["metric"]["room_frame_json"], doc["metric"]["room_frame_sha256"], "metric room_frame.json"),
            (doc["metric"]["object_visual_obj"], doc["metric"]["visual_sha256"], "metric object_visual.obj"),
            (doc["room_pkg"]["validation_json"], doc["room_pkg"]["validation_sha256"], "room_validation.json"),
            (doc["physics"]["priors_path"], doc["physics"]["priors_sha256"], "visual_physics_priors.json"),
            (str(Path(doc["base_stage_b"]["checkpoint_dir"]) / "world_model.pt"), doc["base_stage_b"]["world_model_sha256"], "base world_model.pt"),
            (str(Path(doc["base_stage_b"]["checkpoint_dir"]) / "actor_ema.pt"), doc["base_stage_b"]["actor_ema_sha256"], "base actor_ema.pt"),
        ]
        if doc["metric"].get("render_visual_obj") and doc["metric"].get("render_visual_sha256"):
            checks.append((doc["metric"]["render_visual_obj"], doc["metric"]["render_visual_sha256"], "metric render visual mesh"))
        for path_s, expected, label in checks:
            p = _require_file(path_s, label)
            actual = sha256_file(p)
            if actual != expected:
                raise ValueError(f"Frozen asset digest mismatch for {label} ({p}): {actual[:12]} != {expected[:12]}")
        for pname, expected in doc["metric"]["collision_part_sha256"].items():
            hp = _require_file(Path(doc["metric"]["shared_dir"]) / "collision" / pname, f"hull {pname}")
            if sha256_file(hp) != expected:
                raise ValueError(f"Frozen CoACD hull digest mismatch for {pname}")
        return doc

    # ------------------------------------------------------------------
    # Batch intake & idempotent planning
    # ------------------------------------------------------------------
    def plan_batch(
        self,
        request: BatchRequest,
        training: TrainingSpec | None = None,
        *,
        allow_upgrade: bool = False,
    ) -> dict[str, Any]:
        """Register incoming videos by byte SHA-256 and emit a deterministic, idempotent batch plan."""
        training = training or TrainingSpec()
        with self.exclusive_lock():
            lock_doc = self.verify_frozen_assets()
            meta = self.meta()
            cur_rel = self.current_release_id()
            cur_ds = read_json(self.root / "releases" / cur_rel / "dataset.json")
            published_eps = set(cur_ds["episodes"].keys())

            video_index: dict[str, str] = dict(meta["video_index"])
            reserved_ids: dict[str, str] = dict(meta["reserved_ids"])
            id_prefix = str(meta["id_prefix"])
            id_width = int(meta["id_width"])
            next_idx = int(meta["next_index"])

            # Normalize inputs deterministically by (explicit_id or sha256)
            normalized: list[tuple[str | None, Path, str]] = []
            seen_in_req: dict[str, str] = {}
            for ep_id, vp in sorted(request.explicit_inputs.items()):
                p = _require_file(vp, f"input video {ep_id}")
                vsha = sha256_file(p)
                if ep_id in reserved_ids and reserved_ids[ep_id] != vsha:
                    raise ValueError(
                        f"Episode ID conflict for {ep_id!r}: already bound to sha256 {reserved_ids[ep_id][:12]}, "
                        f"cannot rebind to {p} ({vsha[:12]})"
                    )
                if vsha in video_index and video_index[vsha] != ep_id:
                    raise ValueError(
                        f"Video {p} ({vsha[:12]}) is already registered under episode ID {video_index[vsha]!r}, "
                        f"cannot also bind to {ep_id!r}"
                    )
                if vsha in seen_in_req and seen_in_req[vsha] != ep_id:
                    raise ValueError(f"Duplicate video bytes mapped to two IDs in request: {seen_in_req[vsha]} and {ep_id}")
                seen_in_req[vsha] = ep_id
                normalized.append((ep_id, p, vsha))

            # Deduplicate globbed --videos in deterministic order (sorted by filename then sha256)
            unnamed_rows: list[tuple[Path, str]] = []
            for vp in sorted({Path(v).resolve() for v in request.videos}, key=lambda x: (x.name, str(x))):
                p = _require_file(vp, "input video")
                vsha = sha256_file(p)
                if vsha in seen_in_req:
                    continue
                seen_in_req[vsha] = ""
                unnamed_rows.append((p, vsha))

            for p, vsha in unnamed_rows:
                normalized.append((None, p, vsha))

            # If batch already had a saved request and caller passes empty videos (e.g. resume with new strategy)
            bdir = self.batch_dir(request.batch_id)
            req_path = bdir / "request.json"
            if not normalized and req_path.is_file():
                prev_req = read_json(req_path)
                for row in prev_req["requested_videos"]:
                    p = _require_file(row["source_video"], f"saved input video {row['episode_id']}")
                    actual_sha = sha256_file(p)
                    if actual_sha != row["sha256"]:
                        raise ValueError(
                            f"Saved video {p} changed bytes since batch request "
                            f"({actual_sha[:12]} != {row['sha256'][:12]})"
                        )
                    normalized.append((row["episode_id"], p, actual_sha))

            if not normalized:
                raise ValueError(f"Batch {request.batch_id}: no input videos supplied and no prior request.json found")

            already_published: list[dict[str, Any]] = []
            new_items: list[dict[str, Any]] = []
            requested_records: list[dict[str, Any]] = []

            for explicit_id, p, vsha in normalized:
                if vsha in video_index:
                    ep_id = video_index[vsha]
                else:
                    if explicit_id is not None:
                        ep_id = explicit_id
                        if ep_id.startswith(id_prefix) and ep_id[len(id_prefix):].isdigit():
                            next_idx = max(next_idx, int(ep_id[len(id_prefix):]) + 1)
                    else:
                        while True:
                            cand = f"{id_prefix}{next_idx:0{id_width}d}"
                            next_idx += 1
                            if cand not in reserved_ids:
                                ep_id = cand
                                break
                    video_index[vsha] = ep_id
                    reserved_ids[ep_id] = vsha

                rec = {"episode_id": ep_id, "source_video": str(p), "sha256": vsha}
                requested_records.append(rec)
                if ep_id in published_eps:
                    is_baseline = cur_ds["episodes"][ep_id].get("origin") == "adopted_baseline"
                    if allow_upgrade and not is_baseline:
                        new_items.append({**rec, "is_upgrade": True})
                    else:
                        already_published.append(rec)
                else:
                    new_items.append({**rec, "is_upgrade": False})

            # Persist updated ID reservations under lock
            meta["video_index"] = video_index
            meta["reserved_ids"] = reserved_ids
            meta["next_index"] = next_idx
            write_json(self.cluster_json_path, meta)

            bdir.mkdir(parents=True, exist_ok=True)
            for sub in ("receipts", "quarantine", "harness_0a"):
                (bdir / sub).mkdir(parents=True, exist_ok=True)

            req_doc = {
                "batch_id": request.batch_id,
                "parent_release_id": cur_rel,
                "lock_sha256": lock_doc["lock_sha256"],
                "requested_videos": requested_records,
                "video_backend": request.video_backend,
                "video_model": request.video_model,
                "video_effort": request.video_effort,
                "gpus": list(request.gpus),
                "training": training.to_dict(),
                "updated_at": time.time(),
            }
            write_json(req_path, req_doc)

            # Inspect existing receipts for each new item to compute pending work
            stages = ("reconstruct_0a", "package_0b", "room_0c", "stage_a_v3", "bridge_pack")
            plan_items = []
            for rec in sorted(new_items, key=lambda r: r["episode_id"]):
                ep_id = rec["episode_id"]
                q_path = bdir / "quarantine" / f"{ep_id}.json"
                done_stages = [
                    st for st in stages
                    if self.has_valid_receipt(request.batch_id, ep_id, st, rec["sha256"], lock_doc["lock_sha256"])
                ]
                pending_stages = [st for st in stages if st not in done_stages]
                plan_items.append({
                    **rec,
                    "done_stages": done_stages,
                    "pending_stages": pending_stages,
                    "quarantined": q_path.is_file(),
                })

            plan_doc = {
                "batch_id": request.batch_id,
                "parent_release_id": cur_rel,
                "lock_sha256": lock_doc["lock_sha256"],
                "strategy": training.strategy,
                "already_published_count": len(already_published),
                "already_published": [r["episode_id"] for r in already_published],
                "new_episode_count": len(plan_items),
                "new_episodes": [r["episode_id"] for r in plan_items],
                "items": plan_items,
            }
            write_json(bdir / "plan.json", plan_doc)
            return plan_doc

    # ------------------------------------------------------------------
    # Receipts & Quarantine
    # ------------------------------------------------------------------
    def _receipt_path(self, batch_id: str, ep_id: str, stage: str) -> Path:
        return self.batch_dir(batch_id) / "receipts" / f"{ep_id}.{stage}.json"

    def record_receipt(
        self,
        batch_id: str,
        ep_id: str,
        stage: str,
        *,
        video_sha256: str,
        lock_sha256: str,
        outputs: dict[str, str],
        metrics: dict[str, Any] | None = None,
    ) -> Path:
        output_hashes: dict[str, str] = {}
        for key, path_s in outputs.items():
            p = _require_file(path_s, f"{ep_id}/{stage} output {key}")
            output_hashes[key] = sha256_file(p)
        doc = {
            "episode_id": ep_id,
            "stage": stage,
            "batch_id": batch_id,
            "video_sha256": video_sha256,
            "lock_sha256": lock_sha256,
            "outputs": {k: str(Path(v).resolve()) for k, v in outputs.items()},
            "output_sha256": output_hashes,
            "metrics": metrics or {},
            "completed_at": time.time(),
        }
        rp = self._receipt_path(batch_id, ep_id, stage)
        write_json(rp, doc)
        # Clear any stale quarantine record for this stage once succeeded
        qp = self.batch_dir(batch_id) / "quarantine" / f"{ep_id}.json"
        if qp.is_file() and read_json(qp).get("stage") == stage:
            qp.unlink()
        return rp

    def read_receipt(self, batch_id: str, ep_id: str, stage: str) -> dict[str, Any] | None:
        rp = self._receipt_path(batch_id, ep_id, stage)
        return read_json(rp) if rp.is_file() else None

    def has_valid_receipt(
        self,
        batch_id: str,
        ep_id: str,
        stage: str,
        video_sha256: str,
        lock_sha256: str,
    ) -> bool:
        doc = self.read_receipt(batch_id, ep_id, stage)
        if not doc:
            return False
        if doc.get("video_sha256") != video_sha256 or doc.get("lock_sha256") != lock_sha256:
            return False
        for key, path_s in (doc.get("outputs") or {}).items():
            p = Path(path_s)
            if not p.is_file():
                return False
            expected = (doc.get("output_sha256") or {}).get(key)
            if expected and sha256_file(p) != expected:
                return False
        return True

    def quarantine_episode(
        self,
        batch_id: str,
        ep_id: str,
        stage: str,
        reason: str,
        evidence: dict[str, Any] | None = None,
    ) -> Path:
        qp = self.batch_dir(batch_id) / "quarantine" / f"{ep_id}.json"
        doc = {
            "episode_id": ep_id,
            "batch_id": batch_id,
            "stage": stage,
            "reason": reason,
            "evidence": evidence or {},
            "quarantined_at": time.time(),
        }
        write_json(qp, doc)
        return qp

    def list_quarantined(self, batch_id: str) -> dict[str, dict[str, Any]]:
        qdir = self.batch_dir(batch_id) / "quarantine"
        if not qdir.is_dir():
            return {}
        return {p.stem: read_json(p) for p in sorted(qdir.glob("*.json"))}

    # ------------------------------------------------------------------
    # Atomic release publication
    # ------------------------------------------------------------------
    def publish_release(
        self,
        release_id: str,
        *,
        expected_parent: str,
        batch_id: str,
        new_episodes: dict[str, dict[str, Any]],
        front_view_mp4: str | Path | None = None,
        staged_front_view_mp4: str | Path | None = None,
        metadata: dict[str, Any] | None = None,
        allow_upgrade: bool = False,
    ) -> dict[str, Any]:
        """Atomically publish a new merged dataset release (parent episodes by ref + verified new/upgraded rows)."""
        with self.exclusive_lock():
            cur = self.current_release_id()
            if cur != expected_parent:
                raise RuntimeError(
                    f"Stale release parent: expected {expected_parent!r}, but CURRENT is {cur!r}; replan merge."
                )
            rel_dir = self.root / "releases" / release_id
            if (rel_dir / "dataset.json").exists():
                raise ValueError(f"Release {release_id!r} already exists; releases are immutable")

            lock_doc = self.verify_frozen_assets()
            parent_ds = read_json(self.root / "releases" / cur / "dataset.json")
            merged = dict(parent_ds["episodes"])
            added_eps: list[str] = []
            upgraded_eps: list[str] = []
            for ep_id, row in sorted(new_episodes.items()):
                if ep_id in merged:
                    if not allow_upgrade:
                        raise ValueError(f"Refusing to overwrite existing published episode {ep_id!r}")
                    if merged[ep_id].get("origin") == "adopted_baseline":
                        raise ValueError(f"Refusing to overwrite immutable adopted_baseline episode {ep_id!r}")
                    ev_new = row.get("eval_evidence")
                    v1_new = ev_new.get("val_s1_stats") if isinstance(ev_new, dict) else None
                    if (
                        not isinstance(v1_new, dict)
                        or not v1_new
                        or not any(
                            isinstance(v1_new.get(k), (int, float)) and not isinstance(v1_new.get(k), bool)
                            for k in ("stable_sr", "sr")
                        )
                    ):
                        raise ValueError(
                            f"Refusing metrics-free upgrade for episode {ep_id!r}: missing finite eval_evidence.val_s1_stats"
                        )
                    upgraded_eps.append(ep_id)
                else:
                    added_eps.append(ep_id)
                # Verify critical artifact paths exist on disk before promotion
                for key in ("source_video", "delivery_json", "task_json", "stage_a_report", "clip_json"):
                    if row.get(key):
                        _require_file(row[key], f"release {release_id} {ep_id}.{key}")
                merged[ep_id] = row

            if staged_front_view_mp4 is not None and front_view_mp4 is not None:
                staged_p = _require_file(staged_front_view_mp4, f"staged release MP4 {release_id}")
                target_mp4 = Path(front_view_mp4).resolve()
                target_mp4.parent.mkdir(parents=True, exist_ok=True)
                os.replace(staged_p, target_mp4)

            rel_doc = {
                "schema": RELEASE_SCHEMA,
                "release_id": release_id,
                "parent_release_id": cur,
                "batch_id": batch_id,
                "created_at": time.time(),
                "cluster_id": parent_ds["cluster_id"],
                "task_group": parent_ds["task_group"],
                "family": parent_ds["family"],
                "lock_sha256": lock_doc["lock_sha256"],
                "episode_count": len(merged),
                "added_episodes": added_eps,
                "upgraded_episodes": upgraded_eps,
                "episodes": merged,
                "front_view_mp4": str(Path(front_view_mp4).resolve()) if front_view_mp4 else None,
                "metadata": metadata or {},
            }
            rel_dir.mkdir(parents=True, exist_ok=True)
            write_json(rel_dir / "dataset.json", rel_doc)
            _atomic_write_text(self.current_path, f"{release_id}\n")
            return rel_doc
