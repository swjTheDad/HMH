"""Centralized repository-relative paths, dynamic suite discovery, and runtime environments."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_PARENT = REPO_ROOT.parent
HUMAN2ROBOT_DIR = REPO_ROOT if (REPO_ROOT / "src/human2robot").is_dir() else (REPO_ROOT / "human2robot")
SUPERMIMIC_DIR = REPO_ROOT / "supermimic"
SUPERMIMIC_SRC = SUPERMIMIC_DIR / "src"
CONFIGS_DIR = REPO_ROOT / "configs"
PIPELINE_DIR = REPO_ROOT / "pipeline"


def _resolve_path_env(env_key: str, candidates: tuple[Path, ...], fallback: Path | str) -> Path:
    val = os.environ.get(env_key, "").strip()
    if val:
        return Path(val)
    for cand in candidates:
        if cand.exists():
            return cand
    return Path(fallback)


def _resolve_bin_env(env_key: str, candidates: tuple[Path, ...], fallback: str) -> str:
    val = os.environ.get(env_key, "").strip()
    if val:
        return val
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    found = shutil.which(fallback)
    return found if found else fallback


_DATA_ROOT = Path(os.environ.get("HMH_DATA_ROOT", "") or (REPO_ROOT / "data"))
_CKPT_ROOT = Path(os.environ["CKPT_DATA_ROOT"]) if os.environ.get("CKPT_DATA_ROOT") else (REPO_ROOT / "ckpt_data")

A3_DERIVED_DIR = _resolve_path_env(
    "A3_DERIVED_DIR",
    (
        _CKPT_ROOT / "robot_and_rl_ckpts" / "agibot_a3_derived_v1",
        _DATA_ROOT / "assets" / "agibot_a3" / "derived_v1",
        REPO_ROOT / "assets" / "agibot_a3" / "derived_v1",
    ),
    _DATA_ROOT / "assets" / "agibot_a3" / "derived_v1",
)
HARNESS_ROOT = _resolve_path_env(
    "A3_HARNESS_ROOT",
    (
        REPO_ROOT / "video_recon",
        REPO_ROOT / "work",
    ),
    REPO_ROOT / "work",
)
UPSTREAM_RETARGET_CODE = _resolve_path_env(
    "OBJ_RETARGET_CODE_DIR",
    (
        REPO_ROOT / "video_recon",
    ),
    REPO_ROOT / "video_recon",
)
CARI4D_PYTHON = _resolve_bin_env(
    "CARI4D_PYTHON",
    (
        REPO_ROOT / "video_recon/.venv/bin/python",
        Path.home() / "miniconda3/envs/cari4d/bin/python",
        Path.home() / "anaconda3/envs/cari4d/bin/python",
    ),
    sys.executable,
)
H2R_PYTHON = _resolve_bin_env(
    "H2R_PYTHON",
    (
        REPO_ROOT / ".venv/bin/python",
    ),
    sys.executable,
)
RL_PYTHON = _resolve_bin_env(
    "A3_RL_PYTHON",
    (
        REPO_ROOT / ".venv-rl/bin/python",
        REPO_ROOT / "supermimic/.venv/bin/python",
    ),
    os.environ.get("SM_PYTHON", sys.executable),
)
SM_PYTHON = _resolve_bin_env(
    "SM_PYTHON",
    (
        REPO_ROOT / "supermimic/.venv/bin/python",
        REPO_ROOT / ".venv-rl/bin/python",
    ),
    sys.executable,
)
TORCHRUN_BIN = _resolve_bin_env(
    "TORCHRUN_BIN",
    (
        Path(SM_PYTHON).parent / "torchrun",
    ),
    "torchrun",
)

def read_json(path: Path | str):
    return json.loads(Path(path).read_text())


def write_json(path: Path | str, value) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(p)


def sha256_file(path: Path | str) -> str:
    with Path(path).open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def discover_suites(work_root: Path | str | None = None) -> dict[str, list[str]]:
    """Discover `{family: [episode_ids]}` dynamically from `tasks_shared/manifest.json` or `A3_CLUSTER_HANDOFF`."""
    wroot = Path(work_root) if work_root is not None else Path(os.environ.get("A3_E2E_WORK_ROOT", str(REPO_ROOT / "work")))
    tasks_dir = Path(os.environ.get("A3_TASKS_DIR", str(wroot / "tasks_shared")))

    manifest_p = tasks_dir / "manifest.json"
    manifest = read_json(manifest_p) if manifest_p.is_file() else {}
    episodes = sorted(set(manifest) | {task.parent.name for task in tasks_dir.glob("*/task.json")})
    physical_groups = {}
    asset_hashes = {}
    for ep in episodes:
        if Path(ep).name != ep or ep in (".", ".."):
            raise ValueError(f"Invalid episode directory {ep!r}")
        task_path = tasks_dir / ep / "task.json"
        item = manifest.get(ep)
        family = item.get("family") if isinstance(item, dict) else None
        task = read_json(task_path) if task_path.is_file() else {}
        obj = task.get("object", {})
        if not family:
            provenance = task_path.parent / "input_provenance.json"
            family = read_json(provenance).get("family") if provenance.is_file() else None
            family = family or obj.get("name")
        if not family:
            raise ValueError(f"Missing asset metadata for {ep}")
        # A single vectorized scene can batch motion tracks only when its static
        # room, rigid object and material properties agree. Preserve family labels
        # as prior keys even if one collection spans multiple rooms.
        files = [obj[k] for k in ("visual_mesh", "xml") if obj.get(k)] + list(obj.get("collision_meshes", ()))
        for file in files:
            if file not in asset_hashes:
                asset_hashes[file] = sha256_file(file)
        physical = {
            k: obj.get(k)
            for k in (
                "name",
                "body",
                "free_joint",
                "articulated_joint_names",
                "mass_kg",
                "part_mass_fractions",
                "soft_parts",
                "friction",
            )
        }
        physical.update(meshes=[asset_hashes[f] for f in files], environment=task.get("environment", ()))
        scene = hashlib.sha256(json.dumps(physical, sort_keys=True).encode()).hexdigest()
        physical_groups.setdefault(str(family), {}).setdefault(scene, []).append(ep)
    if physical_groups:
        return {family if len(rooms) == 1 else f"{family}_{scene[:12]}": members
                for family, rooms in physical_groups.items() for scene, members in rooms.items()}

    handoff_env = os.environ.get("A3_CLUSTER_HANDOFF")
    if handoff_env and Path(handoff_env).is_file():
        hdoc = read_json(handoff_env)
        fam = str(hdoc["family"])
        eps = sorted((hdoc.get("episodes") or {}).keys())
        if eps:
            return {fam: eps}

    return {}


SUITES: dict[str, list[str]] = discover_suites()
ALL_EPISODES: list[str] = [ep for eps in SUITES.values() for ep in eps]


def episode_family(ep: str, task_path: Path | str | None = None) -> str:
    """Resolve the object `family` for any episode ID (custom clusters or benchmark `t2_*`/`t3_*`)."""
    tp = Path(task_path) if task_path is not None else Path(os.environ.get("A3_TASKS_DIR", ".")) / ep / "task.json"
    manifest = tp.parent.parent / "manifest.json"
    if manifest.is_file():
        entry = read_json(manifest).get(ep, {})
        if isinstance(entry, dict) and entry.get("family"):
            return str(entry["family"])
    provenance = tp.parent / "input_provenance.json"
    if provenance.is_file() and (family := read_json(provenance).get("family")):
        return str(family)
    if tp.is_file():
        return str(read_json(tp)["object"]["name"])
    for family, eps in SUITES.items():
        if ep in eps:
            return family
    raise ValueError(f"No asset metadata found for episode {ep!r}")


def allowed_gpu_ids() -> list[int]:
    raw = os.environ.get("A3_GPU_IDS", "").strip()
    if raw:
        return [int(x.strip()) for x in raw.split(",") if x.strip()]
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if vis and all(part.strip().isdigit() for part in vis.split(",") if part.strip()):
        return [int(part.strip()) for part in vis.split(",") if part.strip()]
    try:
        import subprocess

        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0:
            detected = [int(line.strip()) for line in proc.stdout.splitlines() if line.strip().isdigit()]
            if detected:
                return detected
    except Exception:
        pass
    return [0]


def resolve_prior(family: str) -> dict:
    priors_path = Path(os.environ.get("A3_PHYSICS_PRIORS", str(CONFIGS_DIR / "visual_physics_priors.json")))
    priors = read_json(priors_path)["families"]
    explicit = family in priors
    doc = dict(priors.get(family, priors["default"]))
    doc["_explicit_family"] = explicit
    mat = Path(doc["materials_file"])
    if not mat.is_absolute():
        cand_local = priors_path.parent / mat
        cand_repo = REPO_ROOT / mat
        mat = cand_local if cand_local.is_file() else cand_repo
    doc["materials_file"] = str(mat.resolve())
    return doc


def object_mass_kg(prior: dict, measured_mass: float | None = None) -> float:
    """A registered asset prior takes precedence over legacy package metadata."""
    if prior["_explicit_family"] or measured_mass is None:
        return float(prior["object_mass_kg"])
    return float(measured_mass)


def object_physics(prior, obj):
    """Resolve the same rigid-body properties for both native models."""
    material = prior if prior.get("_explicit_family") else obj
    fractions = tuple(material.get("part_mass_fractions") or ())
    soft = tuple(material.get("soft_parts") or ())
    if fractions and len(fractions) != len(obj["collision_meshes"]):
        raise ValueError("Reviewed mass fractions do not match collision geometry")
    out = dict(
        mass_kg=object_mass_kg(prior, obj.get("mass_kg")),
        part_mass_fractions=fractions,
        soft_parts=soft,
        friction=(
            prior["object_support_friction"],
            prior.get("object_torsional_friction", 0.02),
            prior.get("object_rolling_friction", 0.002),
        ),
    )
    if prior.get("object_support_solref") is not None:
        out["object_support_solref"] = tuple(float(x) for x in prior["object_support_solref"])
    if prior.get("object_support_solimp") is not None:
        out["object_support_solimp"] = tuple(float(x) for x in prior["object_support_solimp"])
    return out


def supermimic_env(work_dir: Path) -> dict[str, str]:
    cache = work_dir / "cache"
    tmp = cache / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    return {
        **os.environ,
        "PYTHONPATH": f"{SUPERMIMIC_SRC}:{HUMAN2ROBOT_DIR / 'src'}:{REPO_ROOT}:{PIPELINE_DIR}:{PIPELINE_DIR / 'stage_b_utils'}",
        "A3_DERIVED_DIR": str(A3_DERIVED_DIR),
        "PYTHONDONTWRITEBYTECODE": "1",
        "WANDB_MODE": "disabled",
        "MUJOCO_GL": "egl",
        "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "1",
        "XDG_CACHE_HOME": str(cache),
        "TORCHINDUCTOR_CACHE_DIR": str(cache / "inductor"),
        "TORCHINDUCTOR_FX_GRAPH_CACHE": "1",
        "TORCHINDUCTOR_AUTOGRAD_CACHE": "1",
        "TRITON_CACHE_DIR": str(cache / "triton"),
        "WARP_CACHE_PATH": str(cache / "warp"),
        "CUDA_CACHE_PATH": str(cache / "cuda"),
        "TMPDIR": str(tmp),
        "WANDB_DIR": str(work_dir),
    }


def human2robot_env() -> dict[str, str]:
    return {
        **os.environ,
        "PYTHONPATH": f"{HUMAN2ROBOT_DIR / 'src'}:{HUMAN2ROBOT_DIR}:{PIPELINE_DIR}:{PIPELINE_DIR / 'stage_b_utils'}",
        "A3_DERIVED_DIR": str(A3_DERIVED_DIR),
        "PYTHONDONTWRITEBYTECODE": "1",
        "MUJOCO_GL": "egl",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "RAYON_NUM_THREADS": "1",
    }
