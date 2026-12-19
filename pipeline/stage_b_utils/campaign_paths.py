"""Compatibility shim mapping stage_b_utils imports cleanly onto e2e_paths."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from e2e_paths import (
    A3_DERIVED_DIR,
    CONFIGS_DIR,
    REPO_ROOT,
    episode_family,
    read_json,
    resolve_prior,
    supermimic_env,
    write_json,
)
from e2e_paths import ALL_EPISODES as _ALL_EPISODES
from e2e_paths import H2R_PYTHON as RETARGET
from e2e_paths import SM_PYTHON as SM
from e2e_paths import (
    SUITES as _ALL_SUITES,
)
from e2e_paths import TORCHRUN_BIN as TORCHRUN
from e2e_paths import sha256_file as digest

_EP_FILTER = {x.strip() for x in os.environ.get("A3_EPISODES_FILTER", "").split(",") if x.strip()}
EPISODES = [e for e in _ALL_EPISODES if not _EP_FILTER or e in _EP_FILTER]
SUITES = {
    f: [e for e in eps if not _EP_FILTER or e in _EP_FILTER]
    for f, eps in _ALL_SUITES.items()
    if any(not _EP_FILTER or e in _EP_FILTER for e in eps)
}

WORK_ROOT = Path(os.environ.get("A3_E2E_WORK_ROOT", str(REPO_ROOT / "work")))
ROOT = WORK_ROOT
SOURCE = REPO_ROOT
REFS = Path(os.environ.get("A3_STAGE_A_REFS", str(WORK_ROOT / "stage_a_refs")))
TASKS_DIR = Path(os.environ.get("A3_TASKS_DIR", str(WORK_ROOT / "tasks_shared")))
CLIPS = WORK_ROOT / "clips"
RUNS = WORK_ROOT / "runs"
SCRIPTS = REPO_ROOT / "pipeline" / "stage_b_utils"


def fingerprint(family: str) -> str:
    docs = read_json(CLIPS / "manifest_12clips.json")["episodes"]
    checksums = []
    for ep in SUITES[family]:
        if ep not in docs:
            raise ValueError(f"Frozen input manifest is missing {ep} from {family}")
        d = docs[ep]
        for name, expected in {**d.get("room_xmls", {}), **d.get("meshes", {}),
                               d["materials"]: d["material_sha256"]}.items():
            if digest(name) != expected:
                raise RuntimeError(f"Frozen scene changed: {ep} {name}")
            checksums.append(expected)
        for name, key in (("clip", "clip_sha256"), ("motion_file", "motion_sha256")):
            p = Path(d[name])
            if not p.is_absolute():
                p = WORK_ROOT / p
            checksum = digest(p)
            if checksum != d[key]:
                raise RuntimeError(f"Frozen input changed: {ep} {name}")
            checksums.append(checksum)
    return hashlib.sha256(" ".join(checksums).encode()).hexdigest()


def campaign_env() -> dict[str, str]:
    env = supermimic_env(RUNS)
    env["A3_E2E_WORK_ROOT"] = str(WORK_ROOT)
    env["A3_STAGE_A_REFS"] = str(REFS)
    env["A3_TASKS_DIR"] = str(TASKS_DIR)
    return env


__all__ = [
    "A3_DERIVED_DIR",
    "CLIPS",
    "CONFIGS_DIR",
    "EPISODES",
    "REFS",
    "RETARGET",
    "ROOT",
    "RUNS",
    "SCRIPTS",
    "SM",
    "SOURCE",
    "SUITES",
    "TASKS_DIR",
    "TORCHRUN",
    "WORK_ROOT",
    "campaign_env",
    "digest",
    "episode_family",
    "fingerprint",
    "read_json",
    "resolve_prior",
    "write_json",
]
