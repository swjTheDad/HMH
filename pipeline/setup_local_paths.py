#!/usr/bin/env python3
"""Bind a downloaded HMH data/checkpoint directory to this repository without creating symlinks.

Usage:
    python3 pipeline/setup_local_paths.py \
        --data-root /path/to/hmh_data \
        --hmh-repo .
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _rewrite_placeholder_obj(obj, data_root: Path):
    if isinstance(obj, str):
        return obj.replace("${CKPT_DATA}", str(data_root)).replace("${HMH_DATA_ROOT}", str(data_root))
    if isinstance(obj, list):
        return [_rewrite_placeholder_obj(x, data_root) for x in obj]
    if isinstance(obj, dict):
        return {k: _rewrite_placeholder_obj(v, data_root) for k, v in obj.items()}
    return obj


def _first_existing(*candidates: Path) -> Path:
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", "--ckpt-data", dest="data_root", type=Path, required=True, help="Local HMH data/checkpoints directory")
    p.add_argument("--hmh-repo", "--control-repo", dest="hmh_repo", type=Path, default=REPO_ROOT, help="Path to the unified HMH repository")
    p.add_argument("--retarget-repo", type=Path, default=None, help="Optional override for video_recon directory (defaults to <hmh-repo>/video_recon)")
    p.add_argument("--external-root", type=Path, default=None, help="Optional override for external third-party repos directory")
    p.add_argument("--old-vendor-prefix", default="", help="Optional legacy absolute prefix to rewrite inside derived robot XMLs")
    p.add_argument("--cari4d-python", default=os.environ.get("HMH_RECON_PYTHON", os.environ.get("CARI4D_PYTHON", "python3")))
    p.add_argument("--h2r-python", default=os.environ.get("HMH_RETARGET_PYTHON", os.environ.get("H2R_PYTHON", "python3")))
    p.add_argument("--sm-python", default=os.environ.get("HMH_SUPERMIMIC_PYTHON", os.environ.get("SM_PYTHON", "python3")))
    p.add_argument("--torchrun-bin", default=os.environ.get("HMH_TORCHRUN_BIN", os.environ.get("TORCHRUN_BIN", "torchrun")))
    a = p.parse_args()

    data_root = a.data_root.resolve()
    hmh_repo = a.hmh_repo.resolve()
    ret_repo = a.retarget_repo.resolve() if a.retarget_repo else (hmh_repo / "video_recon").resolve()
    models = _first_existing(data_root / "models", data_root / "upstream_models")
    ext_src = a.external_root.resolve() if a.external_root else _first_existing(data_root / "external_repos", ret_repo / "external")
    robot_assets = _first_existing(
        data_root / "assets" / "agibot_a3" / "derived_v1",
        data_root / "robot_and_rl_ckpts" / "agibot_a3_derived_v1",
    )
    robot_vendor = _first_existing(
        data_root / "assets" / "agibot_a3" / "vendor",
        data_root / "robot_and_rl_ckpts" / "agibot_a3_vendor",
    )

    # 1. Optionally rewrite legacy absolute vendor paths inside derived robot XMLs
    if a.old_vendor_prefix and robot_assets.is_dir() and robot_vendor.is_dir():
        for fn in ("robot.xml", "body.xml", "left_hand.xml", "right_hand.xml", "manifest.json"):
            fp = robot_assets / fn
            if fp.is_file():
                txt = fp.read_text()
                if a.old_vendor_prefix in txt:
                    fp.write_text(txt.replace(a.old_vendor_prefix, str(robot_vendor)))

    # 2. Emit relocatable workflow_runtime.local.json (no symlinks required)
    cache_dir = data_root / "runtime_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    common_env = {
        "HF_HOME": str(cache_dir / "huggingface"),
        "TORCH_HOME": str(cache_dir / "torch"),
        "XDG_CACHE_HOME": str(cache_dir / "xdg"),
    }

    def _venv_py(env_name: str, fallback: str) -> str:
        cand = ret_repo / "environments" / env_name / ".venv" / "bin" / "python"
        return str(cand) if cand.is_file() else fallback

    moge_py = ext_src / "moge" / ".venv" / "bin" / "python"
    sapiens_py = ext_src / "sapiens" / ".venv" / "bin" / "python"
    anyhand_repo = _first_existing(ret_repo / "external" / "AnyHand-WiLoR", ext_src / "AnyHand-WiLoR")
    fp_repo = _first_existing(ret_repo / "external" / "FoundationPose", ext_src / "FoundationPose")

    runtime_doc = {
        "cache_root": str(cache_dir),
        "sam3": {
            "python": _venv_py("sam3", a.cari4d_python),
            "script": str(ret_repo / "obj_retarget" / "frontend" / "sam3_worker.py"),
            "checkpoint": str(models / "sam3" / "sam3.pt"),
            "cwd": str(ext_src / "sam3"),
            "pythonpath": [str(ext_src / "sam3")],
            "env": dict(common_env),
        },
        "da3": {
            "python": _venv_py("da3", a.cari4d_python),
            "model": str(models / "da3"),
            "cwd": str(ext_src / "da3"),
            "pythonpath": [str(ext_src / "da3" / "src")],
            "env": dict(common_env),
        },
        "human3r": {
            "python": _venv_py("human3r", a.cari4d_python),
            "script": str(ext_src / "human3r" / "demo.py"),
            "checkpoint": str(models / "human3r" / "human3r_896L.pth"),
            "cwd": str(ext_src / "human3r"),
            "pythonpath": [
                str(ext_src / "human3r"),
                str(ext_src / "human3r" / "src"),
                str(ext_src / "dinov2"),
            ],
            "env": {"OBJ_RETARGET_DINOV2_ROOT": str(ext_src / "dinov2"), **common_env},
        },
        "hunyuan2mv": {
            "python": _venv_py("hunyuan2mv", a.cari4d_python),
            "script": str(ret_repo / "scripts" / "run_hunyuan_multiview.py"),
            "model": str(models / "hunyuan2mv"),
            "cwd": str(ext_src / "hunyuan2mv"),
            "pythonpath": [str(ext_src / "hunyuan2mv")],
            "env": dict(common_env),
        },
        "human": {
            "smplx_model": str(models / "smplx" / "SMPLX_MALE.pkl"),
            "gender": "male",
            "fit_smplx_model": None,
            "fit_gender": None,
        },
        "anyhand": {
            "python": a.cari4d_python,
            "repository": str(anyhand_repo),
            "cwd": str(anyhand_repo),
            "pythonpath": [str(anyhand_repo)],
            "checkpoint": str(models / "anyhand_wilor" / "weights" / "anyhand_wilor.ckpt"),
            "model_config": str(models / "anyhand_wilor" / "weights" / "model_config_wilor.yaml"),
            "mano_dir": str(models / "anyhand_wilor" / "mano_data"),
            "batch_size": 8,
            "device": "cuda",
        },
        "hamer": {
            "python": a.cari4d_python,
            "repository": str(ext_src / "hamer"),
            "cwd": str(ext_src / "hamer"),
            "pythonpath": [str(ext_src / "hamer")],
            "checkpoint": str(models / "hamer" / "_DATA" / "hamer_ckpts" / "checkpoints" / "hamer.ckpt"),
            "model_config": str(models / "hamer" / "_DATA" / "hamer_ckpts" / "model_config.yaml"),
            "mano_dir": str(models / "anyhand_wilor" / "mano_data"),
            "batch_size": 16,
            "device": "cuda",
        },
        "foundationpose": {
            "python": a.cari4d_python,
            "repository": str(fp_repo),
            "cwd": str(fp_repo),
            "weights_dir": str(models / "foundationpose"),
            "pythonpath": [
                str(ret_repo / "external" / "foundationpose_compat"),
                str(fp_repo),
            ],
            "register_iterations": 5,
            "track_iterations": 2,
        },
        "moge3": {
            "python": str(moge_py) if moge_py.is_file() else a.cari4d_python,
            "cwd": str(ext_src / "moge"),
            "pythonpath": [str(ext_src / "moge")],
            "checkpoint": str(_first_existing(models / "moge3" / "model.pt", models / "moge3_vitl" / "model.pt")),
            "num_tokens": 2400,
            "refine_steps": 3,
            "env": {"XFORMERS_DISABLED": "1"},
        },
        "sapiens": {
            "python": str(sapiens_py) if sapiens_py.is_file() else a.cari4d_python,
            "root": str(ext_src / "sapiens"),
            "config": str(
                ext_src / "sapiens" / "pose" / "configs" / "sapiens_pose" / "coco" / "sapiens_0.3b-210e_coco-1024x768.py"
            ),
            "checkpoint": str(models / "sapiens" / "sapiens_0.3b_coco_best_coco_AP_796.pth"),
        },
    }
    rt_out = data_root / "workflow_runtime.local.json"
    rt_out.write_text(json.dumps(runtime_doc, indent=2) + "\n")

    # 3. Materialize optional delivery / cluster_handoff templates if present
    up_deliv = data_root / "raw_and_handoff" / "upstream_deliveries"
    if up_deliv.is_dir():
        for tpl in sorted(up_deliv.glob("**/delivery.template.json")):
            doc = _rewrite_placeholder_obj(json.loads(tpl.read_text()), data_root)
            (tpl.parent / "delivery.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n")
        for h_tpl in sorted(up_deliv.glob("cluster_handoff_*.template.json")):
            doc = _rewrite_placeholder_obj(json.loads(h_tpl.read_text()), data_root)
            out_name = h_tpl.name.replace(".template.json", ".local.json")
            (data_root / out_name).write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n")

    # 4. Materialize optional Stage B clip manifests if present
    clips_dir = data_root / "raw_and_handoff" / "stage_b_clips"
    priors_file = hmh_repo / "configs" / "visual_physics_priors.json"
    priors_map = json.loads(priors_file.read_text()).get("families", {}) if priors_file.is_file() else {}
    if clips_dir.is_dir():
        for cjson in sorted(clips_dir.glob("*/clip.json")):
            cdoc = json.loads(cjson.read_text())
            ep = cjson.parent.name
            cdoc["motion_file"] = str((cjson.parent / "motion_objwm.npz").resolve())
            fam = str(cdoc.get("family", "default"))
            prior_entry = priors_map.get(fam) or priors_map.get("default") or {}
            mat_rel = prior_entry.get("materials_file", "configs/materials.spider_box_v1.json")
            mat_cand = hmh_repo / mat_rel
            if mat_cand.is_file():
                cdoc["materials"] = str(mat_cand.resolve())
            tg = ep.rsplit("_", 1)[0]
            room_pkg = hmh_repo / "configs" / "rooms" / f"{tg}_room_pkg"
            if room_pkg.is_dir():
                for item in cdoc.get("environment", []):
                    xml_cand = room_pkg / Path(item["xml"]).name
                    if xml_cand.is_file():
                        item["xml"] = str(xml_cand.resolve())
            tasks_ep = data_root / "raw_and_handoff" / "tasks_shared" / f"{tg}_shared_assets"
            if tasks_ep.is_dir() and "object" in cdoc:
                vis_m = tasks_ep / "object_visual.obj"
                if vis_m.is_file():
                    cdoc["object"]["visual_mesh"] = str(vis_m.resolve())
                col_dir = tasks_ep / "collision"
                if col_dir.is_dir():
                    cdoc["object"]["collision_meshes"] = [
                        str((col_dir / Path(cm).name).resolve()) for cm in cdoc["object"].get("collision_meshes", [])
                    ]
            cjson.write_text(json.dumps(cdoc, indent=2) + "\n")

    # 5. Emit shell activation file activate_hmh_env.sh
    act = data_root / "activate_hmh_env.sh"
    act.write_text(
        f"""#!/usr/bin/env bash
# Source this file before running HMH stages:
#   source {act}
export HMH_ROOT="{hmh_repo}"
export HMH_DATA_ROOT="{data_root}"
export HMH_EXTERNAL_ROOT="{ext_src}"
export CKPT_DATA_ROOT="{data_root}"
export A3_DERIVED_DIR="{robot_assets}"
export A3_VENDOR_DIR="{robot_vendor}"
export OBJ_RETARGET_CODE_DIR="{ret_repo}"
export OBJ_RETARGET_WORKFLOW_RUNTIME="{rt_out}"
export HMH_RECON_PYTHON="{a.cari4d_python}"
export HMH_RETARGET_PYTHON="{a.h2r_python}"
export HMH_SUPERMIMIC_PYTHON="{a.sm_python}"
export HMH_TORCHRUN_BIN="{a.torchrun_bin}"
source "{hmh_repo}/env.sh"
echo "[HMH ENV READY] HMH_ROOT=$HMH_ROOT HMH_DATA_ROOT=$HMH_DATA_ROOT"
"""
    )
    print(f"[OK] Wrote {rt_out}")
    print(f"[OK] Wrote {act}")


if __name__ == "__main__":
    main()
