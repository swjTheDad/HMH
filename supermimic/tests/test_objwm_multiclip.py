"""Unit tests for multi-clip suite loading, segment-aware grip smoothing, and per-clip reset clamping."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def test_segment_aware_grip_smoothing_does_not_bleed_across_clips():
  """Verify per-segment replicate padding prevents clip i end contact from bleeding into clip i+1 start."""
  phase = torch.zeros(20, 2)
  phase[5:10, :] = 1.0  # Clip 0 ends at frame 10 with active contact!
  # Clip 1 spans [10, 20) with ZERO contact!
  seg_ends = [10, 20]
  seg_starts = [0, 10]
  ramp = 3
  kernel = torch.ones(1, 1, 2 * ramp + 1) / (2 * ramp + 1)
  smooth_parts = [
    F.conv1d(F.pad(phase[lo:hi].T[:, None], (ramp, ramp), mode="replicate"), kernel)[:, 0].T
    for lo, hi in zip(seg_starts, seg_ends, strict=True)
  ]
  smooth = torch.cat(smooth_parts, dim=0)
  assert smooth.shape == (20, 2)
  # Clip 1 [10:20] must remain strictly 0.0 everywhere!
  assert float(smooth[10:].abs().max()) == 0.0
  # Whereas naive global smoothing WOULD have bled > 0 into frames 10..12
  naive = F.conv1d(F.pad(phase.T[:, None], (ramp, ramp), mode="replicate"), kernel)[:, 0].T
  assert float(naive[10].max()) > 0.4


def test_per_clip_reset_frame_clamping():
  """Verify multi-clip reset frame clamping respects each clip's own start offset."""
  seg_ends = torch.tensor([100, 250, 400], dtype=torch.long)
  starts = torch.cat([torch.zeros(1, dtype=torch.long), seg_ends[:-1]])
  offsets = torch.tensor([0, 45, 30], dtype=torch.long)
  seg_min = torch.minimum(starts + offsets, seg_ends - 1)

  query = torch.tensor([0, 50, 99, 100, 120, 145, 249, 250, 260, 285, 399], dtype=torch.long)
  clip_idx = torch.searchsorted(seg_ends, query, right=True).clamp(max=seg_ends.numel() - 1)
  clamped = torch.maximum(query, seg_min[clip_idx])
  expected = torch.tensor([0, 50, 99, 145, 145, 145, 249, 280, 280, 285, 399], dtype=torch.long)
  assert torch.equal(clamped, expected)


def test_a3_suite_load_merges_clips(tmp_path: Path):
  """Verify A3Clip.load handles supermimic-objwm-a3-suite/v1 cleanly."""
  from supermimic.tasks.a3.env_cfg import A3Clip

  vmesh = tmp_path / "vis.obj"
  cmesh = tmp_path / "col.obj"
  vmesh.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
  cmesh.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
  env_xml = tmp_path / "wall.xml"
  env_xml.write_text("<mujoco><worldbody><body name='wall'/></worldbody></mujoco>")

  clips = []
  for idx, (frames, sf) in enumerate([(120, 0), (180, 35), (150, 20)]):
    mfile = tmp_path / f"m_{idx}.npz"
    np.savez(mfile, dummy=np.zeros(1))
    cpath = tmp_path / f"clip_{idx}.json"
    cpath.write_text(
      json.dumps(
        {
          "schema": "supermimic-objwm-a3-clip/v1",
          "episode": f"ep_{idx}",
          "family": "generic",
          "motion_file": str(mfile),
          "frames": frames,
          "fps": 50.0,
          "object": {
            "name": "obj",
            "body": "obj",
            "free_joint": "obj_free_joint",
            "visual_mesh": str(vmesh),
            "collision_meshes": [str(cmesh)],
            "mass_kg": 1.5,
            "friction": [0.9, 0.015, 0.001],
          },
          "environment": [{"name": "wall", "xml": str(env_xml), "position": [1.0, 2.0, 0.5]}],
          "materials": "mat.json",
          "start_frame": sf,
          "initial_root_pose": [0, 0, 0.8, 1, 0, 0, 0],
          "initial_object_pose": [0.5, 0, 0.2, 1, 0, 0, 0],
          "initial_joint_pos": {"j0": 0.0},
        }
      )
    )
    clips.append(str(cpath))

  suite_path = tmp_path / "suite.json"
  suite_path.write_text(
    json.dumps(
      {
        "schema": "supermimic-objwm-a3-suite/v1",
        "suite": "test_suite",
        "clips": clips,
      }
    )
  )
  loaded = A3Clip.load(suite_path)
  assert loaded.episode == "test_suite"
  assert isinstance(loaded.motion_file, list) and len(loaded.motion_file) == 3
  assert loaded.frames == 450
  assert loaded.max_clip_frames == 180
  assert loaded.clip_start_offsets == (0, 35, 20)


def test_materials_optional_hand_pad_compliance(tmp_path: Path):
  """Verify load_materials supports both legacy indoor_v1 and SPIDER compliant hand pads."""
  from supermimic.tasks.a3.assets import load_materials

  legacy = tmp_path / "legacy.json"
  legacy.write_text(
    json.dumps(
      {
        "schema_version": "a3-contact-materials/v1",
        "sliding_friction": {
          "foot_ground": 0.8,
          "hand_object": 0.6,
          "hard_shell_external": 0.3,
          "object_support": 0.4,
        },
      }
    )
  )
  m0 = load_materials(legacy)
  assert m0.hand_pad_solref is None and m0.hand_pad_solimp is None

  spider_mat = tmp_path / "spider_mat.json"
  spider_mat.write_text(
    json.dumps(
      {
        "schema_version": "a3-contact-materials/v1",
        "sliding_friction": {
          "foot_ground": 0.8,
          "hand_object": 0.8,
          "hard_shell_external": 0.3,
          "object_support": 0.55,
        },
        "hand_pad_solref": [0.022, 1.0],
        "hand_pad_solimp": [0.15, 0.95, 0.018, 0.5, 2.0],
      }
    )
  )
  m1 = load_materials(spider_mat)
  assert m1.hand_pad_solref == (0.022, 1.0)
  assert m1.hand_pad_solimp == (0.15, 0.95, 0.018, 0.5, 2.0)
