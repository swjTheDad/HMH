"""Unit tests for universal Codex P11 guardrails and geometric fixes (#28, #33, #34, pixel_region_on_hold)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch


def test_grounded_at_size_pulls_underground_sole_onto_floor_and_anchors_sole():
    from obj_retarget.humanfit.fit import FOOT_POINTS, grounded_at_size

    sole_ids = list(FOOT_POINTS["left"]) + list(FOOT_POINTS["right"])

    class DummyBody:
        device = torch.device("cpu")
        scale = 1.0

        def tensor(self, x):
            return torch.as_tensor(x, dtype=torch.float32)

        def __call__(self, root, rv, t_cur, ids, size):
            # Head at t_cur, soles at (0, +1.5*size, 0) + t_cur in OpenCV camera (+y down, +z forward)
            n = len(ids)
            joints = t_cur[:, None, :].repeat(1, 68, 1)
            joints[:, sole_ids, 1] = t_cur[:, 1:2] + 1.5 * float(size)
            return joints, joints

    # Floor plane at y = 1.5 (normal = [0, -1, 0]). Calibrated MoGe depth on person mask is z = 1.95 (vs 2.30).
    person_mask = np.ones((4, 16, 16), bool)
    moge_depth = np.full((4, 16, 16), 1.95, dtype=np.float32)
    clip = SimpleNamespace(
        n=4,
        valid=np.ones(4, bool),
        rotvec=np.zeros((4, 53, 3)),
        floor_point=np.tile([0.0, 1.5, 2.0], (4, 1)),
        floor_normal=np.tile([0.0, -1.0, 0.0], (4, 1)),
        people=person_mask,
        depth=moge_depth,
    )
    body = DummyBody()
    t_init = np.tile([0.0, 0.25, 2.3], (4, 1))

    t1 = grounded_at_size(clip, body, clip.rotvec, t_init, 1.0)
    _, j1 = body(None, None, body.tensor(t1), torch.arange(4), 1.0)
    # Depth aligned to MoGe (1.95) and underground sole lifted onto floor y = 1.5!
    np.testing.assert_allclose(j1[:, sole_ids[0], 1].numpy(), 1.5, atol=1e-5)
    np.testing.assert_allclose(t1[:, 2], 1.95, atol=1e-5)

    # Scaling to 1.2 or 0.8 keeps the sole anchored at y = 1.5 rather than plunging underground!
    for sz in (0.8, 1.2):
        tsz = grounded_at_size(clip, body, clip.rotvec, t_init, sz)
        _, jsz = body(None, None, body.tensor(tsz), torch.arange(4), sz)
        np.testing.assert_allclose(jsz[:, sole_ids[0], 1].numpy(), 1.5, atol=1e-5)


def test_handtrack_schedule_clears_stale_semantics_holding_on_uncontacted_pad_frames():
    from obj_retarget.humanfit import handtrack_schedule as hs
    from obj_retarget.humanfit import local

    n = 8
    # Semantics marked f1..f6 as 'hold'/'approach' uncertainly; HandTrack covers f1..f6 with contact only on f4..f6
    clip = SimpleNamespace(
        n=n,
        fps=30.0,
        valid=np.ones(n, bool),
        hands=dict(
            left=np.array(["free"] * n, dtype=object),
            right=np.array(["free", "approach", "hold", "hold", "hold", "hold", "hold", "free"], dtype=object),
        ),
        holding=lambda s: np.array([False] * n) if s == "left" else np.array([False, False, True, True, True, True, True, False]),
    )
    fingers = {s: np.zeros((n, 15, 3)) for s in ("left", "right")}
    targets = {
        s: dict(
            position=np.zeros((n, 3)),
            rotation=np.repeat(np.eye(3)[None], n, 0),
            weight=np.zeros(n),
            digits=np.zeros(n),
            strap=np.zeros(n, bool),
            stay=np.zeros(n),
        )
        for s in ("left", "right")
    }
    tr = SimpleNamespace(
        side="right",
        path="/tmp/right.npz",
        arrays=dict(
            valid=np.ones(6, bool),
            frame_ids=np.arange(1, 7),
            rows=np.zeros((6, 15, 3)),
            position=np.zeros((6, 3)),
            rotation=np.repeat(np.eye(3)[None], 6, 0),
            sigma_position_mm=np.ones(6),
            sigma_rotation_deg=np.ones(6),
            sigma_rows_deg=np.ones((6, 15)),
            contact_active=np.array([[False], [False], [False], [True], [True], [True]]),
        ),
        meta=dict(
            solved=True,
            verdict="pass",
            contacts=[dict(id="c0", part="index.pad.1-2", region="F6", mode="surface")],
            spec=dict(lines=[dict(span=[4, 6], hand="right", contact="index.pad @ F6", motion="hold")]),
        ),
    )
    hs.overlay(clip, fingers, targets, [tr], follow=0.3)
    # Frames 1, 2, 3 are covered by HandTrack with contact_active=False -> holding is False and free_frames is True!
    assert targets["right"]["holding"].tolist() == [False, False, False, False, True, True, True, False]
    assert local.free_frames(clip, targets, "right", [1, 2, 3, 4]).tolist() == [True, True, True, False]
    # Even if an approach frame had valid=False (coverage=False) due to a dropped reading, free_frames still releases it!
    targets["right"]["coverage"][1] = False
    assert local.free_frames(clip, targets, "right", [1]).tolist() == [True]


def test_projected_depth_order_ignores_minor_lip_graze_when_hand_is_mostly_unoccluded():
    from obj_retarget.contact_audit.native import projected_depth_order

    K = np.array([[500.0, 0.0, 100.0], [0.0, 500.0, 100.0], [0.0, 0.0, 1.0]])
    depth = np.zeros((200, 200), dtype=np.float32)
    # Box occupies y >= 100 at z = 1.0; hand spans y in 70..108 (80% above the top lip in open air!)
    depth[100:, :] = 1.0
    xs = np.linspace(-0.04, 0.04, 10)
    ys = np.linspace(-0.06, 0.015, 10)  # 8 rows < 0 (y < 100 unoccluded), 2 rows > 0 (y >= 100 slightly behind lip)
    gx, gy = np.meshgrid(xs, ys)
    camera = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, 1.02)])
    assert projected_depth_order(camera, K, depth, clearance=0.005) is None

    # When the hand is genuinely >50% covered behind the box, it still reports 'object_in_front'
    ys_behind = np.linspace(-0.01, 0.06, 10)
    gx2, gy2 = np.meshgrid(xs, ys_behind)
    camera_behind = np.column_stack([gx2.ravel(), gy2.ravel(), np.full(gx2.size, 1.02)])
    assert projected_depth_order(camera_behind, K, depth, clearance=0.005) == "object_in_front"


def test_handseq_checks_flag_pixel_region_hold_and_incomplete_opposing_digits():
    from obj_retarget.humanfit.handseq.checks import segment

    T = 10
    sig = dict(
        frames=np.arange(T),
        readings=np.ones(T, int),
        weak=np.zeros(T, bool),
        visible=np.ones(T) * 0.8,
        obj_mm=np.ones(T) * 5.0,
        slide_mm=np.ones(T) * 0.5,
        gap_mm=np.ones(T) * 1.0,
        scale=np.float32(1.0),
    )
    bad_line = dict(
        span=[0, 9],
        hand="right",
        contact="thumb.pad <-> index/middle.pad @ image_disk(5,100,100,12)",
        motion="hold",
        facing="back",
    )
    seg_bad = segment(sig, bad_line)
    flag_names = {f["what"] for f in seg_bad["flags"] if not f["confirmed"]}
    assert "pixel_region_on_hold" in flag_names
    assert "incomplete_hold_anatomy" in flag_names

    good_line = dict(
        span=[0, 9],
        hand="right",
        contact="palm <-> ring/pinky.pad @ B1-B2; index/middle.pad @ B1-B2; thumb.pad @ B1-B2",
        motion="hold",
        facing="back",
    )
    seg_good = segment(sig, good_line)
    good_flags = {f["what"] for f in seg_good["flags"] if not f["confirmed"]}
    assert "pixel_region_on_hold" not in good_flags
    assert "incomplete_hold_anatomy" not in good_flags


def test_codex_agent_command_disables_web_search_and_keeps_full_permissions():
    from obj_retarget.pipeline.agents import command

    cmd = command("TV", "/tmp", "/tmp/last.md", "go", config=dict(backend="codex", model="gpt-6.2-sol", effort="max"))
    assert 'web_search="disabled"' in cmd
    assert "--dangerously-bypass-approvals-and-sandbox" in cmd
    assert "model_reasoning_effort=max" in cmd
