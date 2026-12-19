"""Automatic SAM feedback for FoundationPose, independent of visual review.

The mesh, scale, cameras and observations are fixed inputs. Every accepted
update is a rigid pose, selected using a fresh triangle render. Observation
confidence is kept separate from pose fit. No contact labels or authored keys
are consumed here.
"""
import cv2
import numpy as np
from scipy.ndimage import median_filter
from scipy.spatial.transform import Rotation

from ..object_refinement.source import correspondences, pack
from ..object_refinement.solver import solve_step


DEFAULTS = dict(outer_iterations=3, min_confidence=.35, recovery_iou=.55,
                recovery_patience=3, recovery_cooldown=20,
                recovery_candidates=3, lookahead=2)


def internal_pose(pose, centered_transform):
    """FP returns source-mesh poses but stores poses of its centered mesh."""
    return np.asarray(pose) @ np.linalg.inv(np.asarray(centered_transform))


def observation_quality(obs):
    masks = obs["masks"] > 0
    area = masks.sum((1, 2))
    local_area = median_filter(area.astype(float), size=9, mode="nearest")
    valid = np.isfinite(obs["depth"]) & (obs["depth"] > 0)
    reliable = np.asarray(obs.get("reliable", valid), bool) & valid
    support = (masks & reliable).sum((1, 2))
    # Local area drop detects fragmented/occluded observations without penalizing
    # an object simply because it is farther from the camera in another phase.
    confidence = np.minimum(1., area / np.maximum(local_area, 1.))
    confidence *= .5 + .5 * support / np.maximum(area, 1)
    confidence[area < 20] = 0.
    return confidence, area, support


def pose_distance(a, b, extent):
    angle = float(Rotation.from_matrix(a[:3, :3] @ b[:3, :3].T).magnitude())
    translation = float(np.linalg.norm(a[:3, 3] - b[:3, 3]) / extent)
    return translation, angle


class Feedback:
    def __init__(self, obs, renderer, extent, options=None):
        self.obs, self.renderer, self.extent = obs, renderer, float(extent)
        self.options = {**DEFAULTS, **(options or {})}
        self.confidence, self.area, self.support = observation_quality(obs)
        self.cache = {}
        self.renders = 0
        self.bad = 0
        self.since_recovery = self.options["recovery_cooldown"]

    def clear(self):
        self.cache.clear()

    def evaluate(self, pose, frame):
        key = (int(frame), np.round(pose, 8).tobytes())
        if key in self.cache:
            return self.cache[key]
        observed = self.obs["masks"][frame] > 0
        people = self.obs["people"][frame]
        K = self.obs["K"][frame]
        mask, depth, _ = self.renderer.render(pose, K)
        self.renders += 1
        visible = (mask > 0) & ~((people > 0) & ~observed)
        iou = float((visible & observed).sum() / max(1, (visible | observed).sum()))
        raw_iou = float(((mask > 0) & observed).sum() / max(1, ((mask > 0) | observed).sum()))
        measured = self.obs["depth"][frame]
        reliable = self.obs.get("reliable")
        valid = visible & observed & np.isfinite(measured) & (measured > 0)
        if reliable is not None:
            valid &= reliable[frame].astype(bool)
        depth_error = float(np.median(np.abs(depth[valid] - measured[valid]))) if valid.any() else None
        local, pixels, weight = correspondences(mask, depth, observed, people, K, pose,
                                                count=64, max_distance=40.)
        xy = np.rint(pixels).astype(int)
        target = measured[xy[:, 1], xy[:, 0]].copy()
        good = np.isfinite(target) & (target > 0)
        if reliable is not None:
            good &= reliable[frame][xy[:, 1], xy[:, 0]].astype(bool)
        target[~good] = 0.
        row = dict(iou=iou, raw_iou=raw_iou, depth_error=depth_error,
                   local=local, pixels=pixels, weight=weight, target_depth=target)
        self.cache[key] = row
        return row

    def cost(self, row):
        depth = row["depth_error"]
        return 1. - row["iou"] + (.025 * min(depth / (self.extent * .1), 3.) if depth is not None else .075)

    def fit(self, pose, frame):
        best = np.asarray(pose, float).copy()
        row = self.evaluate(best, frame)
        if self.confidence[frame] < self.options["min_confidence"]:
            return best, row, 0
        accepted = 0
        for _ in range(self.options["outer_iterations"]):
            if len(row["local"]) < 6:
                break
            corr = pack([row], self.obs["K"][frame:frame+1], [self.confidence[frame]])
            candidate, _ = solve_step(
                best[None], np.eye(4)[None], corr, self.extent, 30.,
                np.array([0]), np.empty((0, 3), int), np.empty((0, 4), int),
                options=dict(inner_evaluations=8, prior=.1, depth_weight=.1,
                             rotation_step_deg=6., translation_step=.07))
            test = self.evaluate(candidate[0], frame)
            if test["iou"] < row["iou"] - .003 or self.cost(test) >= self.cost(row) - .0002:
                break
            best, row = candidate[0], test
            accepted += 1
        return best, row, accepted

    def correct(self, prediction, frame, previous=None):
        original = self.evaluate(prediction, frame)
        pose, row, steps = self.fit(prediction, frame)
        selected = "fp"
        if previous is not None and self.confidence[frame] >= self.options["min_confidence"]:
            translation, angle = pose_distance(prediction, previous, self.extent)
            # A prior pose is an alternative optimization seed, never a frozen
            # substitute for motion. It must earn selection in this frame.
            if row["iou"] < .78 or translation > .12 or angle > np.deg2rad(18):
                other, test, other_steps = self.fit(previous, frame)
                def selection(p, r):
                    t, a = pose_distance(p, previous, self.extent)
                    return self.cost(r) + .01 * min(t / .2, 3.) + .015 * min(a / np.deg2rad(30), 3.)
                if selection(other, test) < selection(pose, row) and test["iou"] >= row["iou"] - .015:
                    pose, row, steps, selected = other, test, other_steps, "previous_seed"
        report = self.report(frame, original, row)
        report.update(selected=selected, correction_steps=steps)
        return pose, report

    def report(self, frame, before, after):
        confidence = float(self.confidence[frame])
        return dict(frame=int(frame), observation_confidence=confidence,
                    mask_pixels=int(self.area[frame]), reliable_depth_pixels=int(self.support[frame]),
                    iou_before=before["iou"], iou_after=after["iou"],
                    raw_iou_after=after["raw_iou"], depth_error=after["depth_error"],
                    status=("unobserved" if self.area[frame] == 0 else
                            "weak_observation" if confidence < self.options["min_confidence"] else
                            "poor_fit" if after["iou"] < self.options["recovery_iou"] else "tracked"))

    def needs_recovery(self, frame, row):
        self.since_recovery += 1
        self.bad = self.bad + 1 if (self.confidence[frame] >= self.options["min_confidence"]
                                  and row["iou_after"] < self.options["recovery_iou"]) else 0
        return (self.bad >= self.options["recovery_patience"] and
                self.since_recovery >= self.options["recovery_cooldown"] and
                self.support[frame] >= 4)

    def recovered(self):
        self.bad = 0
        self.since_recovery = 0


def diverse_candidates(poses, costs, count, extent):
    chosen = []
    for i in np.argsort(costs):
        if all(pose_distance(poses[i], poses[j], extent)[1] > np.deg2rad(20) or
               pose_distance(poses[i], poses[j], extent)[0] > .15 for j in chosen):
            chosen.append(int(i))
        if len(chosen) >= count:
            break
    return chosen
