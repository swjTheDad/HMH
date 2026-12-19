"""OmniRetarget-style interaction mesh and morphology normalization.

The implementation follows the public OmniRetarget formulation: semantically
corresponding body/environment vertices are tetrahedralized with Delaunay and
the primary residual compares uniform Laplacian coordinates.  It intentionally
does not copy human joint angles to the robot.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import savgol_filter
from scipy.spatial import Delaunay, QhullError

KEYPOINT_NAMES = (
    "pelvis",
    "chest",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_foot",
    "right_foot",
)

SMPLX55_INDEX_BY_NAME = {
    "pelvis": 0,
    "chest": 12,
    "left_shoulder": 16,
    "right_shoulder": 17,
    "left_elbow": 18,
    "right_elbow": 19,
    "left_wrist": 20,
    "right_wrist": 21,
    "left_hip": 1,
    "right_hip": 2,
    "left_knee": 4,
    "right_knee": 5,
    "left_ankle": 7,
    "right_ankle": 8,
    "left_foot": 10,
    "right_foot": 11,
}


@dataclass(frozen=True)
class HumanKeypointMap:
    """Auto adapter for ParaHome 23/73-point and native SMPL-X 55-joint layouts."""

    pelvis: int = 0
    chest: int = 5
    left_shoulder: int = 12
    right_shoulder: int = 8
    left_elbow: int = 13
    right_elbow: int = 9
    left_wrist: int = 14
    right_wrist: int = 10
    left_hip: int = 19
    right_hip: int = 15
    left_knee: int = 20
    right_knee: int = 16
    left_ankle: int = 21
    right_ankle: int = 17
    left_foot: int = 22
    right_foot: int = 18
    auto_smplx55: bool = True

    def indices(self, joint_count: int | None = None) -> np.ndarray:
        if self.auto_smplx55 and joint_count == 55:
            return np.asarray(
                [SMPLX55_INDEX_BY_NAME[name] for name in KEYPOINT_NAMES],
                dtype=np.int64,
            )
        return np.asarray([getattr(self, name) for name in KEYPOINT_NAMES], dtype=np.int64)

    def extract(self, joints: np.ndarray) -> np.ndarray:
        joints = np.asarray(joints, dtype=np.float64)
        if joints.ndim != 3 or joints.shape[-1] != 3:
            raise ValueError(f"Expected human joints with shape (T, J, 3), got {joints.shape}")
        indices = self.indices(joints.shape[1])
        if joints.shape[1] <= int(np.max(indices)):
            raise ValueError(
                f"Human trajectory has only {joints.shape[1]} joints; "
                f"index {int(np.max(indices))} is required"
            )
        return joints[:, indices].copy()


@dataclass(frozen=True)
class MorphologyScales:
    torso: float
    shoulder_width: float
    hip_width: float
    left_upper_arm: float
    right_upper_arm: float
    left_forearm: float
    right_forearm: float
    left_thigh: float
    right_thigh: float
    left_shin: float
    right_shin: float
    left_foot: float
    right_foot: float

    def as_dict(self) -> dict[str, float]:
        return {name: float(value) for name, value in vars(self).items()}


@dataclass(frozen=True)
class InteractionFrame:
    source_vertices: np.ndarray
    laplacian: np.ndarray
    source_laplacian: np.ndarray
    edges: np.ndarray
    body_vertex_count: int


def _median_length(points: np.ndarray, first: str, second: str) -> float:
    i = KEYPOINT_NAMES.index(first)
    j = KEYPOINT_NAMES.index(second)
    lengths = np.linalg.norm(points[:, i] - points[:, j], axis=1)
    valid = lengths[np.isfinite(lengths) & (lengths > 1.0e-6)]
    if valid.size == 0:
        raise ValueError(f"Cannot estimate human segment length {first}->{second}")
    return float(np.median(valid))


def _single_length(points: np.ndarray, first: str, second: str) -> float:
    i = KEYPOINT_NAMES.index(first)
    j = KEYPOINT_NAMES.index(second)
    length = float(np.linalg.norm(points[i] - points[j]))
    if not np.isfinite(length) or length <= 1.0e-6:
        raise ValueError(f"Cannot estimate robot segment length {first}->{second}")
    return length


def _safe_ratio(robot: float, human: float, *, low: float = 0.35, high: float = 2.5) -> float:
    return float(np.clip(robot / max(human, 1.0e-8), low, high))


def estimate_morphology_scales(human: np.ndarray, robot_reference: np.ndarray) -> MorphologyScales:
    """Estimate regional morphology ratios instead of one global height scale."""

    human = np.asarray(human, dtype=np.float64)
    robot_reference = np.asarray(robot_reference, dtype=np.float64)
    if human.ndim != 3 or human.shape[1:] != (len(KEYPOINT_NAMES), 3):
        raise ValueError(f"Unexpected human keypoint shape: {human.shape}")
    if robot_reference.shape != (len(KEYPOINT_NAMES), 3):
        raise ValueError(f"Unexpected robot keypoint shape: {robot_reference.shape}")

    def ratio(first: str, second: str) -> float:
        return _safe_ratio(
            _single_length(robot_reference, first, second),
            _median_length(human, first, second),
        )

    return MorphologyScales(
        torso=ratio("pelvis", "chest"),
        shoulder_width=ratio("left_shoulder", "right_shoulder"),
        hip_width=ratio("left_hip", "right_hip"),
        left_upper_arm=ratio("left_shoulder", "left_elbow"),
        right_upper_arm=ratio("right_shoulder", "right_elbow"),
        left_forearm=ratio("left_elbow", "left_wrist"),
        right_forearm=ratio("right_elbow", "right_wrist"),
        left_thigh=ratio("left_hip", "left_knee"),
        right_thigh=ratio("right_hip", "right_knee"),
        left_shin=ratio("left_knee", "left_ankle"),
        right_shin=ratio("right_knee", "right_ankle"),
        left_foot=ratio("left_ankle", "left_foot"),
        right_foot=ratio("right_ankle", "right_foot"),
    )


def normalize_human_morphology(
    human: np.ndarray,
    scales: MorphologyScales,
    left_wrist_targets: np.ndarray,
    right_wrist_targets: np.ndarray,
    *,
    align_to_wrist_midpoint: bool,
) -> np.ndarray:
    """Rebuild the body tree with fixed morphology and fixed wrist anchors.

    Posed SMPL-X regressed joints do not preserve every measured bone length
    exactly.  Multiplying each noisy frame vector by one clip-wide ratio would
    therefore turn skinning/regression noise into torso-width and limb-length
    pulsation.  We retain each frame's segment *direction*, but normalize its
    magnitude to that segment's robust clip median before applying the regional
    morphology ratio.  This is still regional Omni-style normalization (not
    robot joint-angle imitation), and makes a full-clip solve invariant to how
    the input trajectory is windowed.
    """

    human = np.asarray(human, dtype=np.float64)
    left_wrist_targets = np.asarray(left_wrist_targets, dtype=np.float64)
    right_wrist_targets = np.asarray(right_wrist_targets, dtype=np.float64)
    if human.ndim != 3 or human.shape[1:] != (len(KEYPOINT_NAMES), 3):
        raise ValueError(f"Unexpected human keypoint shape: {human.shape}")
    if left_wrist_targets.shape != (human.shape[0], 3):
        raise ValueError(f"Unexpected left wrist target shape: {left_wrist_targets.shape}")
    if right_wrist_targets.shape != (human.shape[0], 3):
        raise ValueError(f"Unexpected right wrist target shape: {right_wrist_targets.shape}")

    source = np.zeros_like(human)
    index = {name: KEYPOINT_NAMES.index(name) for name in KEYPOINT_NAMES}

    def median_vector_length(vectors: np.ndarray, label: str) -> float:
        lengths = np.linalg.norm(vectors, axis=1)
        valid = lengths[np.isfinite(lengths) & (lengths > 1.0e-6)]
        if valid.size == 0:
            raise ValueError(f"Cannot estimate morphology vector length {label}")
        return float(np.median(valid))

    pelvis = human[:, index["pelvis"]]
    chest = human[:, index["chest"]]
    shoulder_mid = 0.5 * (human[:, index["left_shoulder"]] + human[:, index["right_shoulder"]])
    reference_lengths: dict[str, float] = {
        "torso": median_vector_length(chest - pelvis, "pelvis->chest"),
    }
    for side in ("left", "right"):
        reference_lengths[f"{side}_shoulder"] = median_vector_length(
            human[:, index[f"{side}_shoulder"]] - shoulder_mid,
            f"shoulder_mid->{side}_shoulder",
        )
        for label, first, second in (
            ("hip", "pelvis", f"{side}_hip"),
            ("upper_arm", f"{side}_shoulder", f"{side}_elbow"),
            ("forearm", f"{side}_elbow", f"{side}_wrist"),
            ("thigh", f"{side}_hip", f"{side}_knee"),
            ("shin", f"{side}_knee", f"{side}_ankle"),
            ("foot", f"{side}_ankle", f"{side}_foot"),
        ):
            reference_lengths[f"{side}_{label}"] = median_vector_length(
                human[:, index[second]] - human[:, index[first]],
                f"{first}->{second}",
            )

    def normalized_vector(vector: np.ndarray, reference_length: float) -> np.ndarray:
        length = float(np.linalg.norm(vector))
        if not np.isfinite(length) or length <= 1.0e-8:
            return np.zeros(3, dtype=np.float64)
        return (float(reference_length) / length) * vector

    for frame in range(human.shape[0]):
        h = human[frame]
        out = source[frame]
        out[index["pelvis"]] = h[index["pelvis"]]
        out[index["chest"]] = out[index["pelvis"]] + scales.torso * normalized_vector(
            h[index["chest"]] - h[index["pelvis"]],
            reference_lengths["torso"],
        )
        shoulder_mid_h = 0.5 * (h[index["left_shoulder"]] + h[index["right_shoulder"]])
        for side in ("left", "right"):
            shoulder = index[f"{side}_shoulder"]
            out[shoulder] = out[index["chest"]] + scales.shoulder_width * normalized_vector(
                h[shoulder] - shoulder_mid_h,
                reference_lengths[f"{side}_shoulder"],
            )
            hip = index[f"{side}_hip"]
            out[hip] = out[index["pelvis"]] + scales.hip_width * normalized_vector(
                h[hip] - h[index["pelvis"]],
                reference_lengths[f"{side}_hip"],
            )
            elbow = index[f"{side}_elbow"]
            out[elbow] = out[shoulder] + getattr(scales, f"{side}_upper_arm") * normalized_vector(
                h[elbow] - h[shoulder],
                reference_lengths[f"{side}_upper_arm"],
            )
            wrist = index[f"{side}_wrist"]
            out[wrist] = out[elbow] + getattr(scales, f"{side}_forearm") * normalized_vector(
                h[wrist] - h[elbow],
                reference_lengths[f"{side}_forearm"],
            )
            knee = index[f"{side}_knee"]
            out[knee] = out[hip] + getattr(scales, f"{side}_thigh") * normalized_vector(
                h[knee] - h[hip],
                reference_lengths[f"{side}_thigh"],
            )
            ankle = index[f"{side}_ankle"]
            out[ankle] = out[knee] + getattr(scales, f"{side}_shin") * normalized_vector(
                h[ankle] - h[knee],
                reference_lengths[f"{side}_shin"],
            )
            foot = index[f"{side}_foot"]
            out[foot] = out[ankle] + getattr(scales, f"{side}_foot") * normalized_vector(
                h[foot] - h[ankle],
                reference_lengths[f"{side}_foot"],
            )

        predicted_midpoint = 0.5 * (out[index["left_wrist"]] + out[index["right_wrist"]])
        target_midpoint = 0.5 * (left_wrist_targets[frame] + right_wrist_targets[frame])
        if align_to_wrist_midpoint:
            out += target_midpoint - predicted_midpoint
        out[index["left_wrist"]] = left_wrist_targets[frame]
        out[index["right_wrist"]] = right_wrist_targets[frame]
    return source


def adjacency_from_tetrahedra(tetrahedra: np.ndarray, vertex_count: int) -> list[list[int]]:
    adjacency = [set() for _ in range(vertex_count)]
    for tetrahedron in np.asarray(tetrahedra, dtype=np.int64):
        for first in range(4):
            for second in range(first + 1, 4):
                a = int(tetrahedron[first])
                b = int(tetrahedron[second])
                adjacency[a].add(b)
                adjacency[b].add(a)
    return [sorted(neighbors) for neighbors in adjacency]


def uniform_laplacian(adjacency: list[list[int]]) -> np.ndarray:
    count = len(adjacency)
    matrix = np.zeros((count, count), dtype=np.float64)
    for vertex, neighbors in enumerate(adjacency):
        if not neighbors:
            continue
        matrix[vertex, vertex] = 1.0
        matrix[vertex, neighbors] = -1.0 / float(len(neighbors))
    return matrix


def edges_from_adjacency(adjacency: list[list[int]]) -> np.ndarray:
    edges = {(min(i, j), max(i, j)) for i, neighbors in enumerate(adjacency) for j in neighbors}
    return np.asarray(sorted(edges), dtype=np.int64).reshape(-1, 2)


def _semantic_fallback_adjacency(vertex_count: int, body_vertex_count: int) -> list[list[int]]:
    adjacency = [set() for _ in range(vertex_count)]
    body_edges = (
        ("pelvis", "chest"),
        ("chest", "left_shoulder"),
        ("chest", "right_shoulder"),
        ("left_shoulder", "left_elbow"),
        ("right_shoulder", "right_elbow"),
        ("left_elbow", "left_wrist"),
        ("right_elbow", "right_wrist"),
        ("pelvis", "left_hip"),
        ("pelvis", "right_hip"),
        ("left_hip", "left_knee"),
        ("right_hip", "right_knee"),
        ("left_knee", "left_ankle"),
        ("right_knee", "right_ankle"),
        ("left_ankle", "left_foot"),
        ("right_ankle", "right_foot"),
        ("left_shoulder", "right_shoulder"),
        ("left_hip", "right_hip"),
    )
    for first, second in body_edges:
        a = KEYPOINT_NAMES.index(first)
        b = KEYPOINT_NAMES.index(second)
        adjacency[a].add(b)
        adjacency[b].add(a)
    for anchor in range(body_vertex_count, vertex_count):
        for body in range(body_vertex_count):
            adjacency[anchor].add(body)
            adjacency[body].add(anchor)
    return [sorted(neighbors) for neighbors in adjacency]


def build_interaction_frame(source_vertices: np.ndarray, *, body_vertex_count: int) -> InteractionFrame:
    """Tetrahedralize one source frame and compute its Laplacian coordinates."""

    vertices = np.asarray(source_vertices, dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError(f"Expected interaction vertices with shape (V, 3), got {vertices.shape}")
    if vertices.shape[0] < 4:
        raise ValueError("At least four interaction vertices are required")
    try:
        tetrahedra = Delaunay(vertices, qhull_options="QJ Qbb Qc Qz").simplices
        tetrahedra = tetrahedra[np.all(tetrahedra < vertices.shape[0], axis=1)]
        adjacency = adjacency_from_tetrahedra(tetrahedra, vertices.shape[0])
        if any(not neighbors for neighbors in adjacency):
            raise QhullError("Delaunay produced isolated vertices")
    except QhullError:
        adjacency = _semantic_fallback_adjacency(vertices.shape[0], body_vertex_count)
    laplacian = uniform_laplacian(adjacency)
    return InteractionFrame(
        source_vertices=vertices.copy(),
        laplacian=laplacian,
        source_laplacian=laplacian @ vertices,
        edges=edges_from_adjacency(adjacency),
        body_vertex_count=int(body_vertex_count),
    )


def ground_anchor_grid(center_xy: np.ndarray, *, z: float, radius: float, size: int) -> np.ndarray:
    size = max(int(size), 2)
    center = np.asarray(center_xy, dtype=np.float64).reshape(2)
    axis = np.linspace(-float(radius), float(radius), size)
    xx, yy = np.meshgrid(axis, axis)
    return np.column_stack(
        [xx.reshape(-1) + center[0], yy.reshape(-1) + center[1], np.full(xx.size, float(z))]
    )


def estimate_foot_contacts(
    human_keypoints: np.ndarray,
    *,
    fps: float,
    height_threshold_m: float,
    vertical_speed_threshold_m_s: float,
    horizontal_speed_threshold_m_s: float | None = None,
    adaptive_horizontal_speed: bool = False,
    horizontal_speed_noise_multiplier: float = 6.0,
    horizontal_speed_cap_m_s: float = 0.60,
    horizontal_reliability_noise_m_s: float = 0.05,
    smoothing_window_s: float = 0.0,
    maximum_planar_excursion_m: float | None = None,
    minimum_contact_duration_s: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Infer stationary support, not merely a low foot, and reject short pulses."""

    points = np.asarray(human_keypoints, dtype=np.float64)
    masks = []
    for side in ("left", "right"):
        index = KEYPOINT_NAMES.index(f"{side}_foot")
        raw_foot = points[:, index].copy()
        foot = raw_foot.copy()
        requested_window = round(float(smoothing_window_s) * float(fps))
        if requested_window >= 3 and foot.shape[0] >= 3:
            window = min(requested_window, foot.shape[0])
            if window % 2 == 0:
                window -= 1
            if window >= 3:
                foot = savgol_filter(
                    foot,
                    window_length=window,
                    polyorder=min(2, window - 1),
                    axis=0,
                    mode="interp",
                )
        z = foot[:, 2]
        vertical_speed = np.zeros_like(z)
        horizontal_speed = np.zeros_like(z)
        if z.size > 1:
            vertical_speed[1:] = np.abs(np.diff(z)) * float(fps)
            vertical_speed[0] = vertical_speed[1]
            horizontal_speed[1:] = np.linalg.norm(np.diff(foot[:, :2], axis=0), axis=1) * float(fps)
            horizontal_speed[0] = horizontal_speed[1]
        floor = float(np.percentile(z, 5.0))
        low_enough = z <= floor + float(height_threshold_m)
        horizontal_reliable = True
        if adaptive_horizontal_speed and np.any(low_enough):
            noise_floor = float(np.percentile(horizontal_speed[low_enough], 10.0))
            horizontal_reliable = noise_floor <= float(horizontal_reliability_noise_m_s)
            if not horizontal_reliable:
                # High planar noise makes both velocity gating and excursion
                # segmentation create false simultaneous swing frames.  Fall
                # back to the original height/vertical-speed evidence, while
                # the robot-side interval anchor still removes actual skating.
                foot = raw_foot
                z = foot[:, 2]
                vertical_speed = np.zeros_like(z)
                horizontal_speed = np.zeros_like(z)
                if z.size > 1:
                    vertical_speed[1:] = np.abs(np.diff(z)) * float(fps)
                    vertical_speed[0] = vertical_speed[1]
                    horizontal_speed[1:] = np.linalg.norm(np.diff(foot[:, :2], axis=0), axis=1) * float(fps)
                    horizontal_speed[0] = horizontal_speed[1]
                floor = float(np.percentile(z, 5.0))
                low_enough = z <= floor + float(height_threshold_m)
        raw = low_enough & (vertical_speed <= float(vertical_speed_threshold_m_s))
        if horizontal_speed_threshold_m_s is not None and horizontal_reliable:
            horizontal_threshold = float(horizontal_speed_threshold_m_s)
            if adaptive_horizontal_speed and np.any(low_enough):
                noise_floor = float(np.percentile(horizontal_speed[low_enough], 10.0))
                adaptive_threshold = min(
                    float(horizontal_speed_cap_m_s),
                    float(horizontal_speed_noise_multiplier) * noise_floor,
                )
                horizontal_threshold = max(
                    horizontal_threshold,
                    adaptive_threshold,
                )
            raw &= horizontal_speed <= horizontal_threshold
        # Close isolated one-frame holes without locking world-space XY.
        if raw.size >= 3:
            raw[1:-1] |= raw[:-2] & raw[2:]
        minimum_frames = max(
            1,
            int(np.ceil(max(float(minimum_contact_duration_s), 0.0) * float(fps))),
        )
        support = np.zeros_like(raw)
        start = 0
        maximum_excursion = (
            None
            if maximum_planar_excursion_m is None or not horizontal_reliable
            else float(maximum_planar_excursion_m)
        )
        while start < raw.size:
            if not raw[start]:
                start += 1
                continue
            raw_end = start + 1
            while raw_end < raw.size and raw[raw_end]:
                raw_end += 1
            candidate_start = start
            while candidate_start < raw_end:
                seed_end = min(candidate_start + minimum_frames, raw_end)
                anchor = np.median(foot[candidate_start:seed_end, :2], axis=0)
                candidate_end = candidate_start
                while candidate_end < raw_end and (
                    maximum_excursion is None
                    or np.linalg.norm(foot[candidate_end, :2] - anchor) <= maximum_excursion
                ):
                    candidate_end += 1
                if candidate_end - candidate_start >= minimum_frames:
                    support[candidate_start:candidate_end] = True
                # Leave the first out-of-anchor frame as a genuine interval
                # break; a new stationary support anchor may be acquired next.
                candidate_start = max(candidate_end + 1, candidate_start + 1)
            start = raw_end
        masks.append(support)
    return masks[0], masks[1]


def stable_support_anchor_mask(
    contact: np.ndarray,
    *,
    fps: float,
    minimum_duration_s: float,
) -> np.ndarray:
    """Keep only contact intervals reliable enough for a world-pose anchor.

    A short contact pulse may still be physically grounded and therefore stays
    in the independent contact/support schedule.  It must not automatically
    become a no-skating XY/yaw lock, because a monocular stationary detector's
    brief false positive can select an infeasible whole-body branch.
    """

    values = np.asarray(contact, dtype=bool).reshape(-1)
    stable = np.zeros_like(values)
    minimum_frames = max(
        1,
        int(np.ceil(max(float(minimum_duration_s), 0.0) * float(fps))),
    )
    start = 0
    while start < values.size:
        if not values[start]:
            start += 1
            continue
        end = start + 1
        while end < values.size and values[end]:
            end += 1
        if end - start >= minimum_frames:
            stable[start:end] = True
        start = end
    return stable


def complete_grounded_support_gaps(
    human_keypoints: np.ndarray,
    left_contact: np.ndarray,
    right_contact: np.ndarray,
    *,
    maximum_ground_relative_height_m: float,
    switch_penalty_m: float = 0.03,
    transition_overlap_frames: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fill false flight intervals when at least one human foot is near ground.

    Stationary-contact gates can reject both feet under monocular jitter even
    though the motion is visibly grounded.  This post-process does not turn a
    high-foot jump into support: a frame is filled only when at least one foot
    lies within the configured height of its robust low percentile.  A tiny
    two-state dynamic program then chooses the lower foot while discouraging
    left/right chattering and respecting neighboring observed contacts.
    """

    points = np.asarray(human_keypoints, dtype=np.float64)
    left = np.asarray(left_contact, dtype=bool).reshape(-1).copy()
    right = np.asarray(right_contact, dtype=bool).reshape(-1).copy()
    if left.shape != right.shape or left.size != points.shape[0]:
        raise ValueError("Foot contacts and human keypoints have different lengths")
    foot_height = np.column_stack(
        [
            points[:, KEYPOINT_NAMES.index("left_foot"), 2],
            points[:, KEYPOINT_NAMES.index("right_foot"), 2],
        ]
    )
    # Use one shared floor.  A per-foot percentile would incorrectly declare
    # a foot that stays airborne for the entire clip to be "grounded" at its
    # own elevated baseline.
    floor = float(np.percentile(foot_height, 5.0))
    relative_height = np.maximum(foot_height - floor, 0.0)
    height_limit = max(float(maximum_ground_relative_height_m), 0.0)
    switch_penalty = max(float(switch_penalty_m), 0.0)
    unsupported = ~(left | right)
    frame = 0
    while frame < left.size:
        if not unsupported[frame]:
            frame += 1
            continue
        gap_end = frame + 1
        while gap_end < left.size and unsupported[gap_end]:
            gap_end += 1
        eligible_any = np.any(
            relative_height[frame:gap_end] <= height_limit,
            axis=1,
        )
        local_start = 0
        while local_start < eligible_any.size:
            if not eligible_any[local_start]:
                local_start += 1
                continue
            local_end = local_start + 1
            while local_end < eligible_any.size and eligible_any[local_end]:
                local_end += 1
            start = frame + local_start
            end = frame + local_end
            length = end - start
            cost = np.full((length, 2), np.inf, dtype=np.float64)
            back = np.full((length, 2), -1, dtype=np.int64)
            previous_set = (
                np.asarray([left[start - 1], right[start - 1]], dtype=bool)
                if start > 0
                else np.zeros(2, dtype=bool)
            )
            next_set = (
                np.asarray([left[end], right[end]], dtype=bool)
                if end < left.size
                else np.zeros(2, dtype=bool)
            )
            for side in range(2):
                if relative_height[start, side] > height_limit:
                    continue
                boundary = switch_penalty if np.any(previous_set) and not previous_set[side] else 0.0
                cost[0, side] = relative_height[start, side] + boundary
            for offset in range(1, length):
                for side in range(2):
                    if relative_height[start + offset, side] > height_limit:
                        continue
                    candidates = cost[offset - 1] + switch_penalty * np.asarray(
                        [side != 0, side != 1],
                        dtype=np.float64,
                    )
                    predecessor = int(np.argmin(candidates))
                    cost[offset, side] = candidates[predecessor] + relative_height[start + offset, side]
                    back[offset, side] = predecessor
            terminal_cost = cost[-1].copy()
            if np.any(next_set):
                terminal_cost += switch_penalty * ~next_set
            state = int(np.argmin(terminal_cost))
            if np.isfinite(terminal_cost[state]):
                states = np.zeros(length, dtype=np.int64)
                states[-1] = state
                for offset in range(length - 1, 0, -1):
                    states[offset - 1] = back[offset, states[offset]]
                selected = np.arange(start, end)
                left[selected[states == 0]] = True
                right[selected[states == 1]] = True
            local_start = local_end
        frame = gap_end
    # A support transfer cannot jump directly from one disjoint sole polygon
    # to the other.  Extend the incoming foot backward and the outgoing foot
    # forward to create a short double-support weight-transfer phase.
    overlap = max(int(transition_overlap_frames), 0)
    if overlap > 0 and left.size > 1:
        original_left = left.copy()
        original_right = right.copy()
        for side, other in (
            (left, original_right),
            (right, original_left),
        ):
            original_side = original_left if side is left else original_right
            for index in range(1, left.size):
                if not original_side[index - 1] and original_side[index] and other[index - 1]:
                    side[max(0, index - overlap) : index] = True
                if original_side[index - 1] and not original_side[index] and other[index]:
                    side[index : min(left.size, index + overlap)] = True
    return left, right


def augment_near_ground_secondary_support(
    human_keypoints: np.ndarray,
    left_contact: np.ndarray,
    right_contact: np.ndarray,
    *,
    fps: float,
    maximum_ground_relative_height_m: float,
    maximum_vertical_speed_m_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Ground a low, slow secondary foot without granting an XY/yaw anchor.

    A human contact detector often reports one stationary stance foot while
    the other foot hovers only a few centimetres above the estimated floor.
    For quasi-static manipulation, forcing the robot to remain single-support
    in that state creates an unnecessary COM/reach conflict.  The returned
    contact masks may add the secondary foot; stationary lock confidence stays
    in the separate raw lock-allowed masks maintained by the solver.
    """

    points = np.asarray(human_keypoints, dtype=np.float64)
    left = np.asarray(left_contact, dtype=bool).reshape(-1).copy()
    right = np.asarray(right_contact, dtype=bool).reshape(-1).copy()
    if left.shape != right.shape or left.size != points.shape[0]:
        raise ValueError("Foot contacts and human keypoints have different lengths")
    foot_height = np.column_stack(
        [
            points[:, KEYPOINT_NAMES.index("left_foot"), 2],
            points[:, KEYPOINT_NAMES.index("right_foot"), 2],
        ]
    )
    floor = float(np.percentile(foot_height, 5.0))
    relative_height = np.maximum(foot_height - floor, 0.0)
    vertical_speed = np.abs(np.gradient(foot_height, axis=0) * float(fps))
    height_limit = max(float(maximum_ground_relative_height_m), 0.0)
    speed_limit = max(float(maximum_vertical_speed_m_s), 0.0)
    for frame in range(left.size):
        if left[frame] == right[frame]:
            continue
        secondary = 1 if left[frame] else 0
        if (
            relative_height[frame, secondary] <= height_limit
            and vertical_speed[frame, secondary] <= speed_limit
        ):
            if secondary == 0:
                left[frame] = True
            else:
                right[frame] = True
    return left, right
