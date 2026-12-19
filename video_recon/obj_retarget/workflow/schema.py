"""Input contracts retain uncertainties instead of inventing observed contacts."""
import re
import numpy as np
from pathlib import Path

SIDES = ("left", "right")
DIGITS = ("thumb", "index", "middle", "ring", "pinky", "palm")
FOOT_STATES = {"fixed", "pivot", "slide", "airborne", "unknown"}
BODY_PARTS = {"pelvis", "back", "left_knee", "right_knee", "left_elbow", "right_elbow"}
HAND_STATES = {"hold", "touch", "slide", "approach", "release", "free", "unknown"}


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,100}", value):
        raise ValueError("Expected a short filesystem-safe identifier")
    return value


def keyframes(count, stride=10, events=()):
    if type(count) is not int or count < 2 or type(stride) is not int or stride < 1:
        raise ValueError("Positive stride and at least two frames required")
    ids = {0, count - 1, *range(0, count, stride)}
    for frame in events:
        if type(frame) is not int or not 0 <= frame < count:
            raise ValueError("Event frame outside source timeline")
        ids.add(frame)
    return sorted(ids)


def coverage(ranges, count):
    seen = set()
    for row in ranges:
        a, b = row
        if type(a) is not int or type(b) is not int or not 0 <= a <= b < count:
            raise ValueError("Invalid inclusive frame range")
        seen.update(range(a, b + 1))
    if len(seen) != count:
        raise ValueError("Full source viewing must cover every decoded frame")


def active_keyframes(count,stride,events,valid):
    frames=set(keyframes(count,stride,events))
    for f in range(count):
        if valid[f] and (f==0 or f==count-1 or not valid[f-1] or not valid[f+1]):frames.add(f)
    return sorted(f for f in frames if valid[f])


def intervals(rows, count, states):
    cursor = 0
    for row in sorted(rows, key=lambda r: r["start"]):
        a, b = row["start"], row["end"]
        if type(a) is not int or type(b) is not int or a != cursor or not a <= b < count:
            raise ValueError("Intervals must cover the timeline once, without gaps or overlaps")
        if row.get("state") not in states:
            raise ValueError("Unsupported contact state")
        if row.get("basis") not in ("observed", "inferred", "unknown"):
            raise ValueError("Contact basis must distinguish observation, inference and unknown")
        conf = row.get("confidence")
        if not isinstance(conf, (float, int)) or not 0 <= conf <= 1:
            raise ValueError("Contact confidence must be in [0, 1]")
        if row["state"] == "unknown" and conf != 0:
            raise ValueError("Unknown contact has zero confidence")
        cursor = b + 1
    if cursor != count:
        raise ValueError("Contact intervals must include unknown/free portions explicitly")


def sampled_ranges(ranges, count):
    if not ranges or any(type(a) is not int or type(b) is not int or not 0 <= a <= b < count for a, b in ranges):
        raise ValueError("Record the source frames actually sampled")


def source_overview(record, count, episode):
    if record.get("episode_id") != episode or record.get("frame_count") != count:
        raise ValueError("Source overview belongs to another video/timeline")
    sampled_ranges(record.get("viewed_ranges", []), count)
    if not all(isinstance(record.get(k), str) and record[k].strip() for k in ("target", "task_summary")):
        raise ValueError("Identify the target and give a short sampled task summary")
    if any(k in record for k in ("feet", "body_support", "scene_hints", "hands")):
        raise ValueError("Full contact timelines belong to the worker's first source review")
    keyframes(count, 10, record.get("hand_events", []))
    return record


def source_review(record, count, episode):
    """Worker's first complete source viewing, never a main preparation gate."""
    if record.get("episode_id") != episode or record.get("frame_count") != count:
        raise ValueError("Source review belongs to another video/timeline")
    coverage(record.get("viewed_ranges", []), count)
    if not record.get("target", "").strip() or not record.get("notes", "").strip():
        raise ValueError("Actual target identification and viewing notes required")
    for side in SIDES:
        rows = record.get("feet", {}).get(side, [])
        intervals(rows, count, FOOT_STATES)
        for row in rows:
            if row.get("part") not in ("sole", "heel", "forefoot", "none", "unknown"):
                raise ValueError("Foot part must be explicit")
            if row["state"] in ("fixed", "pivot", "slide") and row["part"] in ("none", "unknown"):
                raise ValueError("A support constraint needs an identified foot part")
    keyframes(count, 10, record.get("hand_events", []))
    for part,rows in record.get("body_support",{}).items():
        if part not in BODY_PARTS:raise ValueError("Unsupported body support part")
        intervals(rows,count,{"fixed","slide","free","unknown"})
        for row in rows:
            if row["state"] in ("fixed","slide") and not row.get("surface"):
                raise ValueError("Body support requires an identified scene surface")
    names=set()
    for hint in record.get("scene_hints",[]):
        identifier(hint["name"])
        if hint["name"] in names:raise ValueError("Duplicate scene surface name")
        names.add(hint["name"])
        if hint.get("kind") not in ("ground","wall","support"):raise ValueError("Unsupported scene surface kind")
        if type(hint.get("frame")) is not int or not 0<=hint["frame"]<count:raise ValueError("Scene hint frame outside timeline")
        box=hint.get("bbox_xyxy",[])
        if len(box)!=4 or not (0<=box[0]<box[2] and 0<=box[1]<box[3]):raise ValueError("Scene hint requires source-image pixel rectangle")
    return record


def mask_review(record, count, episode):
    if record.get("episode_id") != episode or record.get("frame_count") != count:
        raise ValueError("SAM3 review belongs to another timeline")
    ranges=record.get('viewed_ranges',[])
    if not ranges or any(type(a) is not int or type(b) is not int or not 0<=a<=b<count for a,b in ranges):
        raise ValueError('Record the object-mask frames actually sampled')
    if record.get("target_only") is not True or record.get("accepted") is not True:
        raise ValueError("Resolve unrelated instances/missing object parts before FP")
    if not record.get("notes") or not record.get("evidence"):
        raise ValueError("Actual mask evidence and notes required")
    return record


def hand_contacts(record, count, episode):
    if record.get("episode_id") != episode or record.get("frame_count") != count:
        raise ValueError("Hand contacts belong to another timeline")
    regions = record.get("regions", {})
    for name, region in regions.items():
        identifier(name)
        bounds = region.get("bounds_fraction")
        if (not isinstance(bounds, list) or len(bounds) != 2 or
                any(len(b) != 3 for b in bounds) or
                any(not -1 <= bounds[0][j] < bounds[1][j] <= 1 for j in range(3))):
            raise ValueError("Contact regions need min/max mesh bounds fractions in [-1,1]")
        if not region.get("description"):
            raise ValueError("Contact region needs a short semantic description")
    for side in SIDES:
        rows = record.get("hands", {}).get(side, [])
        intervals(rows, count, HAND_STATES)
        for row in rows:
            if row.get('grip_kind') not in (None,'wrap','pinch','touch'):
                raise ValueError('grip_kind must be wrap, pinch or touch')
            if 'grip_axis_local' in row:
                axis=np.asarray(row['grip_axis_local'],dtype=float)
                if row.get('grip_kind')!='wrap' or axis.shape!=(3,) or not np.isfinite(axis).all() or np.linalg.norm(axis)<1e-8:
                    raise ValueError('grip_axis_local requires wrap and a finite nonzero local vector')
            observations = row.get('grip_observations', [])
            if observations:
                if row['state'] not in ('hold','touch') or len(observations)<2:
                    raise ValueError('Stable grasp observations need at least two original frames; split slides/regrasps')
                observed_frames=[]
                for observation in observations:
                    f=observation.get('frame');uv=observation.get('uv');size=observation.get('image_size')
                    if type(f) is not int or not row['start']<=f<=row['end']:
                        raise ValueError('Grasp observation outside contact interval')
                    if (not isinstance(uv,list) or len(uv)!=2 or not isinstance(size,list) or len(size)!=2
                            or not all(isinstance(x,(int,float)) and np.isfinite(x) for x in uv+size)
                            or any(size[i]<=0 or not 0<=uv[i]<size[i] for i in range(2))):
                        raise ValueError('Grasp observation needs original-image pixel UV and image_size')
                    if not 0<float(observation.get('confidence',1))<=1:
                        raise ValueError('Grasp observation confidence must be positive')
                    observed_frames.append(f)
                if len(set(observed_frames))!=len(observed_frames):
                    raise ValueError('Grasp observations must use distinct frames')
            for observation in row.get('wrist_observations',[]):
                f=observation.get('frame');uv=observation.get('uv');size=observation.get('image_size')
                if type(f) is not int or not any(r['frame']==f for r in observations):
                    raise ValueError('A wrist observation needs a same-frame original grip observation')
                if (not isinstance(uv,list) or len(uv)!=2 or not isinstance(size,list) or len(size)!=2
                        or not all(isinstance(x,(int,float)) and np.isfinite(x) for x in uv+size)
                        or any(size[i]<=0 or not 0<=uv[i]<size[i] for i in range(2))
                        or not 0<float(observation.get('confidence',1))<=1):
                    raise ValueError('Invalid original-image wrist observation')
            anchors = row.get("anchors", [])
            frames = [a.get("frame") for a in anchors]
            if anchors:
                if row["state"] not in ("hold", "touch", "slide"):
                    raise ValueError("Grasp anchors belong only to active contact intervals")
                if any(type(f) is not int or not row["start"] <= f <= row["end"] for f in frames) or len(set(frames)) != len(frames):
                    raise ValueError("Anchor frames must be distinct and inside their contact interval")
                if row["state"] in ("hold", "touch") and len(anchors) != 1:
                    raise ValueError("A fixed grasp needs one anchor; split intervals for regrasp")
                if row["state"] == "slide" and len(anchors) < 2:
                    raise ValueError("Sliding contact needs at least two anchors")
                for anchor in anchors:
                    if not str(anchor.get("notes", "")).strip():
                        raise ValueError("Anchor needs a short source/geometry rationale")
                    if "contacts" in anchor:
                        one = dict(row, start=0, end=0, contacts=anchor["contacts"])
                        one.pop("anchors", None)
                        one.pop('grip_observations',None)
                        one.pop('wrist_observations',None)
                        hand_contacts(dict(episode_id=episode, frame_count=1, regions=regions,
                                           hands={s:[one] for s in SIDES}), 1, episode)
                        if {(c["digit"],c["region"]) for c in anchor["contacts"]} != {(c["digit"],c["region"]) for c in row.get("contacts", [])}:
                            raise ValueError("Anchor digit/region identities must match the interval; split for regrasp")
            contacts = row.get("contacts", [])
            if row["state"] in ("hold", "touch", "slide") and not contacts:
                raise ValueError("Active contact needs specific digits and object regions")
            for contact in contacts:
                if contact.get("digit") not in DIGITS or contact.get("region") not in regions:
                    raise ValueError("Unknown digit or contact region")
                basis=contact.get("basis",row["basis"]);confidence=contact.get("confidence",row["confidence"])
                if basis not in ("observed","inferred","unknown") or not 0<=confidence<=1 or (basis=="inferred" and confidence>.5):
                    raise ValueError("Contact confidence/basis must preserve weak inferred evidence")
                surface=contact.get("surface",{})
                if not isinstance(surface,dict) or set(surface)-{"point_fraction","normal_local","radius_model"}:
                    raise ValueError("Surface accepts point_fraction, normal_local and radius_model")
                for key in ("point_fraction","normal_local"):
                    if key not in surface:continue
                    v=surface[key]
                    if not isinstance(v,list) or len(v)!=3 or not all(isinstance(x,(int,float)) and np.isfinite(x) for x in v):
                        raise ValueError("Surface vectors must be finite XYZ")
                    if key=="point_fraction" and any(abs(x)>1 for x in v):raise ValueError("Surface point_fraction outside mesh bounds")
                    if key=="normal_local" and np.linalg.norm(v)<1e-6:raise ValueError("Surface normal cannot be zero")
                radius=surface.get("radius_model",.025)
                if not isinstance(radius,(int,float)) or not 0<radius<=.1:raise ValueError("Surface radius_model must be in (0,0.1]")
            if row.get("basis") == "inferred" and row["confidence"] > .5:
                raise ValueError("Inferred contact must remain a weak hypothesis (<=0.5)")
    return record


def grasp_references(record, count, episode, expected_pairs):
    """Main provides sparse frame-local priors, not extrapolated timelines."""
    if record.get("episode_id") != episode or record.get("frame_count") != count:
        raise ValueError("Grasp references belong to another timeline")
    if "hands" in record or "feet" in record:
        raise ValueError("Main grasp references are keyframes, not full contact timelines")
    items = record.get("items", [])
    pairs = [(r.get("frame"), r.get("side")) for r in items]
    if len(pairs) != len(set(pairs)) or set(pairs) != set(expected_pairs):
        raise ValueError("Grasp references must cover the prepared keyframe hand pairs")
    for row in items:
        if type(row.get("frame")) is not int or not 0 <= row["frame"] < count or row.get("side") not in SIDES:
            raise ValueError("Invalid grasp reference frame or side")
        one = dict(row, start=0, end=0)
        hand_contacts(dict(episode_id=episode, frame_count=1, regions=record.get("regions", {}),
                           hands={side:[one] for side in SIDES}), 1, episode)
    return record


def configuration(config):
    if config.get('interaction_mode','independent_video_v2')!='independent_video_v2':
        raise ValueError('Only interaction_mode independent_video_v2 is supported')
    if not config.get('shared_environment'):
        raise ValueError('Main preparation needs a shared environment (scene and one registration per video)')
    # shared_object_scale may come later (workflow set-scale): the asset stage waits for it
    from .engine import gpu_devices
    gpu_devices(config)
    videos = config.get("videos", [])
    if not videos or len({v["episode_id"] for v in videos}) != len(videos):
        raise ValueError("Provide videos with unique episode IDs")
    if config.get("shared_environment"):
        from .shared_environment import definition
        shared=definition(config)
        if not Path(shared["scene"]).is_file():raise ValueError("Missing shared environment scene")
        for video in videos:
            path=shared.get("registrations",{}).get(video["episode_id"])
            if not path or not Path(path).is_file():raise ValueError("Each video needs its own shared environment registration")
            if video.get("scene"):raise ValueError("Shared environment replaces per-video scene overrides")
    for video in videos:
        identifier(video["episode_id"])
        if not Path(video["video"]).is_file():
            raise ValueError(f"Missing video: {video['video']}")
        from .graph import by_name
        unknown = set(video.get("imports", {})) - set(by_name(config))
        if unknown:
            raise ValueError(f"Unsupported preparation imports {sorted(unknown)}; worker contact review/scene cannot be imported as main work")
    stride = config.get("keyframe_stride", 10)
    keyframes(2, stride)
    keyframes(2,config.get('mask_review_stride',10))
    if type(config.get("max_parallel_compute", 1)) is not int or config.get("max_parallel_compute", 1) < 1:
        raise ValueError("Positive compute concurrency required")
    return config
