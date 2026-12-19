"""One static scene per capture location; cheap per-video similarity instances.

No contact annotations, model inference or routine content hashes are needed.
The shared source scene and registrations are explicit inputs, never guessed
from the assumption that videos were captured in the same room.
"""
import copy
from pathlib import Path
import numpy as np
from .io import read, write, locked, stamps, unchanged
from .scene import canonical_scene


def definition(config):
    value = config.get("shared_environment")
    return read(value) if isinstance(value, str) else value


def common_scene(config, root):
    spec = definition(config)
    source = Path(spec["scene"]).resolve()
    inputs = [source]
    if isinstance(config["shared_environment"], str):
        inputs.append(config["shared_environment"])
    base = Path(root)/"shared_environment"
    with locked(base/".lock"):
        pointer = base/"current.json"
        if pointer.exists():
            old = read(pointer)
            if old["inputs"] == stamps(inputs) and unchanged(old["files"]):
                return old
        version = 1+max([int(p.name[1:]) for p in base.glob("v[0-9]*")], default=0)
        out = base/f"v{version:04d}"
        raw = read(source)
        scene = canonical_scene(raw, world_frame=raw.get("coordinates", {}).get("world_frame"))
        scene.update(coordinates=dict(world_frame="shared_environment_world",
                                      units=spec.get("units", "uncalibrated reference units")),
                     reference_episode=spec.get("reference_episode"),
                     basis="shared static geometry; per-video registration preserves its shape",
                     source_scene=str(source))
        write(out/"scene.json", scene)
        result = dict(path=str(out/"scene.json"), source_scene=str(source),
                      inputs=stamps(inputs), files=stamps([out/"scene.json"]), version=version)
        if isinstance(config["shared_environment"], str):
            result["definition"] = str(Path(config["shared_environment"]).resolve())
        write(pointer, result)
        return result


def on_grid(K, size):
    """Intrinsics moved to an image grid of `size` (w, h). DA3 cameras, and the registrations made
    from them, keep the principal point at the image centre, so a camera's own grid is (2 cx, 2 cy)."""
    K = np.array(K, float)
    K[:, :2] *= (np.asarray(size, float)/(2*K[:, :2, 2]))[..., None]
    return K


def registered_camera(config, episode_id):
    """The camera (frame_ids, c2w, K) this video's shared-environment registration was made with,
    or None. Registration keeps the DA3 gauge (c2w) but may refit DA3's focal length."""
    path = ((definition(config) or {}).get("registrations") or {}).get(episode_id)
    if not path:
        return None
    reg = Path(path).resolve()
    cameras = Path(read(reg)["cameras"]).resolve()
    with np.load(cameras, allow_pickle=False) as z:
        return dict(registration=str(reg), cameras=str(cameras), **{k: z[k] for k in ("frame_ids", "c2w", "K")})


def gauge_problem(obs, camera, intrinsics=True):
    """Why observation cameras are not the registered camera, or None when they are."""
    ids, a, b = np.intersect1d(obs["frame_ids"], camera["frame_ids"], return_indices=True)
    if len(ids) != len(obs["frame_ids"]) or not np.allclose(obs["c2w"][a], camera["c2w"][b], atol=1e-6, rtol=1e-6):
        return "Shared environment registration does not match the current DA3 camera gauge"
    K = np.asarray(obs["K"])[a]
    if intrinsics and not np.allclose(K, on_grid(camera["K"][b], 2*K[:, :2, 2]), atol=1e-6, rtol=1e-6):
        return "Observations do not use the registered camera's intrinsics; rebuild the observations stage"
    return None


def similarity(registration):
    s = float(registration["source_to_task_scale"])
    T = np.asarray(registration["source_to_task_rigid"], float)
    if (not np.isfinite(s) or s <= 0 or T.shape != (4, 4) or not np.isfinite(T).all()
            or not np.allclose(T[3], [0, 0, 0, 1])
            or not np.allclose(T[:3, :3].T@T[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(T[:3, :3]), 1)):
        raise ValueError("Invalid source-to-shared similarity")
    return s, T


def instance(scene, registration):
    """x_shared = scale * R @ x_source + t, including support plane normals."""
    s, T = similarity(registration)
    R, t = T[:3, :3], T[:3, 3]
    value = copy.deepcopy(scene)

    def transform(item):
        for field in ("point_world", "center_world"):
            if field in item:
                item[field] = (R.T@(np.asarray(item[field])-t)/s).tolist()
        if "normal_world" in item:
            item["normal_world"] = (R.T@np.asarray(item["normal_world"])).tolist()
        if "rotation_world" in item:
            item["rotation_world"] = (R.T@np.asarray(item["rotation_world"])).tolist()
        if "half_size_world" in item:
            item["half_size_world"] = (np.asarray(item["half_size_world"])/s).tolist()
        if "axes_world" in item:
            item["axes_world"] = (np.asarray(item["axes_world"])@R).tolist()
        if "half_world" in item:
            item["half_world"] = (np.asarray(item["half_world"])/s).tolist()

    if value.get("ground"):
        transform(value["ground"])
    if value.get("up_world") is not None:
        value["up_world"] = (R.T@np.asarray(value["up_world"])).tolist()
    for item in [*value.get("obstacles", []), *value.get("surfaces", {}).values(),
                 *value.get("collision_planes", []), *value.get("support_boxes", [])]:
        transform(item)
    value.update(coordinates=dict(world_frame="episode_source_world", units="uncalibrated source reference units"),
                 source_to_shared=dict(scale=s, rigid=T.tolist()), immutable_shared=True)
    return value


def prepare(spec):
    config, episode = spec["config"], spec["episode"]
    shared = definition(config)
    if not shared:
        raise ValueError("Main preparation needs a shared environment")
    eid = episode["episode_id"]
    reg_path = Path(shared["registrations"][eid]).resolve()
    reg = read(reg_path)
    from ..shared_object_scale.workflow import registration_accepted
    if reg.get("episode_id") != eid or not registration_accepted(reg,reg['cameras']):
        raise ValueError("Shared environment needs this video's accepted static registration")
    if reg.get("environment_overrides"):
        raise ValueError("Per-video geometry overrides are incompatible with a single shared environment")
    similarity(reg)
    # A changed DA3 gauge or focal length must not silently reuse an old camera registration.
    # Read only camera arrays; loading RGB/depth for this check would be wasteful.
    with np.load(spec["dependencies"]["observations"]["path"], allow_pickle=False) as obs:
        problem = gauge_problem({k: obs[k] for k in ("frame_ids", "c2w", "K")}, registered_camera(config, eid))
    if problem:
        raise ValueError(problem)
    common = common_scene(config, spec["workflow_root"])
    value = instance(read(common["path"]), reg)
    value.update(shared_scene=common["path"], registration=str(reg_path), cameras=reg["cameras"])
    if "definition" in common:
        value["definition"] = common["definition"]
    path = Path(spec["output"])/"scene.json"
    write(path, value)
    return dict(mode="shared", path=str(path), **value)
