"""Audit the common controller at the actual Stage A reset in native MuJoCo."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import mujoco as mj
import numpy as np
from campaign_paths import EPISODES, RUNS, write_json
from cpu_physics import ClipAudit


def settled(probe):
    return (probe["position_drift_max_m"] <= .008 and probe["angle_drift_max_rad"] <= .05
            and probe["terminal_speed_m_s"] <= .015 and probe["terminal_angular_speed_rad_s"] <= .05)


def held(probe):
    # Accommodate initial pad seating only when a measured load persists and both
    # linear and angular velocity decay. The separate hands-free bound stays strict.
    return (probe["position_drift_max_m"] <= .016 and probe["angle_drift_max_rad"] <= .15
            and probe["terminal_speed_m_s"] <= .02 and probe["terminal_angular_speed_rad_s"] <= .1
            and sum(probe["final_100ms_normal_force_N"]) > .2)


def _frame_posture_tilts_deg(a, frame):
    """Return (torso_tilt_deg, abs_pelvis_roll_deg) at reference frame via kinematics."""
    robot = a.robot
    robot.reset(frame, still=True)
    m, d = robot.m, robot.d
    tor_id = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "robot/torso_link")
    pel_id = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "robot/pelvis")
    r_tor = d.xmat[tor_id].reshape(3, 3)
    r_pel = d.xmat[pel_id].reshape(3, 3)
    tor_tilt = float(np.rad2deg(np.arccos(np.clip(r_tor[2, 2], -1.0, 1.0))))
    pel_roll = float(abs(np.rad2deg(np.arctan2(r_pel[2, 1], np.hypot(r_pel[2, 0], r_pel[2, 2])))))
    return tor_tilt, pel_roll


def find_start(a, geometry):
    """Independently audit the single reset selected by Stage A in the packaged physics scene."""
    from human2robot.leadin import LeadInConfig

    cfg = LeadInConfig()
    f = int(a.clip["start_frame"])
    row = geometry[f]
    depth = row["depth_m"]
    bare = a.static_probe(f)
    torso, roll = _frame_posture_tilts_deg(a, f)
    rec = {"frame": f, "bare": bare, "torso_tilt_deg": torso, "pelvis_roll_deg": roll}
    checked = {f: rec}
    grasp_active = bool(a.z["contact_phase"][f].any())
    max_torso_rad = np.radians(55.0) if grasp_active else cfg.max_torso_tilt_rad
    if (max(depth[k] for k in ("object_room", "robot_room", "nonfoot_floor", "object_floor"))
            > cfg.contact_tolerance_m or np.radians(torso) > max_torso_rad
            or np.radians(roll) > cfg.max_pelvis_roll_rad):
        return None, "Stage A reset fails native geometry or posture audit", rec, checked
    if settled(bare):
        return f, "free object supported under gravity", rec, checked
    if grasp_active:
        rec["default_hold"] = a.static_probe(f, a.legacy)
        if held(rec["default_hold"]):
            return f, "hand contact confirmed under gravity", rec, checked
    return None, "object lacks support at the prescribed reset", rec, checked


def audit(ep):
    folder = RUNS / "preparation" / ep
    a = ClipAudit(ep)
    geometry = a.geometry_scan()
    write_json(folder / "geometry.json", geometry)
    f, reason, holds, checked = find_start(a, geometry)
    write_json(folder / "start_search.json", checked)
    raw_start = int(a.clip["start_frame"])
    rec = {
        "episode": ep, "mujoco_cpu": mj.__version__, "packager_start": raw_start,
        "start_frame": f, "support": reason, "held_probe": holds,
        "frame0_bare_gravity": a.static_probe(0),
        "frame0_geometry": geometry[0], "proposed_start_geometry": geometry[raw_start],
        "proposed_start_default_hold": a.static_probe(raw_start, a.legacy),
        "selected_geometry": geometry[f] if f is not None else None,
    }
    write_json(folder / "reset_audit.json", rec)
    print(ep, "start", f, "packager", raw_start, reason, flush=True)
    if f is None:
        raise ValueError(f"{ep}: {reason}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("episodes", nargs="*", default=EPISODES)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(audit, args.episodes))
