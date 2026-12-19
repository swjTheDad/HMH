"""Hand evidence at keyframes: what the image says about a hand that the body keypoints do not.

At a few keyframes per hand, where the hand is seen clearly, an image model (AnyHand, run on
the clear reference the agent prepared for that frame) estimates the hand's articulation and
orientation. The agent may add which digits touch the object and which stay off it. These are
estimates. The shape and orientation are trusted; the depth and position are not, because
they follow from the object and the body. Per key:

  side, frame, confidence
  rows      (15, 3) finger rows of the person's own SMPL-X hand (AnyHand's MANO rows, mirrored for a left hand)
  rotation  (3, 3) the hand's rotation in the observation camera, corrected for where the crop looks
  keypoints (21, 2) hand joints in observation pixels (OpenPose order: wrist, then thumb .. pinky, 4 each)
  joints    (21, 3) AnyHand's joints relative to the wrist, metres (for convention-free shape checks)
  image, image_keypoints  the clear reference AnyHand saw and its keypoints there (for the boards)
  contact, free  digits ('thumb' .. 'pinky', 'palm') that touch / stay off the object (agent estimate)

AnyHand conventions (checked against the SMPL-X hand): its rows are MANO's 15 local rotations
in SMPL-X order; it sees a left hand mirrored, so a left hand is the right hand reflected in x
(rows (x, y, z) -> (x, -y, -z), rotation G -> M G M). Its rotation is relative to a virtual
camera looking straight at its crop, so in the source camera it is turned by the rotation that
takes the optical axis to the ray through the crop's centre.
"""
import json
from pathlib import Path

import numpy as np

from .body import DIGITS, FINGER_BASE, WRISTS, digit_joint

MIRROR = np.diag([-1., 1., 1.])
TIP_BASE = {'left': 66, 'right': 71}          # SMPL-X fingertip joints, thumb .. pinky


def openpose_of_skin():
    """Hand-skin joint ids (wrist, 15 finger joints in SMPL-X order, 5 tips) in OpenPose order."""
    ids = [0]
    for i, digit in enumerate(DIGITS):
        ids += [1 + digit_joint(digit, k) for k in range(3)] + [16 + i]
    return np.array(ids)


def openpose_of_body(side):
    """SMPL-X body joint ids of one hand in OpenPose order."""
    ids = [WRISTS[side]]
    for i, digit in enumerate(DIGITS):
        ids += [FINGER_BASE[side] + digit_joint(digit, k) for k in range(3)] + [TIP_BASE[side] + i]
    return np.array(ids)


PALM_POINTS = [0, 1, 5, 9, 13, 17]             # wrist and each digit's base: rigid with the wrist (OpenPose order)


def curls(joints):
    """Per digit: the sum of the bends along wrist-base-middle-end-tip, degrees (joints in OpenPose order)."""
    out = {}
    for i, digit in enumerate(DIGITS):
        p = joints[[0, 1 + 4 * i, 2 + 4 * i, 3 + 4 * i, 4 + 4 * i]]
        bones = np.diff(p, axis=0)
        bones = bones / np.maximum(np.linalg.norm(bones, axis=1, keepdims=True), 1e-9)
        out[digit] = np.degrees(np.arccos(np.clip((bones[:-1] * bones[1:]).sum(1), -1, 1)))
    return out


def toward(direction):
    """The rotation taking the optical axis (0, 0, 1) to a direction."""
    from scipy.spatial.transform import Rotation
    z = np.array([0., 0., 1.])
    d = np.asarray(direction, float) / np.linalg.norm(direction)
    axis = np.cross(z, d)
    s = np.linalg.norm(axis)
    return Rotation.from_rotvec(axis / s * np.arctan2(s, z @ d)).as_matrix() if s > 1e-9 else np.eye(3)


def anyhand_key(item, crop, clip, arrays=None):
    """One AnyHand prediction -> a key. crop: the source frame rectangle (x0, y0, x1, y1) its input image shows.
    arrays: the prediction file's arrays where the caller already holds them (dense.packed)."""
    import torch
    from pytorch3d.transforms import matrix_to_axis_angle
    side, f = item['side'], int(item['frame'])
    def fields(z):
        return (z['mano_rotation_matrices_canonical'].astype(np.float32), z['joints_input_camera'].astype(float),
                z['projection_K'].astype(float), z['input_image_size'], z['box_center'].astype(float))
    if arrays is not None:
        q, joints_in, K_in, (width, height), box = fields(arrays)
    else:
        with np.load(item['prediction'], allow_pickle=False) as z:
            q, joints_in, K_in, (width, height), box = fields(z)
    rows = matrix_to_axis_angle(torch.as_tensor(q[1:])).numpy().astype(float)
    G = q[0].astype(float)
    if side == 'left':
        rows, G = rows * [1., -1., -1.], MIRROR @ G @ MIRROR
    x0, y0, x1, y1 = crop
    k = clip.size[0] / clip.frame_size[0]                       # frame pixels -> observation pixels
    to_obs = lambda uv: np.c_[x0 + uv[:, 0] * (x1 - x0) / width, y0 + uv[:, 1] * (y1 - y0) / height] * k
    uv = joints_in @ K_in.T
    keypoints = to_obs(uv[:, :2] / uv[:, 2:])
    centre = to_obs(box[None])[0]                               # where the model's own crop looks
    rotation = toward(np.linalg.inv(clip.K[f]) @ np.r_[centre, 1.]) @ G
    return dict(name=f'{side}_{f:06d}', side=side, frame=f, confidence=float(item.get('confidence', .5)),
                rows=rows, rotation=rotation, keypoints=keypoints, joints=joints_in - joints_in[0],
                contact=[], free=[], image=item.get('image'), image_keypoints=uv[:, :2] / uv[:, 2:], prediction=item['prediction'],
                box=list(map(float, item.get('bbox_xyxy') or [])), crop=list(map(float, crop)))


def digits_of(regions):
    """Region names (index2, palm, ...) -> digit names."""
    return sorted({r.rstrip('123') for r in regions})


def read_contacts(path):
    """Agent contact estimates: {"keys": {KEY: {"contact": [...], "free": [...]}}}, digits or regions; a list of
    {key, contact} rows (an older hand-key summary) is read the same way, without "free"."""
    value = json.loads(Path(path).read_text())
    if isinstance(value.get('keys'), list):                     # older hand-key summary
        return {k['key']: dict(contact=digits_of(k.get('contact', [])), free=[]) for k in value['keys']}
    return {name: dict(contact=digits_of(v.get('contact', [])), free=digits_of(v.get('free', [])))
            for name, v in value['keys'].items()}


def reference_crops(active_root):
    """Clear reference image -> source crop rectangle (x0, y0, x1, y1).

    Newer sessions bind image and enhancement job in reference_images/*/comparison.json,
    older ones only in reference_reviews/*.json; both point at the job's crop.
    """
    crops = {}
    active_root = Path(active_root)
    records = [*active_root.glob('reference_images/*/comparison.json'), *active_root.glob('reference_reviews/*.json')]
    for path in records:
        record = json.loads(path.read_text())
        if 'job' not in record or 'image' not in record:
            continue
        job = json.loads(Path(record['job']['path']).read_text())
        if 'crop_xyxy' in job:
            crops.setdefault(str(Path(record['image']['path']).resolve()), list(map(float, job['crop_xyxy'])))
    return crops


def from_session(session, clip, contacts=None):
    """Keys from a video_task session's anyhand stage (none without it), without the readings its review rejected,
    with contact estimates: the agent's, on its anchors in the active readings, and those given by key name
    (contacts), which win."""
    from ..active_vision import knowledge
    from ..video_task.session import load, result
    if load(session)['stages'].get('anyhand', {}).get('status') != 'complete':
        return []
    record = result(session, 'anyhand')
    rejected = {r['name'] for r in record.get('readings', []) if r.get('decision') == 'reject'}   # misread: no evidence
    items = [item for item in json.loads(Path(record['path']).read_text())['items']
             if f"{item['side']}_{int(item['frame']):06d}" not in rejected]
    active = result(session, 'active')['session']
    crops = reference_crops(active)
    estimates = {f"{a['side']}_{int(a['frame']):06d}": dict(contact=list(a.get('contact', [])), free=list(a.get('free', [])))
                 for a in knowledge(active)['anchors'] if 'contact' in a or 'free' in a}
    estimates.update(read_contacts(contacts) if contacts else {})
    keys = []
    for item in items:
        crop = crops.get(str(Path(item['image']).resolve())) if item.get('image') else None
        if crop is None or not 0 <= int(item['frame']) < clip.n:
            continue
        key = anyhand_key(item, crop, clip)
        key.update(estimates.get(key['name'], {}))
        keys.append(key)
    return sorted(keys, key=lambda k: (k['frame'], k['side']))


def tolerance_px(key, fraction=.08, floor=2.):
    """Image tolerance of a key's keypoints: a fraction of the hand's size in the image."""
    return max(floor, fraction * float(np.ptp(key['keypoints'], 0).max()))
