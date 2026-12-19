"""The handoff's Human3R person at one whole-clip scale: the motion humanfit starts from."""
import numpy as np
import torch
from ..workflow.io import read


def scaled(handoff, multiplier, output, device='cuda'):
    """Write the baseline motion (the registered Human3R motion, body size times multiplier) to output."""
    from ..human_model import HumanModel, HAND_SLICES, ARM_JOINTS
    with np.load(handoff['human']['path'], allow_pickle=False) as z:
        original = {k: z[k] for k in z.files}
    rotvec, n = original['rotvec'], len(original['frame_ids'])
    has_saved = all(k in original for k in ('vertices_camera', 'joints_camera', 'faces', 'camera_root_translation'))
    model = None
    if not has_saved or 'standard_smplx_transl' in original:
        try:
            model = HumanModel(read(handoff['human']['config']),
                               {k: original[k] for k in ('rotvec', 'shape', 'expression', 'transl')}, original, device)
            model.scale = model.scale * multiplier
        except FileNotFoundError:
            if not has_saved:
                raise
            model = None
    new_scale = float(original['global_scale']) * float(multiplier)
    if has_saved:
        if multiplier == 1:
            vertices, joints = original['vertices_camera'], original['joints_camera']      # the exact saved buffers
        else:
            t = original['camera_root_translation'][:, None]
            vertices = ((original['vertices_camera'] - t) * multiplier + t).astype(original['vertices_camera'].dtype)
            joints = ((original['joints_camera'] - t) * multiplier + t).astype(original['joints_camera'].dtype)
        faces = original['faces']
    else:
        vertices, joints = model.evaluate(rotvec, 24)
        faces = model.faces
    result = dict(original, vertices_camera=vertices, joints_camera=joints,
                  global_scale=np.asarray(new_scale, dtype=original['global_scale'].dtype),
                  camera_root_translation=original['camera_root_translation'].copy(), faces=faces,
                  arm_delta=np.zeros_like(rotvec[:, ARM_JOINTS]))
    for side in HAND_SLICES:
        result[side + '_hand_pose'] = rotvec[:, HAND_SLICES[side]].reshape(n, 45)
    if 'standard_smplx_transl' in result and model is not None:
        m = model.model; w = m.J_regressor[0]
        rest = (w @ m.v_template + model.parameters['shape'] @ torch.einsum('v,vck->kc', w, m.shapedirs)
                + model.parameters['expression'] @ torch.einsum('v,vck->kc', w, m.expr_dirs))
        result['standard_smplx_transl'] = joints[:, 0] / new_scale - rest.detach().cpu().numpy()
    elif 'standard_smplx_transl' in result and multiplier != 1:
        result.pop('standard_smplx_transl', None)
    np.savez_compressed(output, **result)
    return result


def board(handoff, motion, output, count=8, device='cuda'):
    """The baseline over the source at count frames spread over the frames with a person: proportions and identity at
    a glance (one JPEG)."""
    import cv2
    from ..humanfit.render import render
    from ..video_frames import read_frames
    with np.load(motion, allow_pickle=False) as z:
        vertices, faces = z['vertices_camera'], z['faces']
        valid = z['human_valid'] if 'human_valid' in z.files else np.ones(len(vertices), bool)
    with np.load(handoff['observations']['path'], allow_pickle=False) as z:
        K = z['K'].astype(float); size = z['masks'].shape[1:][::-1]
    frames = np.flatnonzero(valid)
    frames = frames[np.linspace(0, len(frames) - 1, min(count, len(frames))).round().astype(int)] if len(frames) else []
    images = read_frames(handoff['video']['path'], [int(f) for f in frames])
    tiles = []
    for f in frames:
        image = images[int(f)]; k = image.shape[1] / size[0]
        Kf = K[f].copy(); Kf[:2] *= k
        over = render([(vertices[f], faces, (.55, .75, .95))], Kf, np.eye(3), np.zeros(3), (image.shape[1], image.shape[0]),
                      device=device, background=image, alpha=.55)
        uv = vertices[f] @ Kf.T; uv = uv[:, :2] / uv[:, 2:]
        x0, y0 = np.maximum(uv.min(0) - 40, 0).astype(int); x1, y1 = np.minimum(uv.max(0) + 40, image.shape[1::-1]).astype(int)
        crop = np.concatenate([image[y0:y1, x0:x1], over[y0:y1, x0:x1]], 1)
        crop = cv2.resize(crop, (max(1, int(crop.shape[1] * 360 / max(1, crop.shape[0]))), 360))
        cv2.putText(crop, f'f{int(f)}', (6, 20), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(crop)
    rows = [np.concatenate(tiles[i:i + 4], 1) for i in range(0, len(tiles), 4)]
    width = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, width - r.shape[1]), (0, 0))) for r in rows]
    cv2.imwrite(str(output), np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return str(output)
