"""The fitted motion as one SMPL-X file.

Keys: rotvec (n,53,3) (root, body, left hand, right hand, jaw), shape (n,10) (one shape, repeated),
expression (n,10), camera_root_translation (n,3) and reference_head_center_local (n,1,3) (the
placement x = (x_local - c) R_root^T * global_scale + t), global_scale, vertices_camera,
joints_camera, faces, left/right_hand_pose (n,45), frame_ids, fps, human_valid, human_recovered (the valid frames the
baseline had no start for: fitted to the image from a start carried from the frames with one, clip.carried),
legs_completed (frames whose unseen legs started standing, clip.standing).
"""
import numpy as np

from .body import ROTVEC_BASE


def motion(path, clip, body, result):
    rotvec = np.asarray(result['rotvec'], np.float32)
    data = dict(rotvec=rotvec, shape=np.repeat(clip.betas[None], clip.n, 0).astype(np.float32),
                expression=clip.expression.astype(np.float32),
                camera_root_translation=np.asarray(result['translation'], np.float32),
                reference_head_center_local=body.center.cpu().numpy().astype(np.float32),
                global_scale=np.asarray(body.scale * result['size'], np.float64),
                vertices_camera=np.asarray(result['vertices'], np.float32), joints_camera=np.asarray(result['joints'], np.float32),
                faces=body.faces, frame_ids=np.arange(clip.n), fps=np.asarray(clip.fps), human_valid=clip.valid,
                human_recovered=np.asarray(getattr(clip, 'recovered', np.zeros(clip.n, bool)), bool),
                legs_completed=np.asarray(getattr(clip, 'legs_completed', np.zeros(clip.n, bool)), bool))
    if getattr(clip, 'smplx_model', None):
        data.update(smplx_model=np.array(str(clip.smplx_model)), gender=np.array(clip.gender))
    for side, base in ROTVEC_BASE.items():
        data[side + '_hand_pose'] = rotvec[:, base:base + 15].reshape(clip.n, 45)
    np.savez_compressed(path, **data)
    return str(path)
