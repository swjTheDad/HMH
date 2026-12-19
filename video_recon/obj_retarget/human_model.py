"""Differentiable Human3R SMPL-X evaluation in the existing scene gauge."""
from pathlib import Path
import subprocess

import numpy as np
import torch
import smplx
from smplx.lbs import batch_rodrigues

ARM_JOINTS = (16, 18, 20, 17, 19, 21)
HAND_SLICES = {'left': slice(22, 37), 'right': slice(37, 52)}
KINEMATIC_HANDS = {'left': np.arange(25, 40), 'right': np.arange(40, 55)}
TIPS = {'left': [5361, 4933, 5058, 5169, 5286],
        'right': [8079, 7669, 7794, 7905, 8022]}
DIGITS = ('thumb', 'index', 'middle', 'ring', 'pinky')


def ensure_readable(path, timeout=3.0):
    """Verify a model weight file actually delivers bytes within `timeout` seconds instead of hanging in FUSE D-state."""
    p = Path(path)
    if p.is_dir():
        candidates = [c for c in p.glob('SMPLX_*.pkl')] or list(p.glob('*.pkl'))
        p = candidates[0] if candidates else p
    r = subprocess.run(['timeout', '-k', '1', str(timeout), 'head', '-c', '64', str(p)], capture_output=True)
    if r.returncode != 0 or (p.exists() and p.is_file() and p.stat().st_size > 0 and len(r.stdout) == 0):
        raise FileNotFoundError(
            f'SMPL-X model file is unreadable (0 bytes within {timeout}s timeout on mounted storage): {p}'
        )
    return str(path)


def load_parameters(raw, ids):
    frames = [dict(np.load(Path(raw)/f'smpl/{int(i):06d}.npz', allow_pickle=False)) for i in ids]
    return {key: np.concatenate([z[key] for z in frames], axis=0)
            for key in ('rotvec', 'shape', 'expression', 'transl')}


class HumanModel:
    def __init__(self, config, parameters, scene, device='cpu', reference_frames=None):
        self.device = device
        ensure_readable(config['smplx_model'])
        self.model = smplx.create(config['smplx_model'], model_type='smplx',
            gender=config.get('gender', 'male'), ext='pkl', num_betas=10,
            use_pca=False, flat_hand_mean=True).to(device)
        self.model.requires_grad_(False)
        self.parameters = {k: torch.as_tensor(v, dtype=torch.float32, device=device)
                           for k,v in parameters.items()}
        self.scale = float(scene['global_scale'])
        self.translation = torch.as_tensor(scene['camera_root_translation'], dtype=torch.float32, device=device)
        self.faces = self.model.faces
        # Human3R's camera translation locates the original local head center.
        # Keep that reference fixed for derived poses: recentering on a changed
        # head would otherwise translate the pelvis and legs when the spine bends.
        # Cache once, with each frame's own shape/expression and original pose.
        count=len(self.parameters['rotvec'])
        frames=np.arange(count) if reference_frames is None else np.unique(np.asarray(reference_frames,int))
        if np.any(frames<0) or np.any(frames>=count):raise ValueError('Invalid reference frames')
        self.reference_frames=None if reference_frames is None else set(frames.tolist())
        centers=torch.zeros((count,1,3),dtype=torch.float32,device=device)
        with torch.no_grad():
            for start in range(0, len(frames), 16):
                ids = torch.as_tensor(frames[start:start+16],device=device)
                body = self._local_body(self.parameters['rotvec'][ids], ids)
                centers[ids]=body.joints[:, 15:16].detach()
        self.reference_head_center_local = centers

    def _local_body(self, rv, ids):
        """SMPL-X local geometry, before the fixed source-camera transform."""
        p = self.parameters
        n = len(ids)
        return self.model(global_orient=torch.zeros(n,3,device=self.device),
            body_pose=rv[:,1:22].flatten(1), left_hand_pose=rv[:,22:37].flatten(1),
            right_hand_pose=rv[:,37:52].flatten(1), jaw_pose=rv[:,52],
            leye_pose=torch.zeros(n,3,device=self.device), reye_pose=torch.zeros(n,3,device=self.device),
            transl=torch.zeros(n,3,device=self.device),
            betas=p['shape'][ids], expression=p['expression'][ids])

    def forward(self, rotvec=None, ids=None):
        if ids is None:
            ids = torch.arange(len(self.parameters['rotvec']), device=self.device)
        else:
            ids = torch.as_tensor(ids,dtype=torch.long,device=self.device)
        if self.reference_frames is not None and not set(ids.detach().cpu().tolist())<=self.reference_frames:
            raise ValueError('Sparse hand model evaluated outside its prepared anchor frames')
        rv = self.parameters['rotvec'][ids] if rotvec is None else rotvec
        body = self._local_body(rv, ids)
        r = batch_rodrigues(rv[:,0])
        center = self.reference_head_center_local[ids]
        vertices = (body.vertices-center) @ r.transpose(1,2) * self.scale + self.translation[ids,None]
        joints = (body.joints-center) @ r.transpose(1,2) * self.scale + self.translation[ids,None]
        return vertices, joints

    def evaluate(self, rotvec=None, batch_size=16):
        vertices, joints = [], []
        with torch.no_grad():
            for start in range(0,len(self.parameters['rotvec']),batch_size):
                ids = torch.arange(start,min(start+batch_size,len(self.parameters['rotvec'])),device=self.device)
                rv = None if rotvec is None else torch.as_tensor(rotvec[ids.cpu().numpy()],dtype=torch.float32,device=self.device)
                v,j = self.forward(rv,ids)
                vertices.append(v.cpu().numpy()); joints.append(j.cpu().numpy())
        return np.concatenate(vertices), np.concatenate(joints)
