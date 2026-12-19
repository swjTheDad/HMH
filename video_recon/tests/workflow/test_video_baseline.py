"""The baseline is the handoff's registered Human3R person at one whole-clip scale."""
import numpy as np
import torch
from obj_retarget.workflow.io import write


class Model:
    """Stands in for the SMPL-X model: geometry 9 everywhere, its scale as given."""
    def __init__(self, config, parameters, scene, device='cpu'):
        self.scale = float(scene['global_scale']); n = len(parameters['rotvec'])
        self.parameters = {k: torch.as_tensor(v) for k, v in parameters.items()}
        self.faces = np.zeros((1, 3), int); self.n = n

    def evaluate(self, rotvec=None, batch_size=16):
        return np.full((self.n, 4, 3), 9., np.float32), np.full((self.n, 55, 3), 9., np.float32)


def test_scale_one_keeps_the_saved_geometry_and_a_multiplier_refits_it(tmp_path, monkeypatch):
    from obj_retarget import human_model
    from obj_retarget.video_task.baseline import scaled
    monkeypatch.setattr(human_model, 'HumanModel', Model)
    n = 3
    source = dict(rotvec=np.zeros((n, 53, 3), np.float32), shape=np.zeros((n, 10), np.float32), expression=np.zeros((n, 10), np.float32),
                  transl=np.zeros((n, 3), np.float32), global_scale=np.array(1., np.float32), camera_root_translation=np.zeros((n, 3), np.float32),
                  vertices_camera=np.ones((n, 4, 3), np.float32), joints_camera=np.ones((n, 55, 3), np.float32),
                  faces=np.zeros((1, 3), int), frame_ids=np.arange(n), fps=np.array(10.))
    np.savez(tmp_path/'human.npz', **source); write(tmp_path/'config.json', {})
    handoff = dict(human=dict(path=str(tmp_path/'human.npz'), config=str(tmp_path/'config.json')))
    same = scaled(handoff, 1., tmp_path/'same.npz', device='cpu')
    assert np.array_equal(same['vertices_camera'], source['vertices_camera']) and float(same['global_scale']) == 1.
    bigger = scaled(handoff, 1.1, tmp_path/'bigger.npz', device='cpu')
    assert np.all(bigger['vertices_camera'] == 9.) and np.isclose(float(bigger['global_scale']), 1.1)
    with np.load(tmp_path/'bigger.npz') as z:
        assert z['left_hand_pose'].shape == (n, 45) and np.array_equal(z['shape'], source['shape'])
