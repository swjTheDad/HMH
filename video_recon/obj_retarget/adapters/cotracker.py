"""Local CoTracker3 offline predictor, with weights and implementation bound to each observation run."""
import os
from pathlib import Path
import sys

import numpy as np


def settings(overrides=None):
    from ..frontend.runtime import load_runtime
    cfg = dict(load_runtime().get('cotracker3', {}), **(overrides or {}))
    cache = Path(os.environ.get('OBJ_RETARGET_COTRACKER_ROOT', '~/.cache/obj-retarget/cotracker3')).expanduser()
    return (Path(cfg.get('repository') or cache/'source').expanduser().resolve(),
            Path(cfg.get('checkpoint') or cache/'scaled_offline.pth').expanduser().resolve())


def provenance(paths):
    from ..object_refinement.storage import digest, sha
    repo, weight = paths
    if not (repo/'cotracker/predictor.py').is_file() or not weight.is_file():
        raise FileNotFoundError('CoTracker3 needs its local official repository and scaled_offline.pth; set OBJ_RETARGET_COTRACKER_ROOT or configure cotracker3')
    sources = [(str(f.relative_to(repo)),sha(f)) for f in sorted((repo/'cotracker').rglob('*.py'))]
    return dict(model='cotracker3_offline', source=digest(sources), checkpoint=sha(weight))


class Predictor:
    def __init__(self, paths, device):
        import torch
        repo, weight = paths
        sys.path.insert(0,str(repo))
        try:
            from cotracker.predictor import CoTrackerPredictor
            module = sys.modules[CoTrackerPredictor.__module__]
            if not Path(module.__file__).resolve().is_relative_to(repo):
                raise RuntimeError('Another CoTracker checkout is active in this process')
            self.model = CoTrackerPredictor(checkpoint=str(weight),offline=True).eval().to(device)
        finally:
            sys.path.remove(str(repo))
        self.device = torch.device(device)

    def __call__(self, images, queries):
        import torch
        with torch.inference_mode():
            rgb = torch.as_tensor(np.ascontiguousarray(images[...,::-1]),device=self.device)
            video = rgb.permute(0,3,1,2)[None].float()
            points = torch.as_tensor(queries,dtype=torch.float32,device=self.device)[None]
            tracks,visible = self.model(video,queries=points,backward_tracking=True)
            return tracks[0].cpu().numpy(),visible[0].cpu().numpy().astype(float)
