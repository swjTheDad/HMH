"""2D body keypoints of the source frames (Sapiens 0.3B, COCO 17 keypoints, top-down).

The person box of every frame comes from the prepared person mask. extract() runs
this file as a script in the Sapiens environment (configs/workflow_runtime.json
"sapiens") and caches OUT/keypoints.npz: keypoints (n, 17, 2) in the pixels of the
person masks (the camera of K) and scores (n, 17). The script part needs only the
Sapiens environment (mmpose), not this repository.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

COCO = ('nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear', 'left_shoulder', 'right_shoulder',
        'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
        'left_knee', 'right_knee', 'left_ankle', 'right_ankle')
# SMPL-X joint of each COCO keypoint (eyes/ears/nose: SMPL-X face landmarks 57/56, 59/58, 55).
SMPLX_OF_COCO = (55, 57, 56, 59, 58, 16, 17, 18, 19, 20, 21, 1, 2, 4, 5, 7, 8)
LIMBS = ((13, 15, 14, 16), (7, 9, 8, 10))     # left knee and ankle, right knee and ankle; the same for elbows and wrists


def consistent_sides(keypoints, scores, prior_px=3.):
    """Left and right limbs kept on the same limb over time.

    The detector names the sides in every image anew, and in side and back views it swaps them
    for a few frames (the planted front foot is the right ankle, then the left,
    then the right again). For each pair of limbs (knees and ankles, elbows and wrists) one
    choice per frame, as labelled or exchanged, is made for the whole clip at once (dynamic
    programming): the limbs move as little as possible between frames, every point weighted by
    its scores, and each exchanged frame costs prior_px, so the detector's labels hold wherever
    the motion does not decide. Returns new keypoints and scores."""
    k, s = np.array(keypoints, float), np.array(scores, float)
    n = len(k)
    for lk, la, rk, ra in LIMBS:
        order = ([lk, la, rk, ra], [rk, ra, lk, la])                    # as labelled, exchanged
        moves = np.zeros((n, 2, 2))                                   # [frame, choice before, choice now]
        for t in range(1, n):
            for a in range(2):
                for b in range(2):
                    before, now = order[a], order[b]
                    w = np.minimum(s[t - 1, before], s[t, now])
                    moves[t, a, b] = (w * np.linalg.norm(k[t, now] - k[t - 1, before], axis=1)).sum() + prior_px * b
        cost, back = np.array([0., prior_px]), np.zeros((n, 2), int)
        for t in range(1, n):
            total = cost[:, None] + moves[t]
            back[t] = total.argmin(0)
            cost = total.min(0)
        choice = np.zeros(n, int)
        choice[-1] = int(cost.argmin())
        for t in range(n - 1, 0, -1):
            choice[t - 1] = back[t, choice[t]]
        swap = choice == 1
        k[np.ix_(swap, order[0])], s[np.ix_(swap, order[0])] = k[np.ix_(swap, order[1])], s[np.ix_(swap, order[1])]
    return k, s


def person_boxes(people):
    """(n, 4) x0, y0, x1, y1 of each person mask in its own pixels; NaN where empty."""
    boxes = np.full((len(people), 4), np.nan)
    for f, mask in enumerate(people):
        ys, xs = np.nonzero(mask)
        if len(xs):
            boxes[f] = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    return boxes


def shared_name(key, config, frames_dir):
    """The name under which runs of one video share these keypoints: the same frames (their folder, how many, the
    newest), person boxes and model files (by size and time: a replaced checkpoint is another model)."""
    import hashlib
    def stamp(p):
        s = Path(p).stat()
        return [str(Path(p).resolve()), s.st_size, s.st_mtime_ns]
    frames = sorted(Path(frames_dir).glob('*.png')) or sorted(Path(frames_dir).glob('*.jpg'))
    seen = [len(frames), max((f.stat().st_mtime_ns for f in frames), default=0)]
    model = [stamp(config[k]) for k in ('config', 'checkpoint') if config.get(k) and Path(config[k]).is_file()]
    return hashlib.sha256(json.dumps([key, seen, model]).encode()).hexdigest()[:32]


def extract(frames_dir, frame_size, people, out, runtime=None, shared=None, known=(), cached_only=False):
    """Keypoints of every frame in the pixels of the person masks; cached in OUT/keypoints.npz. shared: a folder the
    runs of one video have in common (its session's cache): every person-alone, whole-body, local and repair pass
    reads the same frames with the same boxes and model, and each spent three to four minutes detecting them again;
    the first pass's keypoints are copied instead (the same evidence for every pass, not a re-detection of it).
    known: keypoint files made before this one (the main preparation detects them for the person's size, on the same
    frames and masks): one made of these frames and boxes with this model is copied too, so a video's first pass does
    not detect them a second time either."""
    import hashlib
    import os
    import shutil
    from ..frontend.runtime import load_runtime
    out = Path(out); path = out / 'keypoints.npz'
    boxes = person_boxes(people) * (frame_size[0] / people.shape[2])     # mask pixels -> frame pixels
    key = json.dumps(dict(frames=str(Path(frames_dir).resolve()),
                          boxes=hashlib.sha256(np.ascontiguousarray(boxes).tobytes()).hexdigest()))
    if path.is_file():
        with np.load(path, allow_pickle=False) as z:
            if 'key' in z.files and str(z['key']) == key:
                return path
    config = load_runtime(runtime or os.environ.get('OBJ_RETARGET_WORKFLOW_RUNTIME') or Path(__file__).resolve().parents[2] / 'configs' / 'workflow_runtime.json')['sapiens']
    out.mkdir(parents=True, exist_ok=True)
    store = Path(shared) / 'keypoints' / (shared_name(key, config, frames_dir) + '.npz') if shared else None
    if store is not None and store.is_file():
        shutil.copyfile(store, path)
        return path
    for earlier in known:
        if not Path(earlier).is_file():
            continue
        with np.load(earlier, allow_pickle=False) as z:
            same = ('key' in z.files and str(z['key']) == key and 'model' in z.files and str(z['model']) == str(config['checkpoint']))
        if same:
            shutil.copyfile(earlier, path)
            if store is not None:
                store.parent.mkdir(parents=True, exist_ok=True)
                part = store.with_name(f'{store.stem}.{os.getpid()}.part')
                shutil.copyfile(path, part)
                os.replace(part, store)
            return path
    if cached_only:
        return None
    from ..human_model import ensure_readable
    ensure_readable(config['checkpoint'])
    np.save(out / 'person_boxes.npy', boxes)
    raw = out / 'keypoints_frame_pixels.npz'
    subprocess.run([config['python'], __file__, str(frames_dir), str(out / 'person_boxes.npy'), str(raw),
                    config['root'], config['config'], config['checkpoint']], check=True)
    with np.load(raw, allow_pickle=False) as z:
        keypoints, scores = z['keypoints'] * (people.shape[2] / frame_size[0]), z['scores']
    np.savez_compressed(path, keypoints=keypoints, scores=scores, names=np.array(COCO), key=key,
                        model=config['checkpoint'])
    if store is not None:                                   # whole or not at all: another pass may be reading the folder
        store.parent.mkdir(parents=True, exist_ok=True)
        part = store.with_name(f'{store.stem}.{os.getpid()}.part')
        shutil.copyfile(path, part)
        os.replace(part, store)
    return path


def compatible_imports(root):
    """The Sapiens repository's mmpose/mmpretrain on this host (torch 2.7, newer transformers)."""
    import types
    import torch
    if 'torch.distributed.optim' not in sys.modules:       # avoids a torch 2.7 JIT crash in MMEngine
        stub = types.ModuleType('torch.distributed.optim'); stub.ZeroRedundancyOptimizer = object
        sys.modules['torch.distributed.optim'] = stub
    from mmengine.registry import Registry
    register = Registry._register_module

    def tolerant(self, module, module_name=None, force=False):
        names = [module_name] if isinstance(module_name, str) else module_name
        if names and 'Adafactor' in names and not force and 'Adafactor' in self._module_dict:
            return
        return register(self, module, module_name, force)
    Registry._register_module = tolerant
    sys.path[:0] = [str(Path(root) / 'pose'), str(Path(root) / 'pretrain')]
    import transformers.modeling_utils as modeling
    import transformers.pytorch_utils as utils
    for name in ('apply_chunking_to_forward', 'find_pruneable_heads_and_indices', 'prune_linear_layer'):
        if not hasattr(modeling, name):
            setattr(modeling, name, getattr(utils, name))
    import transformers
    for name in ('GenerationConfig', 'GenerationMixin'):
        if not hasattr(modeling, name):
            setattr(modeling, name, getattr(transformers, name))
    import importlib
    importlib.import_module('mmpretrain.models.backbones')   # registers the Sapiens ViT
    load = torch.load
    torch.load = lambda *a, **k: load(*a, **dict(k, weights_only=k.get('weights_only', False)))


def run_model(frames_dir, boxes_path, out_path, root, config, checkpoint):
    import cv2
    compatible_imports(root)
    from mmpose.apis import inference_topdown, init_model
    model = init_model(config, checkpoint, device='cuda:0')
    frames = sorted(Path(frames_dir).glob('*.png')) or sorted(Path(frames_dir).glob('*.jpg'))
    boxes = np.load(boxes_path)
    if len(frames) != len(boxes):
        raise ValueError(f'{len(frames)} frames but {len(boxes)} person boxes')
    keypoints, scores = np.zeros((len(frames), 17, 2)), np.zeros((len(frames), 17))
    for f, path in enumerate(frames):
        if not np.isfinite(boxes[f]).all():
            continue
        x0, y0, x1, y1 = boxes[f]
        pad = .1 * np.array([x1 - x0, y1 - y0])
        box = np.array([x0 - pad[0], y0 - pad[1], x1 + pad[0], y1 + pad[1]])
        result = inference_topdown(model, cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB), bboxes=box[None], bbox_format='xyxy')
        keypoints[f] = result[0].pred_instances.keypoints[0]
        scores[f] = result[0].pred_instances.keypoint_scores[0]
        if f % 50 == 0:
            print(f'keypoints {f}/{len(frames)}', flush=True)
    np.savez_compressed(out_path, keypoints=keypoints, scores=scores)


if __name__ == '__main__':
    run_model(*sys.argv[1:7])
