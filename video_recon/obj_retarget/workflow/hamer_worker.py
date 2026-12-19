"""HaMeR readings with the AnyHand worker's request, camera and MANO output contract."""
import argparse
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np

from .anyhand_worker import projection_metadata
from .io import read, write


def load_model(runtime):
    """Load local weights and MANO assets only; all installation paths come from runtime."""
    sys.path.insert(0, runtime['repository'])
    os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
    import torch
    from hamer.configs import get_config
    from hamer.models import HAMER
    from hamer.datasets.vitdet_dataset import ViTDetDataset

    cfg = get_config(runtime['model_config'], update_cachedir=True)
    cfg.defrost()
    cfg.MODEL.BBOX_SHAPE = [192, 256]
    cfg.MODEL.BACKBONE.pop('PRETRAINED_WEIGHTS', None)
    cfg.MANO.DATA_DIR = runtime['mano_dir']
    cfg.MANO.MODEL_PATH = runtime['mano_dir']
    cfg.MANO.MEAN_PARAMS = str(Path(runtime['mano_dir']) / 'mano_mean_params.npz')
    cfg.freeze()
    model = HAMER(cfg, init_renderer=False)
    checkpoint = torch.load(runtime['checkpoint'], map_location='cpu', weights_only=False)
    # HaMeR's inference loader accepts extra training state. Never silently use unfilled weights.
    incompatible = model.load_state_dict(checkpoint['state_dict'], strict=False)
    if incompatible.missing_keys:
        raise ValueError(f'HaMeR checkpoint is missing model state: {incompatible.missing_keys}')
    del checkpoint
    model.eval().to(runtime.get('device', 'cuda'))
    return cfg, model, ViTDetDataset, dict(strict_checkpoint_load=False,
        checkpoint_missing_keys=list(incompatible.missing_keys),
        checkpoint_unexpected_keys=list(incompatible.unexpected_keys))


PACK = 'readings.npz'      # every reading's camera and pose arrays in one file beside the per-item ones (PACKED fields)
PACKED = ('mano_rotation_matrices_canonical', 'joints_input_camera', 'projection_K', 'input_image_size', 'box_center')


def predict_items(spec, cfg, model, dataset, device, batch_size):
    """Read and export batches; dataset supplies HaMeR's native crop and left-hand flip.

    The model is a small part of the time: each item decodes a whole source frame and leaves two small files, and on
    a network filesystem a small file costs tens of milliseconds whatever its size. So a batch's frames are decoded
    side by side and every file is written by a few writer threads while the next batch is read; what the model sees
    (the items, their order, the batches) and every file's content are as before. With export_projection the arrays a
    reader needs of every item (PACKED) are also written once as PACK, so reading a thousand readings back is one
    file, not a thousand."""
    import torch
    from concurrent.futures import ThreadPoolExecutor
    from torch.utils.data import default_collate

    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError('HaMeR batch_size must be a positive integer')
    out = Path(spec['output'])
    out.mkdir(parents=True, exist_ok=True)
    items = spec['dependencies']['generated_hands']['items']
    results, packed, writes = [], {k: [] for k in PACKED}, []

    def image_write(path, image):
        if not cv2.imwrite(path, image):
            raise OSError(f'Could not write {path}')

    with ThreadPoolExecutor(8) as readers, ThreadPoolExecutor(8) as writers:
        for first in range(0, len(items), batch_size):
            chunk, samples, names = items[first:first + batch_size], [], []
            images = dict(zip(dict.fromkeys(item['image'] for item in chunk),
                              readers.map(cv2.imread, dict.fromkeys(item['image'] for item in chunk))))
            for item in chunk:
                im = images[item['image']]
                if im is None:
                    raise ValueError(f"Unreadable hand image {item['image']}")
                box = np.asarray([item['bbox_xyxy']], np.float32)
                if box.shape != (1, 4) or not np.isfinite(box).all() or np.any(box[0, 2:] <= box[0, :2]):
                    raise ValueError('Invalid generated-image hand ROI')
                if item['side'] not in ('left', 'right'):
                    raise ValueError('HaMeR requires anatomical left/right, not image-side labels')
                if np.any(box[0, :2] < 0) or np.any(box[0, 2:] > [im.shape[1], im.shape[0]]):
                    raise ValueError('Generated-image hand ROI is outside the input image')
                ds = dataset(cfg, im, box, np.asarray([item['side'] == 'right']),
                             rescale_factor=spec.get('bbox_rescale', 1.))
                sample = ds[0]
                samples.append(sample)
                name = f"f{item['frame']:06d}_{item['side']}" + (f"_{item['tag']}" if item.get('tag') else '')
                names.append(name)
                patch = np.asarray(sample['img']).transpose(1, 2, 0) * ds.std + ds.mean
                writes.append(writers.submit(image_write, str(out / f'{name}_model_input.png'),
                                             np.clip(patch[:, :, ::-1], 0, 255).astype(np.uint8)))
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in default_collate(samples).items()}
            with torch.inference_mode():
                prediction = model(batch)
            params = prediction['pred_mano_params']
            for index, (item, name) in enumerate(zip(chunk, names)):
                matrices = np.concatenate([params['global_orient'][index].cpu().numpy(), params['hand_pose'][index].cpu().numpy()])
                canonical_vertices = prediction['pred_vertices'][index].cpu().numpy().copy()
                canonical_joints = prediction['pred_keypoints_3d'][index].cpu().numpy().copy()
                vertices, joints, faces = canonical_vertices.copy(), canonical_joints.copy(), model.mano.faces.copy()
                if item['side'] == 'left':
                    vertices[:, 0] *= -1
                    joints[:, 0] *= -1
                    faces = faces[:, [0, 2, 1]]
                wrist = joints[0].copy()
                path = out / f'{name}.npz'
                projection = {}
                if spec.get('export_projection', False):
                    image_size = np.asarray(samples[index]['img_size'])
                    focal = float(cfg.EXTRA.FOCAL_LENGTH) / float(cfg.MODEL.IMAGE_SIZE) * float(image_size.max())
                    projection = projection_metadata(prediction['pred_cam'][index].cpu().numpy(),
                        samples[index]['box_center'], samples[index]['box_size'], image_size, focal,
                        canonical_vertices, canonical_joints, item['side'])
                arrays = dict(projection, mano_rotation_matrices_canonical=matrices,
                    mano_betas=params['betas'][index].cpu().numpy(), vertices=vertices - wrist, joints=joints - wrist,
                    vertices_canonical=canonical_vertices, joints_canonical=canonical_joints, faces=faces,
                    source_frame=item['frame'], side=item['side'], mirror_x=item['side'] == 'left')
                writes.append(writers.submit(np.savez_compressed, path, **arrays))
                if all(k in arrays for k in PACKED):
                    for k in PACKED:
                        packed[k].append(np.asarray(arrays[k]))
                results.append(dict(frame=item['frame'], side=item['side'], prediction=str(path),
                    confidence=item['confidence'], basis=item['basis'], image=item['image'], bbox_xyxy=item['bbox_xyxy'],
                    model_input=str(out / f'{name}_model_input.png'), model_input_mirrored=item['side'] == 'left',
                    reader='hamer', **({'tag': item['tag']} if item.get('tag') else {})))
        for done in writes:
            done.result()                              # a failed write fails the run, as it did when written in turn
    if results and all(len(v) == len(results) for v in packed.values()):
        partial = out / ('partial-' + PACK)
        np.savez_compressed(partial, names=np.array([Path(r['prediction']).name for r in results]),
                            **{k: np.stack(v) for k, v in packed.items()})
        os.replace(partial, out / PACK)
    return results


def run(spec):
    import torch
    from ..frontend.runtime import load_runtime

    start = time.monotonic()
    runtime = load_runtime(spec['config']['runtime'])['hamer']
    cfg, model, dataset, checkpoint_info = load_model(runtime)
    loaded = time.monotonic()
    device = runtime.get('device', 'cuda')
    items = predict_items(spec, cfg, model, dataset, device, runtime.get('batch_size', 16))
    if device.startswith('cuda'):
        torch.cuda.synchronize(device)
    result = dict(items=items, model='HaMeR', reader='hamer', load_seconds=loaded - start,
        inference_seconds=time.monotonic() - loaded,
        convention='MANO_RIGHT absolute rotation matrices; left anatomy uses x-reflection conjugation. '
                   'Do not transfer MANO betas/scale to Human3R.', **checkpoint_info)
    write(Path(spec['output']) / 'anyhand_result.json', result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', required=True)
    args = parser.parse_args(argv)
    run(read(args.request))


if __name__ == '__main__':
    main()
