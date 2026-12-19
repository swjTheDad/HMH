"""Archive original Human3R parameters byte-for-byte before scene registration."""
from pathlib import Path
import json
import shutil
import numpy as np
from ..common import sha256, write_json


def validate_body_model(source, config):
    path = Path(source)/'human3r_provenance.json'
    if not path.is_file():
        return  # Historical raw outputs predate the explicit model metadata.
    metadata = json.loads(path.read_text())
    expected = dict(gender=config.get('gender', 'male'), num_betas=10, use_pca=False,
                    flat_hand_mean=True, translation_center_joint=15)
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f'Human3R body convention mismatch for {key}: {metadata.get(key)!r} != {value!r}')
    if metadata.get('model_sha256') != sha256(config['smplx_model']):
        raise ValueError('Human3R body model SHA-256 differs from the downstream SMPL-X model')


def source_files(root):
    root = Path(root)
    files = [*root.glob('smpl/*.npz'), *root.glob('camera/*.npz')]
    provenance = root/'human3r_provenance.json'
    if provenance.is_file():
        files.append(provenance)
    return sorted(files)


def archive(source, dest, frame_ids):
    source, dest = Path(source), Path(dest)
    files = source_files(source)
    expected = {f'{kind}/{int(i):06d}.npz' for kind in ['smpl','camera'] for i in frame_ids}
    if {str(p.relative_to(source)) for p in files if p.suffix == '.npz'} != expected:
        raise ValueError('Human3R frame IDs must exactly match the video')
    records = {}
    for p in files:
        if p.suffix == '.npz':
            with np.load(p, allow_pickle=False) as z:
                required = ['rotvec','shape','expression','transl','scores'] if p.parent.name == 'smpl' else ['intrinsics']
                if any(k not in z for k in required):
                    raise ValueError(f'Unsupported Human3R schema: {p}')
                if p.parent.name == 'smpl' and z['rotvec'].shape[0] != 1:
                    raise ValueError('Select a single Human3R person before registration')
        name = str(p.relative_to(source)); out = dest/name
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, out)
        records[name] = sha256(p)
        if sha256(out) != records[name]:
            raise IOError('Human3R archive checksum mismatch')
    write_json(dest/'manifest.json', dict(source=str(source), files=records,
        policy='Original parameter and camera files copied byte-for-byte; no pose, shape, root or hand edits.'))
    return records
