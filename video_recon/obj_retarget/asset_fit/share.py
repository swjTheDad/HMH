"""A new asset version in which every video shows the object at one physical size.

shared_object_scale fits one size S of this mesh in the shared, registered environment from
frames where the object touches known surfaces (rests, and held moments with one end on one),
holds it fixed on held-out videos and is checked visually. Its
export (shared_scale.json, docs/SHARED_OBJECT_SCALE_COLDSTART.txt) gives every video's
registration scale a (x_shared = a R x_source + t). This version sets each video's scale to
S / a: the same object, in each video's own units. The mesh, its colours and everything else
stay as they are; the previous scales and the evidence are recorded.

Videos are matched to the asset's sources by file content: the registration's video_sha256, else the
sha256 of the video the shared-scale inputs name for that id; never by name.
A draft export (unresolved samples) is refused unless draft=True, which is recorded.
"""
import json
import shutil
from pathlib import Path

from ..object_refinement.storage import sha
from .task import read, write


def input_video_sha(shared, video_id):
    """sha256 of the video file the shared-scale fit read for this id (export -> result -> inputs)."""
    result = read(shared['result']['path'])
    if sha(shared['result']['path']) != shared['result']['sha256'] or sha(result['inputs']['path']) != result['inputs']['sha256']:
        raise ValueError('The shared scale result or its inputs changed since export')
    row = next((v for v in read(result['inputs']['path'])['videos'] if v['id'] == video_id), None)
    if row is None or not row.get('video'):
        raise ValueError(f'{video_id}: neither its registration nor the shared-scale inputs name its video')
    return sha(row['video'])


def share(asset_dir, shared_path, out, draft=False):
    asset_dir, out = Path(asset_dir).resolve(), Path(out)
    if out.exists():
        raise ValueError(f'{out} exists; asset versions are immutable')
    shared = read(shared_path)
    if shared.get('schema') != 'shared-object-scale/v1':
        raise ValueError('Expected a shared_object_scale export (shared-object-scale/v1)')
    if shared['status'] != 'sampled_visual_acceptance' and not draft:
        raise ValueError(f"shared scale is {shared['status']}; resolve its review, or pass draft=True knowingly")
    info = read(asset_dir / 'object' / 'asset.json')
    if shared['mesh']['sha256'] != info['mesh_sha256']:
        raise ValueError('The shared scale was fitted to another mesh than this asset')
    by_video = {}
    for v in shared['videos']:
        key = v['registration'].get('video_sha256') or input_video_sha(shared, v['video'])
        if key in by_video:
            raise ValueError(f"Two videos of the shared scale fit are the same file ({v['video']})")
        by_video[key] = v
    task_sources = read(read(asset_dir / 'fit' / 'calibration.json')['task'])['sources']
    S = float(shared['shared_scale']); changes = []
    for source in task_sources:
        v = by_video.get(sha(source['video']))
        if v is None:
            raise ValueError(f"{source['id']}: no video of the shared scale fit is this source's video")
        before = info['source_scale'].get(source['id'])
        changes.append(dict(source=source['id'], video=v['video'], registration_scale=v['source_to_shared_scale'],
                            scale_before=before, scale_after=S / v['source_to_shared_scale'],
                            factor=None if before is None else S / v['source_to_shared_scale'] / before))
    shutil.copytree(asset_dir, out)
    out = out.resolve()
    info = json.loads((out / 'object' / 'asset.json').read_text().replace(str(asset_dir), str(out)))   # paths into the copy
    for c in changes:
        info['source_scale'][c['source']] = c['scale_after']
    info['sources_without_scale'] = [s for s in info.get('sources_without_scale', []) if s not in info['source_scale']]
    info['reference_scale'] = info['source_scale'][info['reference']]
    info['shared_scale'] = True
    (out / 'share').mkdir()
    shutil.copyfile(shared_path, out / 'share' / 'shared_scale.json')
    info['shared'] = dict(size=S, units=shared['units'], status=shared['status'], draft=bool(draft),
                          from_asset=str(asset_dir), export=dict(path=str(Path(shared_path).resolve()), sha256=sha(shared_path)),
                          unresolved=shared.get('unresolved', []), changes=changes)
    write(out / 'object' / 'asset.json', info)
    return dict(asset=str(out), size=S, status=shared['status'],
                changes=[{k: c[k] for k in ('source', 'scale_before', 'scale_after', 'factor')} for c in changes])
