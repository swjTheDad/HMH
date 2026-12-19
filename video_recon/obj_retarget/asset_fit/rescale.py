"""A new asset version whose per-video scales are corrected from evidence.

A video's scale (video units per canonical unit) is measured once, in asset_fit poses, from
the object's depth where it rests. A later check can show it is off: `asset_fit joint` with
{"free_shape": false} refits the poses and the scale of one accepted trajectory.

A correction needs two such fits that share no evidence:
  - one from the contacts alone: {"free_shape": false, "weights": {"depth": 0}};
  - one from the depth alone: {"free_shape": false, "depth": "absolute",
    "weights": {"environment": 0}}, preferably on depth scaled onto the scene
    (scene_depth / "depth_source").
They must agree within max_spread, and the decided factor must be their mean (within .005).
Both must start from this asset's mesh and from its scale for that video.

The mesh, its colours and the other videos stay as they are; the new version records the
decisions and the evidence.

An asset with one size in a shared scene (published with shared_scale, or shared from a
shared_object_scale export) is refused: every video's scale there is the one size over its
registration scale, and changing one video's would give the same object two sizes while the
asset still said one. A video whose rests disagree with the shared size is a registration or
a pose problem; a wrong shared size is fitted again.

DECISIONS.json (asset-fit-rescale/v1):
  {"sources": {"v03": {"factor": 0.9415, "evidence": ["/abs/joint.json", "/abs/joint.json"],
                       "note": "what the boards show"}},
   "reviewer": "...", "actually_viewed": true}
"""
import json
import shutil
from pathlib import Path

import numpy as np

from ..object_refinement.storage import sha
from ..shape_patch.source import session_inputs
from .task import read, write


def check(source, decision, info, task_sources, max_spread):
    """The evidence behind one video's factor; raises when it does not support it."""
    entry = next((s for s in task_sources if s['id'] == source), None)
    if entry is None:
        raise ValueError(f'{source} is not a source of this asset')
    rows = []
    for path in decision['evidence']:
        record = read(path)
        weights = record['options']['weights']
        if record.get('schema') != 'asset-fit-joint/v1' or record['options']['free_shape']:
            raise ValueError(f'{path}: evidence must be an asset_fit joint record with fixed sizes')
        if record['mesh_before']['sha256'] != info['mesh_sha256']:
            raise ValueError(f'{path}: the fit started from another mesh than this asset')
        if not np.isclose(record['scale']['before'], info['source_scale'][source], rtol=1e-6):
            raise ValueError(f'{path}: the fit started from another scale than this asset has for {source}')
        if Path(session_inputs(record['definition'])['video']).resolve() != Path(entry['video']).resolve():
            raise ValueError(f'{path}: another video than {source}')
        kind = 'contacts' if weights['depth'] == 0 else 'depth' if weights['environment'] == 0 else 'both'
        rows.append(dict(path=str(Path(path).resolve()), sha256=sha(path), kind=kind, factor=record['scale']['factor']))
    kinds = {r['kind'] for r in rows}
    if not {'contacts', 'depth'} <= kinds:
        raise ValueError(f'{source}: needs one contacts-only and one depth-only fit (independent evidence)')
    factors = np.array([r['factor'] for r in rows if r['kind'] in ('contacts', 'depth')])
    if np.ptp(factors) > max_spread:
        raise ValueError(f'{source}: the independent fits disagree ({factors.round(4).tolist()}); look again')
    if abs(decision['factor'] - factors.mean()) > .005:
        raise ValueError(f'{source}: the factor must be the mean of the independent fits ({factors.mean():.4f})')
    return rows


def rescale(asset_dir, decisions_path, out, max_spread=.03):
    asset_dir, out = Path(asset_dir).resolve(), Path(out)
    if out.exists():
        raise ValueError(f'{out} exists; asset versions are immutable')
    decisions = read(decisions_path)
    if decisions.get('actually_viewed') is not True or not str(decisions.get('reviewer', '')).strip():
        raise ValueError('decisions need a reviewer who looked at the evidence boards (actually_viewed: true)')
    info = read(asset_dir / 'object' / 'asset.json')
    if info.get('shared_scale') or info.get('shared'):
        raise ValueError('this asset has one size in the shared scene: rescaling one video would give the same object two '
                         'sizes. A video whose rests disagree with it is a registration or pose problem (the scene stage, '
                         'or a calibration edit); a wrong shared size is fitted again (asset_fit fixed-shape, or '
                         'shared_object_scale and share)')
    task_sources = read(read(asset_dir / 'fit' / 'calibration.json')['task'])['sources']
    evidence = {s: check(s, d, info, task_sources, max_spread) for s, d in decisions['sources'].items()}
    shutil.copytree(asset_dir, out)
    out = out.resolve()
    text = (out / 'object' / 'asset.json').read_text().replace(str(asset_dir), str(out))   # paths into the copy
    info = json.loads(text)
    changes = []
    for source, decision in decisions['sources'].items():
        before = info['source_scale'][source]
        info['source_scale'][source] = before * decision['factor']
        changes.append(dict(source=source, factor=decision['factor'], scale_before=before,
                            scale_after=info['source_scale'][source], note=decision.get('note'), evidence=evidence[source]))
    info['reference_scale'] = info['source_scale'][info['reference']]
    info['rescaled'] = dict(from_asset=str(asset_dir), decisions=dict(path=str(Path(decisions_path).resolve()),
                                                                     sha256=sha(decisions_path)), changes=changes)
    (out / 'rescale').mkdir()
    shutil.copyfile(decisions_path, out / 'rescale' / 'decisions.json')
    write(out / 'object' / 'asset.json', info)
    return dict(asset=str(out), changes=[{k: c[k] for k in ('source', 'factor', 'scale_before', 'scale_after')} for c in changes])
