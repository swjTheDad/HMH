"""Reproducible nearest-surface accuracy/timing check on a supplied HandTrack asset.

python -m obj_retarget.humanfit.surface_benchmark --track /abs/hand.npz --model /abs/model.pkl
No asset names, frames or measurements are embedded in the repository. Queries
include the supplied hand's patch samples; random interior/exterior points test
regions beyond the hand's current neighbourhood. Outputs are JSON on stdout.
"""
import argparse
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch
import trimesh

from .body import Body
from .handtrack import HandTrack, ContactPlan, patches
from .regions import Regions


def timed(call, repeats, device):
    def sync():
        if str(device).startswith('cuda'):
            torch.cuda.synchronize(device)
    values = []
    for _ in range(repeats):
        sync(); t = time.perf_counter(); call(); sync()
        values.append((time.perf_counter() - t) * 1000)
    return dict(median_ms=float(np.median(values)), min_ms=min(values), max_ms=max(values))


def load_case(track_path, model, device='cuda', gender=None):
    track = HandTrack.load(track_path)
    meta, arrays = track.meta, track.arrays
    mesh = trimesh.load(meta['object_mesh'], force='mesh', process=False)
    vertices = np.asarray(mesh.vertices) * meta['object_scale']
    regions = Regions(vertices, mesh.faces, meta['scale_s'])
    if gender is None:
        stem = Path(model).stem.upper()
        gender = stem.split('_', 1)[1].lower() if stem.startswith('SMPLX_') and stem.split('_', 1)[1].lower() in ('male', 'female', 'neutral') else 'neutral'
    body = Body(SimpleNamespace(smplx_model=model, gender=gender, n=1, betas=np.zeros(10), expression=np.zeros((1, 10)),
                               scale=meta['scale_s'], rotvec=np.zeros((1, 53, 3))), device)
    hand = body.hands[track.side]
    tensor = lambda x: torch.as_tensor(x, dtype=torch.float32, device=device)
    with torch.no_grad():
        v, _ = hand.place(tensor(arrays['rows']), tensor(arrays['rotation']), tensor(arrays['position']), meta['scale_s'])
    plan = ContactPlan(hand, regions, meta['contacts'], meta.get('anchors'))
    points = torch.stack([patches(hand)[c['part']].sample(v) for c in meta['contacts'] if c.get('mode') in ('surface', 'attach')], 1)
    return track, plan, v, points, vertices


def benchmark(track_path, model, device='cuda', count=38000, repeats=5):
    track, plan, v, points, vertices = load_case(track_path, model, device)
    meta, arrays = track.meta, track.arrays
    tensor = lambda x: torch.as_tensor(x, dtype=torch.float32, device=device)
    queries = np.resize(points.cpu().numpy().reshape(-1, 3), (count, 3)).astype(np.float32)
    query_gpu = tensor(queries)
    report = dict(device=torch.cuda.get_device_name(0) if str(device).startswith('cuda') else 'cpu', points=count, regions={})
    rng = np.random.default_rng(0)
    lo, hi = vertices.min(0), vertices.max(0)
    random = np.concatenate([rng.uniform(lo, hi, (128, 3)), rng.uniform(lo - (hi - lo) * 2, hi + (hi - lo) * 2, (128, 3))])
    for name, surface in sorted(plan.surfaces.items()):
        row = dict(faces=len(surface.mesh.faces))
        reference = None
        def old():
            nonlocal reference
            reference = trimesh.proximity.closest_point(surface.mesh, queries)
        row['trimesh'] = timed(old, 1, 'cpu')
        row['first_gpu'] = timed(lambda: surface.nearest(query_gpu), 1, device)
        row['gpu'] = timed(lambda: surface.nearest(query_gpu), repeats, device)
        actual, normals = surface.nearest(query_gpu)
        row['compatibility_points'] = surface._query.ambiguous_count
        row['point_max_abs'] = float(np.max(np.abs(actual.cpu().numpy() - reference[0])))
        row['normal_max_abs'] = float(np.max(np.abs(normals.cpu().numpy() - surface.mesh.face_normals[reference[2]])))
        check = np.concatenate([queries[::max(1, count // 256)], random]).astype(np.float64)
        expected, _, faces = trimesh.proximity.closest_point(surface.mesh, check)
        y, n = surface.nearest(torch.as_tensor(check, dtype=torch.float64, device=device))
        row['mixed_point_max_abs'] = float(np.max(np.abs(y.cpu().numpy() - expected)))
        row['mixed_normal_max_abs'] = float(np.max(np.abs(n.cpu().numpy() - surface.mesh.face_normals[faces])))
        report['regions'][name] = row
        print(json.dumps(dict(region=name, **row)), flush=True)
    active = torch.as_tensor(arrays['contact_active'] & arrays['valid'][:, None], device=device)
    report['evaluate_points'] = points.numel() // 3
    report['evaluate_first'] = timed(lambda: plan.evaluate(v, active, meta['scale_s']), 1, device)
    report['evaluate'] = timed(lambda: plan.evaluate(v, active, meta['scale_s']), repeats, device)
    print(json.dumps(report, indent=2), flush=True)
    errors = ('point_max_abs', 'normal_max_abs', 'mixed_point_max_abs', 'mixed_normal_max_abs')
    if any(not np.isfinite(row[key]) or row[key] > 1e-6 for row in report['regions'].values() for key in errors):
        raise AssertionError('nearest surface differs from trimesh by more than 1e-6')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--track', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--points', type=int, default=38000)
    parser.add_argument('--repeats', type=int, default=5)
    a = parser.parse_args()
    benchmark(a.track, a.model, a.device, a.points, a.repeats)


if __name__ == '__main__':
    main()
