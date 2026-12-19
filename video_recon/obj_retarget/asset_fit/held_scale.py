"""Estimate a shared size from independently fitted hands and source-read surface correspondences."""
from pathlib import Path
import argparse
import json
import numpy as np

from ..object_refinement.storage import sha


def profile(points, targets, sigmas, fit):
    points, targets, sigmas, fit = map(np.asarray, (points, targets, sigmas, fit))
    if not fit.any() or fit.all() or not np.isfinite([*points.ravel(), *targets.ravel(), *sigmas]).all() or (sigmas <= 0).any():
        raise ValueError('Independent fit and holdout observations with finite positive uncertainties required')
    # Uniform scaling about the camera leaves each surface point on its measured ray.
    inv = sigmas[fit,None] ** -2
    denom = (points[fit]**2 * inv).sum()
    if denom <= 0:
        raise ValueError('Degenerate size observations')
    factor = float((points[fit] * targets[fit] * inv).sum() / denom)
    if factor <= 0:
        raise ValueError('A positive common scale was not identified')
    error = np.linalg.norm(factor * points - targets, axis=1) / sigmas
    return factor, error


def solve(request, out):
    import trimesh
    from ..geometry import ray_pick
    from ..humanfit.body import TIPS
    from ..workflow.io import read, write
    from ..video_task.contract import bound
    r = read(request)
    paths = {k: Path(r[k]).resolve() for k in ('motion','body','mesh','video','support','scene')}
    summary = read(paths['body'].parent / 'summary.json')
    if summary['clip']['sources'].get('object_motion') or 'held_points' not in summary:
        raise ValueError('Scale evidence must come from the independent body-only pass')
    origin = read(Path(summary['clip']['sources']['session']) / 'input.json')
    if (sha(origin['video']['path']) != sha(paths['video']) or sha(origin['scene']['path']) != sha(paths['scene'])):
        raise ValueError('Body, video and scene do not share the same source')
    with np.load(paths['motion'], allow_pickle=False) as z:
        motion = dict(z)
    with np.load(paths['body'], allow_pickle=False) as z:
        ids, valid, vertices, scale_s = z['frame_ids'], z['human_valid'], z['vertices_camera'], float(z['global_scale'])
    if not np.array_equal(ids, motion['frame_ids']) or scale_s <= 0:
        raise ValueError('Body and motion timelines or units disagree')
    hands_path = paths['body'].parent / 'hands.npz'
    with np.load(hands_path, allow_pickle=False) as z:
        hands = dict(z)
    mesh = trimesh.load(paths['mesh'], force='mesh', process=False)
    poses, K, size = motion['poses_camera'], motion['intrinsics'], float(motion['scale'])
    points, targets, sigmas, fitting, roles = [], [], [], [], {}
    for c in r['contacts']:
        f, side, part = c['frame'], c['side'], c['part']
        role = c['role']
        if role not in ('fit','holdout') or roles.setdefault(f,role) != role:
            raise ValueError('Fit and holdout must be disjoint source frames')
        if type(f) is not int or not 0 <= f < len(poses) or not valid[f] or not hands[side+'_holding'][f]:
            raise ValueError('Contact requires a valid held frame of the independent body')
        # Coordinates are explicitly in the supplied intrinsics' pixels. Back surfaces need a reviewed mesh face.
        if 'pixel' in c:
            hit = ray_pick(mesh.vertices*size, mesh.faces, K[f], poses[f], c['pixel'])
        else:
            hit = c
        face, bary = hit['face'], np.asarray(hit['barycentric'], float)
        if type(face) is not int or not 0 <= face < len(mesh.faces) or bary.shape != (3,) or min(bary)<0 or not np.isclose(bary.sum(),1):
            raise ValueError('Invalid surface correspondence')
        local = bary @ mesh.vertices[mesh.faces[face]] * size
        points.append(poses[f,:3,:3] @ local + poses[f,:3,3])
        targets.append(hands[side+'_point_camera'][f] if part == 'palm' else vertices[f,TIPS[side][part]])
        sigmas.append(float(c['sigma_mm']) * scale_s / 1000)
        fitting.append(role == 'fit')
    factor, error = profile(points, targets, sigmas, np.asarray(fitting, bool))
    posed = poses.copy()
    posed[:,:3,3] *= factor
    parent_scale = float(motion['scale'])
    motion.update(poses_camera=posed, poses_world=motion['camera_to_world']@posed, scale=np.asarray(parent_scale*factor))
    out = Path(out); out.mkdir(parents=True, exist_ok=False)
    target = out / 'motion.npz'
    np.savez_compressed(target, **motion)
    test_error = error[~np.asarray(fitting)]
    write(out/'solution.json',dict(schema='landmark-solution/v1',basis_kind='unsupported_grasp',
        supported=bool(np.all(test_error <= 1)), scale=parent_scale*factor, size_factor=factor, groups=[],
        holdout_sigma=test_error.tolist(), observations=[dict(c,error_sigma=float(e)) for c,e in zip(r['contacts'],error)],
        mesh=str(paths['mesh']),mesh_sha256=sha(paths['mesh']),motion=str(target.resolve()),motion_sha256=sha(target),
        inputs={k:bound(p) for k,p in dict(paths,request=Path(request),hands=hands_path).items()},
        note='Conditional on the reviewed surface hits, independent body scale, body-part positions and stated measurement uncertainties.'))
    return out / 'solution.json'


def checked_basis(record):
    for name in ('request', 'mesh', 'video', 'motion', 'body', 'scene', 'support', 'hands'):
        row = record['inputs'][name]
        if sha(row['path']) != row['sha256']:
            raise ValueError('Changed held-size input: ' + name)
    error = np.asarray(record['holdout_sigma'], float)
    if not record.get('supported') or not error.size or not np.isfinite(error).all() or (error > 1).any():
        raise ValueError('The independent hand checks do not support this size')
    return dict(heldout=[str(row['frame']) for row in record['observations'] if row['role'] == 'holdout'],
                holdout_sigma=error.tolist(), factor=record['size_factor'], inputs=record['inputs'])


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('request'); p.add_argument('output')
    args=p.parse_args()
    print(json.dumps(dict(solution=str(solve(args.request,args.output)))))
