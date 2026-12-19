"""Two runs of the same videos, stage by stage, from what each delivered (its handoffs and, when both have them,
its decision records). Works for batches made before the pipeline too: everything is read from the handoffs.

Per video: whether the fixed inputs are the same files, the object masks (IoU), the camera (focal, registration
scale), the scene (each surface's distance from the camera and its tilt, in the video's own units), the object's size
in the video's units, the depth's scale, and the seeds (rotation up to the box symmetries, translation over the object
length). Per decision point: whether both runs chose the same.
"""
import json
from pathlib import Path

import h5py
import numpy as np

SYMMETRIES = [np.diag(d) for d in ([1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1])]


def read(path):
    return json.loads(Path(path).read_text())


def handoffs(batch):
    data = read(Path(batch) / 'batch.json')
    return {v: read(row['handoff']) for v, row in data['videos'].items() if row.get('handoff') and Path(row['handoff']).is_file()}


def angle(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def masks(h):
    s = h['precomputed']['sam3']
    with h5py.File(s['masks'], 'r') as f:
        g = f[s['group']]
        return {int(k.split('-')[0]): g[k][()] > 0 for k in g.keys() if k.endswith('obj_rend_mask.png')}


def surfaces(h):
    """{name: (unit normal, centre, half thickness)} of the scene boxes, in the video's source units."""
    env = read(h['environment']['path'])
    out = {}
    for b in ([env['ground']] if env.get('ground') else []) + list(env.get('support_boxes', [])) + list(env.get('obstacles', [])):
        R, half = np.asarray(b['rotation_world']), np.asarray(b['half_size_world'])
        k = int(np.argmin(half))
        out[b['name']] = (R[:, k], np.asarray(b['center_world']), float(half[k]))
    return out


def video(a, b):
    row = dict(same_human3r=a['precomputed']['human3r']['dir'] == b['precomputed']['human3r']['dir'],
               same_da3=a['precomputed']['da3']['dir'] == b['precomputed']['da3']['dir'],
               same_moge3=[f['path'] for f in read(a['precomputed']['moge3']['index'])['frames']] ==
               [f['path'] for f in read(b['precomputed']['moge3']['index'])['frames']])
    ma, mb = masks(a), masks(b)
    union = {f: (ma[f] | mb[f]).sum() for f in set(ma) & set(mb)}
    iou = [float((ma[f] & mb[f]).sum() / union[f]) if union[f] else 1. for f in sorted(union)]  # both empty: they agree
    row['mask_iou'] = dict(median=float(np.median(iou)), min=float(min(iou)), below_09=int(sum(x < .9 for x in iou)))
    ca, cb = (np.load(h['observations']['intrinsics']['cameras']) for h in (a, b))
    row['focal_ratio'] = float(cb['K'][0, 0, 0] / ca['K'][0, 0, 0])
    row['registration_scale_ratio'] = b['environment']['source_to_shared']['scale'] / a['environment']['source_to_shared']['scale']
    row['object_scale_ratio'] = b['asset']['scale'] / a['asset']['scale']
    depth = [h['observations'].get('depth', {}).get('scale_median') for h in (a, b)]  # older handoffs: no scaled depth
    row['depth_scale_ratio'] = depth[1] / depth[0] if all(depth) else None
    eye_a, eye_b = ca['c2w'][0][:3, 3], cb['c2w'][0][:3, 3]
    sa, sb = surfaces(a), surfaces(b)
    row['surfaces'] = {}
    for name in sorted(set(sa) & set(sb)):
        (na, pa, ta), (nb, pb, tb) = sa[name], sb[name]
        da, db = abs(na @ (eye_a - pa)) - ta, abs(nb @ (eye_b - pb)) - tb
        row['surfaces'][name] = dict(distance_ratio=float(db / da), tilt_deg=float(np.degrees(np.arccos(min(1., abs(na @ nb))))))
    pa_, pb_ = np.load(a['object_seed']['path']), np.load(b['object_seed']['path'])
    n = min(len(pa_['poses_camera']), len(pb_['poses_camera']))
    length = float(np.ptp(np.asarray(read_mesh_extent(b)), 0).max()) * float(pb_['scale'])
    rot = np.array([min(angle(pa_['poses_camera'][i, :3, :3].T @ pb_['poses_camera'][i, :3, :3] @ S) for S in SYMMETRIES)
                    for i in range(n)])
    move = np.array([np.linalg.norm(pa_['poses_camera'][i, :3, 3] - pb_['poses_camera'][i, :3, 3]) / length for i in range(n)])
    row['seeds'] = dict(rotation_median_deg=float(np.median(rot)), frames_over_15deg=int((rot > 15).sum()),
                        move_median=float(np.median(move)), frames_over_02=int((move > .2).sum()), frames=n)
    return row


def read_mesh_extent(h):
    import trimesh
    return trimesh.load(h['asset']['mesh'], force='mesh', process=False).vertices


def decisions(batch):
    """{(stage, scope, point): choice or verdict} of a pipeline batch's last accepted attempts."""
    state = Path(batch) / 'pipeline' / 'state.json'
    if not state.is_file():
        return {}
    from .decisions import load
    out = {}
    for sid, entry in read(state)['stages'].items():
        for item, record in entry['items'].items():
            if record['status'] == 'accepted' and record['attempts']:
                for r in load(Path(record['attempts'][-1]['dir']) / 'decisions')[0]:
                    out[(sid, r.get('scope'), r.get('point'))] = r.get('choice', r.get('verdict'))
    return out


def compare(batch_a, batch_b, output):
    ha, hb = handoffs(batch_a), handoffs(batch_b)
    rows = {v: video(ha[v], hb[v]) for v in sorted(set(ha) & set(hb))}
    da, db = decisions(batch_a), decisions(batch_b)
    agree = {f'{k[0]}/{k[1]}/{k[2]}': dict(a=da[k], b=db[k], same=da[k] == db[k]) for k in sorted(set(da) & set(db), key=str)}
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    report = dict(a=str(batch_a), b=str(batch_b), only_a=sorted(set(ha) - set(hb)), only_b=sorted(set(hb) - set(ha)),
                  videos=rows, decisions=agree)
    (out / 'compare.json').write_text(json.dumps(report, indent=1, ensure_ascii=False))
    lines = [f'# {Path(batch_a).name} vs {Path(batch_b).name}', '',
             f'只在 A：{report["only_a"] or "无"}；只在 B：{report["only_b"] or "无"}', '',
             '| 视频 | 固定输入相同 | mask IoU 中位/最小 | 焦距比 | 配准尺度比 | 物体尺度比 | 深度尺度比 | 地面距离比 | 初值旋转中位 | 旋转>15°帧 |',
             '|---|---|---|---|---|---|---|---|---|---|']
    for v, r in rows.items():
        floor = next((s['distance_ratio'] for name, s in r['surfaces'].items() if name in ('floor', 'ground')), float('nan'))
        same = r['same_human3r'] and r['same_da3'] and r['same_moge3']
        lines.append(f"| {v} | {'是' if same else '否'} | {r['mask_iou']['median']:.3f}/{r['mask_iou']['min']:.2f} | "
                     f"{r['focal_ratio']:.3f} | {r['registration_scale_ratio']:.3f} | {r['object_scale_ratio']:.3f} | "
                     f"{r['depth_scale_ratio'] or float('nan'):.3f} | {floor:.3f} | {r['seeds']['rotation_median_deg']:.1f}° | "
                     f"{r['seeds']['frames_over_15deg']}/{r['seeds']['frames']} |")
    if agree:
        same = sum(x['same'] for x in agree.values())
        lines += ['', f'决策一致：{same}/{len(agree)}', ''] + [f'- {k}: {x["a"]} / {x["b"]}' for k, x in agree.items() if not x['same']]
    (out / 'compare.md').write_text('\n'.join(lines) + '\n')
    return dict(compare=str(out / 'compare.json'), table=str(out / 'compare.md'), videos=len(rows), decisions=len(agree))
