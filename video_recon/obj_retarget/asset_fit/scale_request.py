"""A shared_object_scale request from a published asset: one reviewed static set per video, and any
other accepted sets named (add_sets).

For every video of the environment the sharpest accepted static set gives the sample: its representative
frame, its observation mask and its calibrated pose (the verify-pass pose of the published mesh),
the translation scaled so the start size S0 (median over the fit videos of asset scale x
registration scale) keeps the object's pixels. The support is the named scene box (its thin axis,
the face the camera sees) with the support pixel at the middle of the mask's bottom edge. With
`contact`, every sample also leans on that box (a wall), touching it at the mask pixel farthest
from the support pixel; check both points on the prepare source boards and edit the request
where a video rests differently. Holdout videos (default: the asset_fit holdout sets' videos)
are validation samples. Image evidence: mask bounds and the symmetric silhouette; with
`far_point` also an image point: the model's far end (the cap of its long axis that the calibrated
pose draws nearer the contact pixel) at that pixel.

add_sets adds samples from other accepted sets, moving frames too: a frame where the object, held,
rests one end on the support measures the size as well as a rest does. Such a sample gets the
support but not the contact; where people are next to the object it is `held` (the person may
hold it, so it need not rest) and their pixels are its occluder mask (the model may lie behind
them). A video with no sample takes the shared size through its registration (registered_only).
"""
from pathlib import Path

import cv2
import numpy as np
import trimesh

from .poses import accepted
from .sets import load_observations
from .task import read, write


def environment_videos(environment, sources):
    """{source id: video entry} from a shared-environment-inputs/v1 file (source_id) or a
    batch-environment/v1 manifest (matched by video path)."""
    by_video = {str(Path(s['video']).resolve()): s['id'] for s in sources}
    out = {}
    for v in environment['videos']:
        sid = v.get('source_id') or (by_video.get(str(Path(v['video']).resolve())) if v.get('video') else None)
        if sid:
            out[sid] = v
    return out


def registration_path(video, out):
    """The video's registration file: its path, or a copy under out/registrations where the environment holds it
    inline (a batch-environment/v1 manifest)."""
    r = video['registration']
    return write(Path(out) / 'registrations' / f"{video['id']}.json", r) if isinstance(r, dict) else r


def support_pixel(mask):
    """Middle of the mask's bottom edge: median of the lowest mask pixel in the central 20 % of columns."""
    ys, xs = np.nonzero(mask)
    centre, half = (xs.min() + xs.max()) / 2, max(1., .1 * np.ptp(xs))
    cols = [c for c in range(int(centre - half), int(centre + half) + 1) if mask[:, c].any()]
    return np.median([[c, np.nonzero(mask[:, c])[0].max()] for c in cols], axis=0).tolist()


def far_pixel(mask, start):
    """The mask pixel farthest from `start` (where a leaning object meets what it leans on)."""
    ys, xs = np.nonzero(mask)
    k = int(np.argmax((xs - start[0]) ** 2 + (ys - start[1]) ** 2))
    return [float(xs[k]), float(ys[k])]


def far_end(vertices, pose, K, pixel, cap=.005):
    """Centroid of the long-axis cap (largest extent, `cap` of it) that `pose` and K draw nearer `pixel`."""
    v = np.asarray(vertices); axis = int(np.argmax(np.ptp(v, 0))); t = v[:, axis]; length = np.ptp(t)
    ends = [v[t <= t.min() + cap * length].mean(0), v[t >= t.max() - cap * length].mean(0)]
    uv = [(K @ (pose[:3, :3] @ e + pose[:3, 3]))[:2] / (K @ (pose[:3, :3] @ e + pose[:3, 3]))[2] for e in ends]
    return ends[int(np.argmin([np.linalg.norm(u - np.asarray(pixel)) for u in uv]))]


def sample_sets(sets, videos, add_sets=()):
    """[(video, set, added)] of accepted sets: every video's sharpest rest (a static set), then the sets named in
    add_sets (moving frames too); one sample per frame."""
    picks, seen = [], set()
    for sid in sorted(videos):
        mine = [s for s in sets if s['source'] == sid]
        rests = [s for s in mine if s.get('kind', 'static') != 'frame']
        chosen = [(max(rests, key=lambda s: s.get('sharpness', 0)), False)] if rests else []
        for s, added in chosen + [(s, True) for s in mine if s['id'] in add_sets]:
            if (sid, s['representative']) not in seen:
                seen.add((sid, s['representative'])); picks.append((sid, s, added))
    return picks


def beside(mask, people, margin=6):
    """People pixels within `margin` pixels of the object mask: someone touching or in front of it."""
    near = cv2.dilate(np.asarray(mask, np.uint8), np.ones((2 * margin + 1,) * 2, np.uint8)) > 0
    return bool((np.asarray(people) > 0)[near].any())


def scale_request(asset_dir, environment_path, out, support, contact=None, holdout=None, scene_group=None, far_point=False,
                  add_sets=(), scene=None):
    asset_dir, out = Path(asset_dir).resolve(), Path(out)
    if out.exists():
        raise ValueError(f'{out} exists; use a new folder')
    record = read(asset_dir / 'fit' / 'calibration.json')
    task, env = read(record['task']), read(environment_path)
    scene_group = scene_group or env.get('scene_group')
    if not scene_group:
        raise ValueError('name the shared environment (scene_group in the environment file or --scene-group)')
    scene = scene or env.get('scene')
    if not scene:
        raise ValueError('the environment file names no scene: pass --scene (the shared scene.json)')
    sets, _, _ = accepted(record['poses_review'])
    videos = environment_videos(env, task['sources'])
    if holdout is None:
        holdout = sorted({s['source'] for s in sets if s.get('role') == 'holdout'})
    sets = [s for s in sets if s['id'] in record['poses'].get(s['source'], {})]
    unknown = sorted(set(add_sets) - {s['id'] for s in sets})
    if unknown:
        raise ValueError('add_sets names no accepted set: ' + ', '.join(unknown))
    for v in videos.values():
        v['registration'] = registration_path(v, out)
    a = {sid: float(read(v['registration'])['source_to_task_scale']) for sid, v in videos.items()}
    fit = [sid for sid in videos if sid not in holdout and sid in record['scales']]
    if not fit:
        raise ValueError('every video with accepted sets is held out')
    s0 = float(np.median([record['scales'][sid] * a[sid] for sid in fit]))
    sources = {s['id']: s for s in task['sources']}
    mesh = trimesh.load(asset_dir / 'object' / 'mesh_centered.obj', force='mesh', process=False)
    (out / 'masks').mkdir(parents=True, exist_ok=True)
    samples = []
    for sid, chosen, added in sample_sets(sets, videos, add_sets):
        video = videos[sid]
        frame = int(chosen['representative'])
        obs = load_observations(sources[sid]['observations'])
        k = int(np.flatnonzero(obs['frame_ids'] == frame)[0])
        mask = (obs['masks'][k] > 0).astype(np.uint8) * 255
        path = out / 'masks' / f'{sid}_f{frame:06d}.png'
        cv2.imwrite(str(path), mask)
        # The pixels are of the mask; prepare resizes it to the source size, so give pixels there.
        cap = cv2.VideoCapture(video['video']); size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))); cap.release()
        full = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST) > 0
        pose = np.asarray(record['poses'][sid][chosen['id']], float)
        pose[:3, 3] *= (s0 / a[sid]) / record['scales'][sid]  # same pixels at the start size
        sample = dict(id=f'{sid}_f{frame:06d}', video=video['id'], frame=frame, role='validation' if sid in holdout else 'fit',
                      mask=str(path.resolve()), pose_camera_source=pose.tolist(),
                      support=dict(scene_box=support, face_axis=None, face_sign=None, pixel=support_pixel(full)),
                      mask_bounds=True, silhouette=dict(sigma_px=2., weight=1., symmetric=True, edge_samples=300),
                      provenance=dict(set=chosen['id'], kind=chosen.get('kind', 'static'), sharpness=chosen.get('sharpness'),
                                      asset_scale=record['scales'][sid], registration_scale=a[sid]))
        if beside(mask, obs['people'][k]):
            hidden = out / 'masks' / f'{sid}_f{frame:06d}_people.png'
            cv2.imwrite(str(hidden), (obs['people'][k] > 0).astype(np.uint8) * 255)
            sample.update(occluder_mask=str(hidden.resolve()), held=added)
        if contact and not added:
            sample['contacts'] = [dict(scene_box=contact, pixel=far_pixel(full, sample['support']['pixel']))]
            if far_point:
                K = np.asarray(obs['K'][k], float).copy(); K[:2] *= size[0] / mask.shape[1]
                calibrated = np.asarray(record['poses'][sid][chosen['id']], float)
                end = far_end(mesh.vertices * record['scales'][sid], calibrated, K, sample['contacts'][0]['pixel']) / record['scales'][sid]
                sample['features'] = [dict(kind='point', points=[end.tolist()], uv=[sample['contacts'][0]['pixel']], sigma=2., weight=1.,
                                           origin='far end: the mask pixel farthest from the support pixel; model long-axis cap centroid')]
        samples.append(sample)
    colors = asset_dir / 'object' / 'materials.json'
    sampled = {s['video'] for s in samples}
    request = dict(schema='shared-object-scale-request/v1', object_id=task.get('object') or asset_dir.name, scene_group=scene_group,
                   units=env.get('units', 'shared scene units (uncalibrated)'), mesh=str(asset_dir / 'object' / 'mesh_centered.obj'),
                   scene=str(scene),
                   **(dict(mesh_colors=str(colors)) if colors.is_file() else {}),
                   videos=[{k: v[k] for k in ('id', 'video', 'cameras', 'camera_size', 'registration')} for v in videos.values()],
                   initial_scale=s0, samples=samples,
                   registered_only=[dict(video=v['id'], why='no accepted rest and no added set (scale-request)')
                                    for v in videos.values() if v['id'] not in sampled],
                   # The contact seed fixes the lean; the turn about the pole stays the asset_fit pose's, which
                   # the per-video fits leave up to ~45 degrees off.
                   controls=dict(rotation_deg=70. if contact else 35.),
                   notes=f'From {asset_dir} (asset_fit calibration {record["mesh_sha256"][:12]}): the sharpest accepted rest per '
                         f'video and the added sets {sorted(add_sets)}; start size = median over {len(fit)} fit videos of asset '
                         'scale x registration scale. Check every support and contact pixel, held and occluder on the prepare '
                         'source boards.')
    path = write(out / 'request.json', request)
    return dict(request=str(path), samples=len(samples), held=sum(bool(s.get('held')) for s in samples),
                fit=sum(s['role'] == 'fit' for s in samples), validation=sum(s['role'] == 'validation' for s in samples),
                registered_only=len(request['registered_only']), initial_scale=s0,
                next='prepare it with shared_object_scale and check every source board (support and contact points, '
                     'held and occluder)')
