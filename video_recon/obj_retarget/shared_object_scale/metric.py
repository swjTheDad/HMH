"""The shared size in metres: roughly from the person, exactly from a measured length when one is given.

The person is the ruler every video has. Human3R's SMPL-X body is metric (its shape gives the person's height), and
each video's human registration scales it into the video's units: global_scale = video units per metre. The video's
registration a maps those to shared units, so a x global_scale = shared units per metre, once per video with a
person. Their median is the estimate and their spread its roughness: the body shape from one camera, and how the
person's depth was matched, are only good to several percent.

A family of videos (one scene group) may also give measured lengths, each a pair of points on the canonical mesh and
their distance in metres ({"lengths": [{"object_points": [[x,y,z],[x,y,z]], "length_m": 1.2, "what": "long edge"}]}).
They replace the person when given; the person's estimate stays as a check.
"""
from pathlib import Path

import numpy as np

from ..workflow.io import read, write


def human_scale(workflow, video):
    """(global_scale, frames with a person) of a video's human preparation in the workflow, or None."""
    found = sorted(Path(workflow).glob(f'episodes/{video}/preparation/human/v*/human_motion.npz'))
    if not found:
        return None
    with np.load(found[-1], allow_pickle=False) as z:
        valid = int(np.asarray(z['human_valid']).sum()) if 'human_valid' in z.files else 0
        return float(z['global_scale']), valid


def metric(scale_path, output, workflow=None, measured=None):
    shared = read(scale_path)
    if shared.get('schema') != 'shared-object-scale/v1':
        raise ValueError('Expected an exported shared-object-scale/v1')
    S, dims = float(shared['shared_scale']), np.asarray(shared['dimensions_shared_xyz'], float)
    rows = []
    for v in shared['videos']:
        found = human_scale(workflow, v['video']) if workflow else None
        if found and found[1] > 0:
            per_metre = v['source_to_shared_scale'] * found[0]
            rows.append(dict(video=v['video'], source_to_shared_scale=v['source_to_shared_scale'], global_scale=found[0],
                             person_frames=found[1], shared_per_metre=per_metre,
                             dimensions_m=(dims / per_metre).round(4).tolist()))
    person = None
    if rows:
        k = np.array([r['shared_per_metre'] for r in rows])
        person = dict(shared_per_metre=float(np.median(k)), p25=float(np.percentile(k, 25)), p75=float(np.percentile(k, 75)),
                      spread=float(np.ptp(k) / np.median(k)), videos=len(rows),
                      dimensions_m=(dims / np.median(k)).round(4).tolist())
    lengths = []
    for row in (read(measured)['lengths'] if measured else []):
        a, b = np.asarray(row['object_points'], float)
        per_metre = S * float(np.linalg.norm(b - a)) / float(row['length_m'])
        lengths.append(dict(row, shared_per_metre=per_metre))
    if lengths:
        k = float(np.median([x['shared_per_metre'] for x in lengths]))
        estimate = dict(source='measured', shared_per_metre=k, dimensions_m=(dims / k).round(4).tolist(),
                        person_over_measured=person['shared_per_metre'] / k if person else None)
    elif person:
        estimate = dict(source='person', shared_per_metre=person['shared_per_metre'], dimensions_m=person['dimensions_m'])
    else:
        raise ValueError('No video with a prepared person and no measured length: nothing gives metres')
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    write(out / 'metric.json', dict(schema='shared-object-metric/v1', shared_scale=dict(path=str(Path(scale_path).resolve()), value=S),
                                    estimate=estimate, person=person, per_video=rows, measured=lengths,
                                    note='person: rough, from one camera per video; measured lengths decide when given'))
    return dict(metric=str(out / 'metric.json'), source=estimate['source'], dimensions_m=estimate['dimensions_m'],
                spread=(person or {}).get('spread'))
