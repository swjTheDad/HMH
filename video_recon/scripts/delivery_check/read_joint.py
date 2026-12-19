"""Verify exact source/world binding and run the existing robot readers on an exported motion."""

import argparse
from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path
import numpy as np
import sys
_HMH_ROOT = Path(__file__).resolve().parents[3]
for _p in (str(_HMH_ROOT / 'src'), str(_HMH_ROOT / 'video_recon')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from obj_retarget.video_task.contract import verify
from obj_retarget.video_task.delivery import timeline
from obj_retarget.video_task.preview import same_object_motion
from obj_retarget.workflow.io import read, write


def verify_joint(manifest, handoff, output):
    spec = spec_from_file_location('robot_delivery_read', Path(__file__).with_name('validate_robot_delivery.py'))
    native = module_from_spec(spec)
    spec.loader.exec_module(native)
    m = read(manifest)
    source = timeline(read(handoff)['video']['path'])
    fit = read(Path(m['humanfit_run'])/'summary.json')
    indices = read(Path(__file__).with_name('smplx_hand_indices.json'))
    for name in ('source', 'motion', 'object_motion'):
        verify(m[name])
    if fit.get('object_binding'):
        verify(fit['object_binding'])
    if not same_object_motion(m['object_motion']['path'],m['exports']['object']['path']):
        raise ValueError('Rendered object and exported poses differ')
    if not same_object_motion(m['object_motion']['path'],fit['clip']['sources']['object_motion']):
        raise ValueError('Fitted human and rendered object use different poses')
    proof = native.verify_delivery(manifest,handoff,output)
    with np.load(m['exports']['human']['path'], allow_pickle=False) as human, \
         np.load(m['exports']['object']['path'], allow_pickle=False) as obj, \
         np.load(m['exports']['human_hands']['path'], allow_pickle=False) as hands, \
         np.load(m['exports']['contact_targets']['path'], allow_pickle=False) as target:
        proof['frame_count'] = count = len(source['pts'])
        for data in (human,obj,hands,target):
            np.testing.assert_array_equal(data['frame_ids'], np.arange(count))
            np.testing.assert_array_equal(data['source_pts'], source['pts'])
            np.testing.assert_array_equal(data['source_time_base'], source['time_base'])
        for side in ('left','right'):
            np.testing.assert_allclose(hands[f'{side}_joints_world'], human['joints_world'][:,indices[side]['joints']],
                                       rtol=0, atol=2e-6)
            C = human['camera_to_world']
            vertices = human['vertices_camera'][:,indices[side]['tips']]
            tips = np.einsum('nij,nkj->nki', C[:,:3,:3], vertices) + C[:,None,:3,3]
            np.testing.assert_allclose(hands[f'{side}_tips_world'], tips, rtol=0, atol=2e-6)
            assert hands[f'{side}_faces'].max() < hands[f'{side}_vertices_world'].shape[1]
        proof.update(exact_body_object_hands_pts=True, smplx_anatomical_hand_identity=True,
                     fitted_exported_object_poses_equal=True, status=m.get('status', 'reviewed_media'),
                     manifest=str(manifest))
    return proof


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('manifest',type=Path)
    p.add_argument('handoff',type=Path)
    p.add_argument('output',type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    try:
        proof = verify_joint(a.manifest,a.handoff,a.output)
    except Exception as exc:
        write(a.output/'failure.json',dict(error=str(exc),type=type(exc).__name__))
        raise
    write(a.output/'read_checks.json',proof)
    print(a.output/'read_checks.json')
