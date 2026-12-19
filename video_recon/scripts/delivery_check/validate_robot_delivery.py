"""Verify source PTS, gauge, exact exports and robot ingestion, without fitting."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

from obj_retarget.humanfit.clip import scene_world
from obj_retarget.video_task.contract import verify
from obj_retarget.video_task.delivery import check_video, timeline
from obj_retarget.workflow.io import read, write
from obj_retarget.workflow.validation import motion

SIDES=('left','right')


def assert_close(a,b,error,atol=2e-6):
    if not np.allclose(a,b,atol=atol,rtol=0):
        raise ValueError(error)


def robot_input(out, human, obj, handoff, hands, contact, pts):
    from human2robot.data.transforms import matrices, pose7
    from human2robot.hands.prepare import prepare_problem
    from human2robot.retarget.omni.io import load_human_joints
    out.mkdir(parents=True,exist_ok=False)
    world=scene_world(handoff['scene']['path'])
    U=Rotation.align_vectors([[0.,0.,1.]],world['up'][None])[0].as_matrix()
    origin=world['floor'][0] if world['floor'] is not None else np.zeros(3)
    human_scale=float(human['global_scale']);mesh_scale=float(obj['scale'])/human_scale
    pts_0=pts['pts'][0];frame_ids=human['frame_ids'];timing=dict(frames=frame_ids,fps=pts['fps'],
        source_pts=pts['pts']-pts_0,source_time_base=np.asarray(pts['time_base']))
    metrize=lambda x: ((x-origin)@U.T)/human_scale
    h=human['joints_world'];poses=obj['poses_world'].copy()
    poses[:,:3,:3]=U@poses[:,:3,:3];poses[:,:3,3]=metrize(poses[:,:3,3]);qpos=pose7(poses)
    assert_close(matrices(qpos),poses,'Robot pose quaternion conversion disagrees')
    np.savez_compressed(out/'human_motion.npz',human_joints=metrize(h),**timing)
    np.savez_compressed(out/'object_motion.npz',qpos=qpos,**timing)
    assert_close(load_human_joints(out/'human_motion.npz',frame_ids),metrize(h),'Robot body ingestion differs')
    hs=dict(timing);cs=dict(timing)
    for side in SIDES:
        for name in ('joints_world','tips_world','vertices_world'):
            hs[f'{side}_{name}']=metrize(hands[f'{side}_{name}'])
        hs[f'{side}_faces']=hands[f'{side}_faces']
        cs[f'{side}_weights']=contact[f'{side}_weights']
        cs[f'{side}_targets_obj']=contact[f'{side}_targets_obj']*mesh_scale
    np.savez_compressed(out/'human_hands.npz',**hs);np.savez_compressed(out/'contact_targets.npz',**cs)
    mesh=trimesh.load(handoff['asset']['mesh'],force='mesh',process=False);mesh.apply_scale(mesh_scale);mesh.export(out/'metric_object.obj')
    mesh.convex_hull.export(out/'parse_only_convex_proxy.obj')
    # Exercise the actual downstream hand adapter without a robot solve or
    # fabricating physical material parameters or collision specifications.
    task=SimpleNamespace(fps=pts['fps'],inputs=SimpleNamespace(object_motion=out/'object_motion.npz'),
      object=SimpleNamespace(xml=None,visual_mesh=out/'metric_object.obj',collision_meshes=[out/'parse_only_convex_proxy.obj'],name='rigid_object'))
    prepared=out/'hand_problem'
    prepare_problem(task,out/'human_hands.npz',out/'contact_targets.npz',prepared)
    for name in ('object.npz','inputs.json'):
        if not (prepared/name).is_file():
            raise ValueError('Downstream hand input preparation did not finish')
    sample=prepared/'frames'/f'{len(frame_ids)-1:06d}'/'mano_pregrasp.npz'
    with np.load(sample,allow_pickle=False) as row:
        for side in SIDES:
            if not all(np.isfinite(row[f'{side}_finger_contact_targets_obj']).ravel()):
                raise ValueError('Nonfinite robot contact target')
    return dict(adapter='human2robot.hands.prepare.prepare_problem',metric_from_native_body_scale=human_scale,
        mesh_metric_scale=mesh_scale,whole_sequence_frames=len(frame_ids),files={k:str(out/k) for k in ('human_motion.npz','object_motion.npz','human_hands.npz','contact_targets.npz','metric_object.obj','hand_problem')},
        scope='Adapter parse only with a convex mesh proxy for IO. Robot solving, collisions, dynamics and retargeted motion quality untested.')


def verify_delivery(manifest,handoff_file,out):
    value=read(manifest); handoff=read(handoff_file);n=handoff['frames']['frame_count']
    ts=timeline(handoff['video']['path']);verify(handoff['video']);assert len(ts['pts'])==n
    for item in value['exports'].values():verify(item)
    exported=value['exports']
    proof=dict(native_motion_readable=False,animation_generated=False,numerical_synchrony_verified=False,robot_adapter=None)
    proof['files']=exported
    human=motion(exported['human']['path'],n,human=True);obj=motion(exported['object']['path'],n)
    proof['native_motion_readable']=True
    for side in SIDES:
        if exported.get('human_hands') is None or exported.get('contact_targets') is None:
            proof['hand_exports_missing']=True
    assert_close(float(human['fps']),ts['fps'],'Human FPS differs from original')
    assert_close(float(obj['fps']),ts['fps'],'Object FPS differs from original')
    assert_close(obj['camera_to_world'],human['camera_to_world'],'Human/object world coordinates differ')
    expected_j=np.einsum('nij,nkj->nki',obj['camera_to_world'][:,:3,:3],human['joints_camera'])+obj['camera_to_world'][:,None,:3,3]
    assert_close(human['joints_world'],expected_j,'Human world joints disagree with model camera')
    if not np.array_equal(human['source_pts'],ts['pts']) or list(human['source_time_base'])!=ts['time_base']:
        raise ValueError('SMPL-X source PTS do not match source')
    proof['numerical_synchrony_verified']=True
    proof['human_valid_frames']=int(human.get('human_valid',np.ones(n,bool)).sum())
    for key,item in value.get('videos',{}).items():
        verify(item); proof.setdefault('videos',{})[key]=check_video(item['path'],ts)
    proof['animation_generated']=bool(proof.get('videos'))
    if not proof.get('hand_exports_missing'):
        with np.load(exported['human_hands']['path'],allow_pickle=False) as a,np.load(exported['contact_targets']['path'],allow_pickle=False) as b:
            assert np.array_equal(a['frame_ids'],human['frame_ids']) and np.array_equal(b['frame_ids'],human['frame_ids'])
            a,b=dict(a),dict(b)
            proof['robot_adapter']=robot_input(out/'robot_read',human,obj,handoff,a,b,ts)
    return proof


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('manifest');p.add_argument('handoff');p.add_argument('output');o=p.parse_args()
    output=Path(o.output);output.mkdir(parents=True,exist_ok=False)
    try:
        value=verify_delivery(o.manifest,o.handoff,output)
    except Exception as e:
        write(output/'read_failure.json',{'error':str(e),'class':type(e).__name__});raise
    write(output/'read_checks.json',value); print(json.dumps(value,ensure_ascii=False))
