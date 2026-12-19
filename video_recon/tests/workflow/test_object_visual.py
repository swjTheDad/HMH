from pathlib import Path
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from obj_retarget.geometry import delta_pose
from obj_retarget.workflow import object_visual as visual
from obj_retarget.workflow.io import read,write


def sequence(n=15):
    camera=np.repeat(np.eye(4)[None],n,axis=0)
    camera[:,:3,:3]=Rotation.from_euler('y',np.linspace(-25,30,n),degrees=True).as_matrix()
    camera[:,0,3]=np.linspace(-.2,.2,n)
    world=np.repeat(np.eye(4)[None],n,axis=0);world[:,2,3]=2
    world[:,0,3]=np.linspace(0,.14,n)
    return dict(frame_ids=np.arange(n),camera_to_world=camera,poses_camera=np.linalg.inv(camera)@world,poses_world=world)


def test_bridge_uses_world_and_preserves_outside_boundaries_and_selected_anchor():
    obj=sequence();obj['poses_camera'][7,0,3]+=.2
    anchor=obj['poses_camera'][7].copy();anchor[0,3]-=.2
    after=visual.bridge(obj,(3,11),{7:anchor})
    assert np.array_equal(after[:5],obj['poses_camera'][:5])
    assert np.array_equal(after[10:],obj['poses_camera'][10:])
    assert np.array_equal(after[7],anchor)
    world=obj['camera_to_world']@after
    assert np.allclose(world[3:12],obj['poses_world'][3:12])


def test_bridge_rotation_wrap_is_short_path_and_removes_bad_interior():
    obj=sequence();obj['camera_to_world'][:]=np.eye(4)
    obj['poses_camera'][:,:3,:3]=Rotation.from_euler('z',np.linspace(170,190,15),degrees=True).as_matrix()
    obj['poses_camera'][7,:3,:3]=Rotation.from_euler('z',-50,degrees=True).as_matrix()
    anchor=obj['poses_camera'][7].copy();anchor[:3,:3]=Rotation.from_euler('z',180,degrees=True).as_matrix()
    after=visual.bridge(obj,(3,11),{7:anchor})
    steps=Rotation.from_matrix(after[1:,:3,:3]@after[:-1,:3,:3].transpose(0,2,1)).magnitude()
    assert np.degrees(steps).max()<3


def test_actual_clip_end_can_be_repaired_but_internal_boundary_cannot():
    obj=sequence();anchor=obj['poses_camera'][-1].copy();anchor[1,3]+=.02
    after=visual.bridge(obj,(9,14),{14:anchor})
    assert np.array_equal(after[:11],obj['poses_camera'][:11])
    assert np.array_equal(after[-1],anchor)
    with pytest.raises(ValueError,match='fixed boundaries'):visual.bridge(obj,(3,11),{3:anchor})
    with pytest.raises(ValueError,match='cuts'):visual.span(dict(range=[3,11]),15,[7])


@pytest.fixture
def bundle(tmp_path):
    files=[tmp_path/n for n in ('object.npz','observations.npz','mesh.obj','diagnostics.json','contacts.json')]
    for p in files:p.write_text('fixture')
    parent,obs,mesh,diag,contacts=map(str,files)
    h=dict(observations=dict(path=obs),asset=dict(mesh=mesh),worker_context_files=[contacts])
    images=[str(tmp_path/n) for n in ('grid.jpg','geometry.jpg','context.jpg')]
    for p in images:Path(p).write_bytes(b'fixture; selection validation only')
    p=tmp_path/'candidates.json'
    write(p,dict(schema='workflow-object-candidates/v1',parent_object=parent,files=visual.binding(h,parent,diag),
        range=[0,4],break_frames=[],frames={'2':dict(images=images[:2],candidates={'current':dict(pose_camera=np.eye(4).tolist())})},context=images[2:]))
    choice=dict(bundle=str(p),reviewer='worker',decisions=[dict(frame=2,choice='current',reason='Synthetic unit test')],inspected=images)
    return h,parent,diag,choice


def test_choices_require_actual_bundle_evidence_and_reject_context_changes(bundle):
    h,parent,diag,choice=bundle
    assert visual.selected(h,parent,choice,diag)[2] is False
    missing=dict(choice,inspected=choice['inspected'][:1])
    with pytest.raises(ValueError,match='context'):visual.selected(h,parent,missing,diag)
    missing=dict(choice,inspected=[choice['inspected'][0],choice['inspected'][2]])
    with pytest.raises(ValueError,match='geometry'):visual.selected(h,parent,missing,diag)
    Path(h['worker_context_files'][0]).write_text('changed context')
    with pytest.raises(ValueError,match='Stale'):visual.selected(h,parent,choice,diag)


def test_choices_reject_old_parent_and_undisplayed_choice(bundle):
    h,parent,diag,choice=bundle
    with pytest.raises(ValueError,match='Stale'):visual.selected(h,parent+'.other',choice,diag)
    choice['decisions'][0]['choice']='not_rendered'
    with pytest.raises(ValueError,match='Displayed'):visual.selected(h,parent,choice,diag)


def test_failed_trial_does_not_write_motion(bundle,tmp_path,monkeypatch):
    from obj_retarget import render,refine
    h,parent,diag,choice=bundle;obj=sequence(5)
    obj.update(scale=np.array(1.),fps=np.array(30.),intrinsics=np.repeat(np.eye(3)[None],5,0))
    obs=dict(masks=np.ones((5,2,2),bool))
    class Mesh:extents=np.ones(3)
    monkeypatch.setattr(visual,'inputs',lambda *a:(obj,obs,Mesh()))
    monkeypatch.setattr(visual,'comparison',lambda *a:dict(comparison='trial.mp4',review_pages=[]))
    class Renderer:
        def __init__(self,*a):pass
        def __enter__(self):return self
        def __exit__(self,*a):pass
    class Objective:
        def __init__(self,*a):pass
        def measure(self,*a):return dict(loss=0.,iou=1.,depth_error=0.,valid_depth_pixels=0)
    monkeypatch.setattr(render,'Renderer',Renderer);monkeypatch.setattr(refine,'Objective',Objective)
    write(diag,{})
    record=read(choice['bundle']);record['files']=visual.binding(h,parent,diag);write(choice['bundle'],record)
    # A displayed pose in this validation fixture is far from the source.
    choice['bridge']=True
    out=tmp_path/'rejected'
    with pytest.raises(ValueError,match='rejected'):visual.apply(h,parent,out,choice,diag)
    assert not (out/'object_motion.npz').exists()
    assert read(out/'diagnostics.json')['status']=='rejected_parent_retained'
    assert Path(parent).read_text()=='fixture'
