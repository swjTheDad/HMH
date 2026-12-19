import numpy as np
import pytest

from obj_retarget.object_refinement import point_tracks as pt


def test_dense_windows_preserve_global_queries_and_backward_time():
    times = np.arange(127)
    def predict(images,queries):
        frame = images[queries[:,0].astype(int)]
        tracks = queries[None,:,1:] + (images[:,None,None]-frame[None,:,None])*np.array([2.,0.])
        return tracks,np.ones(tracks.shape[:2])
    pts,vis = pt.sequence(predict,lambda ids:times[ids],len(times),np.array([[12.,4.],[7.,10.]]),58,12)
    np.testing.assert_allclose(pts[:,0],np.stack([12+2*(times-58),np.full(len(times),4)],1))
    assert (vis==1).all()


def test_mask_occlusion_textureless_and_reappearance():
    rng = np.random.default_rng(0)
    frame = rng.integers(0,255,(48,48,3),dtype=np.uint8)
    frames = np.repeat(frame[None],4,axis=0)
    frames[3] = 125
    masks = np.ones((4,48,48),bool)
    people = ~masks
    people[1,18:27,18:27] = True
    uv = np.array([[[22.,22.],[30.,34.]]]*4)
    obs = pt.mark_rows(lambda ids:frames[ids],masks,people,uv,np.ones((4,2)),0,np.zeros((2,3)),np.ones((2,3)),1.,2.)
    assert [(r[0],r[1]) for r in obs]==[(1,1),(2,0),(2,1)]
    assert all(0<r[-1]<=1 for r in obs)
    assert len(pt.sample(masks[0],masks[0],8,2))==0


def test_tracks_feed_existing_residual_and_bind_content(tmp_path):
    from obj_retarget.object_refinement.observations import marks,evidence
    from obj_retarget.object_refinement.solver import mark_residual
    from obj_retarget.workflow.io import write
    from obj_retarget.object_refinement.storage import sha
    src = tmp_path/'points.npz'
    np.savez(src,frame=np.array([1]),local=[[0.,0.,0.]],normal=[[0.,0.,-1.]],pixels=[[12.,16.]],size=[8.],weight=[1.],name=['p'])
    write(tmp_path/'session.json',dict(identity='session'))
    write(pt.selection(tmp_path),dict(source_session='session',scale=1.,sha256=sha(src),path=str(src)))
    K = np.repeat(np.array([[[50.,0,12.],[0,50.,16.],[0,0,1.]]]),2,axis=0)
    cam = np.repeat(np.eye(4)[None],2,axis=0)
    m = marks(tmp_path,1.,K,cam)
    cam[:,2,3] = 1.
    assert not mark_residual(cam,m,.25,.2).any()
    cam[1,0,3] = .05
    assert mark_residual(cam,m,.25,.2)[0,0]>0
    assert evidence(tmp_path)[1]['point_tracks']==sha(src)
    with pytest.raises(ValueError,match='scale'):
        marks(tmp_path,2.,K,cam)
    src.write_bytes(b'changed')
    with pytest.raises(ValueError,match='changed'):
        evidence(tmp_path)


def test_tracking_code_closure_includes_model_and_renderer():
    from obj_retarget.code_closure import files
    names = {p.name for p in files('obj_retarget.object_refinement.point_tracks:make')}
    assert {'point_tracks.py','identity.py','cotracker.py','video_frames.py'} <= names
