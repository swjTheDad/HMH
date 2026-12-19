import multiprocessing
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from obj_retarget.object_refinement.solver import timeline, share_static, solve_step, motion_terms, Constraints, protect_frames
from obj_retarget.object_refinement.source import reliability, correspondences, roi_camera, Source
from obj_retarget.object_refinement.storage import evidence, sha, arrays_key, complete, verified_manifest


def poses(n): return np.tile(np.eye(4), (n,1,1))


def test_static_single_variable_and_cut_halo():
    m,a,j=timeline(20,[(0,5)],[[7,8]],halo=4,cuts=[6,10])
    assert np.flatnonzero(m>=0).tolist()==[6,7,8,9]
    assert not any(row[0]<10<=row[-1] for row in a)
    m,_,_=timeline(20,[(0,5)],[[3,3]],halo=0)
    assert np.all(m[:6]==0) and np.all(m[6:]==-1)


def test_invalid_static_and_cuts():
    with pytest.raises(ValueError): timeline(8,[(0,5)],cuts=[4])
    with pytest.raises(ValueError): timeline(8,[(0,5),(5,6)])


def test_source_limited_frame_protects_shared_variable_without_freezing_rest():
    mapping,_,_=timeline(8,[(0,3)])
    m=protect_frames(mapping,{2,6})
    assert np.all(m[:4]==-1) and m[6]==-1
    assert m[[4,5,7]].tolist()==[0,1,2]


def test_reliability_independent_of_fit():
    mask=np.ones((3,12,12),np.uint8); mask[1,:,6:]=0; mask[2]=0
    obs=dict(masks=mask,reliable=np.ones_like(mask),depth=np.ones_like(mask,float))
    c=reliability(obs)
    assert c[0]>c[1]>c[2]==0
    assert np.array_equal(c,reliability(dict(obs,iou=[0,1,1])))


def test_contour_association_translation_and_occlusion():
    mask=np.zeros((40,50),np.uint8);mask[10:25,10:25]=1
    obs=np.zeros_like(mask);obs[10:25,14:29]=1
    K=np.array([[50,0,25],[0,50,20],[0,0,1]],float)
    pts,pixels,w=correspondences(mask,np.ones_like(mask,float),obs>0,np.zeros_like(mask),K,np.eye(4))
    projected=pts@K.T; projected=projected[:,:2]/projected[:,2:]
    assert (pixels-projected)[:,0].mean()>0
    assert len(w)>0
    pts,_,_=correspondences(mask,np.ones_like(mask,float),obs>0,np.ones_like(mask),K,np.eye(4))
    assert np.isfinite(pts).all()


def test_source_can_correct_wrong_smooth_pose_and_keep_static():
    n=6; world=poses(n);world[:,0,3]=.08;world[:,2,3]=2.
    points=np.array([[-.2,-.2,0],[.2,-.2,0],[.2,.2,0],[-.2,.2,0]])
    K=np.tile(np.array([[200,0,100],[0,200,100],[0,0,1]],float),(n,1,1))
    target=points+np.array([0,0,2]);uv=target@K[0].T;uv=uv[:,:2]/uv[:,2:]
    corr=dict(frame=np.repeat(np.arange(n),4),local=np.tile(points,(n,1)),pixels=np.tile(uv,(n,1)),
              weight=np.ones(n*4)/2,K=K)
    m,a,j=timeline(n,[(0,n-1)])
    result,rep=solve_step(world,poses(n),corr,1.,30.,m,a,j,options=dict(translation_step=.15,inner_evaluations=30))
    assert abs(result[0,0,3])<.002
    assert np.max(abs(result-result[0]))==0
    assert rep['variables']==6


def test_local_solve_preserves_other_frames():
    n=12;world=poses(n);world[:,2,3]=2.;world[5,0,3]=.08
    m,a,j=timeline(n,intervals=[[5,5]],halo=2)
    corr=dict(frame=np.array([],int),local=np.empty((0,3)),pixels=np.empty((0,2)),weight=np.empty(0),K=poses(n)[:,:3,:3])
    result,_=solve_step(world,poses(n),corr,1.,30.,m,a,j)
    assert np.array_equal(result[m<0],world[m<0])
    assert result[5,0,3]<world[5,0,3]


def test_world_static_with_moving_camera():
    p=poses(5);p[:,:3,:3]=Rotation.from_euler('z',[170,175,180,185,190],degrees=True).as_matrix()
    shared=share_static(p,[(0,4)],np.ones(5))
    c=poses(5);c[:,0,3]=np.arange(5)*.1
    camera=np.linalg.inv(c)@shared
    assert not np.array_equal(camera[0],camera[-1])
    assert np.allclose(c@camera,shared)
    a,j=motion_terms(shared,1,30,np.array([[0,1,2],[1,2,3]]),np.array([[0,1,2,3]]))
    assert abs(a).max()<1e-12 and abs(j).max()<1e-12


def test_initial_static_pose_uses_supported_branch_instead_of_rotation_average():
    from obj_retarget.object_refinement.session import initialize_world
    p=poses(8);p[:,2,3]=2.
    p[:,:3,:3]=Rotation.from_euler('z',[0,0,90,90,90,90,0,0],degrees=True).as_matrix()
    rows=[dict(iou=x) for x in [.9,.8,.3,.3,.3,.3,.8,.8]]
    result,report=initialize_world(p,rows,np.ones(8),[(0,7)],30.,1.)
    assert report['static_seeds'][0]['frame']==0
    assert np.allclose(result,p[0])
    p[:,:3,:3]*=1.000001
    rounded,_=initialize_world(p,rows,np.ones(8),[(0,7)],30.,1.)
    assert np.allclose(np.linalg.det(rounded[:,:3,:3]),1.)
    p[:,:3,:3]*=2.
    with pytest.raises(ValueError,match='rigid'):initialize_world(p,rows,np.ones(8),[(0,7)],30.,1.)


def test_initialization_respects_authored_projection_and_shared_world_pose():
    from obj_retarget.object_refinement.session import exact_project
    class Priors:
        cameras=poses(5)
        def project_pose(self,frame,pose):
            q=pose.copy();q[2,3]=.5
            return q
    p=poses(5);p[:,2,3]=.3
    result=exact_project(p,Priors(),np.ones(5,bool),[(0,3)])
    assert np.allclose(result[:,2,3],.5)
    assert np.array_equal(result[:4],np.repeat(result[:1],4,0))


def test_contact_projection_inside_source_solve():
    class Priors: pass
    p=Priors(); p.vertices=np.array([[-1,-1,-.1],[1,-1,-.1],[-1,1,-.1],[1,1,-.1],[0,0,.1]])
    p.sampled=np.arange(5);p.boxes=[];p.tolerance=.001
    p.relations=[dict(hard=True,active=np.ones(4,bool),ids=np.arange(5),normal=np.array([0,0,1.]),
                      offset=0.,surface={},minimum=0.,maximum=.001)]
    world=poses(4);world[:,2,3]=.2
    c=Constraints(p,world);projected=c.project(world)
    assert np.allclose(projected[:,2,3],.101)
    # The projected plane extremum must survive orientation changes too.
    world[:,:3,:3]=Rotation.from_euler('x',20,degrees=True).as_matrix()
    projected=c.project(world)
    points=np.einsum('mj,nij->nmi',p.vertices,projected[:,:3,:3])+projected[:,None,:3,3]
    assert np.allclose(points[:,:,2].min(1),0.)


def test_selected_constraint_frames_keep_full_projection_and_collision_values():
    class Priors: pass
    p=Priors()
    p.vertices=np.array([[-.1,-.1,-.1],[.1,-.1,-.1],[-.1,.1,-.1],[.1,.1,-.1],[0,0,.1]])
    p.sampled=np.arange(5);p.tolerance=.001;p.cameras=poses(4)
    p.boxes=[dict(center=np.array([0.,0.,.15]),R=np.eye(3),half=np.array([.2,.2,.2]))]
    p.relations=[dict(hard=True,kind='gap',active=np.ones(4,bool),ids=np.arange(5),
        normal=np.array([0.,0.,1.]),offset=0.,surface={},minimum=0.,maximum=.001,
        projection='contact_ray',sigma=.01,weight=1.)]
    world=poses(4);world[:,2,3]=[.2,.3,.4,.5];world[:,0,3]=[.01,.02,.03,.04]
    full=Constraints(p,world);scoped=Constraints(p,world,frames=[1,3])
    assert np.allclose(scoped.project(world)[[1,3]],full.project(world)[[1,3]])
    assert np.array_equal(scoped.project(world)[[0,2]],world[[0,2]])
    assert np.allclose(scoped.residual(world)[[1,3]],full.residual(world)[[1,3]])
    assert not scoped.residual(world)[[0,2]].any()


def test_hash_evidence_and_cache_tampering(tmp_path):
    file=tmp_path/'image.png';file.write_bytes(b'original')
    r=dict(actually_viewed=True,reviewer='test',evidence=[dict(path=str(file),sha256=sha(file))])
    evidence(r)
    with pytest.raises(ValueError): evidence(dict(r,actually_viewed=False))
    complete(tmp_path,dict(status='candidate'),['image.png'])
    verified_manifest(tmp_path/'result.json')
    file.write_bytes(b'changed!')
    with pytest.raises(ValueError): evidence(r)
    with pytest.raises(ValueError): verified_manifest(tmp_path/'result.json')
    assert arrays_key(np.zeros((2,3)))!=arrays_key(np.zeros((3,2)))


def test_two_hard_support_regions_retain_rotation_error_after_projection():
    class Priors: pass
    p= Priors()
    p.vertices=np.array([[-.1,0,0],[.1,0,0]],float)
    p.sampled=np.arange(2);p.boxes=[];p.tolerance=.001
    base=dict(hard=True,kind='gap',active=np.ones(1,bool),normal=np.array([0,0,1.]),
              offset=0.,surface={},minimum=0.,maximum=.006,sigma=.002,weight=1.)
    p.relations=[dict(base,ids=np.array([i])) for i in range(2)]
    world=poses(1);world[:,:3,:3]=Rotation.from_euler('y',20,degrees=True).as_matrix()
    constraints=Constraints(p,world)
    assert np.linalg.norm(constraints.residual(constraints.project(world)))>1
    flat=poses(1);flat[:,2,3]=.003
    assert np.linalg.norm(constraints.residual(flat))==0


def test_roi_intrinsics_preserve_source_projection():
    points=np.array([[-.1,-.3,0],[.1,.3,0]])
    pose=np.eye(4);pose[2,3]=2
    K=np.array([[500,0,320],[0,500,180],[0,0,1.]])
    observed=np.zeros((360,640),bool);observed[120:260,280:330]=True
    new,A=roi_camera(points,pose,K,observed,[384,384])
    camera=points+pose[:3,3];uv=camera@K.T;uv=uv[:,:2]/uv[:,2:]
    projected=camera@new.T;projected=projected[:,:2]/projected[:,2:]
    assert np.allclose(projected,np.c_[uv,np.ones(2)]@A.T)


def test_source_cache_hit_and_pose_invalidation(tmp_path):
    class Renderer:
        def __init__(self):self.calls=0
        def render(self,pose,K):
            self.calls+=1
            mask=np.zeros((30,30),np.uint8);mask[8:20,8:20]=1
            return mask,np.ones((30,30)),None
    renderer=Renderer();mask=np.zeros((2,30,30),np.uint8);mask[:,8:20,8:20]=1
    obs=dict(masks=mask,people=np.zeros_like(mask),depth=np.ones_like(mask,float),reliable=np.ones_like(mask),K=np.tile(np.eye(3),(2,1,1)))
    source=Source(obs,renderer,tmp_path,'test');q=poses(2)
    source.evaluate(q);source.evaluate(q)
    assert renderer.calls==2 and source.hits==2
    q[1,0,3]=.01;source.evaluate(q)
    assert renderer.calls==3


def test_source_cache_survives_processes_and_refuses_what_changed(tmp_path):
    """The numerical rows are kept in packs (storage.Packs): a later store of the same folder reads them instead of
    rendering again, a write that was interrupted leaves nothing a reader takes, and a pack whose bytes changed is
    refused."""
    import gc
    class Renderer:
        def __init__(self): self.calls=0
        def render(self,pose,K):
            self.calls+=1
            mask=np.zeros((30,30),np.uint8);mask[8:20,8:20]=1
            return mask,np.ones((30,30)),None
    renderer=Renderer();mask=np.zeros((1,30,30),np.uint8);mask[:,8:20,8:20]=1
    obs=dict(masks=mask,people=np.zeros_like(mask),depth=np.ones_like(mask,float),
             reliable=np.ones_like(mask),K=np.eye(3)[None])
    first=Source(obs,renderer,tmp_path,'test');rows=first.evaluate(poses(1))
    assert not list((tmp_path/'test').glob('*.npz'))          # held until enough wait, the store is dropped or flushed
    del first;gc.collect()
    packs=list((tmp_path/'test').glob('*.npz'))
    assert len(packs)==1 and len(packs[0].stem)==64
    (tmp_path/'test'/'writing-1-x.partial.npz').write_bytes(b'half a pack')      # an interrupted write
    again=Source(obs,renderer,tmp_path,'test');read=again.evaluate(poses(1))
    assert renderer.calls==1 and again.hits==1 and again.renders==0
    assert set(read[0])==set(rows[0]) and all(np.array_equal(read[0][k],rows[0][k]) for k in rows[0])
    del again;gc.collect()
    packs[0].write_bytes(packs[0].read_bytes()[:-1]+b'x')
    with pytest.raises(ValueError,match='Numerical source cache changed'):
        Source(obs,renderer,tmp_path,'test').evaluate(poses(1))


def test_packs_write_many_records_as_one_file_and_share_a_folder_in_a_process(tmp_path):
    from obj_retarget.object_refinement.storage import Packs
    store=Packs.of(tmp_path/'p',limit=3)
    assert Packs.of(tmp_path/'p') is store
    for k in range(7):store.put(f'key{k}',dict(a=np.arange(k+1.),b=np.array(f'text {k}')))
    assert len(list((tmp_path/'p').glob('*.npz')))==2 and 'key6' in store      # two packs of three, one record waiting
    store.flush();store.flush()
    assert len(list((tmp_path/'p').glob('*.npz')))==3
    other=Packs(tmp_path/'p')
    assert all(np.array_equal(other.get(f'key{k}')['a'],np.arange(k+1.)) and str(other.get(f'key{k}')['b'])==f'text {k}'
               for k in range(7))
    assert other.get('missing') is None and 'missing' not in other


class Drawn:
    """A renderer drawing the model as a square about its pose's centre (smaller further away), made from a mesh path,
    a scale and a size as render.Renderer is: a worker process makes the same one. With the mesh 'fails' or 'dies', the
    one a worker process made raises, or ends that process, at its first frame; the one in this process draws."""
    def __init__(self, mesh, scale, size):
        self.mesh = mesh; self.w, self.h = map(int, size); self.xml = f'{mesh} {scale} {self.w} {self.h}'

    def render(self, pose, K):
        import os
        from multiprocessing import parent_process
        if parent_process() is not None and self.mesh in ('fails', 'dies'):
            if self.mesh == 'dies': os._exit(3)
            raise ValueError('this worker cannot draw')
        u, v, z = K @ pose[:3, 3]; u, v, r = u/z, v/z, K[0, 0]*.4/pose[2, 3]
        y, x = np.mgrid[:self.h, :self.w]
        mask = ((abs(x-u) <= r) & (abs(y-v) <= .7*r)).astype(np.uint8)
        return mask, np.where(mask > 0, pose[2, 3]+.002*(x-u), 0.).astype(np.float32), None

    def close(self): pass


def moving_square(n=60, size=48):
    """A square moving across n frames, partly behind a person and passing behind a scene box, the model's poses near
    it, flow pixels on every third frame: (observations, poses, flow, scene, model vertices)."""
    rng = np.random.default_rng(1)
    K = np.array([[50., 0, size/2], [0, 50., size/2], [0, 0, 1]]); x = 6+np.arange(n) % 24
    masks = np.zeros((n, size, size), np.uint8); people = np.zeros_like(masks)
    for f in range(n): masks[f, 16:32, x[f]:x[f]+12] = 1; people[f, 12:22, x[f]+8:x[f]+14] = 1
    obs = dict(masks=masks, people=people, depth=(2+.05*rng.random(masks.shape)).astype(np.float32),
               reliable=(rng.random(masks.shape) > .2).astype(np.uint8), conf=(3*rng.random(masks.shape)).astype(np.float32),
               K=np.tile(K, (n, 1, 1)), c2w=np.tile(np.eye(4), (n, 1, 1)))
    q = poses(n); q[:, 2, 3] = 2+.01*np.arange(n); q[:, :3, :3] = Rotation.from_rotvec(.1*rng.standard_normal((n, 3))).as_matrix()
    q[:, 0, 3] = (x+6-size/2)/50*q[:, 2, 3]+.01*rng.standard_normal(n); q[:, 1, 3] = (24-size/2)/50*q[:, 2, 3]
    flow = {f: np.array([[x[f]+6, 24], [x[f]+8, 23], [x[f]+3, 25], [40, 5], [x[f]+6, 26]])+rng.random((5, 2))
            for f in range(0, n, 3)}
    scene = dict(objects=[dict(name='panel', kind='box', position=[.1, 0, 1.6], quaternion_wxyz=[1, 0, 0, 0],
                               geometry=dict(half_size=[.15, 1., .05]))])
    return obs, q, flow, scene, np.array([[-.15, -.1, -.05], [.15, .1, .05], [.15, -.1, .05], [-.15, .1, -.05]])


def started(before):
    """The child processes alive now that were not when `before` was taken (another module's pool may live on)."""
    return [p for p in multiprocessing.active_children() if p.pid not in before]


def same_rows(a, b):
    return len(a) == len(b) and all(set(r) == set(s) and all(r[k].dtype == s[k].dtype and r[k].shape == s[k].shape
                                                             and r[k].tobytes() == s[k].tobytes() for k in r) for r, s in zip(a, b))


def test_source_workers_measure_what_this_process_measures(tmp_path, monkeypatch):
    """A call's missing frames measured side by side by worker processes (Source mesh=...): the same rows bit for bit,
    the same counts and the same records in the store as one after another here. A frame asked twice is measured once;
    the workers serve the next call too (some of its frames already measured), and end when they are closed."""
    from obj_retarget.object_refinement.storage import Packs
    obs, q, flow, scene, vertices = moving_square()
    before = {p.pid for p in multiprocessing.active_children()}
    frames = list(range(len(q)))+[3, 3]; moved = q.copy(); moved[::2, 0, 3] += .01
    here = Source(obs, Drawn('mesh.obj', 1., (32, 32)), tmp_path/'here', 'id', 16, vertices, flow, scene)
    monkeypatch.setenv('OBJ_RETARGET_CPU_WORKERS', '3')
    side = Source(obs, Drawn('mesh.obj', 1., (32, 32)), tmp_path/'side', 'id', 16, vertices, flow, scene, mesh=('mesh.obj', 1.))
    try:
        for p in (q, moved):
            mine, theirs = here.evaluate(p, frames), side.evaluate(p, frames)
            assert side.pool is not None and not side.pool.closed and not side.serial
            assert same_rows(mine, theirs) and (side.renders, side.hits) == (here.renders, here.hits)
        assert (here.renders, here.hits) == (90, 34)
        assert all(any(k in r and r[k].size and r[k].any() for r in mine) for k in ('local', 'flow_local', 'scene_hidden'))
        workers = side.pool.processes
    finally:
        if side.pool is not None: side.pool.close()
    assert len(workers) == 3 and not any(w.is_alive() for w in workers) and not started(before)
    here.store.flush(); side.store.flush()
    a, b = Packs(tmp_path/'here'/'id'), Packs(tmp_path/'side'/'id')
    assert set(a.index) == set(b.index) and len(a.index) == 90
    assert all(same_rows([a.get(k)], [b.get(k)]) for k in a.index)


@pytest.mark.parametrize('case', ['no mesh', 'few frames', 'one worker', 'poses laid out otherwise',
                                  'another model', 'fails', 'dies'])
def test_source_measures_here_when_workers_cannot(tmp_path, monkeypatch, case):
    """One after another here, as before: when a worker would lack what it needs (no mesh), when starting workers costs
    more than they save (a call missing fewer than INLINE frames) or none is wanted (OBJ_RETARGET_CPU_WORKERS=1), when
    the poses are not laid out as a worker gets them; and when the workers cannot start (the mesh makes another model
    than the renderer's) or one fails or dies: then a warning, the workers closed, this call and every later one here."""
    obs, q, flow, scene, vertices = moving_square()
    before = {p.pid for p in multiprocessing.active_children()}
    frames = range(5) if case == 'few frames' else range(len(q))
    p = np.asfortranarray(q) if case == 'poses laid out otherwise' else q     # (its rows round otherwise, by an ulp)
    expected = Source(obs, Drawn('mesh.obj', 1., (32, 32)), tmp_path/'expected', 'id', 16, vertices, flow, scene).evaluate(p, frames)
    drawn = case if case in ('fails', 'dies') else 'mesh.obj'
    mesh = None if case == 'no mesh' else ('other.obj', 1.) if case == 'another model' else (drawn, 1.)
    monkeypatch.setenv('OBJ_RETARGET_CPU_WORKERS', '1' if case == 'one worker' else '2')
    source = Source(obs, Drawn(drawn, 1., (32, 32)), tmp_path/'source', 'id', 16, vertices, flow, scene, mesh=mesh)
    if case in ('another model', 'fails', 'dies'):
        with pytest.warns(RuntimeWarning, match='Source workers unavailable'):
            rows = source.evaluate(p, frames)
        assert source.serial and (source.pool is None or source.pool.closed)
    else:
        rows = source.evaluate(p, frames)
        assert source.pool is None and not source.serial
    assert not started(before)                                   # no worker left running
    assert same_rows(rows, expected) and source.renders == len(expected)
    moved = p.copy(order='K'); moved[:, 0, 3] += .01              # and the next call: here too, no workers started again
    pool = source.pool
    source.evaluate(moved, frames)
    assert source.pool is pool and source.renders == 2*len(expected) and not started(before)


def test_collision_active_set_still_detects_penetration():
    class Priors:pass
    p=Priors();p.vertices=np.array([[-.1,0,0],[.1,0,0],[0,.1,0],[0,0,.1]])
    p.sampled=np.arange(4);p.relations=[];p.tolerance=.001
    box=dict(center=np.zeros(3),R=np.eye(3),half=np.ones(3)*.2)
    p.boxes=[box,dict(box,center=np.ones(3)*100)]
    c=Constraints(p,poses(2))
    assert len(c.collision_sets)==1 and np.all(c.residual(poses(2))>0)


def test_candidate_review_requires_hashes_coverage_and_checks(tmp_path,monkeypatch):
    import json
    from obj_retarget.object_refinement import review
    root=tmp_path;run=root/'runs'/'test';run.mkdir(parents=True)
    (run/'object_motion.npz').write_bytes(b'motion');(run/'environment_audit.json').write_text('{"failed_frames":[]}')
    complete(run,dict(status='candidate'),['object_motion.npz','environment_audit.json'])
    image=run/'board.jpg';image.write_bytes(b'image')
    packet=run/'packet.json';packet.write_text(json.dumps(dict(run=str(run),motion_sha256=sha(run/'object_motion.npz'),members=[dict(path=str(image),sha256=sha(image))])))
    r=dict(packet=str(packet),packet_sha256=sha(packet),actually_viewed=True,reviewer='synthetic_test',
           viewed_images=[str(image)],decision='pass',checks={k:dict(status='pass',note='synthetic test') for k in review.CHECKS})
    answer=run/'answer.json';answer.write_text(json.dumps(r))
    monkeypatch.setattr(review,'inputs',lambda _:({},{}))
    assert review.record(root,answer)['decision']=='pass'
    answer.write_text(json.dumps(dict(r,viewed_images=[])))
    with pytest.raises(ValueError,match='every packet'):review.record(root,answer)
    answer.write_text(json.dumps(r));image.write_bytes(b'changed')
    with pytest.raises(ValueError,match='evidence changed'):review.record(root,answer)


def test_source_inspect_never_fills_semantics(tmp_path):
    import cv2,json
    from obj_retarget.object_refinement.review import inspect_source
    video=tmp_path/'source.avi';writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'MJPG'),10,(64,48))
    for value in (30,90,150):writer.write(np.full((48,64,3),value,np.uint8))
    writer.release();handoff=tmp_path/'h.json';handoff.write_text(json.dumps(dict(video=dict(path=str(video)))))
    result=inspect_source(handoff,tmp_path/'boards',[0,2])
    template=json.loads(open(result['states_template']).read())
    assert template['actually_viewed'] is False and template['reviewer']==''
    assert template['static_intervals']==[] and len(template['evidence'])==2
    with pytest.raises(ValueError,match='outside'):inspect_source(handoff,tmp_path/'bad',[4])


def test_full_physics_cache_uses_world_geometry_and_active_relations(tmp_path):
    from obj_retarget.object_refinement.physics import Audit
    class Priors:
        def __init__(self):
            self.calls=0;self.cameras=poses(3);self.relations=[dict(active=np.array([True,True,False]))]
        def measure(self,f,pose,full=False):
            assert full;self.calls+=1
            return dict(physical_valid=bool(pose[0,3]>=0),max_environment_penetration=max(0.,float(-pose[0,3])))
    priors=Priors();audit=Audit(priors,tmp_path,'fixed_inputs');q=poses(3)
    result=audit.audit(q)
    assert priors.calls==2 and audit.hits==1 and result['failed_frames']==[]
    other=Audit(priors,tmp_path,'fixed_inputs');other.audit(q)
    assert priors.calls==2 and other.hits==3
    q[1,0,3]=-.1;result=other.audit(q)
    assert priors.calls==3 and result['failed_frames']==[1]


def test_a_local_revision_eases_into_its_neighbours_over_the_continuity_window():
    from obj_retarget.object_refinement.session import halo_frames
    from obj_retarget.object_refinement.solver import DEFAULTS
    assert halo_frames(DEFAULTS, 30.) == 11 and halo_frames(DEFAULTS, 60.) == 22    # .36 s either side
    assert halo_frames(DEFAULTS, 5.) == 4 and halo_frames(dict(DEFAULTS, halo=6), 30.) == 6


def test_a_local_correction_eases_in_across_its_halo():
    from obj_retarget.object_refinement.session import eased, eases
    share = eases(40, [[15, 20]], 5, cuts=[30], static=[(0, 8), (33, 39)])
    assert np.all(share[15:21] == 1) and np.all(share[:9] == 0) and np.all(share[26:] == 0)
    assert np.all(np.diff(share[9:16]) > 0) and np.all(np.diff(share[20:27]) < 0)     # in and out, smoothly
    rest = eases(154, [[64, 96]], 11, static=[(0, 53), (130, 153)])                   # a static interval is one step
    assert np.ptp(rest[:54]) == 0 and 0 < rest[0] < rest[54] < .1 and np.all(rest[130:] == 0)
    over = eases(40, [[10, 14]], 4, static=[(12, 25)])                                # reached into, it moves all of it
    assert np.all(over[10:26] == 1) and np.all(np.diff(over[25:31]) < 0) and over[30] == 0
    parent, moved = poses(40), poses(40)
    moved[:, 0, 3] += .1; moved[:, :3, :3] = Rotation.from_euler('z', 20, degrees=True).as_matrix()
    out = eased(parent, moved, share)
    assert np.allclose(out[:, 0, 3] - parent[:, 0, 3], .1 * share)
    angle = Rotation.from_matrix(out[:, :3, :3]).magnitude()
    assert np.allclose(angle[share == 1], np.radians(20)) and np.allclose(angle[share == 0], 0)


def test_jacobian_pattern_made_of_arrays_is_the_one_set_cell_by_cell():
    """solver.sparsity: the same CSR matrix (structure, values, type) as writing every block's cells one by one."""
    from scipy.sparse import lil_matrix
    from obj_retarget.object_refinement.solver import sparsity, timeline
    rng=np.random.default_rng(0);n=120
    mapping,second,third=timeline(n,[(10,30),(80,95)],[[5,60],[70,110]],4,[50])
    count=int(mapping.max()+1);frame=rng.integers(0,n,900)
    ragged=[np.array([1,2]),np.array([3]),np.array([4,5,6]),np.array([100]),np.array([8,8]),np.array([0]),np.array([119])]
    layout=[(np.zeros((900,2)),frame[:,None]),(np.zeros((900,1)),frame[:,None]),(np.zeros((n,6)),np.arange(n)[:,None]),
            (np.zeros((len(second),3)),second),(np.zeros((len(third),3)),third),(np.zeros((7,1)),ragged)]
    reference=lil_matrix((sum(v.size for v,_ in layout),count*6),dtype=int);offset=0
    for values,dependencies in layout:
        width=values.shape[1]
        for i,frames in enumerate(dependencies):
            for group in np.unique(mapping[frames]):
                if group>=0:reference[offset+i*width:offset+(i+1)*width,group*6:group*6+6]=1
        offset+=values.size
    free=np.flatnonzero(np.tile([True,True,False,True,True,True],count))
    for a,b in ((reference.tocsr(),sparsity(layout,mapping,count)),(reference.tocsr()[:,free],sparsity(layout,mapping,count)[:,free])):
        assert a.shape==b.shape and a.dtype==b.dtype and a.nnz>0
        assert np.array_equal(a.indptr,b.indptr) and np.array_equal(a.indices,b.indices) and np.array_equal(a.data,b.data)
