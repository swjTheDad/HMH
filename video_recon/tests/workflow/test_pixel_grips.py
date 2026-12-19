from types import SimpleNamespace

import numpy as np
import pytest
import torch
import trimesh

from obj_retarget.humanfit.handseq import spec
from obj_retarget.humanfit.handseq.run import alternatives
from obj_retarget.humanfit.pixel_regions import PixelViews
from obj_retarget.humanfit.regions import Regions
from obj_retarget.humanfit.handtrack import RegionSurface, validate_contacts


def fixture():
    mesh = trimesh.creation.box(extents=[.8,.8,.004])
    K = np.asarray([[[50.,0,20.],[0,50.,20.],[0,0,1.]]])
    poses = np.eye(4)[None]
    poses[0,2,3] = 2.
    masks = np.ones((1,40,40),bool)
    r = Regions(mesh.vertices,mesh.faces,1.,options={'samples':1000})
    r.views = PixelViews(K,poses,masks,~masks,(80,80))
    return r


def test_pixel_contact_exact_thin_wall_and_parser():
    r = fixture()
    atom = 'pin(0,41,39,.15)'
    region = RegionSurface(r,atom).mesh
    assert np.allclose(region.vertices[:,2],-.002)
    assert np.max(np.linalg.norm(region.vertices-r.brush(atom).center,axis=1)) <= .001501
    assert (region.face_normals[:,2] < 0).all()
    local,normals = r.points_of(atom)
    assert len(local) and np.all(normals[:,2]<0)
    union = atom+'|B3&B4'
    assert alternatives(union)==[atom,'B3&B4']
    line = spec.compile_line(dict(contact='palm @ '+atom,span=[0,0]))
    assert line['contacts'][0]['region']==atom
    validate_contacts([dict(id='x',part='palm',mode='surface',region=atom)],{},r)
    with pytest.raises(ValueError):
        spec.compile_line(dict(contact='palm @ pin(0,1,2)',span=[0,0]))


def test_grid_pin_and_source_occlusion():
    r = fixture()
    grid = np.asarray(r.views.grid(0))
    i = int(np.linalg.norm(grid-[40,40],axis=1).argmin())
    a = r.brush(f'anchor(0,{i+1},1)')
    b = r.brush(f'pin(0,{grid[i,0]},{grid[i,1]},1)')
    np.testing.assert_allclose(a.center,b.center)
    r.views.people[0,20,20] = True
    with pytest.raises(ValueError,match='visible'):
        r.brush('pin(0,40,40,1)')
    with pytest.raises(ValueError,match='anchor'):
        r.brush('anchor(0,0,1)')


def test_image_disk_preserves_depth_ambiguity_and_source_pixel_units():
    r = fixture()
    r.views.people[0,20,20] = True
    expr = 'image_disk(0,40,40,4)'
    line = spec.compile_line(dict(contact='palm @ '+expr,span=[0,0]))
    assert line['contacts'][0]['region'] == expr
    mesh = RegionSurface(r,expr).mesh
    assert set(np.sign(mesh.face_normals[:,2])) == {-1,1}
    cam = mesh.vertices + r.views.poses[0,:3,3]
    projected = cam @ r.views.K[0].T
    uv = projected[:,:2]/projected[:,2:] * r.views.ratio
    assert np.linalg.norm(uv-[40,40],axis=1).max() <= 4+1e-8
    assert np.ptp(uv,axis=0).min()>7
    pts,normals = r.points_of(expr)
    assert len(pts) and (normals[:,2] > 0).any()
    assert r.brush(expr).contains(pts,None).all()
    assert r.brush(expr).binding['radius_px'] == 4
    grid = np.asarray(r.views.grid(0))
    index = int(np.linalg.norm(grid-[40,40],axis=1).argmin())
    np.testing.assert_allclose(r.brush(f'image_disk(0,{index+1},3)').binding['source_pixel'],grid[index])
    with pytest.raises(ValueError,match='outside'):
        r.brush('image_disk(0,-1,0,4)')


def test_image_disk_rejects_behind_camera_and_uses_original_surface_with_proxy():
    r = fixture()
    proxy = trimesh.creation.box(extents=[.8,.8,.04])
    other = r.on(proxy.vertices,proxy.faces)
    mesh = RegionSurface(other,'image_disk(0,40,40,3)').mesh
    np.testing.assert_allclose(abs(mesh.vertices[:,2]),.002)
    r.views.poses[0,2,3] = -2.
    with pytest.raises(ValueError,match='no triangles'):
        RegionSurface(r,'image_disk(0,40,40,5)')


def test_handseq_image_disk_track_binds_the_receiving_camera(tmp_path):
    from obj_retarget.humanfit.handseq.scene import export
    from obj_retarget.humanfit.handseq.solver import Spec
    from obj_retarget.humanfit.handtrack import HandTrack

    regions = fixture()
    region = 'image_disk(0,40,40,4)'
    declared = Spec([spec.compile_line(dict(contact=f'palm @ {region}', span=[0, 0], motion='hold'))])
    score = SimpleNamespace(
        result=lambda: dict(R=np.eye(3)[None], p=np.zeros((1, 3)), rows=np.zeros((1, 15, 3))),
        ev=dict(has=np.ones(1, bool), sig_rot=np.full(1, 6.)),
        contacts=[dict(id='c0', segment=0, part='palm', region=region, mode='surface',
                       source='agent', active=torch.ones(1, dtype=torch.bool))], anchors={})
    prepared = SimpleNamespace(T=1, frames=np.arange(1), s=1., hand=SimpleNamespace(side='left'),
                               bench=SimpleNamespace(regions=regions))
    path = export(tmp_path / 'left', prepared, score, declared, {}, tmp_path / 'mesh.obj', 1.)
    receiving_regions = fixture()
    track = HandTrack.load(path, regions=receiving_regions)
    assert track.meta['pixel_bindings'][region]['radius_px'] == 4
    changed_camera = fixture()
    changed_camera.views.K[0, 0, 2] += .5
    with pytest.raises(ValueError, match='source geometry or reference camera changed'):
        HandTrack.load(path, regions=changed_camera)


def test_batched_seeds_keep_control_and_separate_gradients():
    from obj_retarget.humanfit.handseq.multistart import initial
    R = torch.eye(3)
    wrist = torch.tensor([.04,0.,.02])
    axis,normal,pivot = R[0],R[2],torch.zeros(3)
    rotations,position = initial(R,wrist,axis,normal,pivot,.005,9)
    torch.testing.assert_close(rotations[0],R)
    torch.testing.assert_close(position[0],wrist)
    torch.testing.assert_close(torch.det(rotations),torch.ones(9))
    assert torch.unique(position,dim=0).shape==(9,3)


def test_parallel_screen_on_articulated_observations():
    from obj_retarget.humanfit.handseq.multistart import screen, OPENPOSE
    class Hand:
        side = 'left'
        def skin(self, rows):
            points = torch.linspace(0,.09,21)
            joints = torch.stack([points,points.square(),torch.zeros_like(points)], dim=1)[None]
            return joints, joints
    hand = Hand()
    rows = torch.zeros(15,3)
    local = hand.skin(rows)[1][0,OPENPOSE]
    pose = torch.eye(3).expand(4,3,3)
    p = torch.tensor([0.,0.,1.])
    uv = (local[:,:2]*100).expand(4,21,2)
    mask = torch.ones(4,dtype=torch.bool)
    obj = SimpleNamespace(scene=SimpleNamespace(s=1.,frames=np.arange(4)),mm=.001,has=mask,
              hand=hand,arm=None,Ro=pose,to=torch.zeros(4,3),K=torch.diag(torch.tensor([100.,100.,1.])).expand(4,3,3),
              uv=uv,sig_uv=torch.ones(4,21),grid=lambda xyz: xyz[...,2]-1,
              patches={'palm':SimpleNamespace(sample=lambda v:v[:,:4])},
              contacts=[dict(active=mask,mode='surface',part='palm',surface=(hand.skin(rows)[0][0,:4]+p,torch.eye(3)[2].expand(4,3)))],
              o=dict(touch_mm=3.,pen_mm=1.,touch_share=.25,gap_mm=3.,grip_screen_steps=2))
    R,t,report = screen(obj,mask,pose[0],p,rows,9)
    torch.testing.assert_close(R,pose[0])
    torch.testing.assert_close(t,p)
    assert len(report['seeds'])==9 and report['chosen']==0
    obj.o['grip_choices'] = {report['key']:3}
    assert screen(obj,mask,pose[0],p,rows,9)[2]['chosen']==3

def test_region_and_seed_dependencies_in_hand_solve_closure():
    from obj_retarget.code_closure import files
    actual = {p.name for p in files('obj_retarget.humanfit.handseq.run:solve')}
    assert {'pixel_regions.py', 'geometry.py', 'multistart.py', 'solver.py'} <= actual
