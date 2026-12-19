"""Nearest point and normal parity, including ambiguous edges and clipped regions."""
import os

import numpy as np
import pytest
import torch
import trimesh

from obj_retarget.humanfit.handtrack import RegionSurface
from obj_retarget.humanfit.regions import Regions
from obj_retarget.humanfit.surface_query import TriangleQuery


DEVICES = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])


def queries(mesh):
    rng = np.random.default_rng(12)
    lo, hi = mesh.bounds
    size = hi - lo
    return np.concatenate([
        rng.uniform(lo, hi, (83, 3)),  # includes interior points
        rng.uniform(lo - 7 * size, hi + 7 * size, (83, 3)),
        mesh.vertices,
        mesh.triangles.mean(1),
        mesh.triangles[:, :2].mean(1),
        mesh.vertices + size * 2,
    ])


def check(query, mesh, points, device, dtype):
    x = torch.tensor(points, dtype=dtype, device=device, requires_grad=True)
    y, n = query.nearest(x)
    expected, _, face = trimesh.proximity.closest_point(mesh, x.detach().cpu().numpy().reshape(-1, 3))
    assert y.shape == n.shape == x.shape
    assert y.device == n.device == x.device and y.dtype == n.dtype == dtype
    assert not y.requires_grad and not n.requires_grad
    np.testing.assert_allclose(y.cpu().numpy().reshape(-1, 3), expected, atol=1e-6, rtol=0)
    np.testing.assert_allclose(n.cpu().numpy().reshape(-1, 3), mesh.face_normals[face], atol=1e-6, rtol=0)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('shape', ['box', 'cylinder', 'irregular'])
def test_nearest_matches_reference(shape, dtype, device):
    if shape == 'box':
        mesh = trimesh.creation.box(extents=[.1, .2, .4])
    elif shape == 'cylinder':
        mesh = trimesh.creation.cylinder(radius=.07, height=.4, sections=32)
    else:
        mesh = trimesh.convex.convex_hull(np.random.default_rng(4).normal(size=(47, 3)) * [.03, .04, .2])
    query = TriangleQuery(mesh.triangles, mesh.face_normals, point_chunk=97, leaf_size=8, reference=mesh)
    check(query, mesh, queries(mesh), device, dtype)


@pytest.mark.parametrize('device', DEVICES)
def test_clipped_region_tensor_numpy_shape_and_empty(device):
    mesh = trimesh.creation.cylinder(radius=.04, height=.5, sections=48)
    surface = RegionSurface(Regions(mesh.vertices, mesh.faces, 1.), 'B3-B6')
    points = queries(surface.mesh)[:165].reshape(5, 33, 3)
    check(surface, surface.mesh, points, device, torch.float64)
    y, n = surface.nearest(points)
    assert y.shape == n.shape == points.shape
    empty = torch.empty(2, 0, 3, device=device)
    y, n = surface.nearest(empty)
    assert y.shape == n.shape == empty.shape


@pytest.mark.parametrize('device', DEVICES)
def test_single_triangle_and_conservative_search(device):
    # A large triangle can be nearest even when its centroid is very far away.
    tri = np.array([[[0, 0, 0], [100, 0, 0], [0, 100, 0]]], dtype=float)
    mesh = trimesh.Trimesh(tri.reshape(-1, 3), [[0, 1, 2]], process=False)
    q = TriangleQuery(mesh.triangles, mesh.face_normals, reference=mesh)
    check(q, mesh, np.array([[.01, .01, .001], [-1., -1., 0.], [30., 40., 9.]]), device, torch.float64)
    small = trimesh.creation.icosphere(subdivisions=2, radius=.01)
    small.apply_translation([0., 0., .04])
    mesh = trimesh.util.concatenate([mesh, small])
    q = TriangleQuery(mesh.triangles, mesh.face_normals, leaf_size=4, point_chunk=17, reference=mesh)
    check(q, mesh, np.random.default_rng(5).uniform([-.01, -.01, .001], [.1, .1, .01], (39, 3)), device, torch.float64)


@pytest.mark.skipif(not os.environ.get('HANDTRACK_SURFACE_TRACK'), reason='provide a real HandTrack asset explicitly')
def test_supplied_real_regions():
    from obj_retarget.humanfit.surface_benchmark import load_case
    path = os.environ['HANDTRACK_SURFACE_TRACK']
    model = os.environ['HANDTRACK_SURFACE_MODEL']
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    _, plan, _, samples, _ = load_case(path, model, device)
    points = samples.detach().cpu().numpy().reshape(-1, 3)
    for surface in plan.surfaces.values():
        mixed = np.concatenate([points[::31], queries(surface.mesh)[::17]])
        check(surface, surface.mesh, mixed, device, torch.float64)


@pytest.mark.parametrize('device',DEVICES)
def test_near_faces_use_the_reference_candidate_cube(device):
    radius, step = .001, .000002
    diagonal = np.array([1.,0.,1.]) * (radius+2*step)/np.sqrt(2.)
    triangles = np.array([
        [radius,0.,0.] + np.array([[0,0,0],[.01,0,0],[0,.01,0]]),
        [radius+step,0.,0.] + np.array([[0,0,0],[0,.01,0],[0,0,.01]]),
        diagonal + np.array([[0,0,0],[0,.01,0],[.01,0,-.01]])])
    mesh=trimesh.Trimesh(triangles.reshape(-1,3),np.arange(9).reshape(-1,3),process=False)
    point=np.zeros((1,3))
    assert set(trimesh.proximity.nearby_faces(mesh,point)[0])=={0,2}
    query=TriangleQuery(mesh.triangles,mesh.face_normals,reference=mesh)
    check(query,mesh,point,device,torch.float64)


def test_near_coplanar_faces_preserve_the_reference_normal_choice():
    from scipy.spatial.transform import Rotation
    from obj_retarget.humanfit.surface_ties import ReferenceTies
    lower = np.array([[-.04,-.04,0.], [.04,-.04,0.], [0.,.06,0.]])
    upper = lower.copy()
    upper[:,2] = lower[:,0] * .002 + 1e-8
    rng = np.random.default_rng(17)
    points = np.column_stack([rng.uniform(-.00005,.00005,120), rng.uniform(-.006,.006,120), rng.uniform(.008,.034,120)])
    rotation = Rotation.random(random_state=np.random.default_rng(22)).as_matrix()
    mesh = trimesh.Trimesh(np.vstack([lower,upper]) @ rotation.T + .18, [[0,1,2],[3,4,5]], process=False)
    points = points @ rotation.T + .18
    y, normals = ReferenceTies(mesh).nearest(torch.from_numpy(points))
    ref, _, ids = trimesh.proximity.closest_point(mesh, points)
    np.testing.assert_allclose(y.numpy(), ref, atol=1e-6, rtol=0)
    np.testing.assert_allclose(normals.numpy(), mesh.face_normals[ids], atol=1e-6, rtol=0)


def test_reference_compatibility_without_native_compiler(monkeypatch):
    from obj_retarget.humanfit import surface_ties
    monkeypatch.setattr(surface_ties, 'native', lambda: None)
    mesh = trimesh.creation.box(extents=[.1, .2, .4])
    reference = surface_ties.ReferenceTies(mesh)
    p = torch.tensor(queries(mesh)[:19], dtype=torch.float64)
    y, n = reference.nearest(p)
    expected, _, ids = trimesh.proximity.closest_point(mesh, p.numpy())
    np.testing.assert_allclose(y.numpy(), expected, atol=1e-6, rtol=0)
    np.testing.assert_allclose(n.numpy(), mesh.face_normals[ids], atol=1e-6, rtol=0)
