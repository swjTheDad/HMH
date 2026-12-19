"""Preserve trimesh's platform-specific ordering at nonunique nearest faces.

The main torch query is on device. Only ambiguous ties use this CPU compatibility
kernel: exact reference arithmetic and NumPy's native argsort in R-tree order.
The small native helper is compiled lazily and cached by torch; without a compiler,
trimesh itself is the exact (slower) fallback. No fitting state is cached.
"""
from functools import lru_cache
from pathlib import Path
import os
import hashlib
import importlib.util
import subprocess
import sys
import sysconfig
import warnings

import numpy as np
import torch


def binary():
    from torch.utils.cpp_extension import get_default_build_root
    source = Path(__file__).with_suffix('.cpp')
    abi = (torch.__version__, torch._C._GLIBCXX_USE_CXX11_ABI, np.__version__,
           sysconfig.get_config_var('SOABI'), os.environ.get('CXX'))
    key = hashlib.sha256(source.read_bytes() + repr(abi).encode()).hexdigest()
    root = Path(os.environ.get('TORCH_EXTENSIONS_DIR') or get_default_build_root())
    return root / 'obj_retarget' / key / 'handtrack_surface_ties.so'


def precompile(target):
    import fcntl
    from tempfile import TemporaryDirectory
    from torch.utils.cpp_extension import load
    target.parent.mkdir(parents=True, exist_ok=True)
    with (target.parent / 'build.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.is_file():
            return
        with TemporaryDirectory(dir=target.parent) as build_dir:
            module = load(name=target.stem, sources=[str(Path(__file__).with_suffix('.cpp'))],
                          build_directory=build_dir, extra_include_paths=[np.get_include()],
                          extra_cflags=['-O3', '-fopenmp', '-ffp-contract=off'], extra_ldflags=['-fopenmp'])
            os.replace(module.__file__, target)


@lru_cache(maxsize=1)
def native():
    try:
        target = binary()
        if not target.is_file():
            subprocess.run([sys.executable, str(Path(__file__).resolve()), '--precompile'], check=True,
                           timeout=float(os.environ.get('OBJ_RETARGET_SURFACE_BUILD_TIMEOUT', '120')))
        spec = importlib.util.spec_from_file_location(target.stem, target)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    except (RuntimeError, OSError, ImportError, subprocess.SubprocessError) as exc:
        warnings.warn(f'Surface tie accelerator unavailable; using trimesh: {exc}', RuntimeWarning)
        return None


class ReferenceTies:
    def __init__(self, mesh):
        from scipy.spatial import cKDTree
        from threadpoolctl import ThreadpoolController
        self.mesh = mesh
        self.vertices = cKDTree(np.unique(mesh.vertices[mesh.referenced_vertices], axis=0))
        self.order = np.array(list(mesh.triangles_tree.intersection(mesh.bounds.ravel())), dtype=np.int64)
        self.triangles = np.array(mesh.triangles[self.order], copy=True)
        self.blas = ThreadpoolController()
        self.native = native()
        cpus = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)
        self.threads = max(1, min(cpus, int(os.environ.get('OBJ_RETARGET_SURFACE_THREADS', '64'))))

    def nearest(self, points):
        import trimesh
        p = points.cpu().numpy()
        if self.native is None:
            y, _, ids = trimesh.proximity.closest_point(self.mesh, p)
            return torch.as_tensor(y, device=points.device), torch.as_tensor(np.array(self.mesh.face_normals[ids]), device=points.device)
        radius = self.vertices.query(p, workers=min(8, self.threads, len(p)))[0] + 1e-8
        selected = self.native.select_faces(p, self.triangles, radius, threads=min(self.threads, len(p)))
        if (selected < 0).any():
            raise RuntimeError('empty reference nearest-surface candidate set')
        ids = self.order[selected]
        # Recompute only the chosen two faces using the reference arithmetic.
        with self.blas.limit(limits=1, user_api='blas'):
            near = trimesh.triangles.closest_point(self.mesh.triangles[ids].reshape(-1, 3, 3), np.repeat(p, 2, axis=0)).reshape(-1, 2, 3)
            delta = p[:, None] - near
            vectors = delta.reshape(-1, 3)
            # The last bit of the squared distance can select a different normal on nearly coplanar faces.
            dist = trimesh.util.diagonal_dot(vectors, vectors).reshape(-1, 2)
        normals = self.mesh.face_normals[ids]
        dots = np.sum(normals * (delta / np.maximum(np.sqrt(dist)[..., None], 1e-30)), -1)
        choose = (np.ptp(dist, axis=1) < 1e-8) & (np.abs(dist) > 1e-8).all(1) & (dots[:, 1] > dots[:, 0])
        rows = np.arange(len(p))
        return torch.as_tensor(near[rows, choose.astype(int)], device=points.device), torch.as_tensor(np.array(normals[rows, choose.astype(int)]), device=points.device)



if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Precompile the exact nearest-face helper for this environment.')
    parser.add_argument('--precompile', required=True, action='store_true')
    parser.parse_args()
    precompile(binary())
