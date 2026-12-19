"""One video's frames are searched in worker processes: the same poses, rows and alternatives as in one process."""
import json

import numpy as np
import trimesh

from obj_retarget.asset_fit import fit


def block_on_rod():
    rod = trimesh.creation.cylinder(radius=.04, height=.6, sections=24)
    rod.apply_translation([0, 0, .4])
    block = trimesh.creation.box([.3, .12, .1])
    block.apply_translation([0, 0, .05])
    return trimesh.util.concatenate([rod, block])


def video(mesh, size=(160, 120)):
    """Three frames of the mesh turned and moved, rendered with their masks and depth."""
    K = np.array([[150., 0, 80], [0, 150., 60], [0, 0, 1]])
    rows = []
    for k, (turn, shift) in enumerate([(100, .0), (70, .05), (130, -.04)]):
        pose = np.eye(4)
        pose[:3, :3] = trimesh.transformations.rotation_matrix(np.radians(turn), [1, .2 * k, 0])[:3, :3]
        pose[:3, 3] = [shift, .1, 2.]
        mask, depth, _ = fit.RayRenderer(mesh.vertices, mesh.faces, 1., size).render(pose, K)
        rows.append(dict(K=K, masks=mask, people=np.zeros_like(mask), depth=depth, reliable=mask > 0, frame_ids=k))
    return {key: np.stack([r[key] for r in rows]) for key in rows[0]}


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    return value.item() if isinstance(value, np.generic) else value


def test_frames_searched_in_worker_processes_give_what_one_process_gives(monkeypatch):
    monkeypatch.setenv('OBJ_RETARGET_CPU_WORKERS', '3')
    monkeypatch.setattr(fit, '_pool', None)             # this test's own pool, ended with it
    mesh = block_on_rod()
    obs = video(mesh)
    settings = dict(so3_samples=12, keep=2, tilts_deg=[-30., 0., 30.], spins_deg=[0., 120., 240.],
                    local=dict(fit.SETTINGS['local'], passes=2, repeat=2))
    try:
        here = fit.fit_source(mesh, obs, [0, 1, 2], settings=settings)
        pooled = fit.fit_source(mesh, obs, [0, 1, 2], settings=settings, parallel=True)
        assert fit._pool and json.dumps(plain(here), sort_keys=True) == json.dumps(plain(pooled), sort_keys=True)
        again = fit.fit_source(mesh, obs, [2, 0], seeds=[here['poses'][2], here['poses'][0]], scale=here['scale'],
                               settings=settings, parallel=True)
        alone = fit.fit_source(mesh, obs, [2, 0], seeds=[here['poses'][2], here['poses'][0]], scale=here['scale'],
                               settings=settings)
        assert json.dumps(plain(again), sort_keys=True) == json.dumps(plain(alone), sort_keys=True)
    finally:
        if fit._pool:
            fit._pool.shutdown()


def test_each_runs_here_without_workers_or_when_they_cannot_start(monkeypatch):
    monkeypatch.setenv('OBJ_RETARGET_CPU_WORKERS', '1')
    assert fit.each(divmod, [(7, 2), (9, 4)], parallel=True) == [(3, 1), (2, 1)]

    class Broken:
        def map(self, *a):
            from concurrent.futures.process import BrokenProcessPool
            raise BrokenProcessPool('no processes here')

        def shutdown(self, **k):
            pass
    monkeypatch.setenv('OBJ_RETARGET_CPU_WORKERS', '4')
    monkeypatch.setattr(fit, '_pool', Broken())
    assert fit.each(divmod, [(7, 2), (9, 4)], parallel=True) == [(3, 1), (2, 1)] and fit._pool is False
    assert fit.each(divmod, [(5, 5)], parallel=True) == [(1, 0)]
