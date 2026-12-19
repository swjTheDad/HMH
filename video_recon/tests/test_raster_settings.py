"""Which rasterizer pass a caller gets: bins where only coverage and depth are read, the naive pass where the faces'
identity is, off CUDA, and past the memory bound."""
import pytest

from obj_retarget.humanfit import render


def test_bins_serve_depth_and_coverage_and_the_naive_pass_names_faces():
    binned = render.raster_settings((480, 640), 20908, 16, 'cuda')
    assert binned.bin_size == 32 and binned.max_faces_per_bin == 20908 and binned.faces_per_pixel == 1
    assert 1 + (640 - 1) // binned.bin_size < 22                      # PyTorch3D's limit on bins a side
    assert render.raster_settings((1536, 2048), 32908, 1, 'cuda:1').bin_size == 128
    assert render.raster_settings(64, 5000, 16, 'cuda').bin_size == 16
    for naive in (render.raster_settings((480, 640), 20908, 16, 'cuda', named=True),      # the faces' identity is read
                  render.raster_settings((480, 640), 20908, 16, 'cpu'),                   # no fine pass off CUDA
                  render.raster_settings((480, 640), 2_000_000, 16, 'cuda')):              # the bins would not fit
        assert naive.bin_size == 0


def test_the_audits_part_depths_ask_for_the_faces_the_naive_pass_names():
    import inspect
    from obj_retarget.humanfit import audit
    assert 'named=True' in inspect.getsource(audit.visible_depth)
    for reader in (audit.silhouettes, audit.body_depth):               # coverage and depth only
        assert 'named=True' not in inspect.getsource(reader)
