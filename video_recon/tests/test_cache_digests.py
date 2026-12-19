"""A cached model run is hashed by a few threads: the same manifest, and the same first changed file named."""
import json

import pytest

from obj_retarget import cache
from obj_retarget.common import sha256


def run(tmp_path, files=12):
    root = tmp_path / 'cache' / 'model' / 'key'
    (root / 'frames').mkdir(parents=True)
    for i in range(files):
        (root / 'frames' / f'{i:06d}.npz').write_bytes(bytes([i]) * (1000 + 37 * i))
    (root / 'index.json').write_text('{}')
    records = {str(p.relative_to(root)): sha256(p) for p in root.rglob('*') if p.is_file()}
    (root / 'cache.json').write_text(json.dumps(dict(schema_version=1, files=records)))
    return root


def test_verify_returns_the_manifest_and_names_the_first_changed_file_in_its_order(tmp_path):
    root = run(tmp_path)
    assert cache.verify(root)['files'] == json.loads((root / 'cache.json').read_text())['files']
    (root / 'frames' / '000009.npz').write_bytes(b'changed')
    (root / 'frames' / '000004.npz').unlink()
    names = list(json.loads((root / 'cache.json').read_text())['files'])
    first = min(names.index('frames/000009.npz'), names.index('frames/000004.npz'))
    with pytest.raises(ValueError, match='Cached artifact changed: .*' + names[first].replace('/', '.')):
        cache.verify(root)
    with pytest.raises(ValueError, match='Cached artifact changed'):
        cache.verify(root, full=True)


def test_digests_are_one_threads_in_order_and_an_error_is_raised_where_its_path_is(tmp_path):
    root = run(tmp_path, 20)
    paths = sorted(root.rglob('*.npz'))
    assert list(cache.digests(paths, sha256)) == [sha256(p) for p in paths] == list(cache.digests(paths, sha256, workers=1))
    found = cache.digests(paths[:3] + [root / 'missing.npz'] + paths[3:], sha256)
    assert [next(found) for _ in range(3)] == [sha256(p) for p in paths[:3]]
    with pytest.raises(FileNotFoundError):
        next(found)


def test_a_published_run_records_every_files_digest(tmp_path):
    def build(dest):
        for i in range(10):
            (dest / f'{i:03d}.bin').write_bytes(bytes([i]) * (500 + i))
        (dest / 'sub').mkdir()
        (dest / 'sub' / 'x.json').write_text('[1]')
    root = cache.materialize(tmp_path / 'cache', 'model', dict(video='a'), build)
    files = json.loads((root / 'cache.json').read_text())['files']
    assert files == {str(p.relative_to(root)): sha256(p) for p in root.rglob('*') if p.is_file() and p.name != 'cache.json'}
    assert list(files) == [str(p.relative_to(root)) for p in root.rglob('*') if p.is_file() and p.name != 'cache.json']
