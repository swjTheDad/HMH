"""Content-addressed stage artifacts with atomic publication and file verification."""
from concurrent.futures import ThreadPoolExecutor
import contextlib
import fcntl
import hashlib
import json
import os
import math
import time
import shutil
import uuid
from pathlib import Path
from .common import read_json, write_json
from . import input_checks
from .input_checks import checked_digest as sha256
from .common import sha256 as content_sha256


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


REPO_DIRS = ('external', 'environments', 'obj_retarget', 'configs', 'scripts')   # what lies inside a checkout


def portable(value):
    """value with every path into a checkout of this repository (a snapshot, the main tree) written from the
    checkout's root (${repo}/...): what identifies a model run is what its files and settings hold, not where the
    checkout lies, so moving a batch to another snapshot keeps its cached results."""
    if isinstance(value, dict):
        return {portable(k) if isinstance(k, str) else k: portable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [portable(v) for v in value]
    if isinstance(value, str) and value.startswith('/'):
        parts = Path(value).parts
        for i, part in enumerate(parts[2:], 2):
            if part in REPO_DIRS:
                return '${repo}/' + '/'.join(parts[i:])
    return value


def cache_key(inputs):
    """The key of a model run: its inputs made portable."""
    return fingerprint(portable(inputs))


def find(cache_root, stage, inputs):
    """The cached run of these inputs, or None: under its portable key; else under the key its inputs had before
    keys were portable; else an entry whose recorded inputs read the same once portable (made from another checkout).
    Only identical inputs match: the video, the code's and the model files' contents, the settings."""
    base = Path(cache_root) / stage
    for key in (cache_key(inputs), fingerprint(inputs)):
        if (base / key / 'cache.json').is_file():
            return base / key
    want = portable(inputs)
    for manifest in sorted(base.glob('*/cache.json')):
        try:
            recorded = json.loads(manifest.read_text()).get('inputs')
        except (OSError, ValueError):
            continue
        if portable(recorded) == want:
            return manifest.parent
    return None


def files_fingerprint(paths):
    return {str(Path(p).resolve()): sha256(p) for p in sorted(map(Path, paths))}


def implementation(*names):
    root = Path(__file__).parent
    return {n: sha256(root/n) for n in names}


class LockTimeout(TimeoutError):
    """A live owner retained a file lock beyond the caller's finite budget."""


@contextlib.contextmanager
def lock(path, *, timeout=0.):
    if not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout < 0:
        raise ValueError('Lock timeout must be finite and nonnegative')
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        deadline = time.monotonic() + timeout
        while True:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if timeout == 0:raise
                remaining = deadline - time.monotonic()
                if remaining <= 0:raise LockTimeout(f'Timed out waiting for state lock: {path}') from None
                time.sleep(min(.05, remaining))
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


WORKERS = 8     # threads hashing the files of a cached run at once


def digests(paths, digest, workers=WORKERS):
    """digest(path) of every path, in their order (a generator: an error is raised where its path is reached, as one
    after the other). A model run holds gigabytes (a video's MoGe depth: tens of GB in 600 files) and hashing them one
    after the other ran at one core's speed: verifying a video's cached runs took eleven minutes. A few threads read
    and hash at once (hashlib lets other threads run): the same digests."""
    paths = list(paths)
    if workers <= 1 or len(paths) < 2:
        yield from map(digest, paths)
        return
    with ThreadPoolExecutor(min(workers, len(paths))) as pool:
        futures = [pool.submit(digest, p) for p in paths]
        try:
            for future in futures:
                yield future.result()
        finally:
            for future in futures:
                future.cancel()


def verify(root, *, full=False):
    """The run's manifest, every file of it checked against its digest (the first that is missing or changed, in the
    manifest's order, raises). Its files are hashed by a few threads (digests), except inside an input_checks scope:
    its registry is a context variable of this thread, which other threads would not see."""
    root = Path(root)
    manifest = read_json(root/'cache.json')
    names = list(manifest['files'])
    present = [(root/name).is_file() for name in names]
    scoped = input_checks._active.get() is not None
    found = digests([root/name for name, ok in zip(names, present) if ok], content_sha256 if full else sha256,
                    WORKERS if full or not scoped else 1)
    for name, ok in zip(names, present):
        if not ok or next(found) != manifest['files'][name]:
            raise ValueError(f'Cached artifact changed: {root/name}')
    return manifest


def materialize(cache_root, stage, inputs, build):
    key = cache_key(inputs)
    root = Path(cache_root)/stage/key
    root.parent.mkdir(parents=True, exist_ok=True)
    with lock(root.parent/f'{key}.lock'):
        found = find(cache_root, stage, inputs)
        if found is not None:
            verify(found)
            return found
        temp = root.parent/f'.{key}.{uuid.uuid4().hex}.partial'
        temp.mkdir(parents=True)
        try:
            build(temp)
            files = [p for p in temp.rglob('*') if p.is_file()]          # hashed by a few threads (digests)
            records = dict(zip((str(p.relative_to(temp)) for p in files), digests(files, content_sha256)))
            write_json(temp/'cache.json', dict(schema_version=1, stage=stage, key=key, inputs=inputs, files=records))
            os.rename(temp, root)
            from .input_checks import register_written
            for name, digest in records.items():
                register_written(root/name, digest)
        except BaseException:
            # Only unpublished, task-owned temporary artifacts are removed.
            shutil.rmtree(temp)
            raise
    return root


def link(source, target):
    source, target = Path(source).resolve(), Path(target)
    if target.exists() or target.is_symlink():
        if target.resolve() != source:
            raise ValueError(f'Existing path points to different input: {target}')
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    target.symlink_to(source, target_is_directory=source.is_dir())
