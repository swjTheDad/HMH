"""Opt-in local metadata checks of previously content-registered dependencies.

sha256 in common.py always reads content. A checked_digest returns a *previously
registered* SHA only inside an explicit lightweight experiment scope. This is
not a guarantee against metadata-preserving external writes. Legacy runs remain
strict. No process-global filesystem memoization or fake hashes are used.
"""
from __future__ import annotations

import contextlib
import contextvars
import functools
import time
import uuid
from pathlib import Path

from .common import read_json, sha256, write_json

_active = contextvars.ContextVar('obj_retarget_input_checks', default=None)


def metadata(path):
    p = Path(path).resolve(); s = p.stat()
    return dict(path=str(p), size=s.st_size, mtime_ns=s.st_mtime_ns, inode=s.st_ino, device=s.st_dev)


class Checks:
    def __init__(self, root, policy, *, full=False, readonly=False):
        self.root = Path(root).resolve(); self.path = self.root/'input_registry.json'
        self.mode = policy.get('mode', 'strict'); self.full = full; self.readonly = readonly
        if self.mode not in ('strict', 'lightweight'):
            raise ValueError('input_check.mode must be strict or lightweight')
        self.version = str(policy.get('input_version', '1'))
        self.data = read_json(self.path) if self.path.exists() else dict(
            schema_version='registered-inputs/v1', experiment_id=uuid.uuid4().hex,
            input_version=self.version, mode=self.mode, files={}, directories={})
        if self.data['mode'] != self.mode or self.data['input_version'] != self.version:
            raise ValueError('Input check mode/version changed; prepare a new experiment')
        self.changed = False
        self.counts = dict(content_hashes=0, content_bytes=0, metadata_checks=0, directory_scans=0)

    def digest(self, path):
        p = Path(path).resolve(); key = str(p); stat = metadata(p)
        old = self.data['files'].get(key)
        # Small changing configs and code are cheap and always content-checked.
        reusable = p.suffix.lower() not in ('.json', '.yaml', '.yml', '.py', '.md')
        if old and self.mode == 'lightweight' and not self.full and reusable:
            self.counts['metadata_checks'] += 1
            if stat != old['metadata']:
                raise ValueError(f'Registered input metadata changed; create a new input version/run: {p}')
            return old['sha256_at_registration']
        digest = sha256(p)
        self.counts['content_hashes'] += 1; self.counts['content_bytes'] += stat['size']
        if metadata(p) != stat:
            raise ValueError(f'Input changed during content check: {p}')
        if old and reusable and old['sha256_at_registration'] != digest:
            raise ValueError(f'Registered input content changed: {p}')
        if not self.readonly:
            record = dict(metadata=stat, sha256_at_registration=digest,
                          content_checked_at=time.time(), input_version=self.version)
            self.data['files'][key] = record; self.changed = True
        return digest

    def model_files(self, directory):
        p = Path(directory).resolve(); key = str(p)
        old = self.data['directories'].get(key)
        if old and self.mode == 'lightweight' and not self.full:
            # Check already-known directories for additions/removals without rglob.
            for path, stat in old['directories'].items():
                if metadata(path) != stat:
                    raise ValueError(f'Model directory metadata changed: {path}')
            return [Path(path) for path in old['files']]
        paths = sorted(p.rglob('*')); self.counts['directory_scans'] += 1
        files = [str(x) for x in paths if x.is_file()]
        if old and files != old['files']:
            raise ValueError(f'Model directory content membership changed: {p}')
        if not self.readonly:
            self.data['directories'][key] = dict(files=files, directories={str(x): metadata(x) for x in [p, *paths] if x.is_dir()})
            self.changed = True
        return [Path(path) for path in files]

    def save(self):
        if self.changed and not self.readonly and self.mode == 'lightweight':
            write_json(self.path, self.data)


def checked_digest(path):
    scope = _active.get()
    return scope.digest(path) if scope is not None else sha256(path)


def model_files(directory):
    scope = _active.get()
    return scope.model_files(directory) if scope else sorted(p for p in Path(directory).rglob('*') if p.is_file())


def binding():
    scope = _active.get()
    return None if scope is None or scope.mode == 'strict' else dict(
        experiment_id=scope.data['experiment_id'], input_version=scope.version,
        check_mode='lightweight', content_status='SHA from registration; current check uses metadata')


@contextlib.contextmanager
def experiment(root, policy=None, *, full=False, readonly=False):
    root = Path(root).resolve()
    if _active.get() is not None and _active.get().root == root:
        yield _active.get(); return
    if policy is None:
        policy = read_json(root/'input_registry.json') if (root/'input_registry.json').exists() else {'mode': 'strict'}
    scope = Checks(root, policy, full=full, readonly=readonly)
    token = _active.set(scope)
    try:
        yield scope
    except BaseException:
        raise
    else:
        scope.save()
    finally:
        _active.reset(token)


def scoped(kind):
    """Command boundary: persist registration under the existing writer lock."""
    def decorate(fn):
        @functools.wraps(fn)
        def wrapped(first, *args, **kwargs):
            policy = None
            if kind == 'job':
                import yaml
                if not Path(first).exists():
                    return fn(first, *args, **kwargs)
                job = yaml.safe_load(Path(first).read_text())
                if 'run_dir' not in job:
                    return fn(first, *args, **kwargs)
                root = Path(job['run_dir']); policy = job.get('input_check', {'mode': 'strict'})
                if (root/'manifest.json').exists() and not (root/'input_registry.json').exists() and policy.get('mode') == 'lightweight':
                    raise ValueError('Legacy manifest remains strict; create a new lightweight run')
            elif kind == 'config':
                root = first.get('experiment_root', first['run_dir'])
                policy = first.get('input_check')
            else:
                root = first
            with experiment(root, policy):
                return fn(first, *args, **kwargs)
        return wrapped
    return decorate


def register_written(path, digest):
    """Record a new artifact immediately after its real write-time content hash."""
    scope = _active.get()
    if scope is None or scope.mode != 'lightweight' or scope.readonly:
        return
    p = Path(path).resolve()
    scope.data['files'][str(p)] = dict(metadata=metadata(p), sha256_at_registration=digest,
        content_checked_at=time.time(), input_version=scope.version)
    scope.changed = True


def register_file_written(path):
    """Authorized local render writes get a new real digest, once per write.

    Cache builders use register_written only after atomic publication; never
    register their transient paths or bless an externally modified fixed input.
    """
    scope=_active.get();p=Path(path).resolve()
    if scope is None or scope.mode!='lightweight' or scope.readonly or not p.is_relative_to(scope.root):return
    stat=metadata(p);old=scope.data['files'].get(str(p))
    if old and old['metadata']==stat:return
    digest=sha256(p);scope.counts['content_hashes']+=1;scope.counts['content_bytes']+=stat['size']
    if metadata(p)!=stat:raise ValueError('Artifact changed during write-time fingerprint')
    register_written(p,digest)
