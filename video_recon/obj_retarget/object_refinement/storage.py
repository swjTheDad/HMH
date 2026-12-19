"""Content identities, immutable outputs and honest evidence records."""
from pathlib import Path
import hashlib
import json
import numpy as np
from ..workflow.io import read, write


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def arrays_key(*arrays):
    h = hashlib.sha256()
    for value in arrays:
        a = np.ascontiguousarray(value)
        h.update(str((a.dtype.str, a.shape)).encode()); h.update(a.tobytes())
    return h.hexdigest()


def evidence(record):
    if record.get('actually_viewed') is not True or not str(record.get('reviewer', '')).strip():
        raise ValueError('An actual viewer and reviewer are required')
    if not record.get('evidence'): raise ValueError('Image evidence is required')
    for row in record['evidence']:
        if sha(row['path']) != row['sha256']: raise ValueError('Viewed evidence changed')
    return record


class Packs:
    """A content-keyed store of numerical records ({name: array} under a key) kept in a few files, not a file or two a
    record. On the batch's filesystem a small file costs about 25 ms to write whatever its size; a solve wrote two per
    frame and pose it measured and one per pose it audited, thousands a solve: half its time.

    Records made here are held in memory and written together as one pack once `limit` of them wait, at flush() and
    when the store is dropped or the process ends: an .npz whose members are '<key>/<name>', named by the SHA-256 of
    its own bytes. It is written under a partial name and renamed, so a reader never sees half a pack, an interrupted
    write leaves nothing a reader takes, and a pack whose bytes no longer hash to its name is refused. A record is
    read from its pack when it is first asked for. Records not yet written are lost with a killed process: they are a
    cache, computed again. Within a process every user of a folder shares one store (Packs.of), so what one has
    measured and not yet written the next finds."""
    _stores = None

    @classmethod
    def of(cls, folder, **options):
        """The process's store of this folder."""
        import weakref
        if cls._stores is None: cls._stores = weakref.WeakValueDictionary()
        key = str(Path(folder).resolve())
        store = cls._stores.get(key)
        if store is None: store = cls._stores[key] = cls(folder, **options)
        return store

    def __init__(self, folder, limit=512, changed='Numerical cache changed'):
        import weakref
        self.folder = Path(folder); self.folder.mkdir(parents=True, exist_ok=True)
        self.limit, self.changed = limit, changed
        self.memory = {}                      # key -> record, every one read or made by this store
        self.index = {}                       # key -> (pack, names) of the records on disk
        self.opened = {}                      # pack -> its open file, verified
        self.pending = {}                     # key -> record, not yet in a pack
        for pack in sorted(self.folder.glob('*.npz')):
            if len(pack.stem) != 64: continue                 # a partial write
            names = {}
            with np.load(pack, allow_pickle=False) as z:
                for member in z.files:
                    key, name = member.split('/', 1); names.setdefault(key, []).append(name)
            for key, found in names.items(): self.index[key] = (pack, found)
        self._finalizer = weakref.finalize(self, Packs._write, self.folder, self.pending)

    def __contains__(self, key):
        return key in self.memory or key in self.index

    def get(self, key):
        """The record under key, or None."""
        if key in self.memory: return self.memory[key]
        if key not in self.index: return None
        pack, names = self.index[key]
        if pack not in self.opened:
            if sha(pack) != pack.stem: raise ValueError(self.changed)
            self.opened[pack] = np.load(pack, allow_pickle=False)
        z = self.opened[pack]
        row = self.memory[key] = {name: z[key+'/'+name] for name in names}
        return row

    def put(self, key, row):
        self.memory[key] = self.pending[key] = row
        if len(self.pending) >= self.limit: self.flush()

    def flush(self):
        Packs._write(self.folder, self.pending)

    @staticmethod
    def _write(folder, pending):
        if not pending: return
        import os, uuid
        partial = folder/f'writing-{os.getpid()}-{uuid.uuid4().hex}.partial.npz'
        np.savez_compressed(partial, **{key+'/'+name: value for key, row in pending.items() for name, value in row.items()})
        os.replace(partial, folder/(sha(partial)+'.npz'))
        pending.clear()


SOLVE = 'obj_retarget.object_refinement.session:solve'


def code_identity(*entries):
    """One digest of every source file the solve depends on, and the entries given ('package.module:function'): read
    from what the code references (code_closure), so a module the solve starts to use enters the key by itself. A list
    kept by hand left out the support rules, the observations and the symmetries; an edit of those returned the run of
    the old code as a cache hit."""
    from ..code_closure import identity
    return identity(SOLVE, *entries)


def source_identity(session, scale, size):
    """Cache identity of the numerical source rows (silhouette, depth) of one session's poses: its observations, mesh
    and scene, and the code that renders and measures them."""
    from ..code_closure import identity
    code = identity('obj_retarget.object_refinement.source:Source', 'obj_retarget.render:Renderer')
    return digest([session['frozen']['observations']['sha256'], session['frozen']['mesh']['sha256'], float(scale), list(size),
                   session['frozen'].get('scene', {}).get('sha256'), code])


def physics_identity(session, scale):
    """Cache identity of the full-geometry physical audit of one session's poses: its priors, mesh, scene and scale, and
    the code that measures them."""
    from ..code_closure import identity
    code = identity('obj_retarget.object_refinement.physics:Audit', 'obj_retarget.workflow.object_environment:EnvironmentPriors')
    frozen = session['frozen']
    return digest([frozen['environment_priors']['sha256'], frozen['mesh']['sha256'], frozen['scene']['sha256'], float(scale), code])


def verified_manifest(path):
    result = read(path)
    for name, checksum in result['artifacts'].items():
        if sha(Path(path).parent/name) != checksum: raise ValueError('Cached artifact changed: '+name)
    return result


def complete(folder, result, names):
    result = dict(result, artifacts={name: sha(Path(folder)/name) for name in names})
    write(Path(folder)/'result.json', result)
    return result
