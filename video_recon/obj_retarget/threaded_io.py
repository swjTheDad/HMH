"""Reading and writing many or large files with a few threads, the results exactly what one thread gives.

The batch folder is a network filesystem: a cold read of a file costs tens of milliseconds before its first byte, and
decoding a PNG or inflating an npz member runs on one core. Loops that read one file per frame waited on them one after
the other (a video's MoGe depth: 600 files, about three minutes). The functions these loops call (cv2.imread, zlib,
cv2.resize) let other threads run while they work, so a few threads read ahead.

ordered(): function(item) for every item, computed by a few threads ahead of their use and handed out in the items'
order: the loop that uses them is unchanged, and so are its results.

load(): np.load's arrays of an npz, each member inflated by a thread of its own.

savez_compressed(): np.savez_compressed, byte for byte, with the arrays deflated by a few threads at once. Writing a
video's observations (images, masks, depth maps) took np.savez_compressed one and a half minutes on one core: the
archive deflates its members one after the other. Here every member is deflated in a thread of its own exactly as the
archive deflates it: by numpy's own write_array, writing into the compressor zipfile makes (zlib's default level, raw
deflate), in the same pieces. zipfile then writes the archive as np.savez_compressed does, each member passed
through it once more for its CRC and sizes, its deflated bytes taken from the thread instead of being deflated again.
The file is the same, byte for byte (tests/test_threaded_io.py compares). A member as large as all the others together
still takes as long as before: one member's deflate stream cannot be cut without changing its bytes.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import itertools
import os
import zipfile
import zlib

import numpy as np
from numpy.lib import format as npy_format

WORKERS = 8


def ordered(function, items, workers=WORKERS, ahead=None):
    """function(item) of every item, in the items' order, computed by `workers` threads at most `ahead` items (twice
    the workers) before the one handed out. An exception is raised where the loop takes that item, as without threads
    (items after it may have been computed already)."""
    ahead = max(1, int(ahead or 2 * workers))
    items = iter(items)
    with ThreadPoolExecutor(max(1, int(workers))) as pool:
        pending = deque(pool.submit(function, x) for x in itertools.islice(items, ahead))
        try:
            while pending:
                result = pending.popleft().result()
                pending.extend(pool.submit(function, x) for x in itertools.islice(items, 1))
                yield result
        finally:
            for future in pending:
                future.cancel()


def load(path, keys=None, workers=WORKERS):
    """{key: array} of the members `keys` of an npz that it holds (all of them, in its order, where None), each exactly
    what np.load(path)[key] reads. np.load inflates one member after the other on one core (a video's observations:
    10-14 s, read by several steps of the asset and the seeds); here each member is read by a thread of its own, with a
    handle of its own, so the whole takes about as long as its largest member."""
    with np.load(path, allow_pickle=False) as z:
        names = [k for k in (z.files if keys is None else keys) if k in z.files]

    def member(key):
        with np.load(path, allow_pickle=False) as z:
            return z[key]
    return dict(zip(names, ordered(member, names, workers=workers)))


class _Deflating:
    """A file numpy's write_array writes into: each piece deflated as zipfile's writer deflates it."""

    def __init__(self):
        self.compressor = zlib.compressobj(zlib.Z_DEFAULT_COMPRESSION, zlib.DEFLATED, -15)
        self.parts = []

    def write(self, data):
        self.parts.append(self.compressor.compress(data))
        return len(data) if isinstance(data, (bytes, bytearray)) else memoryview(data).nbytes

    def result(self):
        self.parts.append(self.compressor.flush())
        return b''.join(self.parts)


class _Deflated:
    """zipfile's compressor of one member, its output made beforehand: handed out once, on the first call."""

    def __init__(self, data):
        self.data = data

    def compress(self, piece):
        data, self.data = self.data, b''
        return data

    def flush(self):
        data, self.data = self.data, b''
        return data


def deflated(array):
    """The member of `array` in a compressed npz: its .npy bytes deflated as np.savez_compressed deflates them."""
    sink = _Deflating()
    npy_format.write_array(sink, np.asanyarray(array), allow_pickle=True, pickle_kwargs=None)
    return sink.result()


def savez_compressed(file, workers=WORKERS, **arrays):
    """np.savez_compressed(file, **arrays): the same file, byte for byte (see the module docstring), the members
    deflated by `workers` threads at once."""
    if not hasattr(file, 'write'):
        file = os.fspath(file)
        if not file.endswith('.npz'):
            file = file + '.npz'
    arrays = {key: np.asanyarray(value) for key, value in arrays.items()}
    with ThreadPoolExecutor(max(1, int(workers))) as pool:
        members = {key: pool.submit(deflated, value) for key, value in arrays.items()}
        try:
            with zipfile.ZipFile(file, mode='w', compression=zipfile.ZIP_DEFLATED, allowZip64=True) as archive:
                for key, value in arrays.items():
                    with archive.open(key + '.npy', 'w', force_zip64=True) as member:
                        if hasattr(member, '_compressor'):      # else zipfile deflates it again: the same bytes
                            member._compressor = _Deflated(members[key].result())
                        npy_format.write_array(member, value, allow_pickle=True, pickle_kwargs=None)
                    members[key] = None                         # its deflated bytes are written: let them go
        finally:
            for future in members.values():
                if future is not None:
                    future.cancel()
