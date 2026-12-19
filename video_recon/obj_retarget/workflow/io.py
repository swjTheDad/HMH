"""Small records, atomic writes and stat-based reuse; no routine content hashes."""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import tempfile
import time


def read(path):
    return json.loads(Path(path).read_text())


def plain(value):
    """A numpy scalar as the plain number it holds: a record never fails on a number's type (a numpy count in a repair's
    report once failed its operation's record after an hour of fitting). Arrays and anything else still fail."""
    if getattr(value, "shape", None) == () and hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".writing-", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False, default=plain)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


@contextmanager
def locked(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def stamp(path):
    path = Path(path).resolve()
    info = path.stat()
    return dict(path=str(path), size=info.st_size, mtime_ns=info.st_mtime_ns,
                kind="directory" if path.is_dir() else "file")


def stamps(paths):
    return [stamp(path) for path in sorted(set(map(str, paths)))]


def unchanged(records):
    try:
        return all(stamp(row["path"]) == row for row in records)
    except OSError:
        return False


def event(path, kind, **fields):
    with locked(str(path) + ".lock"):
        with Path(path).open("a") as stream:
            stream.write(json.dumps(dict(time=time.time(), kind=kind, **fields),
                                    ensure_ascii=False, allow_nan=False) + "\n")


def under(path, root):
    path, root = Path(path).resolve(), Path(root).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Output must be inside {root}: {path}")
    return path


def process_identity(pid):
    try:
        fields = Path(f"/proc/{int(pid)}/stat").read_text().rsplit(")", 1)[1].split()
        return None if fields[0] == "Z" else fields[19]
    except (OSError, ValueError, IndexError, TypeError):
        return None


def alive(row):
    return bool(row.get("pid") and row.get("identity") and
                process_identity(row["pid"]) == row["identity"])
