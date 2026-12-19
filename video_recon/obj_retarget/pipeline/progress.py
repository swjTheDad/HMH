"""Telling a new request from the same one again: what the orchestrator's limits rest on.

A count cannot tell a review that keeps finding real, different faults (each send-back fixes one) from one that keeps
asking for the same thing. So a send-back is identified by what it asks (the stage, the videos, the content of its
edits or its reason) and by the version of what it asks it of, and it is refused only when it shows no progress:

  repeat      the same request was already carried out on the same version (a computation gives the same result
              again; a model was already told this on what it has now)
  persisting  the same request came in each of the last two rounds: two redos did not answer it
  unchanged   the last two redos left what the stage delivers exactly as it was (its product digest): whatever was
              asked changed nothing
  limit       a wide bound on how often one stage sends one earlier stage (one video's) back at all

The same holds for a model task told what its output lacks: only rounds that leave the same gaps count against it.
"""
import hashlib
import json
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def content(value):
    """A JSON value with every existing file it names replaced by that file's SHA-256: two requests that name
    different copies of the same file are the same request, and the same path with other content is another."""
    if isinstance(value, dict):
        return {k: content(v) for k, v in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [content(v) for v in value]
    if isinstance(value, str) and value.startswith('/') and len(value) < 4096:
        path = Path(value)
        try:
            if path.is_file():
                return 'sha256:' + sha256(path)
        except OSError:
            pass
    return value


def digest(value):
    return hashlib.sha256(json.dumps(content(value), sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()[:16]


def request(reopen):
    """What a reopen asks, apart from where and when it was written: its target, and its edits by content (a
    computation is told what to do differently), else its reason (a model stage is told why)."""
    target = reopen.get('target') or {}
    edits = reopen.get('edits')
    return digest(dict(stage=target.get('stage'), edits=edits, why=None if edits else str(reopen.get('why', '')).strip()))


def stalled(rows, new, limit, product=False):
    """Why the send-back `new` shows no progress after the earlier ones `rows` of the same stage pair and scope (each
    {request, base}: what was asked and the version it was asked of), or None when it may run. product: base is a
    digest of what the target delivers (so two equal bases mean a redo changed nothing), not just which attempt."""
    if any(r['request'] == new['request'] and r['base'] == new['base'] for r in rows):
        return 'the same request was already carried out on this version'
    if len(rows) >= 2 and rows[-1]['request'] == rows[-2]['request'] == new['request']:
        return 'the same request came in the last two rounds and is asked again: two redos did not answer it'
    if product and len(rows) >= 2 and rows[-1]['base'] == rows[-2]['base'] == new['base']:
        return 'the last two redos left what the stage delivers unchanged'
    if len(rows) >= limit:
        return f'sent back {len(rows)} times already'
    return None
