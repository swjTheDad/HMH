"""A hand is solved once per problem.

The solver reads a line's span, contact, motion and facing. Answering a flag by confirming it, or rewording a line's
why, changes the record and not the problem; and a round that edits one hand's lines leaves the other hand's problem
as it was. Solving such a hand again took minutes and gave, at best, the same hand: the earlier solution is taken
instead (its track, candidates and record copied, the lines' new words written into it).

What makes two problems the same (key): the bench (its record and the files it names: the object's motion, the
person-alone pass and its readings), the hand, the window of frames, the compiled segments without their words, the
options, the start and its mode, and the code of the hand fit. Solutions are indexed in BENCH/solved/ with their
files' digests; one whose files changed or are gone is not used. Option `reuse: false` solves regardless.
"""
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

WORDS = ('note', 'source', 'line')          # of a compiled segment: what the agent wrote, not what the solver reads
CODE = Path(__file__).resolve().parents[1]  # obj_retarget/humanfit: the hand fit and what it stands on


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def stamp(path):
    s = Path(path).stat()
    return [str(Path(path).resolve()), s.st_size, s.st_mtime_ns]


def named_files(value):
    """Every existing file a JSON value names, sorted."""
    found = set()
    def visit(v):
        if isinstance(v, dict):
            for x in v.values():
                visit(x)
        elif isinstance(v, (list, tuple)):
            for x in v:
                visit(x)
        elif isinstance(v, str) and v.startswith('/') and Path(v).is_file():
            found.add(v)
    visit(value)
    return sorted(found)


def image_files(bench_dir, sources):
    """Image evidence used in addition to the motion files named in keys.json."""
    files = []
    if sources.get('body_only'):
        body_dir = Path(sources['body_only']).parent
        files.extend([body_dir / 'keypoints.npz', body_dir / 'dense/prediction/anyhand_result.json'])
    handoff = Path(sources['session']) / 'input.json' if sources.get('session') else None
    if not handoff or not handoff.is_file():
        handoff = Path(bench_dir) / 'handoff.json'
    if handoff.is_file():
        observation = json.loads(handoff.read_text()).get('observations', {}).get('path')
        if observation:
            files.append(Path(observation))
    return [p for p in files if p.is_file()]


def problem_files(bench_dir, sources, readings=None, starts=()):
    """The indirect inputs read by Bench and scene_for, as well as keys.json."""
    files = [*named_files(sources), *image_files(bench_dir, sources)]
    motion = sources.get('object')
    if motion:
        session = next((p / 'session.json' for p in Path(motion).resolve().parents
                        if (p / 'session.json').is_file()), None)
        if session:
            files += [session, *named_files(json.loads(session.read_text()).get('frozen', {}).get('mesh'))]
    if sources.get('session'):
        from ...workflow.io import read
        root = Path(sources['session'])
        if (root / 'input.json').is_file():
            data = read(root / 'input.json')
            files += [root / 'input.json', *named_files(data.get('human'))]
            configs = data.get('human', {}).get('config')
            if configs:
                human = read(configs)
                files += named_files({k: human.get(k) for k in ('smplx_model', 'fit_smplx_model')})
            stages = read(root / 'session.json').get('stages', {})
            for name in ('semantics', 'baseline', 'active', 'references', 'anyhand'):
                stage = stages.get(name)
                if stage and stage.get('status') == 'complete':
                    files += [Path(stage['record']), *(Path(p) for p in named_files(read(stage['record']).get('result', {}))
                                                   if p.endswith(('.npz', '.json')))]
    if readings and Path(readings).is_file():
        files.append(readings)
        from ...workflow.hamer_worker import PACK
        for item in json.loads(Path(readings).read_text()).get('items', []):
            prediction = Path(item['prediction'])
            files.extend((prediction, prediction.parent / PACK))
    for start in starts:
        files += [start, Path(start).with_suffix('.json')]
    return sorted({Path(p).resolve() for p in files if Path(p).is_file()})


def code():
    """One digest of the hand fit's source."""
    h = hashlib.sha256()
    for path in sorted([*CODE.rglob('*.py'), *CODE.rglob('*.cpp'), CODE.parent / 'geometry.py']):
        h.update(str(path.relative_to(CODE.parent)).encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def context(bench_dir, sources, readings, object_masks, code_id=None, device=None):
    """Common numerical inputs for a bench evaluated against multiple plans."""
    keys = json.loads((Path(bench_dir) / 'keys.json').read_text())
    keys.get('sources', {}).pop('object', None)
    path = Path(sources['object']).resolve() if sources.get('object') else None
    return dict(bench=hashlib.sha256(json.dumps(keys,sort_keys=True).encode()).hexdigest(),
                sources=[stamp(p) for p in problem_files(bench_dir, sources, readings) if p != path],
                object_motion=sha(path) if path else None, object_path=str(path) if path else None,
                object_masks=bool(object_masks), code=code_id or code(), device=None if device is None else str(device))


def object_window(path, window, segments):
    """Geometry read by this hand, including any reference pixels outside the solve window."""
    from ..pixel_regions import alternatives, parsed

    frames = set(range(int(window[0]), int(window[1]) + 1))
    for segment in segments:
        for contact in segment.get('contacts', []):
            frames.update(pin[0] for clause in alternatives(contact['region']) for atom in clause if (pin := parsed(atom)))
    frames = sorted(frames)
    h = hashlib.sha256()
    with np.load(path, allow_pickle=False) as motion:
        for key in ('frame_ids', 'poses_camera', 'intrinsics', 'camera_to_world', 'scale', 'fps'):
            if key not in motion:
                return sha(path)                  # keep older noncanonical inputs conservatively bound to all bytes
            a = motion[key] if key in ('scale', 'fps') else motion[key][frames]
            h.update(str((key, a.dtype.str, a.shape)).encode())
            h.update(a.tobytes())
    return h.hexdigest()


def filter_options(options, side):
    """Strip options specific to the other hand so editing one hand's grip_choices never invalidates the other's cache."""
    if not isinstance(options, dict):
        return options
    out = dict(options)
    gc = out.get('grip_choices')
    if isinstance(gc, dict) and gc:
        other = 'left' if side == 'right' else 'right'
        out['grip_choices'] = {
            k: v for k, v in gc.items()
            if not (k == other or str(k).startswith(f'{other}:') or str(k).startswith(f'{other}_') or str(k).startswith(f'{other}/'))
        }
    return out


def key(bench_dir, sources, side, window, segments, options, start=None, mode='full', readings=None, object_masks=False,
        code_id=None, inputs=None):
    """The identity of one hand's problem (see the module docstring)."""
    asked = [{k: v for k, v in sorted(seg.items()) if k not in WORDS} for seg in segments]
    shared = context(bench_dir, sources, readings, object_masks, code_id) if inputs is None else inputs
    meta = Path(start).with_suffix('.json') if start else None
    value = dict(shared, side=side, window=[int(window[0]), int(window[1])], segments=asked,
                 options=filter_options(options, side),
                 start=sha(start) if start else None, start_metadata=sha(meta) if meta and meta.is_file() else None,
                 mode=mode)
    if path := value.pop('object_path', None):
        value['object_motion'] = object_window(path, window, segments)
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=float).encode()).hexdigest()[:32]


def files_of(out_dir, side):
    out_dir = Path(out_dir)
    return [p for p in (out_dir / f'{side}.npz', out_dir / f'{side}.json') if p.is_file()] + \
        sorted(out_dir.glob(f'candidates/{side}@*.npz')) + sorted(out_dir.glob(f'candidates/{side}@seeds-*.jpg')) + sorted(out_dir.glob(f'stages/{side}@*.npz'))


def index_folder(bench_dir):
    bench = Path(bench_dir)
    session = json.loads((bench / 'keys.json').read_text()).get('sources', {}).get('session')
    return Path(session) / 'handseq_cache' if session and (Path(session) / 'input.json').is_file() else bench / 'solved'


def publish(bench_dir, name, out_dir, side, entry):
    """Index a solved hand: where it is, its files as they are now, and its report entry."""
    out_dir = Path(out_dir).resolve()
    folder = index_folder(bench_dir)
    from ...workflow.io import write
    write(folder / f'{name}.json', dict(side=side, out=str(out_dir), entry=entry,
                                        files=[[str(p), sha(p)] for p in files_of(out_dir, side)]))


def take(bench_dir, name, out_dir, side, lines):
    """The report entry of an earlier solution of this problem, its files copied into OUT_DIR with the lines' present
    words; None when there is none (or its files are not what was indexed)."""
    index = index_folder(bench_dir) / f'{name}.json'
    if not index.is_file():
        return None
    saved = json.loads(index.read_text())
    source, out_dir = Path(saved['out']), Path(out_dir).resolve()
    try:
        intact = saved['files'] and all(sha(p) == digest for p, digest in saved['files'])     # by content: tracks are small
    except OSError:
        intact = False
    if not intact or saved.get('side') != side:
        return None
    if source != out_dir:
        for p, _ in saved['files']:
            target = out_dir / Path(p).relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, target)
    meta_path = out_dir / f'{side}.json'
    meta = json.loads(meta_path.read_text())
    spec = json.loads(meta.get('spec') or '[]')
    if len(spec) == len(lines):                             # the same segments in the same order: only their words differ
        for row, line in zip(spec, lines):
            row.update(line=line['contact'], note=line.get('why', ''))
        meta['spec'] = json.dumps(spec)
        from ...workflow.io import write
        if json.loads(meta_path.read_text()) != meta:
            write(meta_path, meta)
    return dict(saved['entry'], track=str(out_dir / f'{side}.npz'), seconds=0., reused_from=str(source))
