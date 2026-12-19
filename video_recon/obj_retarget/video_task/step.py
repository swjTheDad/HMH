"""One transaction to compute, bind, record and return the next visual decision.

Defaults produce candidates only. No source interpretation or visual acceptance is
invented here. Existing native commands remain available in the same transaction.
"""
import contextlib
import copy
import importlib
import io
import json
from pathlib import Path
import sys
import time
import uuid

from ..workflow.io import read, write, locked, under
from . import session
from .contract import bound

NATIVE = {'object_refinement', 'humanfit.handseq', 'humanfit', 'contact_audit', 'active_vision'}


def bind_review(value):
    """Accept actual viewed paths in place of hand-written hashes; preserve explicit hashes. A review that names a
    look ("look": its folder) gets the images the look bound and its viewer (look.packet.expand)."""
    from ..look.packet import expand
    return bind_paths(expand(value))


def bind_paths(value):
    if isinstance(value, list):
        return [bind_paths(v) for v in value]
    if not isinstance(value, dict):
        return value
    out = {k: bind_paths(v) for k, v in value.items()}
    if out.get('actually_viewed') is True:
        out['images'] = [bound(p) if isinstance(p, str) else p for p in out.get('images', [])]
    return out


def materialize(root, request, folder):
    """Inline JSON artifacts are immutable files, referenced with $file or $bound."""
    artifacts = {}
    for name, value in request.get('artifacts', {}).items():
        from ..workflow.schema import identifier
        identifier(name)
        path = under(folder / (name + '.json'), root)
        write(path, bind_review(value))
        artifacts[name] = str(path)
    def replace(value):
        if isinstance(value, list):
            return [replace(v) for v in value]
        if isinstance(value, dict):
            if set(value) == {'$file'}:
                return artifacts[value['$file']]
            if set(value) == {'$bound'}:
                return bound(artifacts[value['$bound']])
            return {k: replace(v) for k, v in value.items()}
        return value
    return bind_review(replace(copy.deepcopy(request)))


def named(root, request):
    """The request with its options and, where it names none, the id its content gives it (the operation, its options
    and what it reads)."""
    from .operations import operation_inputs
    value = dict(request)
    value.setdefault('options', {})
    if 'id' not in value:
        inputs = operation_inputs(root, value)
        # Hash explicit file contents as well as native dependency revisions.
        inputs['contents'] = [bound(r['path']) for r in inputs['files']]
        value['id'] = 'step_' + value['op'] + '_' + session.digest([value, inputs])[:16]
    return value


def compute(root, request):
    from .operations import computing, execute
    if 'id' in request:
        return execute(root, named(root, request))
    value = named(root, request)
    name = value['id']
    with computing(root, name):                  # another process computing this very request: wait, then take its result
        output = Path(root) / 'operations' / name
        # Failed attempts are kept; a later call retries under a new name.
        attempt = 1
        while output.exists() and not (output / 'result.json').is_file():
            attempt += 1
            value['id'] = name + '_' + str(attempt)
            output = Path(root) / 'operations' / value['id']
        return execute(root, value)


def beside(root, request):
    """The operation started in a process of its own, for a caller that computes something else meanwhile and then
    asks for the same request (compute gives it the same id, waits for this process and takes its result). Returns
    the process, or None where the result is already there. Only for operations that do not need the card the caller
    computes on (operations.CARD_FREE)."""
    import subprocess
    from ..workflow.processes import module_command
    value = named(root, request)
    folder = Path(root) / 'operations' / value['id']
    if folder.exists():                          # done, or left by a failed attempt: compute deals with either
        return None
    payload = Path(root) / 'requests' / ('beside_' + value['id'] + '.json')
    write(payload, value)
    return subprocess.Popen(module_command('obj_retarget.video_task', 'run', root, payload), stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def native(request):
    module = request['module']
    if module not in NATIVE:
        raise ValueError('Unsupported native module: ' + module)
    args = request.get('args', [])
    if not all(isinstance(a, str) for a in args):
        raise ValueError('Native args must be strings')
    stdout = io.StringIO()
    argv = sys.argv
    try:
        sys.argv = ['obj_retarget.' + module, *args]
        with contextlib.redirect_stdout(stdout):
            try:
                importlib.import_module('obj_retarget.' + module + '.__main__').main()
            except SystemExit as exc:
                if exc.code:
                    raise ValueError(f'Native command exited with status {exc.code}') from exc
    finally:
        sys.argv = argv
    text = stdout.getvalue().strip()
    print(text)
    try:
        return json.loads(text)
    except ValueError:
        # Some native inspection commands return newline-separated board paths.
        return dict(output=text[-6000:], boards=[line for line in text.splitlines()
                                               if line.startswith('/') and len(line)<4096 and Path(line).is_file()])


def act(root, action):
    from . import hands
    if 'op' in action:
        return dict(command='run', op=action['op'], result=compute(root, action))
    if 'record' in action:
        value = action['record']
        return dict(command='record', stage=value['stage'], result=session.record(root, value))
    if 'hands' in action:
        return dict(command='hands', result=hands.execute(root, action['hands']))
    if 'native' in action:
        from .resources import card
        with card():                             # a native command computes in this process: on the card, for its time
            value = native(action['native'])
        if isinstance(value, dict) and value.get('record_request'):
            record = value['record_request']
            session.record(root, read(record) if isinstance(record, str) else record)
        return dict(command='native', result=value)
    if 'decide' in action:
        from .decision import decide
        return dict(command='decide', result=session.record(root, decide(root, action['decide'])))
    if 'carry' in action:
        return dict(command='carry', result=session.carry(root, action['carry']))
    if 'finalize' in action:
        from .delivery import finalize
        return dict(command='finalize', result=finalize(root, action['finalize']))
    raise ValueError('Supply op, record, hands, native, decide, carry or finalize')


def settled_hands(root, state, complete):
    """The hand evidence the person-alone fit reads (the accepted AnyHand readings, its keys) is in: the readings are
    registered, or the active stage is registered with no anchor to read. Fitted before that, the person alone was
    fitted again as soon as a reading was accepted, half an hour each time."""
    if 'anyhand' in complete:
        return True
    if 'active' not in complete:
        return False
    from .hands import active_session, reference_queue
    active = active_session(root)
    return active is not None and reference_queue(active)['anchors'] == 0


def defaults(root, settings, slow=True):
    """Advance deterministic candidates whose prerequisites exist, without approving any. The ones that take seconds
    first (what the agent looks at next: the baseline, the hands' overview, the object session), then the ones that
    take minutes, in the order nothing waits for what it does not read: the plain object solve, the person alone once
    its hand evidence is in (settled_hands), the solve with held points, the whole-body fit, the render.
    slow=False (a request's "advance": "quick") stops before the minutes: the agent gets the quick material at once
    and starts the rest as a background step."""
    made = []
    def run(op, options=None):
        value = compute(root, dict(op=op, options=options or {}))
        made.append(dict(command='run', op=op, result=value))
        return value
    state = session.load(root)
    complete = {s for s, r in state['stages'].items() if r['status'] == 'complete'}
    if 'delivery' in complete:
        return made
    if 'semantics' not in complete:
        run('source_package')
        return made
    if 'baseline' not in complete:
        run('baseline')
    from .hands import active_session, sync, reference_queue
    active = active_session(root)
    if active is None and 'active' not in state['stages']:
        run('active_init')
    elif active is not None:
        sync(root, active)
        state=session.load(root)
        complete={s for s,r in state['stages'].items() if r['status']=='complete'}
        if 'active' in complete:
            queue = reference_queue(active)
            if queue['accepted'] == queue['anchors'] and 'references' not in complete:
                run('references_export')
                complete.add('references')
    if 'references' in complete and 'anyhand' not in complete:
        run('anyhand')
    pointer = Path(root) / 'object_session.json'
    context = read(pointer) if pointer.exists() else None
    if context is None and 'object' not in state['stages']:
        options = {}
        if settings.get('asset'):
            static = run('static_poses', {'asset': settings['asset']})
            if static.get('static_poses'):
                options['static_poses'] = static['static_poses']
        run('object_init', options)
        context = read(pointer)
    if not slow:
        return made
    with locked(Path(root) / '.advance.lock'):   # one chain of minutes-long candidates at a time
        return made + slow_defaults(root, settings)


def slow_defaults(root, settings):
    """The candidates that take minutes (defaults): the plain object solve and the person alone side by side (a solve is
    CPU work in a process of its own, beside; the person alone computes on the card; neither reads the other), then
    the solve with held points and their comparison, the hand sequence's entry, the whole-body fit, the render."""
    made = []
    def run(op, options=None):
        value = compute(root, dict(op=op, options=options or {}))
        made.append(dict(command='run', op=op, result=value))
        return value
    state = session.load(root)
    complete = {s for s, r in state['stages'].items() if r['status'] == 'complete'}
    pointer = Path(root) / 'object_session.json'
    context = read(pointer) if pointer.exists() else None
    solving = ('object' not in state['stages'] and context and
               context['semantics'] == state['stages']['semantics']['id'])
    fitting = 'baseline' in complete and settled_hands(root, state, complete)
    plain_options = dict(session=context['session'], held_points=None) if solving else None
    if solving:
        from ..adapters.cotracker import settings as tracker_paths
        from ..object_refinement.point_tracks import selection
        tracking = settings.get('point_tracking', 'auto')
        if tracking != 'auto' and type(tracking) not in (dict, bool):
            raise ValueError('point_tracking must be auto, boolean, or tracker options')
        if not selection(context['session']).exists() and tracking is not False:
            options = tracking if isinstance(tracking, dict) else {}
            repo, checkpoint = tracker_paths(options.get('model'))
            if tracking != 'auto' or ((repo/'cotracker/predictor.py').is_file() and checkpoint.is_file()):
                run('object_point_track', dict(options, session=context['session']))
    apart = beside(root, dict(op='object_solve', options=plain_options)) if solving and fitting else None
    try:
        body = None
        if fitting:
            body = compute(root, dict(op='humanfit_body', options=settings.get('body', {'dense': {'model': 'hamer'}})))
    finally:
        if apart is not None:
            apart.wait()
    plain = run('object_solve', plain_options) if solving else None
    if body is not None:
        made.append(dict(command='run', op='humanfit_body', result=body))
    if solving:
        object_session = context['session']
        semantics = session.result(root, 'semantics')
        holds = any(r['state'] == 'hold' for rows in semantics['hands'].values() for r in rows)
        chosen = plain
        if body and holds:
            chosen = run('object_solve', dict(session=object_session, held_points=body['held_points']))
        h = read(Path(root) / 'input.json')
        frames = {0, h['frames']['frame_count'] // 2, h['frames']['frame_count'] - 1}
        for rows in semantics['hands'].values():
            for r in rows:
                frames.update([r['start'], r['end']])
        run('object_compare', dict(session=object_session, run=chosen['run'], against=plain['run'], frames=sorted(frames)))
    state = session.load(root)
    complete = {s for s, r in state['stages'].items() if r['status'] == 'complete'}
    if {'object', 'baseline'} <= complete and body:
        run('handseq')
    candidate = None
    if {'object', 'baseline', 'anyhand'} <= complete and settings.get('hand_tracks'):
        fit_options=dict(settings.get('fit', {}), hand_tracks=settings['hand_tracks'])
        if settings.get('fast_dynamics_mode'):
            fit_options['fast_dynamics_mode']=True
        candidate=run('humanfit', fit_options)
    accepted = session.result(root,'humanfit') if 'humanfit' in complete else None
    if accepted and 'render' not in complete and (candidate is None or candidate['run']==accepted['run']):
        render_options=dict(settings.get('render',{}))
        render_options.setdefault('layout','comparison')
        if settings.get('fast_dynamics_mode'):
            render_options['fast_dynamics_mode']=True
        run('render',render_options)
    return made


def step(root, request):
    """One request: its records, its actions in order, then the default candidates. The step's lock holds only while its
    own records are written; what it computes locks what it uses (an operation its id, its session group and the card;
    the minutes-long default chain .advance.lock). So a step that registers something, or prepares the candidates that
    take seconds, does not wait for another step's solves and fits."""
    root = Path(root).resolve()
    if not (root / 'session.json').exists():
        session.init(request['handoff'], root)
    started = time.monotonic()
    with locked(root / '.step.lock'):
        folder = root / 'steps' / uuid.uuid4().hex
        folder.mkdir(parents=True)
        request = materialize(root, request, folder / 'artifacts')
        write(folder / 'request.json', request)
        config_path = root / 'step_settings.json'
        settings = read(config_path) if config_path.exists() else {}
        settings.update(request.get('settings', {}))
        if request.get('asset'):
            settings['asset'] = request['asset']
        write(config_path, settings)
    completed = []
    actions = request.get('actions')
    if actions is None:
        keys = {'op', 'record', 'hands', 'native', 'decide', 'carry', 'finalize'} & request.keys()
        actions = [{k: v for k, v in request.items() if k not in ('artifacts', 'advance', 'settings', 'asset')}] if keys else []
    for action in actions:
        completed.append(act(root, action))
    advance = request.get('advance', True)
    if advance not in (True, False, 'quick'):
        raise ValueError('advance: true, false or "quick" (the candidates that take seconds, not the minutes-long fits)')
    if advance:
        completed.extend(defaults(root, settings, slow=advance != 'quick'))
    from .decision import brief, make
    value = brief(make(root, completed, folder))       # the packet is on disk; the receipt says where and what next
    value['seconds'] = round(time.monotonic() - started, 3)
    write(folder / 'receipt.json', value)
    return value
