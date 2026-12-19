"""A model at work on one task: a Codex (`codex exec`) or Claude Code (`claude -p`) session with its tier's model and
effort, watched through its process and its event log, and resumed in the same session after an interface error (the
session keeps its context). Both look the same to the orchestrator: a run record (pid, events, thread: the session),
poll (running, completed, failed), last_message.md beside the events and what the process spent (usage). Switching
backends: docs/BATCH.md."""
import json
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path

from .spec import TIERS

RETRY_MINUTES = (5, 15, 30)  # waits before resuming after the 1st, 2nd and 3rd failure; then the task fails
STOP_AFTER = (60, 120)       # seconds a stop is asked gently before SIGTERM, and before SIGKILL
BACKENDS = ('codex', 'claude', 'agy')
# A Claude task is a session of its own: not part of a Claude Code session that started the loop (whose markers the
# loop's environment carries), and without the auto-memory that every batch on one checkout would share
CLAUDE_INHERITED = ('CLAUDECODE', 'CLAUDE_CODE_ENTRYPOINT', 'CLAUDE_CODE_SESSION_ID', 'CLAUDE_CODE_CHILD_SESSION',
                    'CLAUDE_CODE_SESSION_ATTENDED', 'CLAUDE_CODE_MESSAGING_SOCKET', 'CLAUDE_CODE_MESSAGING_TOKEN',
                    'CLAUDE_PID', 'CLAUDE_JOB_DIR', 'CLAUDE_EFFORT')
AGY_INHERITED = ('ANTIGRAVITY_CONVERSATION_ID', 'ANTIGRAVITY_TRAJECTORY_ID')
# Background tasks a turn leaves running (an independent check's subagent, a wait on a job): print mode stops them 10
# minutes after the turn's last result, which killed independent contact checks half way and cost a resumed round. Here
# it waits up to 2 hours (a finished subagent's report continues the same process); a hung background command still ends.
BACKGROUND_WAIT_MS = 2 * 3600 * 1000
CLAUDE_ENV = dict(CLAUDE_CODE_DISABLE_AUTO_MEMORY='1', CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS=str(BACKGROUND_WAIT_MS))
# Apply on every fresh/resumed worker, even if the supervising user's defaults later enable personal memories.
# This disables automatic recall/storage/import; task input boundaries are also stated in the prompt.
CODEX_MEMORY_CONFIG = ('features.memories=false', 'memories.use_memories=false', 'memories.generate_memories=false',
                       'features.external_agent_memory_import=false', 'web_search="disabled"')


def agy_bin():
    return os.environ.get('AGY_BIN') or shutil.which('agy') or str(Path.home() / '.local/bin/agy')


def model(tier, tiers=None, stage=None, stages=None):
    """The backend, model and effort of a task of `tier`: spec.TIERS, overridden per batch by pipeline.json's "tiers"
    ({"T2": {"backend": "claude", "model": "claude-opus-5-5", "effort": "max"}}), then by its "stage_agents" for the
    task's stage ({"mesh": {"backend": "codex", ...}}): stage > tier > default. A model belongs to one backend: an
    override that changes the backend names its model and effort too."""
    t = dict(TIERS[tier])
    default_backend = t.get('backend', 'codex')
    for name, layer in ((f'tier {tier}', (tiers or {}).get(tier)), (f'stage {stage}', (stages or {}).get(stage) if stage else None)):
        layer = layer or {}
        if layer.get('backend', t.get('backend', default_backend)) != t.get('backend', default_backend) and not {'model', 'effort'} <= set(layer):
            raise ValueError(f'{name} changes the backend to {layer["backend"]}: name its model and effort too')
        t.update(layer)
    t.setdefault('backend', default_backend)
    if t['backend'] not in BACKENDS or not t.get('model') or not t.get('effort'):
        raise ValueError(f'tier {tier}' + (f' (stage {stage})' if stage else '') + f' needs a backend in {BACKENDS}, a model and an effort')
    return t


def command(tier, cwd, last, message, thread=None, tiers=None, config=None, add_dirs=()):
    """The task's command line; config: model()'s answer (else the tier's). Claude Code and agy run in cwd and write
    `last` from their result event in poll()."""
    t = config or model(tier, tiers)
    if t['backend'] == 'agy':
        dirs = []
        for d in (cwd, *add_dirs):
            if d:
                p = str(Path(d).resolve())
                if p not in dirs:
                    dirs.append(p)
        head = [agy_bin(), '-p', message, '--model', t['model'], '--effort', t['effort'], '--output-format', 'stream-json',
                '--dangerously-skip-permissions', '--disable-slash-commands']
        for d in dirs:
            head += ['--add-dir', d]
        return head + (['--conversation', thread] if thread else ['--new-project'])
    if t['backend'] == 'claude':
        head = ['claude', '-p', message, '--model', t['model'], '--effort', t['effort'], '--output-format', 'stream-json',
                '--verbose', '--permission-mode', 'auto']
        return head + (['--resume', thread] if thread else [])
    head = ['codex', 'exec', '-m', t['model'], '-c', f"model_reasoning_effort={t['effort']}",
            '--dangerously-bypass-approvals-and-sandbox', '--skip-git-repo-check',
            '-C', str(cwd), '--json', '-o', str(last)]
    for setting in CODEX_MEMORY_CONFIG:
        head += ['-c', setting]
    return head + (['resume', thread, message] if thread else [message])


def launch(tier, folder, message, cwd, thread=None, tiers=None, config=None, env=None, add_dirs=()):
    """Start a task (or, with thread, continue its session); config: model()'s answer (else the tier's); env: variables
    added to its environment (the command line is the same). Logs: folder/agent/events_<n>.jsonl, stderr_<n>.txt and
    last_message.md. Returns (run record, process)."""
    agent = Path(folder) / 'agent'
    agent.mkdir(parents=True, exist_ok=True)
    n = len(list(agent.glob('events_*.jsonl'))) + 1
    events = agent / f'events_{n}.jsonl'
    t = config or model(tier, tiers)
    run = dict(tier=tier, backend=t['backend'], model=t['model'], effort=t['effort'], events=str(events), started=time.time(),
               thread=thread, round=n)
    window = (env or {}).get('CLAUDE_CODE_AUTO_COMPACT_WINDOW')       # the size its client compacts the session at (legs.compact_at)
    if window and t['backend'] == 'claude':
        run['compact_at'] = int(window)
    # the intent before the process, and the process's pid before it does anything (a shell writes it, then becomes the
    # task): a loop that stops in between finds the task it started (started_run), never starts a second
    (agent / f'launch_{n}.json').write_text(json.dumps(dict(run, told=message[:400]), ensure_ascii=False))   # told: how its turn began
    dirs = list(add_dirs) + [str(Path(folder).resolve())]
    wrapped = ['bash', '-c', 'echo $$ > "$0"; exec "$@"', str(agent / f'pid_{n}')] + command(
        tier, cwd, agent / 'last_message.md', message, thread, config=t, add_dirs=dirs)
    extra, base_env = env or {}, None
    if t['backend'] == 'claude':
        base_env = dict({k: v for k, v in os.environ.items() if k not in CLAUDE_INHERITED + AGY_INHERITED}, **CLAUDE_ENV)
    elif t['backend'] in ('agy', 'codex'):
        base_env = {k: v for k, v in os.environ.items() if k not in AGY_INHERITED + CLAUDE_INHERITED}
        for bindir in ('/usr/local/bin', str(Path.home() / '.local/bin')):
            if bindir not in base_env.get('PATH', '').split(os.pathsep):
                base_env['PATH'] = f"{bindir}:{base_env.get('PATH', '')}"
    if extra:
        base_env = dict(os.environ if base_env is None else base_env, **extra)
    if base_env is not None:
        for name in AGY_INHERITED:
            base_env.pop(name, None)
    if t['backend'] == 'claude':
        base_env['CLAUDE_CODE_DISABLE_AUTO_MEMORY'] = '1'  # per-task settings cannot re-enable shared personal memory
    with open(events, 'w') as out, open(agent / f'stderr_{n}.txt', 'w') as err:
        proc = subprocess.Popen(wrapped, stdin=subprocess.DEVNULL, stdout=out, stderr=err, start_new_session=True,
                                cwd=str(cwd), env=base_env)
    return dict(run, pid=proc.pid), proc


def started_run(folder, settle=30.):
    """The task the last launch in folder/agent started: its run record, 'starting' while its intent is under `settle`
    seconds old and its pid not written yet, or None (nothing started: its launch failed, or no launch)."""
    agent = Path(folder) / 'agent'
    intents = sorted(agent.glob('launch_*.json'), key=lambda p: int(p.stem.split('_')[1]))
    if not intents:
        return None
    run = json.loads(intents[-1].read_text())
    pid = agent / f"pid_{run['round']}"
    if pid.is_file() and pid.read_text().strip().isdigit():
        return dict(run, pid=int(pid.read_text()))
    return 'starting' if time.time() - run['started'] < settle else None


def claude_results(events):
    """(session id, result events) of a Claude Code stream-json log. Only result lines are parsed whole: a long
    session's log runs to tens of MB."""
    session, results = None, []
    path = Path(events)
    if not path.is_file():
        return None, []
    with open(path, errors='replace') as lines:
        for line in lines:
            if session is None and '"session_id"' in line or '"result"' in line:
                try:
                    e = json.loads(line)
                except json.JSONDecodeError:
                    continue
                session = session or e.get('session_id')
                if e.get('type') == 'result':
                    results.append(e)
    return session, results


def claude_reset(events):
    """When a usage limit that refused a Claude process lifts (its last rate_limit_event, rejected: resetsAt), or None."""
    reset, path = None, Path(events)
    if not path.is_file():
        return None
    with open(path, errors='replace') as lines:
        for line in lines:
            if '"rate_limit_event"' in line:
                try:
                    info = json.loads(line).get('rate_limit_info') or {}
                except json.JSONDecodeError:
                    continue
                reset = info.get('resetsAt') if info.get('status') == 'rejected' else None
    return reset


def claude_state(results):
    """('completed' | 'failed' | None, error) from a Claude process's last result: is_error marks a failed turn (an
    interface error or a usage limit, whatever its subtype says); its result text is the message."""
    if not results:
        return None, None
    last = results[-1]
    if last.get('is_error'):
        return 'failed', str(last.get('result') or last.get('subtype') or 'error')[:500]
    return 'completed', None


def _agy_scan(events):
    """(conversation id, result events, last step_update) of an Antigravity (`agy --output-format stream-json`) log."""
    session, results, last_step = None, [], None
    path = Path(events)
    if not path.is_file():
        return None, [], None
    with open(path, errors='replace') as lines:
        for line in lines:
            if ((session is None and '"conversation_id"' in line)
                    or '"step_update"' in line
                    or '"event":"result"' in line or '"event": "result"' in line):
                try:
                    e = json.loads(line)
                except json.JSONDecodeError:
                    continue
                session = session or e.get('conversation_id') or (e.get('result') or {}).get('conversation_id') or (e.get('step_update') or {}).get('conversation_id')
                if e.get('event') == 'step_update' and isinstance(e.get('step_update'), dict):
                    last_step = e['step_update']
                elif e.get('event') == 'result' and isinstance(e.get('result'), dict):
                    results.append(dict(e['result'], _last_step=last_step))
    return session, results, last_step


def agy_results(events):
    """(conversation id, result events) of an Antigravity (`agy --output-format stream-json`) log."""
    session, results, _ = _agy_scan(events)
    return session, results


def agy_state(results):
    """('completed' | 'failed' | None, error) from an agy process's last result.
    `agy --output-format stream-json` retains `status: "ERROR"` in its final result summary if any earlier step in the
    conversation had a recoverable planner error that Antigravity internally retried. When the final `step_update`
    before `result` is a completed (`DONE`) `agent_response`, the turn itself finished cleanly."""
    if not results:
        return None, None
    last = results[-1]
    status = str(last.get('status') or '').upper()
    if status and status != 'SUCCESS':
        step = last.get('_last_step') or {}
        if step.get('step_type') == 'agent_response' and step.get('state') == 'DONE':
            return 'completed', None
        return 'failed', str(last.get('error') or last.get('response') or status)[:500]
    return 'completed', None


def outcome(events, backend='codex'):
    """(thread id, 'completed' | 'failed' | None, last error message) of an event log."""
    if backend == 'agy':
        thread, results = agy_results(events)
        return (thread,) + agy_state(results)
    if backend == 'claude':
        session, results = claude_results(events)
        return (session,) + claude_state(results)
    thread, state, error = None, None, None
    path = Path(events)
    for line in (path.read_text().splitlines() if path.is_file() else []):
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        kind = e.get('type')
        if kind == 'thread.started':
            thread = e.get('thread_id')
        elif kind == 'turn.completed':
            state = 'completed'
        elif kind == 'turn.failed':
            state, error = 'failed', (e.get('error') or {}).get('message') or error
        elif kind == 'error':
            error = e.get('message') or error
    return thread, state, error


def usage(events, backend='codex'):
    """What one process spent, in the same fields for both backends (None: not reported): input (every input token
    the model read; cache_read and cache_write are parts of it), output and cost_usd. Codex: its turn.completed usage
    (input_tokens counts the cached ones), no cost. Claude Code: model_usage_since_last_result of its result events over
    every model (its subagents too); a resumed session's total_cost_usd and modelUsage also count the processes before
    it, so summing those would count them again."""
    rows = []
    if backend == 'agy':
        results = agy_results(events)[1]
        if not results:
            return None
        for r in results:
            u = r.get('usage') or {}
            read = u.get('cache_read_tokens') or 0
            written = u.get('cache_write_tokens') or 0
            uncached = u.get('input_tokens') or 0
            out_tok = (u.get('output_tokens') or 0) + (u.get('thinking_tokens') or 0)
            rows.append(dict(input=uncached + read + written, cache_read=read, cache_write=written,
                             output=out_tok, cost_usd=None))
    elif backend == 'claude':
        results = claude_results(events)[1]
        if not results:
            return None
        for e in results:
            if 'model_usage_since_last_result' in e:
                models = list((e['model_usage_since_last_result'] or {}).values())
            else:            # an older Claude Code: the result's own (main thread) tokens, at an unknown cost
                u = e.get('usage') or {}
                models = [dict(inputTokens=u.get('input_tokens'), cacheReadInputTokens=u.get('cache_read_input_tokens'),
                               cacheCreationInputTokens=u.get('cache_creation_input_tokens'),
                               outputTokens=u.get('output_tokens'), costUSD=None)]
            for m in models:
                read, written = m.get('cacheReadInputTokens') or 0, m.get('cacheCreationInputTokens') or 0
                rows.append(dict(input=(m.get('inputTokens') or 0) + read + written, cache_read=read, cache_write=written,
                                 output=m.get('outputTokens') or 0, cost_usd=m.get('costUSD')))
    else:
        path = Path(events)
        for line in (path.read_text().splitlines() if path.is_file() else []):
            if '"turn.completed"' not in line:
                continue
            try:
                u = json.loads(line).get('usage') or {}
            except json.JSONDecodeError:
                continue
            rows.append(dict(input=u.get('input_tokens') or 0, cache_read=u.get('cached_input_tokens') or 0,
                             cache_write=u.get('cache_write_input_tokens'), output=u.get('output_tokens') or 0, cost_usd=None))
        if not rows:
            return None
    total = dict(input=0, cache_read=0, cache_write=0, output=0, cost_usd=0.)
    for r in rows:
        for k in total:
            total[k] = None if total[k] is None or r.get(k) is None else total[k] + r[k]
    if total['cost_usd'] is not None:
        total['cost_usd'] = round(total['cost_usd'], 6)
    return dict(total, backend=backend)


def context_tokens(events, backend='codex', limit=64 << 20):
    """The size of a task's context now: the tokens its last request read (input, cache read and cache written), of
    its own thread (not a subagent's). Read from the end of a Claude Code or agy stream-json log, at most `limit`
    bytes back; None when the log does not say."""
    if backend not in ('claude', 'agy') or not events:
        return None
    path = Path(events)
    try:
        size = path.stat().st_size
    except OSError:
        return None
    block, tail, seen = 1 << 20, b'', 0
    with open(path, 'rb') as stream:
        while seen < min(size, limit):
            step = min(block, size - seen)
            stream.seek(size - seen - step)
            data = stream.read(step) + tail
            seen += step
            lines = data.split(b'\n')
            tail = lines.pop(0) if seen < size else b''          # its start is in the block before
            for line in reversed(lines):
                if backend == 'agy':
                    if b'"step_update"' not in line or b'"agent_response"' not in line:
                        continue
                    try:
                        event = json.loads(line)
                    except ValueError:
                        continue
                    su = event.get('step_update') or {}
                    if su.get('step_type') != 'agent_response' or su.get('state') != 'DONE' or not su.get('usage'):
                        continue
                    spent = su['usage']
                    return sum(spent.get(k) or 0 for k in ('input_tokens', 'cache_read_tokens', 'cache_write_tokens'))
                if not line.startswith(b'{"type":"assistant"'):
                    continue
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if event.get('parent_tool_use_id') is not None:
                    continue
                spent = (event.get('message') or {}).get('usage') or {}
                return sum(spent.get(k) or 0 for k in ('input_tokens', 'cache_read_input_tokens', 'cache_creation_input_tokens'))
    return None


def alive(pid):
    """Running: a process that exited but was never reaped (a zombie) is not."""
    try:
        state = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[0]
    except (FileNotFoundError, IndexError):
        return False
    return state != 'Z'


def group_alive(pgid):
    """Some process of the group (a model task or a computation: each starts a session of its own) still runs: its leader
    may have exited while a child keeps working. Zombies do not count."""
    if not pgid:
        return False
    for stat in Path('/proc').glob('[0-9]*/stat'):
        try:
            fields = stat.read_text().rsplit(')', 1)[1].split()
        except (OSError, IndexError):
            continue
        if fields[0] != 'Z' and int(fields[2]) == int(pgid):
            return True
    return False


def poll(run, proc=None):
    """'running', 'completed', or 'failed' (with run['error'], run['thread'] and, once it ended, run['usage'] filled
    in). A Claude process can go on after a result (a background task of its own ended and woke it): it has finished
    only once it exited, as its last result says; its last message is written then."""
    running = proc.poll() is None if proc is not None else alive(run['pid'])
    backend = run.get('backend', 'codex')
    if backend == 'agy':
        thread, results, last_step = _agy_scan(run['events'])
        state, error = agy_state(results)
        if running and (state == 'failed' or (last_step or {}).get('step_type') == 'error_message'):
            try:
                idle = time.time() - Path(run['events']).stat().st_mtime
            except OSError:
                idle = 0.
            if idle > 90.:
                stop(run, gentle=False)
    elif backend == 'claude':
        thread, results = claude_results(run['events'])
        state, error = claude_state(results)
    else:
        thread, state, error = outcome(run['events'])
    run['thread'] = run.get('thread') or thread
    if running and (state is None or backend in ('claude','agy')):
        return 'running'
    run['usage'] = usage(run['events'], backend)
    if state == 'completed':
        if backend in ('claude','agy'):
            key = 'response' if backend == 'agy' else 'result'
            Path(run['events']).with_name('last_message.md').write_text(str(results[-1].get(key) or ''))
        return 'completed'
    reset = claude_reset(run['events']) if backend == 'claude' else None
    if reset:
        run['retry_after'] = reset                           # a usage limit: resuming before it lifts fails again
    stderr = Path(run['events']).parent / Path(run['events']).name.replace('events_', 'stderr_').replace('.jsonl', '.txt')
    tail = stderr.read_text(errors='replace').strip()[-300:] if stderr.is_file() and stderr.name.startswith('stderr_') else ''
    run['error'] = error or 'the process ended without finishing its turn' + (f' (stderr: {tail})' if tail else '')
    return 'failed'


def stop(run, gentle=True, now=None):
    """Ask a task's process group to stop, harder the longer it has not; called on every step until the group is gone
    (group_alive). SIGINT first (a model process ends its turn and keeps its session); SIGTERM once the leader has
    exited or after STOP_AFTER[0] seconds (a child started with & from a non-interactive shell ignores SIGINT);
    SIGKILL after STOP_AFTER[1]. gentle=False starts at SIGTERM (a computation). The time of the first request is kept
    in the run record; returns the name of the signal sent."""
    now = time.time() if now is None else now
    waited = now - run.setdefault('stop_asked', now)
    if waited >= STOP_AFTER[1]:
        sent = signal.SIGKILL
    elif not gentle or waited >= STOP_AFTER[0] or not alive(run['pid']):
        sent = signal.SIGTERM
    else:
        sent = signal.SIGINT
    try:
        os.killpg(run['pid'], sent)
    except (ProcessLookupError, PermissionError):
        pass
    return sent.name
