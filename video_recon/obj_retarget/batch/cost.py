"""Read-only session cost accounting for Codex or Claude Code events*.jsonl and batch video folders.

Usage is reported only at turn.completed (Codex) or a result event (Claude Code), never per command.
Stage/category allocations are explicit command-share estimates, not measured token billing. Job wall
intervals are unioned so concurrent jobs are not counted twice. Event streams without image tools or
timestamps cannot establish actual viewing or agent wall time; missing evidence remains null.
"""
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import shlex


def read(path):
    return json.loads(Path(path).read_text())


def stage(name):
    for prefix, value in (('humanfit', 'humanfit'), ('object', 'object'), ('baseline', 'baseline'),
                          ('anyhand', 'anyhand'), ('reference', 'references'), ('active', 'active'),
                          ('semantic', 'semantics'), ('render', 'render'), ('delivery', 'delivery')):
        if name.startswith(prefix):
            return value
    return 'unclassified'


def shell(command):
    """Unwrap the logged shell, without executing it."""
    try:
        parts = shlex.split(command)
        if len(parts) >= 3 and Path(parts[0]).name in ('bash', 'sh', 'zsh') and 'c' in parts[1]:
            return parts[2]
    except ValueError:
        pass
    return command


def classify(command, session):
    command = shell(command)
    requests, ops, stages = [], [], []
    # Resolve only JSON files inside this session; logs are data, never instructions to execute.
    for match in re.finditer(r'(/[\w./-]+\.json)\b', command):
        path = Path(match[1]).resolve()
        if not path.is_relative_to(session) or not path.is_file():
            continue
        try:
            value = read(path)
        except (ValueError, OSError):
            continue
        if not isinstance(value, dict):
            continue
        requests.append(str(path))
        nested = value.get('request', {})
        op = value.get('op') or (nested.get('op') if isinstance(nested, dict) else None) or value.get('command')
        if op:
            ops.append(str(op))
        if value.get('stage'):
            stages.append(value['stage'])
    inline = re.findall(r'''["']op["']\s*:\s*["']([\w-]+)''', command)
    candidates = [stage(op) for op in ops + inline] + stages
    if 'obj_retarget.humanfit' in command:
        candidates.append('humanfit')
    if 'obj_retarget.object_refinement' in command:
        candidates.append('object')
    if not any(s != 'unclassified' for s in candidates):
        candidates += [stage(x) for x in re.findall(r'\b(?:humanfit|object|baseline|anyhand|reference|active|semantic|render|delivery)[\w-]*', command)]
    stages = sorted(set(candidates) - {'unclassified'})
    phase = stages[0] if len(stages) == 1 else 'mixed' if stages else 'unclassified'
    tags = []
    if re.search(r'cv2|PIL|\.crop\(|\.resize\(|video_frames|imwrite|Image\.open', command):
        tags.append('image_preparation')
    if re.search(r'json\.dump|write_text|write_bytes', command):
        tags.append('request_or_record_writing')
    if 'imagegen_arguments' in command:
        tags.append('imagegen_arguments')
    if re.search(r'job\.sh\s+(?:wait|status|log)|\bsleep\s+\d', command):
        category = 'wait_poll'
    elif re.search(r'\b(?:view_image|open_image)\b', command):
        category = 'view_image'
    elif re.search(r'\bpython\S*\s+(?:-B\s+)?(?:-c\s|-(?:\s|$)|[^\s]+\.py\b)', command):
        category = 'temporary_python'
    elif re.search(r'\bobj_retarget\.', command):
        for module, action in re.findall(r'\bobj_retarget\.(humanfit|object_refinement|video_frames)\s+([\w-]+)', command) if '--help' not in command else []:
            prefix = 'object' if module == 'object_refinement' else module
            ops.append(prefix + '_' + action)
        category = 'operation' if ops else 'repository_cli'
    elif re.search(r'(^|\s)(cat|rg|sed|head|tail|ls|find|stat|wc)\s', command):
        category = 'file_read'
    else:
        category = 'other_shell'
    return dict(stage=phase, category=category, tags=tags, operations=ops if category == 'operation' else [],
                requests=requests)


def union_seconds(intervals):
    end, total = None, 0.
    for a, b in sorted(intervals):
        if b < a:
            continue
        total += max(0., b - max(a, end if end is not None else a))
        end = max(b, end if end is not None else b)
    return total


def timestamp(value):
    if isinstance(value, (float, int)):
        return float(value)
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value.replace('Z', '+00:00')).timestamp()
        except ValueError:
            pass
    return None


IMAGE = re.compile(r'\.(?:png|jpe?g|webp|gif|bmp|mp4)$', re.I)


def agy_stream(path):
    """(usage records, commands, other tools, problems) of an Antigravity (`agy --output-format stream-json`) log."""
    usages, commands, tools, problems, turn = [], [], Counter(), [], 0
    for line, text in enumerate(path.open(errors='replace'), 1):
        try:
            event = json.loads(text)
        except ValueError:
            problems.append(f'{path}:{line}: invalid JSON (possibly truncated stream)')
            continue
        kind = event.get('event')
        if kind == 'init':
            turn += 1
        elif kind == 'result' and isinstance(event.get('result'), dict):
            u = event['result'].get('usage') or {}
            usages.append(dict(file=str(path), line=line, usage=u))
        elif kind == 'step_update' and isinstance(event.get('step_update'), dict):
            su = event['step_update']
            if su.get('step_type') != 'tool' or su.get('state') != 'DONE':
                continue
            name = su.get('tool_name') or 'unknown'
            info = su.get('tool_info') or {}
            params = info.get('parameters') or {}
            if name == 'run_command':
                cmd = str(params.get('CommandLine') or '')
                out_text = str(info.get('output') or '')
                m_code = re.search(r'Command exited with code (-?\d+)', out_text)
                code = int(m_code.group(1)) if m_code else None
                commands.append(dict(line=line, turn=turn, item=f"step_{su.get('step_index')}", command=cmd,
                                     exit_code=code, status='completed' if code in (0, None) else 'failed',
                                     seconds=su.get('duration_seconds'), output_chars=len(out_text)))
            elif name in ('view_file', 'read_file') and IMAGE.search(str(params.get('AbsolutePath') or params.get('Path') or '')):
                tools['view_image'] += 1
            else:
                tools[name] += 1
    return usages, commands, tools, problems


def claude_stream(path):
    """(usage records, commands, other tools, problems) of a Claude Code stream-json log. Its Bash tool calls are the
    commands, timed from the call to its result; Read of an image is a view_image. Usage per result event:
    model_usage_since_last_result summed over models (subagents included), which a resumed session counts from its last
    result; its total_cost_usd and modelUsage also count the processes before it, so they are not added up."""
    usages, uses, results, tools, problems, turn = [], {}, {}, Counter(), [], 0
    for line, text in enumerate(path.open(errors='replace'), 1):
        try:
            event = json.loads(text)
        except ValueError:
            problems.append(f'{path}:{line}: invalid JSON (possibly truncated stream)')
            continue
        kind = event.get('type')
        turn += kind == 'system' and event.get('subtype') == 'init'
        if kind == 'result':
            if 'model_usage_since_last_result' in event:
                total = {}
                for model in (event['model_usage_since_last_result'] or {}).values():
                    for key in ('inputTokens', 'cacheReadInputTokens', 'cacheCreationInputTokens', 'outputTokens', 'costUSD'):
                        total[key] = total.get(key, 0) + (model.get(key) or 0)
            else:
                total = event.get('usage') or {}
            usages.append(dict(file=str(path), line=line, usage=total))
        content = (event.get('message') or {}).get('content') if kind in ('assistant', 'user') else None
        for block in content if isinstance(content, list) else []:
            if not isinstance(block, dict):
                continue
            if block.get('type') == 'tool_use':
                given = block.get('input') or {}
                if block.get('name') == 'Bash':
                    uses[block.get('id')] = (line, turn, given.get('command', ''), timestamp(event.get('timestamp')))
                else:
                    tools['view_image' if block.get('name') == 'Read' and IMAGE.search(str(given.get('file_path', '')))
                          else block.get('name') or 'unknown'] += 1
            elif block.get('type') == 'tool_result':
                results[block.get('tool_use_id')] = (block, timestamp(event.get('timestamp')))
    commands = []
    for ident, (line, turn, command, started) in uses.items():
        result, ended = results.get(ident, (None, None))
        output = (result or {}).get('content')
        output = output if isinstance(output, str) else ''.join(
            c.get('text', '') for c in output or [] if isinstance(c, dict))
        commands.append(dict(line=line, turn=turn, item=ident, command=command, exit_code=None,
                             status=None if result is None else 'failed' if result.get('is_error') else 'completed',
                             seconds=ended - started if ended is not None and started is not None and ended >= started else None,
                             output_chars=len(output)))
    return usages, commands, tools, problems


def backend_of(path):
    """'agy' for Antigravity stream-json, 'claude' for Claude Code stream-json, else 'codex'."""
    with path.open(errors='replace') as lines:
        for text in lines:
            try:
                event = json.loads(text)
            except ValueError:
                continue
            if isinstance(event, dict):
                if 'conversation_id' in event or event.get('event') in ('init', 'step_update', 'result'):
                    return 'agy'
                if 'session_id' in event:
                    return 'claude'
            return 'codex'
    return 'codex'


def analyze(events, session):
    session = Path(session).resolve()
    if not session.is_dir():
        raise ValueError(f'No session directory: {session}')
    if session.name == 'video_task' and (session.parent / 'jobs').is_dir():
        session = session.parent
    paths = sorted({Path(p).resolve() for p in events})
    if not paths:
        raise ValueError('Provide at least one events JSONL')
    from ..pipeline.agents import usage as spent
    commands, usages, problems, sources, tools, by_backend = [], [], [], [], Counter(), {}
    # Item IDs restart after a resume; deduplicate started/completed only inside each stream.
    for path in paths:
        backend = backend_of(path)
        sources.append(dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(), backend=backend))
        one = spent(path, backend) or {}           # the same fields for both backends, summed per backend
        total_of = by_backend.setdefault(backend, dict(streams=0))
        total_of['streams'] += 1
        for key, value in one.items():
            if key != 'backend':
                total_of[key] = None if value is None or total_of.get(key, 0) is None else total_of.get(key, 0) + value
        if backend in ('claude', 'agy'):
            found, calls, others, bad = (agy_stream if backend == 'agy' else claude_stream)(path)
            usages += found
            tools.update(others)
            problems += bad
            commands += [dict(file=str(path), **c, **classify(c['command'], session)) for c in calls]
            continue
        items, starts, turn = {}, {}, 0
        for line, text in enumerate(path.open(), 1):
            try:
                event = json.loads(text)
            except ValueError:
                problems.append(f'{path}:{line}: invalid JSON (possibly truncated stream)')
                continue
            kind, item = event.get('type'), event.get('item', {})
            itype = item.get('type')
            if kind == 'turn.started':
                turn += 1
            if kind == 'turn.completed':
                usages.append(dict(file=str(path), line=line, usage=event.get('usage', {})))
            if kind == 'item.started' and itype == 'command_execution':
                starts[(turn, item['id'])] = timestamp(event.get('timestamp'))
                items[(turn, item['id'])] = (line, item, None)
            if kind == 'item.completed' and itype == 'command_execution':
                items[(turn, item['id'])] = (line, item, timestamp(event.get('timestamp')))
            elif kind == 'item.completed' and itype not in ('agent_message', 'error'):
                tools[itype or 'unknown'] += 1
        for ident, (line, item, ended) in items.items():
            command = item.get('command', '')
            started = starts.get(ident)
            seconds = ended - started if ended is not None and started is not None and ended >= started else None
            commands.append(dict(file=str(path), line=line, turn=ident[0], item=ident[1], command=command,
                                 exit_code=item.get('exit_code'), status=item.get('status'), seconds=seconds,
                                 output_chars=len(item.get('aggregated_output', '')), **classify(command, session)))
    total = {}
    for row in usages:
        for key, value in row['usage'].items():
            if isinstance(value, (int, float)):
                total[key] = total.get(key, 0) + value
    usage = total or None
    missing_usage = [str(p) for p in paths if not any(u['file'] == str(p) for u in usages)]
    jobs, intervals = [], defaultdict(list)
    for path in sorted((session / 'jobs').glob('*/status.json')):
        try:
            state, spec = read(path), read(path.parent / 'command.json')
        except (ValueError, OSError) as exc:
            problems.append(f'{path}: {exc}')
            continue
        info = classify(shlex.join(spec.get('argv', [])), session)
        start, end, created = (timestamp(state.get(k)) for k in ('started', 'ended', 'created'))
        runtime = max(0, end - start) if start is not None and end is not None else None
        queue = max(0, start - created) if start is not None and created is not None else None
        jobs.append(dict(name=path.parent.name, stage=info['stage'], operations=info['operations'],
                         started=start, ended=end, created=created, runtime_seconds=runtime, queue_seconds=queue,
                         state=state.get('state'), source=str(path)))
        if runtime is not None:
            intervals[info['stage']].append((start, end))
    job_stages = {j['name']: j['stage'] for j in jobs}
    polls = Counter(); poll_timeouts = Counter()
    for command in commands:
        text = shell(command['command'])
        match = re.search(r'job\.sh\s+(wait|status|log)(?:\s+([\w.-]+))?', text)
        if match:
            action, name = match.groups(); polls[(action, name)] += 1
            if command['stage'] == 'unclassified' and name in job_stages:
                command['stage'] = job_stages[name]
            timeout = re.search(r'--timeout\s+([\d.]+)', text)
            if action == 'wait':
                poll_timeouts[timeout[1] if timeout else 'default'] += 1
    by_stage, by_category = {}, {}
    for field, result in (('stage', by_stage), ('category', by_category)):
        names = {c[field] for c in commands} | (set(intervals) if field == 'stage' else set())
        for name in sorted(names):
            selected = [c for c in commands if c[field] == name]
            share = len(selected) / max(len(commands), 1)
            result[name] = dict(commands=len(selected), output_chars=sum(c['output_chars'] for c in selected),
                                token_estimate_command_share={k: round(v * share) for k, v in total.items()} if usage else None,
                                timed_command_seconds=sum(c['seconds'] for c in selected if c['seconds'] is not None),
                                commands_with_timing=sum(c['seconds'] is not None for c in selected))
            if field == 'stage':
                result[name]['job_wall_seconds'] = round(union_seconds(intervals[name]), 3)
                result[name]['jobs'] = sum(j['stage'] == name for j in jobs)
                result[name]['job_runtime_seconds'] = round(sum(j['runtime_seconds'] or 0 for j in jobs if j['stage'] == name), 3)
    times = []
    for path in sorted({p.parent / 'times.txt' for p in paths}):
        if not path.is_file():
            continue
        starts = {}
        for line in path.read_text().splitlines():
            match = re.fullmatch(r'(?:(\S+) )?(start|end) (\S+)(?: exit=(-?\d+))?', line)
            if not match:
                continue
            name, kind, when, code = match.groups(); when = timestamp(when)
            if kind == 'start':
                starts[name] = when
            elif name in starts and when is not None:
                times.append(dict(start=starts[name], end=when, exit_code=int(code) if code else None, source=str(path)))
    known = [(j['created'], j['ended']) for j in jobs if j['created'] is not None and j['ended'] is not None]
    all_intervals = [w for values in intervals.values() for w in values]
    counts = Counter(shell(c['command']) for c in commands)
    return dict(schema='session-cost/v1', session=str(session), sources=sources, commands=len(commands),
                usage=usage, usage_records=usages, streams_without_usage=missing_usage,
                usage_by_backend=by_backend,
                stages=by_stage, categories=by_category,
                operations=dict(Counter(op for c in commands for op in c['operations'])),
                tags=dict(Counter(tag for c in commands for tag in c['tags'])), noncommand_tools=dict(tools),
                wall=dict(launcher_seconds=union_seconds([(t['start'], t['end']) for t in times]) if times else None,
                          launcher_intervals=times,
                          jobs_span_seconds=max(b for a, b in known) - min(a for a, b in known) if known else None,
                          job_wall_seconds=union_seconds(all_intervals),
                          queue_seconds_sum=sum(j['queue_seconds'] or 0 for j in jobs)),
                repeated_commands=[dict(command=c, count=n) for c, n in counts.most_common() if n > 1],
                job_polls=[dict(action=a, job=j, count=n) for (a, j), n in polls.most_common()],
                wait_timeouts=dict(poll_timeouts),
                jobs=jobs, command_records=commands, warnings=problems,
                limitations=['Stage/category tokens are command-share estimates of reported turn totals, not measured usage.',
                             'Missing turn.completed (Codex) or result (Claude Code) usage is unknown, never zero. Resumed usage scope depends on the producer.',
                             'usage sums each backend\'s own fields; usage_by_backend has the same fields for both (input includes cache reads and writes; cost only from Claude Code).',
                             'Job intervals measure background work; stage agent/thinking wall time is unknown without event timestamps.',
                             'Launcher time may include stalled transport. Stage job intervals can overlap; do not add them as session wall time.',
                             'Command logs alone do not record actual image viewing; image preparation is a separate tag.'])
