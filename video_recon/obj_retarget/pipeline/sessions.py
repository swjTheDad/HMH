"""What one model session cost and why, from its Claude Code log: the measurement that showed where a video's money
went, kept as a tool so that every run reports it.

A session's bill is mostly its context read again on every request: requests x context. profile() gives, for one
process's log (events_<n>.jsonl), its requests (own thread and subagents), the mean and the largest context, the images
it took in, and its cache rewrites: requests that found most of the context no longer cached and wrote it again at the
cache-write price. A rewrite follows the client editing old tool results out of a long history (the context shrinks:
'history edited', which also drops the model's kept reasoning), or a pause longer than the cache lives ('cache
expired'). Both are the signature of a session that should have been cut (legs.py).

A compaction (the client summarizes the conversation and goes on from the summary: its log's compact_boundary) is
counted apart (compactions, with the context before each and after): it writes tens of thousands of tokens where a
rewrite writes hundreds of thousands, and it is how a long task's context is meant to be bounded (legs.compact_at).

What fills the context is reported too (content: about how many tokens of each kind entered the main thread: the
model's own reasoning, which the client keeps for the whole session; the inputs of its tool calls; images; other tool
results), with the images the main thread opened itself once its context was already large (late_images: each is paid
for with a re-read of that context, and they are what brings the client's cleanup on) and what was looked at by
subagents instead, in contexts of their own that ended with them (docs/LOOK.md): measures, not faults.

Money: the log's results carry the process's cost and its tokens by kind; the split by kind uses the price ratios the
Claude models share (cache read 0.05x, 5-minute write 1.25x, 1-hour write 2x, output 5x the input price) scaled to the
log's own total, so no price list lives here. A Codex log has no per-request usage: profile() returns None for it.
"""
import json
import re
from datetime import datetime
from pathlib import Path

RATIO = dict(input=1., cache_read=.05, write_5m=1.25, write_1h=2., output=5.)
LATE_CONTEXT = 200_000          # an image the main thread opens above this much context is a 'late' image
REWRITE_TOKENS = 30_000         # a request that wrote at least this much cache while reading under half of the context
SHRUNK_TOKENS = 20_000          # ... after the context lost at least this much: the client edited the history
EXPIRY_SECONDS = 3500           # ... or after a pause of about the cache's hour


def seconds(stamp):
    try:
        return datetime.fromisoformat(stamp.replace('Z', '+00:00')).timestamp() if stamp else None
    except ValueError:
        return None


def about_tokens(text):
    """About how many tokens a text is (fitted on recorded sessions: within a few percent over a session)."""
    wide = sum(1 for ch in text if ord(ch) > 0x2e80)
    return ((len(text) - wide) / 3.6 + wide / 1.4) * 1.5


def image_tokens(data):
    """About how many tokens an image costs its reader, from the header of its base64 data (pixels / 750)."""
    import base64
    import struct
    try:
        head = base64.b64decode(data[:87000] + '=' * (-len(data[:87000]) % 4))
    except ValueError:
        return 2600
    if head[:8] == b'\x89PNG\r\n\x1a\n':
        width, height = struct.unpack('>II', head[16:24])
        return width * height / 750.
    i = 2
    while head[:2] == b'\xff\xd8' and i + 9 < len(head):
        if head[i] != 0xFF:
            i += 1
        elif head[i + 1] in (0xC0, 0xC1, 0xC2):
            height, width = struct.unpack('>HH', head[i + 5:i + 9])
            return width * height / 750.
        elif head[i + 1] in (0xD8, 0xD9) or 0xD0 <= head[i + 1] <= 0xD7:
            i += 2
        else:
            i += 2 + struct.unpack('>H', head[i + 2:i + 4])[0]
    return 2600


def requests(events, content=None):
    """(rows, results): one row per request (message id) in order: thread ('main' or 'sub'), at (seconds), the tokens
    it read (input, cache_read) and wrote to the cache (write_5m, write_1h), images (in the tool results that followed
    it); and the log's result events. content: a dict that receives about how many tokens of each kind entered the
    main thread's context (thinking, calls, text, images, results) and the subagents started."""
    rows, by_id, results, last, last_any = [], {}, [], None, {}
    thinking, compacted = 0., False
    count = content if content is not None else {}
    for key in ('thinking', 'calls', 'text', 'images', 'results', 'subagents'):
        count.setdefault(key, 0)
    count.setdefault('compactions', [])
    with open(events, errors='replace') as lines:
        for line in lines:
            if line.startswith(('{"type":"system","subtype":"thinking_tokens"', '{"type": "system", "subtype": "thinking_tokens"')):
                try:
                    thinking += json.loads(line).get('estimated_tokens_delta') or 0
                except ValueError:
                    pass
            elif line.startswith(('{"type":"system","subtype":"compact_boundary"', '{"type": "system", "subtype": "compact_boundary"')):
                try:
                    meta = json.loads(line).get('compact_metadata') or {}
                except ValueError:
                    meta = {}
                count.setdefault('compactions', []).append(dict(before=meta.get('pre_tokens'), after=meta.get('post_tokens'),
                                                                 trigger=meta.get('trigger')))
                compacted = True
            elif line.startswith(('{"type":"assistant"', '{"type": "assistant"')):
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                message = event.get('message') or {}
                main = event.get('parent_tool_use_id') is None
                for block in message.get('content') or []:
                    kind = block.get('type')
                    if not main:
                        if kind == 'thinking':
                            thinking = 0.
                        continue
                    if kind == 'thinking':
                        count['thinking'] += thinking
                        thinking = 0.
                    elif kind == 'text':
                        count['text'] += about_tokens(block.get('text') or '')
                    elif kind == 'tool_use':
                        count['calls'] += about_tokens(json.dumps(block.get('input') or {}, ensure_ascii=False)) + 20
                        count['subagents'] += block.get('name') in ('Agent', 'Task')
                if message.get('id') in by_id:
                    continue
                usage, made = message.get('usage') or {}, (message.get('usage') or {}).get('cache_creation') or {}
                written = usage.get('cache_creation_input_tokens') or 0
                short = made.get('ephemeral_5m_input_tokens') or 0
                row = dict(thread='main' if main else 'sub', at=seconds(event.get('timestamp')),
                           input=usage.get('input_tokens') or 0, cache_read=usage.get('cache_read_input_tokens') or 0,
                           write_5m=short, write_1h=written - short, images=0)
                row['context'] = row['input'] + row['cache_read'] + written
                by_id[message.get('id')] = row
                rows.append(row)
                last_any[event.get('parent_tool_use_id')] = row
                if row['thread'] == 'main':
                    last = row
                    if compacted:                 # the first request after the client summarized the conversation
                        row['after_compaction'], compacted = True, False
            elif line.startswith(('{"type":"user"', '{"type": "user"')):
                has_image = '"type":"image"' in line or '"type": "image"' in line
                if content is None and not has_image:
                    continue
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                parent = event.get('parent_tool_use_id')
                owner = last if parent is None else last_any.get(parent)
                body = (event.get('message') or {}).get('content')
                if isinstance(body, str):
                    count['text'] += about_tokens(body) if parent is None else 0
                    continue
                for block in body if isinstance(body, list) else []:
                    if not isinstance(block, dict):
                        continue
                    inner = block.get('content') if block.get('type') == 'tool_result' else [block]
                    if isinstance(inner, str):
                        count['results'] += about_tokens(inner) if parent is None else 0
                        continue
                    for x in inner if isinstance(inner, list) else []:
                        if not isinstance(x, dict):
                            continue
                        if x.get('type') == 'image':
                            if owner is not None:
                                owner['images'] += 1
                            if parent is None:
                                count['images'] += image_tokens((x.get('source') or {}).get('data') or '')
                        elif x.get('type') == 'text' and parent is None:
                            count['results' if block.get('type') == 'tool_result' else 'text'] += about_tokens(x.get('text') or '')
            elif '"type":"result"' in line or '"type": "result"' in line:
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if event.get('type') == 'result':
                    results.append(event)
    return rows, results


def spent(results):
    """Tokens by kind and the cost of this process (its results' usage since the last result, every model)."""
    total = dict(input=0, cache_read=0, write_5m=0, write_1h=0, output=0, thinking=0, cost_usd=0.)
    for event in results:
        for m in (event.get('model_usage_since_last_result') or {}).values():
            short = m.get('cacheCreationEphemeral5mInputTokens') or 0
            total['input'] += m.get('inputTokens') or 0
            total['cache_read'] += m.get('cacheReadInputTokens') or 0
            total['write_5m'] += short
            total['write_1h'] += (m.get('cacheCreationInputTokens') or 0) - short
            total['output'] += m.get('outputTokens') or 0
            total['thinking'] += m.get('thinkingTokens') or 0
            total['cost_usd'] += m.get('costUSD') or 0.
    return total


def profile(events, backend='claude', budget=None, compact_at=None):
    """The cost profile of one process's log (see the module docstring), or None when the log has no requests to
    read (Codex; a process that asked nothing). budget: the context budget its session ran under, for the flag.
    compact_at: the size its client was to compact it at (its launch record): a context that went well past it
    without a compaction is flagged, since then the setting did not take (auto-compaction switched off in the
    client's own settings, or a client that does not know the variable)."""
    path = Path(events)
    if backend != 'claude' or not path.is_file():
        return None
    content = {}
    rows, results = requests(path, content)
    main = [r for r in rows if r['thread'] == 'main']
    if not main:
        return None
    sub = [r for r in rows if r['thread'] == 'sub']
    late = sum(r['images'] for r in main if r['context'] > LATE_CONTEXT)
    rewrites, before = [], None
    compactions = content.pop('compactions')
    for row in main:
        if row.get('after_compaction'):          # a summary written in place of the history: the cheap kind, not a rewrite
            before = row
            continue
        if before is not None and row['cache_read'] < .5 * before['context'] and row['write_5m'] + row['write_1h'] >= REWRITE_TOKENS:
            idle = row['at'] - before['at'] if row['at'] and before['at'] else 0
            cause = ('history edited' if row['context'] < before['context'] - SHRUNK_TOKENS else
                     'cache expired' if idle >= EXPIRY_SECONDS else 'other')
            rewrites.append(dict(cause=cause, tokens=row['write_5m'] + row['write_1h'], units=row['write_5m'] * RATIO['write_5m'] + row['write_1h'] * RATIO['write_1h']))
        before = row
    total = spent(results)
    units = {k: total[k] * RATIO[k] for k in RATIO}
    unit_price = total['cost_usd'] / sum(units.values()) if sum(units.values()) else 0.
    cost = dict(read=round(units['cache_read'] * unit_price, 2), write=round((units['write_5m'] + units['write_1h']) * unit_price, 2),
                output=round(units['output'] * unit_price, 2), input=round(units['input'] * unit_price, 2),
                rewrites=round(sum(r['units'] for r in rewrites) * unit_price, 2))
    peak = max(r['context'] for r in main)
    causes = {}
    for r in rewrites:
        causes[r['cause']] = causes.get(r['cause'], 0) + 1
    flags = (['over its context budget'] if budget and peak > budget else []) + \
            ([f"{len(rewrites)} cache rewrites ({', '.join(f'{k} x{v}' for k, v in sorted(causes.items()))})"] if rewrites else []) + \
            ([f'its context reached {peak // 1000}K though its client was to compact it at {compact_at // 1000}K: the '
              'setting did not take (is auto-compaction off in the client\'s settings?)']
             if compact_at and peak > 1.15 * compact_at else [])
    sub_units = sum(r['input'] * RATIO['input'] + r['cache_read'] * RATIO['cache_read'] + r['write_5m'] * RATIO['write_5m'] +
                    r['write_1h'] * RATIO['write_1h'] for r in sub)
    stamps = [r['at'] for r in rows if r['at']]
    return dict(requests=len(main), subagent_requests=len(rows) - len(main),
                mean_context=round(sum(r['context'] for r in main) / len(main)), peak_context=peak,
                images=sum(r['images'] for r in main), late_images=late, subagents=content.pop('subagents'),
                subagent_images=sum(r['images'] for r in sub), subagent_input_usd=round(sub_units * unit_price, 2),
                subagent_mean_context=round(sum(r['context'] for r in sub) / len(sub)) if sub else 0,
                content={k: round(v) for k, v in content.items()},
                compactions=len(compactions), compacted_from=[c['before'] for c in compactions],
                compacted_to=[r['context'] for r in main if r.get('after_compaction')],
                rewrites=len(rewrites), rewritten_tokens=sum(r['tokens'] for r in rewrites),
                minutes=round((max(stamps) - min(stamps)) / 60, 1) if stamps else None,
                cost_usd=round(total['cost_usd'], 2), cost=cost, output_tokens=total['output'], thinking_tokens=total['thinking'],
                flags=flags)


def listing(folder, budget=None):
    """Every model process of a batch's pipeline folder, in the order they ran: stage, item, attempt, process, leg (a
    task made of legs: from its attempt's prompt), and its profile."""
    folder, rows = Path(folder), []
    logs = sorted(list(folder.glob('stages/*/*/*/agent/events_*.jsonl')) + list(folder.glob('stages/*/*/*/audit/agent/events_*.jsonl')),
                  key=lambda p: p.stat().st_mtime)
    for log in logs:
        n = log.stem.split('_')[1]
        launch = log.with_name(f'launch_{n}.json')
        record = json.loads(launch.read_text()) if launch.is_file() else {}
        parts = log.relative_to(folder / 'stages').parts
        named = re.search(r'/prompt\.(\w+)\.md', record.get('told') or '')     # a leg's session is told its leg's prompt
        leg = named.group(1) if named else None
        value = profile(log, record.get('backend', 'codex'), budget if leg else None, record.get('compact_at'))
        rows.append(dict(stage=parts[0] + ('/audit' if 'audit' in parts[3:4] else ''), item=parts[1], attempt=parts[2], process=int(n),
                         **({'leg': leg} if leg else {}), backend=record.get('backend', 'codex'),
                         **(value or dict(requests=None))))
    return rows


def compute(folder):
    """What a video's background computations took, and how much of it was a kind of computation run again: from its
    folder's operations (video_task/operations/<id>: the operation and the seconds its result records) and its jobs
    that are not video_task operations (jobs/<name>: the module and command, the seconds it ran). Per kind: runs,
    minutes, and repeated minutes (every run after the first: re-solves, re-fits; some are the work, many are not);
    failed: the minutes of jobs that ended in failure. The measure that showed a video's cards busy for hours on
    repeats, kept so that every run reports it."""
    folder, rows = Path(folder), []
    for request in folder.glob('video_task/operations/*/request.json'):
        try:
            op = json.loads(request.read_text()).get('op')
            result = request.with_name('result.json')
            took = json.loads(result.read_text()).get('seconds') if result.is_file() else None
        except (OSError, ValueError):
            continue
        if op and took is not None:
            rows.append((request.stat().st_mtime, op, float(took)))
    failed = 0.
    for status in folder.glob('jobs/*/status.json'):
        try:
            state = json.loads(status.read_text())
            argv = json.loads(status.with_name('command.json').read_text()).get('argv') or []
        except (OSError, ValueError):
            continue
        took = (state.get('ended') or 0) - (state.get('started') or 0) if state.get('ended') and state.get('started') else 0.
        if state.get('state') == 'failed':
            failed += took
        module = next((a for a in argv if isinstance(a, str) and a.startswith('obj_retarget.')), None)
        if module is None or module == 'obj_retarget.video_task':        # an operation: counted by its own record
            continue
        after = argv[argv.index(module) + 1:]
        kind = module.split('.')[-1] + (' ' + after[0] if after and not after[0].startswith(('-', '/')) else '')
        rows.append((state.get('created') or 0, kind, float(took)))
    kinds = {}
    for _, kind, took in sorted(rows):
        row = kinds.setdefault(kind, dict(runs=0, minutes=0., repeated_minutes=0.))
        row['repeated_minutes'] += took / 60 if row['runs'] else 0.
        row['runs'] += 1
        row['minutes'] += took / 60
    kinds = {k: {n: round(v, 1) if isinstance(v, float) else v for n, v in row.items()}
             for k, row in sorted(kinds.items(), key=lambda kv: -kv[1]['minutes'])}
    return dict(minutes=round(sum(r['minutes'] for r in kinds.values()), 1),
                repeated_minutes=round(sum(r['repeated_minutes'] for r in kinds.values()), 1),
                failed_minutes=round(failed / 60, 1), kinds=kinds)
