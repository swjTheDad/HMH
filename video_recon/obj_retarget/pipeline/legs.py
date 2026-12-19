"""A long model task as a chain of sessions.

A session re-reads everything it has seen on every request, so one session that carries a task for hours pays for
its whole history hundreds of times over: the bill grows with the square of the work, and once enough images have
piled up the client edits old ones out of the history, which rewrites the entire cache each time and drops the
model's kept reasoning. What the task has decided is on disk anyway (the video session's immutable stage records,
its report, its notes), so its context can start empty wherever the work changes kind.

Legs: a stage may cut its task into legs (spec.Stage.legs), each with products the tools can check (spec.Leg.done).
Each leg runs in a session of its own: the stage's prompt, the leg's own section (prompts/<stage>.<leg>.md) and the
task's notes. A leg bounds where a context starts, not what a session may do: a later leg that finds an earlier
product wrong fixes it with the same tools. The last leg ends on the stage's own acceptance check.

Budget: within a leg a session's context has a budget (pipeline.json "context": {"budget": tokens, "stop": tokens};
0 or null switches one off). Past the budget the task is told, through the command wrappers it calls anyway
(notice), to bring its notes up to date and end its turn; the leg goes on in a new session that starts from the
notes. Past `stop` the turn is ended for it (the work is on disk; a session that ignores the budget would otherwise
cost without bound). A log that does not report each request's size (Codex) has no budget; its legs still apply.

One session: a task whose legs are switched off ("context": {"legs": false}, the default: measured, a chain of
some twenty sessions cost more than it saved, each new session reading the documents and records again) runs as one
session and is never cut by the pipeline. Its context is bounded by its own client instead (compact_at): at the
stage's size (spec.Stage.compact; pipeline.json "context": {"compact_at": tokens, or {stage: tokens}}; 0 or null:
off) the client summarizes the conversation and the session goes on from the summary, in the same process, without a
new prompt to read. Measured on recorded sessions: what a long session pays for is its own history read again on every
request (its kept reasoning and the inputs of its tool calls most of all) and, once images pile up, the client's
cleanup that writes hundreds of thousands of tokens to the cache again; a compaction writes a summary of some tens of
thousands instead, and the one recorded went straight on with its work. A few compactions are the cheap point between
one session that carries everything and a chain of many that each start over. Past ADVISE tokens the wrappers tell
the task how large it has grown and what to put in its notes before the summary (notice), at most every TELL_EVERY
seconds; batches of images it hands to viewers do not fill its context at all (docs/LOOK.md).

Notes: <the task's folder>/notes.md is what one session leaves the next: what is settled, what was tried and
dropped, what comes next, what to watch. The orchestrator never writes it and never reads more of it than whether
it exists; it is the task's memory, not a record to check.
"""
import json
import os
import time
from pathlib import Path

ADVISE = 200_000        # context tokens past which a task that runs as one session is told how large it has grown
BUDGET = 200_000        # context tokens past which a session is asked to hand over (four measured single sessions
STOP = 400_000          # averaged 450-510K a request); and past which its turn is ended for it
CHECK_EVERY = 60.       # seconds between two looks at a running task's context
TELL_EVERY = 600.       # seconds between two reminders to a task that is over its budget
ATTEMPT = 'OBJ_RETARGET_ATTEMPT'
HERE = Path(__file__).parent / 'prompts'


def read(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def plan(stage):
    return tuple(getattr(stage, 'legs', ()) or ())


def limits(settings):
    """(budget, stop) in tokens; None for one that is switched off."""
    given = (settings or {}).get('context') or {}
    budget, stop = given.get('budget', BUDGET), given.get('stop', STOP)
    if budget and stop and stop <= budget:
        raise ValueError(f'pipeline.json context: stop ({stop}) must be above budget ({budget})')
    return (int(budget) if budget else None), (int(stop) if stop else None)


COMPACT_ENV = 'CLAUDE_CODE_AUTO_COMPACT_WINDOW'     # the client's setting: the window its auto-compaction works to
COMPACT_RANGE = (100_000, 1_000_000)               # what the client accepts


def compact_at(settings, stage):
    """The context size (tokens) at which a Claude session of this stage's task is compacted by its client, or None:
    the stage's own (spec.Stage.compact), overridden by pipeline.json "context": {"compact_at": tokens for every stage
    that has one, or {stage id: tokens}}; 0 or null switches it off."""
    given = ((settings or {}).get('context') or {}).get('compact_at', ...)
    own = getattr(stage, 'compact', 0) or 0
    if isinstance(given, dict):
        value = given.get(stage.id, own)
    else:
        value = own if given is ... else (given if own else 0)
    if not value:
        return None
    value = int(value)
    if not COMPACT_RANGE[0] <= value <= COMPACT_RANGE[1]:
        raise ValueError(f'pipeline.json context.compact_at: {value} is outside {COMPACT_RANGE[0]}-{COMPACT_RANGE[1]} tokens')
    return value


def current(stage, attempt):
    """The leg an attempt is on, or None: a stage without legs, or an attempt started as one session (before legs:
    its record names none, and it stays one session)."""
    legs = plan(stage)
    return next((g for g in legs if g.id == attempt.get('leg')), None)


def following(stage, leg):
    legs = plan(stage)
    i = legs.index(leg)
    return legs[i + 1] if i + 1 < len(legs) else None


def last(stage, leg):
    return following(stage, leg) is None


def notes(run, sid, item):
    """Where the task keeps its notes: beside its own work (a video: its folder; else the batch's main folder)."""
    if run.stages[sid].scope == 'video':
        from .repair import current_session
        return current_session(run.root, item)[0].parent / 'notes.md'
    return run.root / 'main' / f'notes.{sid}.md'


# ---- what a leg still lacks
def video_gaps(run, item, leg):
    """A video's leg against its session (video_task): every stage the leg names is registered and current;
    hand_tracks: a whole-body fit that follows a chosen hand sequence has been asked for (its operation exists) or the
    sequence was handed to the session's settings."""
    from .repair import current_session
    session = current_session(run.root, item)[0]
    manifest = read(session / 'session.json')
    if not manifest:
        return [f'video_task 会话还没有建立（{session}）：先 video_task init']
    stages, found = manifest.get('stages', {}), []
    for name in leg.done:
        if name == 'hand_tracks':
            if not hand_tracks(session):
                found.append('还没有按选定的手轨迹起全身拟合：handseq 复查完以后，用后台作业跑 op humanfit（options.hand_tracks 写最后那一轮的目录）')
            continue
        state = stages.get(name, {}).get('status')
        if state != 'complete':
            found.append(f'{name} 还没有登记' if state is None else f'{name} 已失效（它的上游改了）：重做或 carry 后重新登记')
    return found


def follows_tracks(request):
    """A request (an operation, or a step's) asks for a whole-body fit that follows a hand sequence there is."""
    if not isinstance(request, dict):
        return False
    tracks = [(request.get('options') or {}).get('hand_tracks') if request.get('op') == 'humanfit' else None,
              (request.get('settings') or {}).get('hand_tracks')]
    tracks += [(a.get('options') or {}).get('hand_tracks') for a in request.get('actions') or []
               if isinstance(a, dict) and a.get('op') == 'humanfit']
    return any(t and Path(t).is_dir() for t in tracks)


def hand_tracks(session):
    """A hand sequence was chosen for the whole-body fit: the session's settings name one, a humanfit operation was
    asked to follow one, or a background job of the video was started that asks for it (the operation's folder
    appears only when the job gets its card: the task that just started it is done with its leg)."""
    session = Path(session)
    if follows_tracks(dict(settings=read(session / 'step_settings.json') or {})):
        return True
    if any(follows_tracks(read(request)) for request in session.glob('operations/*/request.json')):
        return True
    for command in session.parent.glob('jobs/*/command.json'):
        for arg in (read(command) or {}).get('argv') or []:
            if not isinstance(arg, str) or 'hand_tracks' not in arg and not arg.endswith('.json'):
                continue
            try:
                value = json.loads(arg) if arg.lstrip().startswith('{') else read(arg) if Path(arg).is_file() else None
            except ValueError:
                value = None
            if follows_tracks(value):
                return True
    return False


GAPS = dict(video=video_gaps)


def gaps(run, sid, item, leg):
    """What the leg's products still lack, in words the task can act on; [] when the leg is done."""
    return GAPS[sid](run, item, leg)


def first_open(run, sid, item, after=None):
    """The leg a new session is for: the first whose products are not all there (after leg `after`, when given), or
    the task's last. A task taken up again (a new attempt on work that got as far as its fourth leg) does not open a
    session for each leg already done."""
    legs = plan(run.stages[sid])
    rest = legs[legs.index(after) + 1:] if after is not None else legs
    for leg in rest[:-1]:
        if gaps(run, sid, item, leg):
            return leg
    return rest[-1]


# ---- the prompt of one leg
def section(run, stage, item, attempt, leg):
    """The part of a session's prompt that says which leg it is: its scope and what ends it (prompts/<stage>.<leg>.md),
    the notes, and what the earlier legs were."""
    legs = plan(stage)
    i = legs.index(leg)
    path = notes(run, stage.id, item)
    body = (HERE / f'{stage.id}.{leg.id}.md').read_text().format(notes=path, attempt=attempt['dir'], root=run.root, item=item)
    before = '；'.join(g.title for g in legs[:i]) or '（没有：这是第一段）'
    after = '；'.join(g.title for g in legs[i + 1:]) or '（没有：这是最后一段）'
    return (HERE / '_leg.md').read_text().format(n=i + 1, count=len(legs), title=leg.title, before=before, after=after,
                                                 notes=path, body=body.rstrip('\n'), budget_k=round((limits(run.settings)[0] or 0) / 1000))


def outcomes(folders):
    """The background jobs a session left running, as they ended (batch.jobs.outcome of each)."""
    from ..batch import jobs
    return [jobs.outcome(folder) for folder in folders if (Path(folder) / 'status.json').is_file()]


def opening(prompt, rows=(), why=None):
    """The one message that starts a session: read the prompt; then what a session that continues a task must know
    first (why it is a new session, how the jobs of the session before it ended)."""
    text = f'读取 {prompt}，严格按其中的要求执行'
    if why:
        text += '\n' + why
    if rows:
        text += '\n上一个会话结束时还在跑的后台作业已经结束：\n' + '\n'.join('- ' + json.dumps(r, ensure_ascii=False) for r in rows)
    return text


# ---- the budget of a running session
def watch(run, sid, item, attempt, now=None):
    """Look at a running task's context (at most every CHECK_EVERY seconds): past the budget, say so where the
    command wrappers read it (context.json in the attempt's folder); past the stop, return 'stop' (the caller ends the
    turn). Only for a task made of legs (its prompt taught it the notes) whose log reports each request."""
    stage = run.stages.get(sid)
    if stage is None:
        return None
    one_session = current(stage, attempt) is None
    budget, stop = (ADVISE, None) if one_session else limits(run.settings)
    agent = attempt.get('agent') or {}
    now = time.time() if now is None else now
    if not (budget or stop) or now - agent.get('context_checked', 0) < CHECK_EVERY:
        return None
    agent['context_checked'] = now
    from . import agents
    tokens = agents.context_tokens(agent.get('events'), agent.get('backend', 'codex'))
    if tokens is None:
        return None
    agent['context'] = tokens
    flag = Path(attempt['dir']) / 'context.json'
    if one_session:
        # A task that runs as one session is never cut. Past ADVISE it is told its size through the wrappers (notice):
        # a session cannot see its own context, and what it opens itself from here on is re-read on every request.
        if tokens >= ADVISE:
            flag.write_text(json.dumps(dict(advise=True, tokens=tokens, session=agent.get('events'), at=now,
                                            compact_at=compact_at(run.settings, stage),
                                            **({'notes': str(notes(run, sid, item))} if sid in GAPS else {}))))
        elif (read(flag) or {}).get('advise'):
            flag.unlink(missing_ok=True)          # compacted since: nothing to say until it has grown again
        return None
    if budget and tokens >= budget:
        if not flag.is_file() or (read(flag) or {}).get('session') != agent.get('events'):
            flag.write_text(json.dumps(dict(over=True, tokens=tokens, budget=budget, leg=attempt.get('leg'),
                                            notes=str(notes(run, sid, item)), session=agent.get('events'), at=now)))
    if stop and tokens >= stop:
        return 'stop'
    return None


def over(run, attempt):
    """The attempt's last session ended (or was ended) over its budget: what it does next starts a new session."""
    budget, _ = limits(run.settings)
    agent = attempt.get('agent') or {}
    if agent.get('cut'):
        return True
    if not budget:
        return False
    from . import agents
    tokens = agents.context_tokens(agent.get('events'), agent.get('backend', 'codex'))
    if tokens is not None:
        agent['context'] = tokens
    return tokens is not None and tokens >= budget


def clear(attempt):
    """A new session starts within its budget: the wrappers stop telling."""
    for name in ('context.json', 'context_told'):
        (Path(attempt['dir']) / name).unlink(missing_ok=True)


def notice(now=None, environ=None):
    """For the command wrappers (batch exec and job): the line to show a task whose session is over its budget, at most
    every TELL_EVERY seconds; None otherwise. The task's environment names its attempt."""
    folder = (os.environ if environ is None else environ).get(ATTEMPT)
    if not folder:
        return None
    flag = read(Path(folder) / 'context.json')
    if not flag or not (flag.get('over') or flag.get('advise')):
        return None
    now = time.time() if now is None else now
    told = Path(folder) / 'context_told'
    try:
        if now - float(told.read_text()) < TELL_EVERY:
            return None
    except (OSError, ValueError):
        pass
    try:
        told.write_text(str(now))
    except OSError:
        return None
    if flag.get('advise'):
        text = f"[流水线] 这个会话的上下文现在约 {round(flag['tokens'] / 1000)}K tokens，之后每次请求都要把它整段重读一遍。"
        if flag.get('compact_at'):
            text += (f"到约 {round(flag['compact_at'] / 1000)}K 时客户端会自动把前面的对话压缩成摘要、接着往下做："
                     '现在就把定下来的事实、试过不行的做法和下一步记进 ' + (flag.get('notes') or '你的 notes') +
                     '（摘要会丢细节，记录和 notes 不会）。')
        return text + ('读 JSON 只取要用的字段；能合并的命令和 Read 合成一次调用；一大批看板可以交给看图员（docs/LOOK.md）。')
    return (f"[流水线] 这个会话的上下文已经到预算（约 {round(flag['tokens'] / 1000)}K tokens，预算 {round(flag['budget'] / 1000)}K）："
            f"做完手头这一小步，把进展写进 {flag['notes']}（定下来的事实、试过不行的、下一步、要留意的），然后结束本轮。"
            '流水线会开一个新会话从 notes 接着做同一段，已登记的结果和后台作业都保留；继续拖下去，本轮会被直接结束。')
