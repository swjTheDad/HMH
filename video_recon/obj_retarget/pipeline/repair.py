"""Upstream repair: a video stage that finds a shared input wrong hands it back instead of delivering, and an
event-driven upstream review (T2) answers it (docs/design/STAGED_PIPELINE.md, upstream repair).

A blocked attempt writes A/outputs.json {"status": "blocked", "blocker": path, "report": path} with the blocker
(pipeline-blocker/v1, docs/VIDEO_TASK.md "Blocked"). blocker_problems holds it to its contract: whose session and
handoff, which requirement fails where, the evidence it rests on (files bound by sha256, a visual review actually
viewed), what was tried, and which inputs are suspected; the root cause may be unknown (requested_action diagnose).
A valid one makes the item blocked, not failed, and files a case (file_case) in the state's repairs.

The review of a case is a T2 model task in pipeline/stages/upstream_review/<case>/<n>/. It may diagnose (look, run
the tools, compare explanations) and then writes one choose decision on point 'resolution', its choice one of EXITS,
with the record the choice needs:
  edit               a reopen of one earlier stage: a model stage told why, or a computation with the edits it runs
                     (the asset: decisions.edit_problems); the loop stops the work that reads it and sends it back
  accept_limitation  an exception naming the limitation (affected, frames, unaffected, invalidated_by): a deviation
                     shown not to touch what the video must get right; the video continues in its session
  resume_video       a describe with the instructions: the video can do it with what it has (a tool, an option)
  waiting            a describe with waiting_for: what is missing (a capability, evidence), for whom; the case waits
Each case keeps the actions it ran and what each asked: the same reopen of the same base runs once, and a request
that two edits in a row carried without unblocking the video is not carried a third time (progress, not a count,
decides; MAX_EDITS is a wide bound behind that, extended like the reviews by a retry after a fix). A video blocked
again on a case (naming it, or one of its issues) continues that case.
"""
import hashlib
import json
import shutil
import time
from pathlib import Path

from . import progress
from .decisions import load, sha256

SCHEMA = 'pipeline-blocker/v1'
SUSPECTS = ('timeline', 'object', 'masks', 'scene', 'camera', 'human', 'mesh', 'asset', 'object_seed', 'observations',
            'perception')
REQUESTS = ('edit', 'diagnose')
EXITS = ('edit', 'accept_limitation', 'resume_video', 'waiting')
EDITABLE = ('asset',)          # computations a reopen can tell what to do differently (its edits); model stages: a why
MAX_EDITS = 6                   # edits of one case whatever they ask: the wide bound (review_problems refuses repeats)
MAX_REVIEWS = 4                 # reviews of one case; then it waits (a case answered again and again goes nowhere)
ANSWERED = ('applied', 'limited', 'resumed', 'superseded')
OPEN = ('queued', 'reviewing', 'quiescing')                 # a case at work
LIMITATION = ('affected', 'frames', 'unaffected', 'invalidated_by')


def read(path, default=None):
    """A JSON file's value; default when it is missing or not JSON (an agent's broken file is its problem, not the loop's)."""
    path = Path(path) if path else None
    try:
        return json.loads(path.read_text()) if path and path.is_file() else default
    except (OSError, ValueError):
        return default


def current_session(root, item):
    """(the video's current video_task session folder, bound(its current handoff) or None) from the batch: a new
    handoff gets a new folder (batch.prompts.revise)."""
    row = (read(Path(root) / 'batch.json') or {}).get('videos', {}).get(item, {})
    k = int(row.get('revision', 1) or 1)
    session = Path(root) / 'videos' / item / (f'r{k}' if k > 1 else '') / 'video_task'
    return session, (bound(row['handoff']) if row.get('handoff') and Path(row['handoff']).is_file() else None)


def bound(path):
    return dict(path=str(Path(path).resolve()), sha256=sha256(path))


def blocked(attempt):
    """The attempt says it is blocked (its outputs.json)."""
    return (read(Path(attempt['dir']) / 'outputs.json') or {}).get('status') == 'blocked'


def blocker_problems(root, item, out):
    """What keeps a blocked attempt's handoff package from its contract (empty: a valid package)."""
    found = []
    if out.get('delivery'):
        found.append('受阻的 outputs.json 不能带 delivery：受阻就是没有交付')
    if not out.get('report') or not Path(out['report']).is_file():
        found.append(f"outputs.json 的 report 不是存在的文件: {out.get('report')}")
    path = out.get('blocker')
    value = read(path) if path else None
    if not isinstance(value, dict):
        return found + [f'outputs.json 的 blocker 不是存在的 JSON 文件: {path}（格式见 docs/VIDEO_TASK.md 的“受阻交接”）']
    if value.get('schema') != SCHEMA:
        found.append(f'blocker 的 schema 是 {SCHEMA}')
    if value.get('video') != item:
        found.append(f"blocker 的 video 是 {item}，不是 {value.get('video')}")
    session = Path(value.get('session') or '')
    manifest = read(session / 'session.json') if value.get('session') else None
    if not manifest:
        found.append(f"blocker 的 session 不是一个 video_task 会话: {value.get('session')}")
    expected, current = current_session(root, item)
    if manifest and session.resolve() != expected.resolve():
        found.append(f'blocker 的 session 不是本视频当前的会话 {expected}：只交当前输入上的受阻')
    if manifest and current and manifest.get('input') != current:
        found.append('这个会话的 handoff 不是本视频当前的 handoff：只交当前输入上的受阻')
    handoff = value.get('handoff') if isinstance(value.get('handoff'), dict) else {}
    if not handoff.get('path') or not Path(handoff['path']).is_file() or handoff.get('sha256') != sha256(handoff['path']):
        found.append('blocker 的 handoff 要有 path 和它现在的 sha256')
    elif manifest and manifest.get('input') != dict(path=str(Path(handoff['path']).resolve()), sha256=handoff['sha256']) \
            and manifest.get('input') != handoff:
        found.append('blocker 的 handoff 不是这个会话初始化时用的那一份')
    if not str(value.get('stopped_before') or '').strip():
        found.append('blocker 的 stopped_before 写停在哪个阶段')
    if value.get('requested_action') not in REQUESTS:
        found.append(f'blocker 的 requested_action 是 {" 或 ".join(REQUESTS)}（不知道根因就写 diagnose）')
    evidence = [e if isinstance(e, dict) else {} for e in value.get('evidence') or []]
    ids = set()
    for e in evidence:
        p = Path(e.get('path') or '')
        if not e.get('id') or not p.is_file() or e.get('sha256') != sha256(p):
            found.append(f"evidence {e.get('id')}: 要有 id、存在的 path 和它现在的 sha256")
            continue
        ids.add(e['id'])
        if e.get('kind') == 'visual_review':
            found += visual_problems(e['id'], p)
    if not any(e.get('kind') in ('visual_review', 'tool_result') for e in evidence):
        found.append('evidence 至少要有一份实际看图的记录（visual_review）或工具结果（tool_result）')
    problems = [p if isinstance(p, dict) else {} for p in value.get('problems') or []]
    if not problems:
        found.append('blocker 的 problems 至少一条：哪条要求、哪些帧、看到了什么、怀疑哪些输入')
    issues = Path(root) / 'issues'
    for i, p in enumerate(problems):
        tag = f'problems[{i}]'
        issue = read(issues / f"{int(p.get('issue', -1)):04d}.json") if str(p.get('issue', '')).lstrip('-').isdigit() else None
        if not issue or issue.get('video') != item:
            found.append(f'{tag}: issue 要是本视频登记过的 issue 编号（batch issue 登记）')
        for key in ('requirement', 'observed'):
            if not str(p.get(key) or '').strip():
                found.append(f'{tag}: 缺 {key}')
        frames = p.get('frames')
        if not isinstance(frames, list) or not frames or not all(
                isinstance(r, list) and len(r) == 2 and all(isinstance(x, int) for x in r) and r[0] <= r[1] for r in frames):
            found.append(f'{tag}: frames 是 [[开始, 结束], ...]（闭区间，整数帧号）')
        suspects = p.get('suspected_inputs')
        if not isinstance(suspects, list) or not suspects or not set(suspects) <= set(SUSPECTS):
            found.append(f'{tag}: suspected_inputs 从 {", ".join(SUSPECTS)} 里选（可以多个）')
        refs = p.get('evidence_refs')
        if not isinstance(refs, list) or not refs or not set(refs) <= ids:
            found.append(f'{tag}: evidence_refs 列出它依据的 evidence id')
        if not p.get('resume_checks'):
            found.append(f'{tag}: resume_checks 写上游改完后要怎么核对这个问题')
    for i, a in enumerate(value.get('attempted') or []):
        a = a if isinstance(a, dict) else {}
        if not str(a.get('conclusion') or '').strip() or (a.get('result_ref') and a['result_ref'] not in ids):
            found.append(f'attempted[{i}]: 写 conclusion，result_ref 指向一条 evidence')
    if not value.get('attempted') and not str(value.get('why_not_attempted') or '').strip():
        found.append('attempted 为空时，why_not_attempted 说明为什么不用先试文档里的操作')
    return found


def visual_problems(eid, path):
    """A visual review: a JSON record of images actually viewed, each bound by its sha256."""
    try:
        review = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return [f'evidence {eid}: visual_review 是 JSON 看图记录']
    images = review.get('images') or []
    if review.get('actually_viewed') is not True or not images:
        return [f'evidence {eid}: visual_review 要 actually_viewed: true 并列出看过的 images']
    return [f'evidence {eid}: 看过的图 {i.get("path")} 不在或已改' for i in images
            if not Path(i.get('path') or '').is_file() or i.get('sha256') != sha256(i['path'])]


def matching_case(run, item, blocker):
    """The open case a blocker continues: the one it names, else one sharing an issue with it, else (unless a problem
    says new: true) the video's latest answered case: a video blocked again after an answer is on the same problem
    until it says otherwise, whatever issue it filed this time (its edit budget is not reset by a new issue number)."""
    repairs = run.state.get('repairs', {})
    issues = {int(p['issue']) for p in blocker['problems']}
    named = {p.get('case') for p in blocker['problems']} - {None}
    mine = [c for c in repairs.values() if c['video'] == item and c['status'] != 'resolved']
    case = next((c for c in mine if c['id'] in named), None) or next((c for c in mine if set(c['issues']) & issues), None)
    if case is None and not any(p.get('new') for p in blocker['problems']):
        answered = [c for c in mine if c['status'] in ANSWERED]
        case = answered[-1] if answered else None
    return case


def file_case(run, item, attempt, out):
    """The case a valid blocked attempt files or continues (matching_case). The blocker is copied next to the case (the
    issue files can change later)."""
    blocker = read(out['blocker'])
    repairs = run.state.setdefault('repairs', {})
    issues = sorted({int(p['issue']) for p in blocker['problems']})
    case = matching_case(run, item, blocker)
    if case is None:
        cid = f'case{len(repairs) + 1}'
        case = repairs[cid] = dict(id=cid, video=item, issues=[], blockers=[], attempts=[], edits=0, actions=[],
                                   status='queued', created=time.time())
    folder = run.folder / 'stages' / 'upstream_review' / case['id']
    folder.mkdir(parents=True, exist_ok=True)
    k = len(case['blockers']) + 1
    copy = folder / f'blocker_{k}.json'
    shutil.copyfile(out['blocker'], copy)
    for i in issues:
        source = run.root / 'issues' / f'{i:04d}.json'
        if source.is_file():
            shutil.copyfile(source, folder / f'issue_{i:04d}_{k}.json')
    case['issues'] = sorted(set(case['issues']) | set(issues))
    case['blockers'].append(dict(bound(copy), source=str(Path(out['blocker']).resolve()), attempt=attempt['n'],
                                 report=out.get('report'), session=blocker.get('session')))
    case['status'], case['waiting_for'] = 'queued', None
    return case


def review_problems(run, case, attempt):
    """What the review attempt still lacks (empty: its resolution can run). Returns (problems, resolution)."""
    folder = Path(attempt['dir'])
    records, found = load(folder / 'decisions')
    if not (folder / 'summary.json').is_file():
        found.append('A/summary.json 缺：一页以内的摘要（看了什么、诊断做了什么、选了哪个出口、为什么）')
    rows = [r for r in records if r.get('point') == 'resolution' and r.get('kind') == 'choose']
    if len(rows) != 1:
        return found + ['写且只写一条 point=resolution 的 choose 决策（choice 是 ' + '、'.join(EXITS) + ' 之一）'], None
    choice = rows[0].get('choice')
    if choice not in EXITS:
        return found + [f'resolution 的 choice 是 {"、".join(EXITS)} 之一'], None
    resolution = dict(choice=choice, decision=rows[0])
    if choice == 'edit':
        reopens = [r for r in records if r.get('kind') == 'reopen']
        if len(reopens) != 1:
            return found + ['edit 要一条 reopen 决策：target 是要重做的那个更早的阶段'], None
        target = (reopens[0].get('target') or {}).get('stage')
        before = run.order[:run.order.index('video')] if 'video' in run.order else run.order
        if target not in before:
            found.append(f'reopen 的 target 是主准备的一个阶段：{", ".join(before)}')
        elif run.stages[target].run == 'compute' and target not in EDITABLE:
            found.append(f'{target} 是计算阶段，原样重算结果不变；现在能带编辑重做的只有 {", ".join(EDITABLE)}。'
                         '修不了就选 waiting，写清缺什么能力')
        elif run.stages[target].run == 'compute' and not reopens[0].get('edits'):
            found.append(f'重开 {target} 要带 edits（docs/ASSET_FIT.md：opening 或部件计划）')
        if case['edits'] >= case.get('edit_budget', MAX_EDITS):
            found.append(f'这个 case 已经改了 {case["edits"]} 次（上限 {case.get("edit_budget", MAX_EDITS)}）：'
                         '选 accept_limitation、resume_video 或 waiting')
        resolution.update(reopen=reopens[0], target=target)
        if any((e or {}).get('kind') == 'plan' for e in reopens[0].get('edits') or []) and target == 'asset':
            openings = [e for e in (current_outputs(run, 'asset').get('edits') or []) if e.get('kind') == 'opening']
            if openings:
                found.append(f'当前资产有 {len(openings)} 个开口；部件计划从生成的网格重做，会丢掉它们。'
                             '改形状和开口不能一次做：选 waiting 写清楚，或者只用开口')
        if not found and action(run, reopens[0], attempt.get('inputs', {}).get(target)) in case['actions']:
            found.append('同样的重开已经在同一版输入上执行过：要么带新的编辑或理由，要么选别的出口')
        elif not found and (case.get('requests') or [])[-2:] == [progress.request(reopens[0])] * 2:
            found.append('同样的编辑请求已经连续执行了两次，视频还是受阻：再执行一次也不会不同。'
                         '带新的编辑或新的证据，或者选 accept_limitation、resume_video、waiting')
    elif choice == 'accept_limitation':
        rows = [r for r in records if r.get('kind') == 'exception']
        limitation = (rows[0].get('limitation') if rows else None) or {}
        if len(rows) != 1 or any(limitation.get(k) in (None, '', [], {}) for k in LIMITATION):
            found.append('accept_limitation 要一条 exception 决策，带 limitation：' + '、'.join(LIMITATION) +
                         '（偏差在哪、哪些帧、不影响哪些验收命题、什么情况下失效）')
        resolution.update(record=rows[0] if rows else None)
    else:
        key = 'instructions' if choice == 'resume_video' else 'waiting_for'
        rows = [r for r in records if r.get('kind') == 'describe' and (r.get('content') or {}).get(key)]
        if len(rows) != 1:
            found.append(f'{choice} 要一条 describe 决策，content 里写 {key}')
        resolution.update(record=rows[0] if rows else None)
    return found, resolution


def current_outputs(run, sid, item='batch'):
    """outputs.json of a stage item's last attempt ({} when none)."""
    attempts = run.state['stages'].get(sid, {}).get('items', {}).get(item, {}).get('attempts')
    return read(Path(attempts[-1]['dir']) / 'outputs.json', {}) if attempts else {}


def action(run, reopen, base=None):
    """The identity of a reopen: its stage, what it carries and the base it applies to (the attempts the review saw;
    by default that stage's last attempts)."""
    target = reopen['target']['stage']
    base = base or inputs(run).get(target, [])
    what = dict(stage=target, scope=reopen['target'].get('scope'), edits=reopen.get('edits'),
                why=None if reopen.get('edits') else reopen.get('why'), base=base)
    return hashlib.sha256(json.dumps(what, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def repeat_problems(run, item, attempt):
    """A video that continued in its session after an answer (accept_limitation, resume_video) and blocks again on the
    same case must bring evidence the case has not seen (a file it did not cite before): the same evidence reworded is
    the answer not followed."""
    out = read(Path(attempt['dir']) / 'outputs.json') or {}
    blocker = read(out.get('blocker')) or {}
    case = matching_case(run, item, blocker) if blocker.get('problems') else None
    if not case or case['status'] not in ('limited', 'resumed'):
        return []
    seen = set()
    for b in case['blockers']:
        seen |= {e.get('sha256') for e in (read(b['path']) or {}).get('evidence', [])}
    if {e.get('sha256') for e in blocker.get('evidence', [])} <= seen:
        return [f"{case['id']} 已经答复（{case['status']}）；这次交接包的证据都是它看过的：按答复做，"
                '答复不够时，带上新的证据（新的看图记录或工具结果）说明为什么，再交']
    return []


def inputs(run):
    """The main preparation a review sees: per stage before the video stage, its items' last attempt folders."""
    before = run.order[:run.order.index('video')] if 'video' in run.order else run.order
    return {sid: sorted(r['attempts'][-1]['dir'] for r in run.state['stages'].get(sid, {}).get('items', {}).values() if r['attempts'])
            for sid in before}


def decision_file(folder, kind):
    """The first decisions/*.json of a folder holding a record of that kind."""
    for path in sorted(Path(folder).glob('*.json')):
        rows = read(path, [])
        if any(r.get('kind') == kind for r in (rows if isinstance(rows, list) else [rows])):
            return path
    raise ValueError(f'no {kind} decision in {folder}')


def bind(run, case, attempt, resolution):
    """The edit a review chose, bound to what it applies to: repair_apply.json in the review's folder names the case,
    the reopen decision, its action and the base (the target stage's attempts the review saw); the stage that runs the
    edit takes that base, not whatever attempt came last (compute.asset_replay). Returns the case's pending edit."""
    target = resolution['target']
    base = attempt.get('inputs', {}).get(target) or inputs(run)[target]          # what the review saw
    source = decision_file(Path(attempt['dir']) / 'decisions', 'reopen')
    frozen = Path(attempt['dir']) / 'frozen' / 'reopen.json'                   # the decision as approved: what was
    frozen.parent.mkdir(exist_ok=True)                                          # validated runs, not the file as it
    frozen.write_text(json.dumps(resolution['reopen'], indent=1, ensure_ascii=False))   # is by now
    value = dict(schema='pipeline-repair-apply/v1', case=case['id'], review=attempt['n'], target=target,
                 decision=str(frozen), decision_sha256=sha256(frozen), approved_from=str(source),
                 files=edit_files(json.loads(frozen.read_text())), action=action(run, resolution['reopen'], base), base=base)
    path = Path(attempt['dir']) / 'repair_apply.json'
    path.write_text(json.dumps(value, indent=1, ensure_ascii=False))
    return dict(target=target, decision=value['decision'], action=value['action'], review=attempt['n'], apply=str(path),
                request=progress.request(resolution['reopen']))


def edit_files(rows):
    """{path: sha256} of every file an approved reopen's edits name (a request, a solution, a patch record, its review, a
    plan): what the edit is bound to, checked again where it runs (unchanged_files)."""
    out = {}
    for r in rows if isinstance(rows, list) else [rows]:
        for e in (r or {}).get('edits') or []:
            for v in (e or {}).values():
                if isinstance(v, str) and len(v) < 4096 and Path(v).is_file():
                    out[str(Path(v))] = sha256(v)
    return out


def unchanged_files(decision):
    """Problems when a bound reopen (repair_apply.json beside its folder) or a file its edits name changed since it was
    approved; [] for a reopen no repair bound."""
    value = read(Path(decision).parent.parent / 'repair_apply.json') if decision else None
    if not value or not value.get('decision_sha256'):
        return []
    out = [] if sha256(decision) == value['decision_sha256'] else [f'{decision} changed since it was approved']
    return out + [f'{p} changed since the edit was approved' for p, h in (value.get('files') or {}).items()
                  if not Path(p).is_file() or sha256(p) != h]


def applied_base(decision):
    """The base attempt folder a repair bound its edit to (repair_apply.json next to the decision's folder), or None."""
    value = read(Path(decision).parent.parent / 'repair_apply.json') if decision else None
    return value['base'][0] if value and value.get('base') else None


def jobs_alive(root, video, fresh=60., owner=None):
    """The background jobs of a video (its folder and the folders of its later input revisions) still at work: their
    runner or their command alive, whatever the status file says (a runner records stopped before its child has
    exited), or queued within `fresh` seconds (its runner has not written its pid yet). owner: only the jobs a model
    task started (the attempt folder batch.jobs.start recorded from the task's environment), among the main
    conversation's jobs and, with a video, that video's."""
    from ..batch.jobs import alive
    folders = [Path(root, 'main')] if owner else []
    if video:
        folders += [Path(root, 'videos', video), *sorted(Path(root, 'videos', video).glob('r[0-9]*'))]
    out = []
    for folder in folders:
        for path in folder.glob('jobs/*/status.json'):
            value = read(path, {}) or {}
            if owner and value.get('owner') != owner:
                continue
            running = any(value.get(k) and alive(value[k]) for k in ('pid', 'runner'))
            starting = value.get('state') == 'queued' and not value.get('runner') and time.time() - value.get('created', 0) < fresh
            if running or starting:
                out.append(path.parent)
    return out
