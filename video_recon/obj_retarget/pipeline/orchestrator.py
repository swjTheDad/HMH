"""The loop that runs a task's stages: computes as subprocesses, judgments as model tasks, each checked before the
next stage starts. Deterministic: it decides nothing a model should, and a model decides nothing it can check.

Every stage item (the batch, or one video) moves pending -> running -> accepted, or failed. A model task whose
output the check refuses is told what is missing and continues in its session; one that fails on the interface
resumes after a wait (agents.RETRY_MINUTES). A stage with audit is reviewed by T3 after it is accepted; a rejection
sends T2 the auditor's reasons once. Accepted reopen decisions send the named earlier stage and everything after it
back to pending; so does an item that cannot pass and says why with a reopen decision, instead of failing: a stage
whose inputs are wrong cannot finish until they are redone.

Limits follow progress, not counts (progress.py). A send-back is refused, and its item fails, only when it repeats
one already carried out on the same version of what it asks, when the same request survived two redos, or when two
redos left the stage's product unchanged; MAX_REOPENS is a wide bound behind that. Send-backs are kept per pair of
stages and video: a reopen that names one video of a per-video stage sends back that video's item alone, and counts
for it alone. Retry after a fix forgets a failed item's send-backs; redoing an earlier stage forgets those asked of
the stages after it (they work on new inputs). A model task fails after MAX_ROUNDS check rounds in a row that leave the
same gaps (ROUND_LIMIT rounds of any kind); a turn that ends while a background job of the task still runs is no
round: the task is woken in its session when the job has ended. Stages over budget are flagged once (state warnings
and a batch issue), never killed; a send-back starts a stage's budget again. A run that stopped continues with retry
(after a fix), then the loop again.

A task made of legs (spec.Stage.legs, legs.py) is a chain of sessions: a turn that ends before the task's last leg
is checked against its leg's own products; a finished leg starts the next in a new session, and a session over its
context budget hands the same leg to a new one (no check round; at once, told which of its jobs still run: it did not
end to wait for them). The last leg ends on the stage's check as before.

A video stage that finds a shared input wrong may end blocked instead of delivering (repair.py): a valid handoff
package makes the item blocked, not failed, and files a case; the upstream review of the case (a T2 model task outside
the stage table) answers it, and the loop runs the answer: an edit stops the work that reads the stage it reopens and
sends that stage back; an accepted limitation or a resume continues the video in its session; waiting leaves the case
open. A loop with nothing left to run but blocked videos and waiting cases finishes (awaiting the upstream).
"""
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

from dataclasses import replace as dc_replace
from . import accept, agents, legs, progress, prompts, repair
from .decisions import problems as record_problems
from .spec import CONCURRENCY, MAIN_PREP, descendants, table

MAX_ROUNDS = 3    # check rounds in a row that leave a model task's output with the same gaps, before the item fails
ROUND_LIMIT = 12  # check rounds of one model task whatever they fixed: the wide bound
MAX_REOPENS = 8   # times one stage sends the same earlier stage (the same video's) back whatever it asks: the wide bound
MAX_SESSIONS = 24 # sessions of one leg of a task (legs.py): wide bound for multi-board visual legs on Gemini/Claude
ATTEMPT = 'OBJ_RETARGET_ATTEMPT'   # a model task's environment names its attempt; the jobs it starts carry it (batch.jobs)
REPO = Path(__file__).resolve().parents[2]


def read(path, default=None):
    path = Path(path)
    return json.loads(path.read_text()) if path.is_file() else default


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=1, ensure_ascii=False))
    tmp.replace(path)
    return str(path)


class Run:
    def __init__(self, batch, stages=MAIN_PREP):
        self.root = Path(batch).resolve()
        self.folder = self.root / 'pipeline'
        self.batch = read(self.root / 'batch.json')
        self.settings = read(self.folder / 'pipeline.json')
        if not self.batch or not self.settings:
            raise ValueError(f'{self.root}: not a batch with pipeline.json (pipeline init first)')
        if self.settings.get('frozen_assets'):
            frozen_ids = {'object', 'scene', 'mesh', 'asset'}
            adapted = []
            for s in stages:
                if s.id == 'scene':
                    adapted.append(dc_replace(s, title='P5 增量相机配准（冻结共享场景）', run='compute',
                                              tier=None, points=(), audit=False, may_reopen=()))
                elif s.id == 'seeds_review':
                    adapted.append(dc_replace(s, may_reopen=tuple(x for x in s.may_reopen if x not in frozen_ids)))
                else:
                    adapted.append(s)
            stages = tuple(adapted)
        self.stages, self.order = table(stages), [s.id for s in stages]
        self.state = read(self.folder / 'state.json') or dict(schema='pipeline-state/v1', batch=str(self.root),
                                                                stages={}, warnings=[])
        self.procs = {}

    # ---- bookkeeping
    def videos(self):
        return sorted(self.batch['videos'])

    def frozen_lock(self):
        path = self.settings.get('frozen_assets')
        return read(path) if path else None

    def active_videos(self):
        """In frozen-assets mode, intersect with survivors after `scene` registration and after `seeds` depth."""
        base = self.videos()
        if not self.settings.get('frozen_assets'):
            return base
        pool = set(base)
        scene_out = self.outputs('scene')
        if scene_out.get('accepted_videos') is not None:
            pool &= set(scene_out['accepted_videos'])
        seeds_out = self.outputs('seeds')
        if seeds_out.get('accepted_videos') is not None:
            pool &= set(seeds_out['accepted_videos'])
        elif seeds_out.get('handoffs'):
            pool &= set(seeds_out['handoffs'].keys())
        return [v for v in base if v in pool]

    def items(self, sid):
        """A stage's items: 'batch', or its videos: every video, or those pipeline.json names for it ("items":
        {stage: [video, ...]}, e.g. a pilot of a few)."""
        if self.stages[sid].scope != 'video':
            return ['batch']
        pool = self.active_videos() if sid == 'video' else self.videos()
        chosen = self.settings.get('items', {}).get(sid)
        if chosen and not set(chosen) <= set(self.videos()):
            raise ValueError(f'{sid}: items not in the batch: {sorted(set(chosen) - set(self.videos()))}')
        if chosen:
            return [v for v in chosen if v in set(pool)]
        return pool

    def entry(self, sid):
        entry = self.state['stages'].setdefault(sid, dict(items={}))
        for item in self.items(sid):
            entry['items'].setdefault(item, dict(status='pending', attempts=[]))
        return entry

    def accepted(self, sid):
        entry = self.state['stages'].get(sid)
        return bool(entry) and all(i['status'] == 'accepted' for i in entry['items'].values()) and \
            entry.get('apply', {}).get('status', 'accepted') == 'accepted'

    def outputs(self, sid, item='batch'):
        """The accepted outputs of a stage item (its last attempt's outputs.json). A video stage with an apply step
        has its batch outputs in the apply's."""
        entry = self.state['stages'].get(sid, {})
        if item == 'batch' and entry.get('apply', {}).get('attempts'):
            return read(Path(entry['apply']['attempts'][-1]['dir']) / 'outputs.json', {})
        attempts = entry.get('items', {}).get(item, {}).get('attempts')
        return read(Path(attempts[-1]['dir']) / 'outputs.json', {}) if attempts else {}

    def new_attempt(self, sid, item, record):
        """A new attempt in a folder of its own: its number is past every folder there (one a loop that stopped before it
        saved its state left behind stays that run's)."""
        parent = self.folder / 'stages' / sid / item
        taken = [int(p.name) for p in parent.glob('[0-9]*') if p.name.isdigit()] if parent.is_dir() else []
        record['attempts'].append(dict(n=max([len(record['attempts'])] + taken) + 1, started=time.time()))
        folder = parent / str(record['attempts'][-1]['n'])
        (folder / 'decisions').mkdir(parents=True, exist_ok=True)
        record['attempts'][-1]['dir'] = str(folder)
        return record['attempts'][-1]

    def warn(self, text):
        """Once per text: into the state's warnings and the batch's issues."""
        if text not in self.state['warnings']:
            self.state['warnings'].append(text)
            self.issue(text)

    def issue(self, text):
        subprocess.run([sys.executable, '-B', '-m', 'obj_retarget.batch', 'issue', str(self.root), '--title', text[:120],
                            '--details', text, '--severity', 'friction'], env=self.env(), capture_output=True)

    def env(self):
        return dict(os.environ, PYTHONPATH=f"{REPO}{os.pathsep}{os.environ.get('PYTHONPATH', '')}")

    def save(self):
        self.state['updated'] = time.time()
        write(self.folder / 'state.json', self.state)

    # ---- starting work
    def compute(self, sid, item, attempt, step=None):
        log = open(Path(attempt['dir']) / 'compute.log', 'a')
        proc = subprocess.Popen([sys.executable, '-B', '-m', 'obj_retarget.pipeline', 'compute', str(self.root), step or sid,
                                 '--item', item, '--attempt', attempt['dir']], stdin=subprocess.DEVNULL, stdout=log,
                                stderr=subprocess.STDOUT, env=self.env(), cwd=str(REPO), start_new_session=True)
        attempt['compute'] = dict(pid=proc.pid)
        write(Path(attempt['dir']) / 'launch.json', dict(kind='compute', run=attempt['compute'], at=time.time()))
        self.procs[(sid, item, step or 'compute')] = proc

    def agent_model(self, sid, kind, tier, continued=None, leg=None):
        """The backend, model and effort of a model task (None: its tier's spec.TIERS): pipeline.json's "stage_agents"
        entry for its stage (the stage's own task; an upstream review's key is upstream_review; an audit follows its
        tier), over its "tiers" entry, over spec.TIERS (agents.model). A leg of a task made of legs may have an entry
        of its own, "<stage>.<leg>" (each leg is a new session, so each can run on what suits its work); it applies
        over the stage's. A task that continues a session stays on that session's backend, with its model and effort:
        a changed backend applies from the next new session."""
        named = self.settings.get('stage_agents') or {}
        if kind == 'agent' and leg and named.get(f'{sid}.{leg}'):
            named = dict(named, **{sid: dict(named.get(sid) or {}, **named[f'{sid}.{leg}'])})
        config = agents.model(tier, self.settings.get('tiers'), sid if kind == 'agent' else None, named)
        if continued and continued.get('backend', 'codex') != config['backend']:
            config = dict(backend=continued.get('backend', 'codex'), model=continued['model'], effort=continued['effort'])
        return None if config == agents.model(tier) else config

    def check_models(self):
        """Every model task's backend, model and effort resolve, and stage_agents names only stages (a misspelt stage
        would quietly run on its tier's backend)."""
        of_legs = {f'{s.id}.{g.id}' for s in self.stages.values() for g in legs.plan(s)}
        unknown = set(self.settings.get('stage_agents') or {}) - set(self.order) - {'upstream_review'} - of_legs
        if unknown:
            raise ValueError(f'pipeline.json stage_agents: no such stage or leg {sorted(unknown)}')
        for s in self.stages.values():
            if s.run == 'agent':
                self.agent_model(s.id, 'agent', s.tier)
                for g in legs.plan(s):
                    self.agent_model(s.id, 'agent', s.tier, leg=g.id)
        self.agent_model('upstream_review', 'agent', 'T2')
        self.agent_model('audit', 'audit', 'T3')
        legs.limits(self.settings)
        unchecked = [s.id for s in self.stages.values() if legs.plan(s) and s.id not in legs.GAPS]
        if unchecked:
            raise ValueError(f'stages with legs but nothing that checks a leg\'s products (legs.GAPS): {unchecked}')

    def agent(self, sid, item, attempt, tier, prompt, kind='agent', thread=None, message=None):
        message = message or f'读取 {prompt}，严格按其中的要求执行'
        folder = Path(attempt['dir']) / ('audit' if kind == 'audit' else '')
        config = self.agent_model(sid, kind, tier, attempt.get(kind) if thread else None,     # pipeline.json's models
                                  leg=attempt.get('leg') if kind == 'agent' else None)
        if not thread:
            prompts.backend_rules(prompt, (config or agents.model(tier))['backend'])
            if kind == 'agent':
                legs.clear(attempt)               # a new session starts within its context budget
        env = {ATTEMPT: str(attempt['dir'])}
        window = legs.compact_at(self.settings, self.stages[sid]) if kind == 'agent' and sid in self.stages else None
        if window:                                # the client compacts this task's session at the stage's size
            env[legs.COMPACT_ENV] = str(window)
        run, proc = agents.launch(tier, folder, message, REPO, thread, env=env, add_dirs=[str(self.root)],
                                  **({'config': config} if config else {}))
        before = attempt.get(kind, {})
        attempt[kind] = dict(run, prompt=str(prompt), rounds=before.get('rounds', 0), failures=before.get('failures', 0),
                             **{k: before[k] for k in ('stalled', 'lacking') if k in before})
        write(Path(attempt['dir']) / f'launch_{kind}.json', dict(kind=kind, run=attempt[kind], at=time.time()))
        self.procs[(sid, item, kind)] = proc

    def launch(self, sid, item, attempt):
        """Start an attempt's work (a computation or the stage's model task), its launch record written right after."""
        stage = self.stages[sid]
        if stage.run == 'compute':
            if sid == 'scene' and self.settings.get('frozen_assets'):
                self.compute(sid, item, attempt, step='attach_scene')
            else:
                self.compute(sid, item, attempt)
        else:
            if legs.plan(stage) and (self.settings.get('context') or {}).get('legs', False):
                attempt['leg'] = legs.first_open(self, sid, item).id      # a chain of sessions: from the first leg not done
                attempt['legs'] = [dict(leg=attempt['leg'], started=time.time(), sessions=1)]
            self.agent(sid, item, attempt, stage.tier, prompts.render(self, stage, item, attempt))

    def adopt(self, sid, item, attempt):
        """An attempt saved while it was being started (the loop stopped then): the worker its launch record names is
        taken over; with no record, nothing started, and it starts now. True when it was an attempt being started."""
        if not attempt.get('launching'):
            return False
        folder = Path(attempt['dir'])
        if self.stages[sid].run == 'compute':
            record = read(folder / 'launch.json') or read(folder / 'worker.json')      # the worker registers first
            if record:
                attempt['compute'] = record.get('run') or dict(pid=record['pid'])
            elif time.time() - attempt.get('started', 0) < 30:
                return True                                   # starting: looked at again on the next step
            else:
                self.launch(sid, item, attempt)
        else:
            record = read(folder / 'launch_agent.json')
            run = record['run'] if record else agents.started_run(folder)
            if run == 'starting':
                return True
            if run:
                attempt['agent'] = dict(run, prompt=run.get('prompt', str(folder / 'prompt.md')),
                                        rounds=run.get('rounds', 0), failures=run.get('failures', 0))
            else:
                self.launch(sid, item, attempt)
        attempt.pop('launching', None)
        return True

    def start(self, sid, item):
        stage, record = self.stages[sid], self.entry(sid)['items'][item]
        attempt = self.new_attempt(sid, item, record)
        record['status'] = 'running'
        self.entry(sid).setdefault('started', time.time())
        kept = self.kept_mesh(record) if sid == 'mesh' and not self.reopened_itself(sid) else None
        if not kept and self.settings.get('frozen_assets'):
            lock = self.frozen_lock()
            if sid == 'object':
                obj_doc = read(lock['upstream']['object_outputs'])
                kept = dict(obj_doc, frozen_from=lock['upstream']['object_outputs'])
            elif sid == 'mesh':
                kept = dict(mesh=lock['upstream']['canonical_mesh'], given=True, frozen=True)
            elif sid == 'seeds_review' and self.settings.get('auto_approve_seeds_on_frozen'):
                kept = dict(auto_approved=True, frozen=True)
        if kept:
            # init gave the object's mesh, or one was accepted before a stage before it was redone: it carries over (a
            # reopen of the mesh itself redoes it, from that mesh)
            write(Path(attempt['dir']) / 'outputs.json', kept)
            self.accept(sid, item, record, attempt)
            return
        attempt['launching'] = True       # the intent is saved before the worker exists: a loop that stops in between
        self.save()                       # adopts it (its launch record) or starts it, never a second one (adopt)
        self.launch(sid, item, attempt)
        attempt.pop('launching', None)
        self.save()

    def kept_mesh(self, record):
        """outputs for a mesh stage reset by an earlier stage: its latest accepted mesh (whatever made it: given, generated,
        or redone at a review's request), else the one init gave; None: generate one."""
        for attempt in reversed(record['attempts'][:-1]):
            out = read(Path(attempt['dir']) / 'outputs.json', {}) if attempt.get('finished') else {}
            if out.get('mesh') and Path(out['mesh']).is_file():
                return dict(out, carried_from=attempt['dir'])
        return dict(mesh=self.settings['mesh'], given=True) if self.settings.get('mesh') else None

    def reopened_itself(self, sid):
        """The last reset of the stage was a reopen naming it (not one of a stage before it, which resets it too)."""
        reasons = self.state['stages'].get(sid, {}).get('reopened', [])
        rows = read(reasons[-1], []) if reasons and Path(str(reasons[-1])).is_file() else []
        return any(r.get('kind') == 'reopen' and (r.get('target') or {}).get('stage') == sid
                   for r in (rows if isinstance(rows, list) else [rows]))

    def running(self, tier):
        """Model tasks of this tier at work now."""
        n = 0
        for entry in self.state['stages'].values():
            for record in entry['items'].values():
                kind = {'running': 'agent', 'auditing': 'audit'}.get(record['status'])
                n += bool(kind and record['attempts'][-1].get(kind, {}).get('tier') == tier)
        for case in self.state.get('repairs', {}).values():          # upstream reviews at work
            n += case['status'] == 'reviewing' and case['attempts'][-1].get('agent', {}).get('tier') == tier
        return n

    # ---- watching work
    def finished_compute(self, sid, item, attempt, step='compute'):
        proc = self.procs.get((sid, item, step))
        if proc is not None:
            if proc.poll() is None or agents.group_alive(proc.pid):     # its children still at work: not finished
                return None
            return proc.returncode
        if agents.group_alive(attempt['compute']['pid']):
            return None
        return read(Path(attempt['dir']) / 'exit.json', {}).get('code', 1)

    def watch_agent(self, sid, item, record, attempt, kind):
        """Advance a model task: None while it works; 'done' when it finished its turn."""
        run = attempt[kind]
        status = agents.poll(run, self.procs.get((sid, item, kind)))
        if status == 'running':
            if kind == 'agent' and (run.get('cut') or legs.watch(self, sid, item, attempt) == 'stop'):
                # far over its context budget and told so: the turn is ended for it (asked harder on each step until
                # its processes are gone); its work is on disk, and what comes next starts a new session (go_on)
                run.setdefault('cut', time.time())
                self.halt(run, f'{sid}/{item} (over its context stop)')
            return None
        if run.get('cut'):
            return 'done'
        if status == 'completed':
            waiting=Path(attempt['dir'])/'await.json'
            if sid=='video' and kind=='agent' and waiting.is_file():
                from ..video_task.contract import bound
                from ..video_task.wake import ready
                identity=bound(waiting)['sha256']
                if identity not in attempt.get('awaited',[]):
                    try:
                        completed=ready(waiting)
                    except (ValueError,OSError,KeyError) as error:
                        completed=dict(error=str(error),await_file=str(waiting))
                    if completed is None:return None
                    attempt.setdefault('awaited',[]).append(identity)
                    message='后台计算已结束，继续同一任务；先看返回的决定材料（完整内容在 packet 和 log 文件里），不必查询作业状态。\n'+json.dumps(completed,ensure_ascii=False)
                    self.go_on(sid,item,attempt,message)
                    for field in ('rounds','failures'):
                        attempt[kind][field]=run[field]
                    return None
            return 'done'
        if run['failures'] >= len(agents.RETRY_MINUTES):
            attempt['problems'] = [f'model task failed {run["failures"] + 1} times: {run.get("error")}']
            if sid in self.stages and self.edit_failed(sid, item, record, attempt, attempt['problems']):
                return None
            record['status'] = 'failed'
            self.warn(f'{sid}/{item}: {attempt["problems"][0]}')
            return None
        if 'retry_at' not in run:  # wait (at least until a usage limit lifts), then continue in the same session
            run['retry_at'] = max(time.time() + 60 * agents.RETRY_MINUTES[run['failures']], run.get('retry_after') or 0)
            return None
        if time.time() >= run['retry_at'] and run.get('thread'):
            failures = run['failures'] + 1
            message = f'上一轮因接口错误（{run.get("error")}）中断。从中断处继续，严格按 {run["prompt"]} 的要求执行。'
            self.agent(sid, item, attempt, run['tier'], run['prompt'], kind, run['thread'], message)
            attempt[kind]['failures'] = failures
        elif not run.get('thread'):  # it never started a session: start over
            self.agent(sid, item, attempt, run['tier'], run['prompt'], kind)
            attempt[kind]['failures'] = run['failures'] + 1
        return None

    def check(self, sid, item, attempt):
        stage = self.stages[sid]
        try:
            found = accept.problems(self, stage, item, attempt)
        except Exception as error:                                           # noqa: BLE001
            found = [f'验收检查读不了这次的产出（{type(error).__name__}: {error}）：按格式重写后再结束']
        attempt['problems'] = found
        write(Path(attempt['dir']) / 'acceptance.json', dict(problems=found, at=time.time()))
        return found

    def advance(self, sid, item):
        stage, record = self.stages[sid], self.entry(sid)['items'][item]
        attempt = record['attempts'][-1]
        if self.adopt(sid, item, attempt):
            return
        if record['status'] == 'running' and stage.run == 'compute':
            step = 'attach_scene' if (sid == 'scene' and self.settings.get('frozen_assets')) else 'compute'
            code = self.finished_compute(sid, item, attempt, step)
            if code is None:
                return
            found = self.check(sid, item, attempt) if code == 0 else [f'compute exited with {code}; see compute.log']
            if not found:
                return self.accept(sid, item, record, attempt)
            if len(record['attempts']) < 2:
                return self.start(sid, item)
            if self.edit_failed(sid, item, record, attempt, found):
                return
            record['status'] = 'failed'
            self.warn(f'{sid}/{item}: ' + '; '.join(found)[:400])
        elif record['status'] == 'running':
            if self.watch_agent(sid, item, record, attempt, 'agent') != 'done':
                return
            if attempt.get('parked') and self.jobs_at_work(sid, item, attempt):
                return self.overdue(sid, item, attempt)        # its turn ended on jobs that still run: nothing to check yet
            leg = self.open_leg(sid, item, attempt)
            if leg:                                            # before the task's last leg: the leg's own products
                found = legs.gaps(self, sid, item, leg)
                write(Path(attempt['dir']) / 'legs' / f'{leg.id}.json', dict(leg=leg.id, missing=found, at=time.time()))
                if not found:
                    return self.next_leg(sid, item, attempt, leg)
            else:
                found = self.check(sid, item, attempt)
                if not found and repair.blocked(attempt):
                    found = repair.repeat_problems(self, item, attempt)
                    if not found:
                        return self.block(sid, item, record, attempt)
                if not found:
                    if stage.audit:
                        record['status'] = 'auditing'
                        return self.agent(sid, item, attempt, 'T3', prompts.render_audit(self, stage, item, attempt), 'audit')
                    return self.accept(sid, item, record, attempt)
            run = attempt['agent']
            handed = bool(legs.current(stage, attempt)) and legs.over(self, attempt)
            # a session that ended over its context budget did not end to wait: its leg goes on in a new session at
            # once, told which of its jobs still run (the new one waits for those it needs; nothing waits for it idle)
            left = (self.jobs_at_work(sid, item, attempt)
                    if handed and not attempt.get('parked') and attempt['legs'][-1]['sessions'] < MAX_SESSIONS else [])
            if not left and self.parked(sid, item, attempt, found):
                return
            what = f'「{leg.title}」这一段还没做完' if leg else '这一阶段的验收还没通过'
            message = f'{what}，缺：\n' + '\n'.join(f'- {p}' for p in found) + f'\n补上后再结束（要求见 {run["prompt"]}）。'
            if handed:
                # its session ended over its context budget, as it was told to: the leg goes on in a new session.
                # No check round (it did not claim to be done); a leg that fills session after session is stuck
                row = attempt['legs'][-1]
                if row['sessions'] >= MAX_SESSIONS:
                    record['status'] = 'failed'
                    return self.warn(f'{sid}/{item}: leg {row["leg"]} filled {row["sessions"]} sessions without finishing: '
                                     + '; '.join(found)[:400])
                if left:
                    message += ('\n上一个会话结束时这些后台作业还在跑：' + '、'.join(Path(p).name for p in left)
                                + '。不要重新提交；先做不依赖它们的事，要用它们的结果时再用 job.sh wait 等。')
                return self.go_on(sid, item, attempt, message)
            # a round counts against the task only when it leaves the same gaps: one that fixed something is progress
            stalled = run.get('stalled', 0) + 1 if sorted(found) == run.get('lacking') else 1
            if stalled >= MAX_ROUNDS or run['rounds'] + 1 >= ROUND_LIMIT:
                if self.send_back(sid, item, attempt) or self.edit_failed(sid, item, record, attempt, found):
                    return
                record['status'] = 'failed'
                return self.warn(f'{sid}/{item}: still missing after {stalled} rounds that fixed nothing '
                                 f'({run["rounds"] + 1} rounds in all): ' + '; '.join(found)[:400])
            self.go_on(sid, item, attempt, message)
            attempt['agent'].update(rounds=run['rounds'] + 1, stalled=stalled, lacking=sorted(found))
        elif record['status'] == 'auditing':
            if self.watch_agent(sid, item, record, attempt, 'audit') != 'done':
                return
            verdict, reasons = accept.audit_verdict(Path(attempt['dir']) / 'audit' / 'decisions')
            if verdict == 'accept':
                return self.accept(sid, item, record, attempt)
            audits = attempt.setdefault('audits_rejected', 0) + 1
            attempt['audits_rejected'] = audits
            if audits > 1:
                if self.send_back(sid, item, attempt) or self.edit_failed(sid, item, record, attempt, reasons):
                    return
                record['status'] = 'failed'
                return self.warn(f'{sid}/{item}: the audit rejected it twice: ' + '; '.join(reasons)[:400])
            record['status'] = 'running'
            run = attempt['agent']
            message = '独立审核没有通过，理由：\n' + '\n'.join(f'- {r}' for r in reasons) + f'\n按 {run["prompt"]} 的要求处理后再结束。'
            self.agent(sid, item, attempt, run['tier'], run['prompt'], 'agent', run['thread'], message)

    def jobs_at_work(self, sid, item, attempt):
        """The background jobs of an attempt's model task that still run or wait for their card: the ones the batch
        tool tagged with the attempt (ATTEMPT in the task's environment), and for the video stage, whose task works in
        its video's own folder, every job of that video (a session from before the tag has none)."""
        found = repair.jobs_alive(self.root, item) if sid == 'video' else []
        video = item if sid in self.stages and self.stages[sid].scope == 'video' else None
        return sorted(set(found) | set(repair.jobs_alive(self.root, video, owner=str(attempt['dir']))))

    def parked(self, sid, item, attempt, found=()):
        """A model task whose turn ended without passing: True when that is no check round. Its background jobs still
        run: it waits for them (parked), however it started them. They have ended since it parked: it is woken in its
        session with how each ended (and what the check still lacks, `found`). Otherwise False: the check's gaps are
        its to fix."""
        run = attempt['agent']
        alive = self.jobs_at_work(sid, item, attempt)
        if alive:
            attempt.setdefault('parked', dict(since=time.time(), jobs=[]))
            attempt['parked']['jobs'] = sorted(set(attempt['parked']['jobs']) | {str(p) for p in alive})
            return True
        waited = attempt.pop('parked', None)
        if not waited:
            return False
        from ..batch import jobs
        rows = [jobs.outcome(folder) for folder in waited['jobs'] if (Path(folder) / 'status.json').is_file()]
        message = ('你结束上一轮时还在跑的后台作业已经结束（这一轮不算验收轮数）。先看结果，再接着做同一任务'
                   f'（要求见 {run["prompt"]}）：\n' + '\n'.join('- ' + json.dumps(r, ensure_ascii=False) for r in rows))
        if found:
            message += '\n验收目前还缺（做完后补上再结束）：\n' + '\n'.join(f'- {p}' for p in list(found)[:20])
        self.go_on(sid, item, attempt, message)
        return True

    # ---- a task as a chain of sessions (legs.py)
    def open_leg(self, sid, item, attempt):
        """The leg whose own products the attempt's turn is checked against: the one it is on, unless that is the task's
        last (the stage's acceptance is its check) or the task has written its outputs (delivered, or blocked on a
        shared input: either ends the task, whatever leg it was on)."""
        stage = self.stages.get(sid)
        leg = legs.current(stage, attempt) if stage else None
        if leg is None or legs.last(stage, leg) or (Path(attempt['dir']) / 'outputs.json').is_file():
            return None
        return leg

    def next_leg(self, sid, item, attempt, leg):
        """A finished leg: the next starts in a session of its own, with an empty context, once the jobs the finished
        one left running have ended (it starts on their results)."""
        alive = self.jobs_at_work(sid, item, attempt)
        if alive:
            attempt.setdefault('parked', dict(since=time.time(), jobs=[]))
            attempt['parked']['jobs'] = sorted(set(attempt['parked']['jobs']) | {str(p) for p in alive})
            return
        waited = attempt.pop('parked', None)
        stage = self.stages[sid]
        attempt['legs'][-1]['finished'] = time.time()
        attempt['leg'] = legs.first_open(self, sid, item, after=leg).id
        attempt['legs'].append(dict(leg=attempt['leg'], started=time.time(), sessions=1))
        prompt = prompts.render(self, stage, item, attempt)
        self.agent(sid, item, attempt, stage.tier, prompt,
                   message=legs.opening(prompt, legs.outcomes(waited['jobs']) if waited else ()))
        attempt['agent'].update(rounds=0, failures=0)
        for key in ('stalled', 'lacking'):
            attempt['agent'].pop(key, None)

    def go_on(self, sid, item, attempt, message):
        """The task's next turn, told `message`: in its session; or, for a task made of legs whose session is over its
        context budget (or was ended for it), in a new session of the same leg that starts from the task's notes."""
        run = attempt['agent']
        stage = self.stages.get(sid)
        if stage is None or legs.current(stage, attempt) is None or not legs.over(self, attempt):
            return self.agent(sid, item, attempt, run['tier'], run['prompt'], 'agent', run['thread'], message)
        why = (f'这是同一任务、同一段的新会话：上一个会话的上下文到了预算。先读 {legs.notes(self, sid, item)}，'
               '再看任务状态，从停下的地方接着做；已经登记的结果不重做。\n' + message)
        attempt['legs'][-1]['sessions'] += 1
        self.agent(sid, item, attempt, run['tier'], run['prompt'], message=legs.opening(run['prompt'], why=why))

    def overdue(self, sid, item, attempt):
        """A task parked on its jobs for longer than its stage's budget is flagged once (never stopped)."""
        minutes = (time.time() - attempt['parked']['since']) / 60
        budget = self.stages[sid].budget if sid in self.stages else 60
        if minutes > budget:
            names = ', '.join(Path(p).name for p in attempt['parked']['jobs'])
            self.warn(f'{sid}/{item}: waiting for its background jobs for over {budget} minutes ({names}): '
                      'look at the jobs (job.sh status, log); stop one that hangs and the task goes on')

    def accept(self, sid, item, record, attempt):
        record['status'] = 'accepted'
        attempt['finished'] = time.time()
        attempt.pop('parked', None)
        for case in self.state.get('repairs', {}).values():          # it delivered: the cases it was blocked on are answered
            if case.get('stage') == sid and case['video'] == item and case['status'] in ('applied', 'limited', 'resumed'):
                case['status'], case['resolved'] = 'resolved', time.time()
        for target, path, row in self.reopen_rows(sid, attempt):
            refused = self.send(sid, item, target, path, row)
            if refused:
                # no progress: what the earlier stage is given or how it works has to change first (a computation
                # gives the same result again); retry after the fix
                record['status'] = 'failed'
                return self.warn(f'{sid}/{item} asks to send {target} back again ({path}) without progress: {refused}. '
                                 f'Fix what {target} is given or how it works, then retry')

    def scope(self, target, row):
        """The video a reopen of a per-video stage names (its target's scope, one of that stage's videos), else
        'batch': every item of the stage."""
        named = (row.get('target') or {}).get('scope')
        return named if self.stages[target].scope == 'video' and named in self.items(target) else 'batch'

    def version(self, target, scope):
        """What a send-back is asked of: a digest of what the stage delivers (accept.product: redone without a change,
        it is the same version), else which attempts its items stand at. Returns (version, whether it is a product)."""
        items = self.state['stages'].get(target, {}).get('items', {})
        chosen = {i: r for i, r in items.items() if scope in ('batch', i)}
        made = {i: accept.product(self, target, i) for i in chosen}
        if chosen and all(made.values()):
            return progress.digest(made), True
        return progress.digest({i: r['attempts'][-1]['dir'] if r['attempts'] else None for i, r in chosen.items()}), False

    def send(self, sid, item, target, path, row):
        """Carry out a reopen decision of sid/item, unless it shows no progress (progress.stalled): returns why it
        does not, None once the target is sent back."""
        scope = self.scope(target, row)
        base, product = self.version(target, scope)
        new = dict(source=sid, item=item, target=target, scope=scope, request=progress.request(row), base=base,
                   decision=str(path), at=time.time())
        ledger = self.state.setdefault('send_backs', [])
        earlier = [r for r in ledger if (r['source'], r['item'], r['target'], r['scope']) == (sid, item, target, scope)]
        refused = progress.stalled(earlier, new, MAX_REOPENS, product)
        if refused:
            return refused
        ledger.append(new)
        self.reopen(target, path, scope)
        return None

    def reopen_requests(self, sid, attempt):
        """[(earlier stage, decision file)] of the attempt's reopen decisions to stages this one may send back."""
        return [(target, path) for target, path, _ in Run.reopen_rows(self, sid, attempt)]

    def reopen_rows(self, sid, attempt):
        """[(earlier stage, decision file, the reopen record)] of the attempt's valid reopen decisions."""
        out = []
        for path in sorted((Path(attempt['dir']) / 'decisions').glob('*.json')):
            try:
                rows = read(path)
            except json.JSONDecodeError:
                continue
            for r in rows if isinstance(rows, list) else [rows]:
                if not isinstance(r, dict) or not isinstance(r.get('target') or {}, dict):
                    continue
                target = (r.get('target') or {}).get('stage') if r.get('kind') == 'reopen' else None
                try:
                    invalid = record_problems(r)
                except Exception as error:                                   # noqa: BLE001
                    invalid = [str(error)]
                if target not in self.stages[sid].may_reopen or invalid:
                    continue              # a reopen runs only as a valid record (its edits checked): never by a stage failing
                has_kin_override = target == 'seeds' and bool(
                    r.get('kinematics_override') or (r.get('content') or {}).get('kinematics_override')
                )
                if self.stages[target].run == 'compute' and not r.get('edits') and not has_kin_override:
                    continue            # a computation sent back as it was gives the same result: not a reopen
                if any(t == target for t, _, _ in out):
                    continue            # one reopen of a stage per attempt (the review allows one record)
                out.append((target, str(path), r))
        return out

    def send_back(self, sid, item, attempt):
        """An item that cannot pass and has a reopen decision sends that earlier stage (and everything after it, this
        stage too) back instead of failing, unless the reopen shows no progress (send); True when it did."""
        for target, path, row in self.reopen_rows(sid, attempt):
            if self.send(sid, item, target, path, row) is None:
                self.warn(f'{sid}/{item} could not pass and sent {target} back: {path}')
                return True
        return False

    def reopen(self, target, why, scope='batch'):
        """Send target back, and with it every stage after it (they read what it delivers). scope: one video of a
        per-video target: only that video's item of the target is redone (the other videos' items were not asked
        about and read nothing that changes); the stages after it are redone whole."""
        redone = descendants(target, [self.stages[s] for s in self.order])
        # a send-back is judged against what the stage was given: a stage after the one redone works on new inputs,
        # so what it was sent back for before no longer counts (an edit asked of it on an old mesh is asked anew on
        # the new one); the target's own stay (its inputs are the same)
        after = set(redone) - {target}
        self.state['send_backs'] = [r for r in self.state.get('send_backs', []) if r['target'] not in after]
        if scope != 'batch':
            entry = self.state['stages'].get(target)
            if entry and scope in entry['items']:
                entry['items'][scope]['status'] = 'pending'
                if entry.get('apply'):
                    entry['apply']['status'] = 'pending'
                    entry['apply'].pop('answers', None)
                entry.pop('started', None)
                entry['reopened'] = entry.get('reopened', []) + [why]
                entry.setdefault('reopened_for', {})[str(why)] = scope
                return self.reset(redone[1:], why)
        self.reset(redone, why)

    def versions(self, sids):
        """What a reset of sids would undo: each item's status and attempt count, each apply step (to restore them)."""
        kept = {}
        for sid in sids:
            entry = self.state['stages'].get(sid)
            if entry:
                kept[sid] = dict(items={item: dict(status=r['status'], attempts=len(r['attempts']))
                                        for item, r in entry['items'].items()},
                                 apply=json.loads(json.dumps(entry['apply'])) if entry.get('apply') else None)
        return kept

    def restore(self, sids, kept, why):
        """Undo a reset of sids (versions() taken before it, sids in the stage order): an item that has not run since,
        in a stage none of whose inputs is redone, takes back its status; the rest stays pending, to be redone on what
        is current (a stage that ran since is redone, and so is every stage after it)."""
        redone = set()
        for sid in sids:
            entry = self.state['stages'].get(sid)
            if not entry:
                continue
            was = kept.get(sid, dict(items={}, apply=None))
            if not set(self.stages[sid].needs) & redone:
                for item, record in entry['items'].items():
                    old = was['items'].get(item)
                    if old is not None and len(record['attempts']) == old['attempts'] and record['status'] == 'pending':
                        record['status'] = old['status']
                    elif record['status'] == 'pending' or old is None or len(record['attempts']) != old['attempts']:
                        redone.add(sid)
                        if record['status'] not in ('running', 'auditing'):
                            record['status'] = 'pending'       # it ran on the edit: redone on what is current
                if sid not in redone and was.get('apply') is not None and 'apply' not in entry:
                    entry['apply'] = was['apply']
            else:
                redone.add(sid)                         # its inputs are redone: whatever it delivered on them, again
                for record in entry['items'].values():
                    if record['status'] not in ('running', 'auditing'):
                        record['status'] = 'pending'
            entry['reopened'] = entry.get('reopened', []) + [why if sid not in redone else why + ' (redone: ran since)']

    def reset(self, sids, why):
        for sid in sids:
            entry = self.state['stages'].get(sid)
            if not entry:
                continue
            for record in entry['items'].values():
                record['status'] = 'pending'
            entry.pop('apply', None)
            entry.pop('started', None)                  # its budget runs from when it starts again
            entry['reopened'] = entry.get('reopened', []) + [why]

    def retry(self, recheck=()):
        """Continue a run that stopped, after a fix: failed items and apply steps start again (a new attempt). The
        accepted items of each `recheck` stage (its checks changed) are checked again: a model task that no longer
        passes continues in its session, told what is missing; a computation starts again. Then that stage's apply
        step runs again and the stages after it go back to pending."""
        if agents.alive(self.state.get('loop', {}).get('pid')) and not self.state.get('finished'):
            raise ValueError('the loop is running; stop it first')
        changed = []
        for sid, entry in list(self.state['stages'].items()):
            for item, record in entry['items'].items():
                if record['status'] == 'failed':
                    self.state['send_backs'] = [r for r in self.state.get('send_backs', [])      # after a fix: what it
                                                if (r['source'], r['item']) != (sid, item)]      # sent back is forgotten
                    if record['attempts'] and record['attempts'][-1].get('agent'):
                        for key in ('stalled', 'lacking'):
                            record['attempts'][-1]['agent'].pop(key, None)
                    sent = record['attempts'] and self.send_back(sid, item, record['attempts'][-1])
                    record['status'] = 'pending'
                    changed.append(f'{sid}/{item}' + (' (sent an earlier stage back)' if sent else ''))
            if entry.get('apply', {}).get('status') == 'failed':
                entry['apply']['status'] = 'pending'
                entry['apply']['rounds_from'] = len(entry['apply'].get('attempts', []))     # its rounds count anew
                entry['apply'].pop('answers', None)
                changed.append(f'{sid}/apply')
        for case in self.state.get('repairs', {}).values():          # after a fix: a case that waited or failed is reviewed
            if case['status'] in ('waiting', 'failed'):                 # again (its counts kept, new reviews allowed)
                case['status'] = 'queued'
                case['review_budget'] = len(case['attempts']) + repair.MAX_REVIEWS
                case['edit_budget'] = case['edits'] + repair.MAX_EDITS
                changed.append(f"upstream_review/{case['id']}")
        for sid in recheck:
            entry, back = self.entry(sid), []
            for item, record in entry['items'].items():
                attempt = record['attempts'][-1] if record['attempts'] else None
                if record['status'] != 'accepted' or not self.check(sid, item, attempt):
                    continue
                attempt.pop('finished', None)
                if self.stages[sid].run == 'agent':
                    record['status'] = 'running'
                    attempt['agent']['pid'] = None  # its turn is over: the loop checks it and continues the session
                else:
                    record['status'] = 'pending'
                back.append(f'{sid}/{item}')
            if back:
                if entry.get('apply'):
                    entry['apply']['status'] = 'pending'
                self.reset(descendants(sid, [self.stages[s] for s in self.order])[1:], f'recheck {sid}')
            changed += back
        self.state.pop('finished', None)
        self.save()
        return changed

    def advance_apply(self, sid):
        """A video stage with a batch step after it (accept.APPLY): run it once every video is accepted; the videos
        it names go back to pending, otherwise the stage is done."""
        entry = self.entry(sid)
        step = accept.APPLY.get(sid)
        if not step or not all(i['status'] == 'accepted' for i in entry['items'].values()):
            return
        apply = entry.setdefault('apply', dict(status='pending', attempts=[]))
        if apply['status'] == 'pending':
            apply['status'] = 'running'
            self.compute(sid, 'apply', self.new_attempt(sid, 'apply', apply), step)
        elif apply['status'] == 'running':
            attempt = apply['attempts'][-1]
            code = self.finished_compute(sid, 'apply', attempt, step)
            if code is None:
                return
            out = read(Path(attempt['dir']) / 'outputs.json', {})
            if code != 0:
                apply['status'] = 'failed'
                return self.warn(f'{sid}/apply exited with {code}; see {attempt["dir"]}/compute.log')
            redo = out.get('redo', [])
            # a video sent back again made progress when it answered something else than last time (its outputs, the
            # files they name by content); the same answer sent back twice goes nowhere
            answers = {v: progress.digest(self.outputs(sid, v)) for v in redo}
            same = sorted(v for v in redo if apply.get('answers', {}).get(v) == answers[v])
            rounds = len(apply['attempts']) - apply.get('rounds_from', 0)                     # since the last retry
            if redo and (same or rounds >= ROUND_LIMIT):
                apply['status'] = 'failed'
                return self.warn(f'{sid}/apply: sends {same} back again with the answers they gave last round' if same else
                                 f'{sid}/apply: still sending {redo} back after {rounds} rounds')
            apply['answers'] = dict(apply.get('answers', {}), **answers)
            for video in redo:
                entry['items'][video]['status'] = 'pending'
            apply['status'] = 'pending' if redo else 'accepted'

    def budget(self, sid):
        """Minutes before a stage is flagged: a video stage of model tasks runs its items in waves of its tier's
        concurrency, each wave with the stage's budget."""
        stage = self.stages[sid]
        if stage.scope == 'video' and stage.run == 'agent':
            return stage.budget * math.ceil(len(self.items(sid)) / CONCURRENCY[stage.tier])
        return stage.budget

    # ---- upstream repair (repair.py)
    def block(self, sid, item, record, attempt):
        """A valid blocked attempt: the item waits for the upstream review of its case (filed, or continued)."""
        record['status'] = 'blocked'
        attempt['finished'] = time.time()
        case = repair.file_case(self, item, attempt, read(Path(attempt['dir']) / 'outputs.json'))
        case['stage'] = sid
        record['case'] = case['id']

    def edit_failed(self, sid, item, record, attempt, found):
        """The stage an applied edit reopened cannot complete: the case goes back to its review with what the stage found,
        and the batch to where it was before the edit: the stage to its earlier version (that attempt listed again as
        the latest, its folder whole), the stages after it to the versions and statuses they had (none of them ran on the
        edit), the blocked video blocked again in its session. Nothing is redone, so the review sees the inputs the
        video blocked on, and a resume continues the session on the delivery it had. False when no applied edit
        reopened it, or it had no accepted version before."""
        last = (self.state['stages'].get(sid, {}).get('reopened') or [None])[-1]     # what last reopened this stage
        mine = [c for c in self.state.get('repairs', {}).values()                   # was this case's edit (not an
                if c['status'] == 'applied' and (c.get('applied') or [{}])[-1].get('target') == sid  # earlier one
                and str((c.get('applied') or [{}])[-1].get('decision')) == str(last)]               # still applied)
        case = max(mine, key=lambda c: c['applied'][-1].get('at', 0.)) if mine else None
        before = next((a for a in reversed(record['attempts'][:-1]) if a.get('finished')
                       and (Path(a['dir']) / 'outputs.json').is_file()), None)
        if case is None or before is None:
            return False
        # the earlier attempt again as the latest (its whole folder: outputs, decisions, boards; readers take the last)
        record['attempts'].append(dict(before, restored_after=attempt['dir'], restored_at=time.time()))
        record['status'] = 'accepted'
        later = descendants(sid, [self.stages[s] for s in self.order])[1:]
        saved = case['applied'][-1].get('before')
        if saved is None:                                       # an edit applied before versions were kept: redo them
            self.reset(later, f'edit of {case["id"]} failed')
        else:
            self.restore(later, saved, f'edit of {case["id"]} failed: back to the versions before it')
        for cid, was in (case['applied'][-1].get('superseded') or {}).items():   # the cases it made moot, back
            other = self.state['repairs'].get(cid)
            video = self.state['stages'].get(other.get('stage', 'video') if other else 'video', {}).get('items', {}).get(
                other['video'] if other else None, {})
            if other and other['status'] == 'superseded' and other.get('superseded_by') == case['id'] and \
                    video.get('status') == 'blocked':
                other['status'] = 'waiting' if was == 'waiting' else 'queued'
                other.pop('superseded_by', None)
        case['status'] = 'queued'
        case.setdefault('failed_edits', []).append(dict(stage=sid, attempt=attempt['dir'], problems=found[:10], at=time.time()))
        self.warn(f"{sid}/{item}: the edit of {case['id']} could not be completed; back to its review ({attempt['dir']})")
        return True

    def awaiting(self):
        """The blocked items and the cases that wait, for the finished record (empty lists when none)."""
        blocked = [f'{sid}/{item}' for sid, e in self.state['stages'].items() for item, r in e['items'].items() if r['status'] == 'blocked']
        waiting = {c['id']: c.get('waiting_for') for c in self.state.get('repairs', {}).values() if c['status'] == 'waiting'}
        return dict(blocked=blocked, waiting=waiting)

    def needs_review(self):
        """The accepted items whose delivery reports a finding upward (its status needs_review): accepted like any
        other, and named in the finished record so that a person looks at them."""
        out = []
        for sid, entry in self.state['stages'].items():
            for item, record in entry['items'].items():
                if record['status'] == 'accepted' and record['attempts']:
                    delivery = (repair.read(Path(record['attempts'][-1]['dir']) / 'outputs.json') or {}).get('delivery')
                    if delivery and (repair.read(delivery) or {}).get('status') == 'needs_review':
                        out.append(f'{sid}/{item}')
        return out

    def held(self, sid, item):
        """A video whose case is open (queued, reviewing, quiescing) waits for its answer before it starts again, and
        one whose case waits for the upstream stays where it is (a retry reviews the case again first)."""
        return any(c.get('stage', 'video') == sid and c['video'] == item and c['status'] in repair.OPEN + ('waiting',)
                   for c in self.state.get('repairs', {}).values())

    def settled(self):
        """Every stage before the video stage accepted: no rebuild in flight that a review's inputs would miss."""
        before = self.order[:self.order.index('video')] if 'video' in self.order else self.order
        return all(self.accepted(sid) for sid in before)

    def limit(self, tier):
        return int((self.settings.get('concurrency') or {}).get(tier, CONCURRENCY[tier]))

    def advance_repairs(self):
        for case in self.state.get('repairs', {}).values():
            if case['status'] == 'queued' and len(case['attempts']) >= case.get('review_budget', repair.MAX_REVIEWS):
                case['status'] = 'waiting'
                case['waiting_for'] = (f"reviewed {len(case['attempts'])} times without an answer that held: "
                                       '读历次审核和交接包，决定新的诊断方法或新能力，再 pipeline retry')
            elif case['status'] == 'queued' and self.running('T2') < self.limit('T2') and self.settled():
                self.start_review(case)       # on a main preparation at rest (a rebuild after a failed edit first)
            elif case['status'] == 'reviewing':
                self.watch_review(case)
            elif case['status'] == 'quiescing':
                self.apply_edit(case)

    def start_review(self, case):
        n = len(case['attempts']) + 1
        folder = self.folder / 'stages' / 'upstream_review' / case['id'] / str(n)
        (folder / 'decisions').mkdir(parents=True, exist_ok=True)
        attempt = dict(n=n, dir=str(folder), started=time.time(), inputs=repair.inputs(self), launching=True)
        case['attempts'].append(attempt)
        case['status'] = 'reviewing'
        self.save()                                         # the intent first (adopt_review), then the worker
        self.agent('upstream_review', case['id'], attempt, 'T2', prompts.render_review(self, case, attempt))
        attempt.pop('launching', None)
        self.save()

    def adopt_review(self, case, attempt):
        """A review saved while it was being started: its worker taken over from its launch record, else started now."""
        if not attempt.get('launching'):
            return False
        folder = Path(attempt['dir'])
        record = read(folder / 'launch_agent.json')
        run = record['run'] if record else agents.started_run(folder)
        if run == 'starting':
            return True
        if run:
            attempt['agent'] = dict(run, prompt=run.get('prompt', str(folder / 'prompt.md')),
                                    rounds=run.get('rounds', 0), failures=run.get('failures', 0))
        else:
            self.agent('upstream_review', case['id'], attempt, 'T2', prompts.render_review(self, case, attempt))
        attempt.pop('launching', None)
        return True

    def watch_review(self, case):
        attempt = case['attempts'][-1]
        if self.adopt_review(case, attempt):
            return
        if self.watch_agent('upstream_review', case['id'], case, attempt, 'agent') != 'done':
            return                                  # at work (watch_agent fails the case after repeated interface errors)
        task = attempt.get('agent') or {}
        if task.get('pid') and agents.group_alive(task['pid']):
            self.halt(task, f"upstream_review/{case['id']}")   # its turn is done but its group still runs: quiet first,
            return                                  # then read and bind what it wrote (nothing can change it in between)
        try:
            found, resolution = repair.review_problems(self, case, attempt)
        except Exception as error:                                           # noqa: BLE001
            found, resolution = [f'读不了这次审核的记录（{type(error).__name__}: {error}）：按格式重写'], None
        if found:
            run = attempt['agent']
            if self.parked('upstream_review', case['id'], attempt, found):   # it waits for its jobs: no round
                return self.overdue('upstream_review', case['id'], attempt) if attempt.get('parked') else None
            stalled = run.get('stalled', 0) + 1 if sorted(found) == run.get('lacking') else 1   # as for a stage's task
            if stalled >= MAX_ROUNDS or run['rounds'] + 1 >= ROUND_LIMIT:
                case['status'] = 'failed'
                return self.warn(f"upstream_review/{case['id']}: still missing after {stalled} rounds that fixed nothing "
                                 f"({run['rounds'] + 1} rounds in all): " + '; '.join(found)[:400])
            message = '上游审核还没写完，缺：\n' + '\n'.join(f'- {p}' for p in found) + f'\n补上后再结束（要求见 {run["prompt"]}）。'
            self.agent('upstream_review', case['id'], attempt, run['tier'], run['prompt'], 'agent', run['thread'], message)
            attempt['agent'].update(rounds=run['rounds'] + 1, stalled=stalled, lacking=sorted(found))
            return
        attempt['finished'], attempt['choice'] = time.time(), resolution['choice']
        if resolution['choice'] == 'waiting':
            case['status'], case['waiting_for'] = 'waiting', resolution['record']['content']['waiting_for']
            return
        record = self.state['stages'].get(case['stage'], {}).get('items', {}).get(case['video'], {})
        if repair.inputs(self) != attempt.get('inputs', repair.inputs(self)) or record.get('status') not in ('blocked', 'pending'):
            case['status'] = 'queued'           # the main preparation changed while it was reviewed: review again on it
            return self.warn(f"upstream_review/{case['id']}: the inputs changed during review {attempt['n']}; reviewed again")
        if resolution['choice'] == 'edit':
            case['pending'] = repair.bind(self, case, attempt, resolution)
            case['status'] = 'quiescing'
            return self.apply_edit(case)
        case['status'] = 'limited' if resolution['choice'] == 'accept_limitation' else 'resumed'
        self.resume_video(case, attempt)

    def apply_edit(self, case):
        """Once nothing that reads it runs any more: the reopen of the case's edit (once: its action is recorded with it)."""
        pending = case['pending']
        live_cfg = read(self.folder / 'pipeline.json') or self.settings
        if live_cfg.get('p11_only') or self.settings.get('p11_only') or (
            self.settings.get('frozen_assets') and pending.get('target') in ('object', 'scene', 'mesh', 'asset')
        ):
            case['status'] = 'blocked_frozen'
            case.pop('pending', None)
            self.warn(
                f"upstream_review/{case['id']}: refused edit targeting {pending.get('target')!r} "
                f"(p11_only={bool(self.settings.get('p11_only'))}, frozen_assets={bool(self.settings.get('frozen_assets'))})"
            )
            return
        if not self.quiesce(pending['target']):
            return
        before = self.versions(descendants(pending['target'], [self.stages[s] for s in self.order])[1:])
        self.reopen(pending['target'], pending['decision'])
        case['edits'] += 1
        case['actions'].append(pending['action'])
        case.setdefault('requests', []).append(pending.get('request'))
        case.setdefault('applied', []).append(dict(pending, at=time.time(), before=before))
        case.pop('pending')
        case['status'] = 'applied'
        superseded = case['applied'][-1].setdefault('superseded', {})
        for other in self.state.get('repairs', {}).values():      # their videos start again on the new inputs: their
            if other is not case and other['status'] in repair.OPEN + ('waiting',):          # answers would be stale
                if other['status'] == 'reviewing' and agents.alive(other['attempts'][-1].get('agent', {}).get('pid')):
                    self.halt(other['attempts'][-1]['agent'], f"upstream_review/{other['id']}")
                other.pop('pending', None)
                superseded[other['id']] = other['status']
                other['status'], other['superseded_by'] = 'superseded', case['id']

    def halt(self, task, name, gentle=True):
        """Ask a task's process group to stop (agents.stop: harder the longer it has not, with a deadline); the kill
        it comes to when the group ignored the rest is flagged once."""
        if agents.stop(task, gentle=gentle) == 'SIGKILL':
            self.warn(f'{name}: its processes did not stop when asked (SIGINT, SIGTERM) within '
                      f'{agents.STOP_AFTER[1]} s and were killed')

    def quiesce(self, target):
        """Stop the work that reads what a reopen of target changes: the model tasks of the stages after it and the
        background jobs of their videos. True once none of it runs (stopping is asked here, its end seen on a later
        step; what does not stop is asked harder, then killed: halt, jobs.stop)."""
        from ..batch import jobs
        quiet = True
        for sid in descendants(target, [self.stages[s] for s in self.order]):          # the target too
            entry = self.state['stages'].get(sid, {})
            records = list(entry.get('items', {}).items()) + ([('apply', entry['apply'])] if entry.get('apply') else [])
            for item, record in records:
                attempt = record['attempts'][-1] if record['attempts'] else {}
                for kind in ('agent', 'audit'):               # a model task's group: whatever its item's status says
                    task = attempt.get(kind) or {}             # (accepted on turn.completed, a child may still write)
                    if task.get('pid') and agents.group_alive(task['pid']):
                        self.halt(task, f'{sid}/{item} ({kind})')
                        quiet = False
                task = attempt.get('compute') or {}                # a computation: its own process group, every member,
                if task.get('pid') and agents.group_alive(task['pid']):          # whatever its item's status says
                    self.halt(task, f'{sid}/{item} (compute)', gentle=False)
                    quiet = False
                if self.stages[sid].scope == 'video' and item != 'apply':
                    for folder in repair.jobs_alive(self.root, item):
                        if jobs.stop(folder).get('signal') == 'SIGKILL':
                            self.warn(f'{sid}/{item}: job {Path(folder).name} did not stop on SIGTERM and was killed')
                        quiet = False
        for case in self.state.get('repairs', {}).values():      # a review's group (its turn done, a child may write)
            task = (case['attempts'][-1].get('agent') or {}) if case.get('attempts') else {}
            if task.get('pid') and agents.group_alive(task['pid']):
                self.halt(task, f"upstream_review/{case['id']}")
                quiet = False
        return quiet

    def resume_video(self, case, review):
        """The video continues in its session, told the review's answer."""
        record = self.entry(case['stage'])['items'][case['video']]
        ready = all(self.accepted(n) for n in self.stages[case['stage']].needs)
        if record['status'] == 'pending' and ready:   # its inputs were redone before the review (which saw them: else
            case['fresh'] = review['dir']             # it is reviewed again): a new session on them starts with the
            return                                    # answer (prompts.repaired)
        if record['status'] != 'blocked' or not ready:
            case['status'] = 'superseded'        # its inputs are being redone: the video starts again on the new ones
            return
        attempt = record['attempts'][-1]
        run = attempt['agent']
        files = '\n'.join(f'- {p}' for p in sorted((Path(review['dir']) / 'decisions').glob('*.json')))
        message = (f"主准备的上游审核答复了你的受阻（{case['id']}，出口 {review['choice']}）。先读它的决策和摘要：\n{files}\n"
                   f"- {Path(review['dir']) / 'summary.json'}\n然后在同一会话里接着做，完成后照常交付（要求见 {run['prompt']}）。"
                   f"同一个问题仍然挡住你时，再交受阻交接包，problems 里写 case: {case['id']}，并写清楚答复为什么不够。")
        record['status'] = 'running'
        attempt.pop('finished', None)
        self.agent(case['stage'], case['video'], attempt, run['tier'], run['prompt'], 'agent', run['thread'], message)
        attempt['agent']['rounds'] = 0
        for key in ('stalled', 'lacking'):
            attempt['agent'].pop(key, None)

    # ---- the loop
    def step(self):
        for sid in self.order:
            stage = self.stages[sid]
            if not all(self.accepted(n) for n in stage.needs):
                continue
            entry = self.entry(sid)
            for item, record in entry['items'].items():
                if record['status'] == 'pending' and self.held(sid, item):
                    continue                  # its case is being reviewed: it starts on what the review decides
                if record['status'] == 'pending' and (stage.run == 'compute' or self.running(stage.tier) < self.limit(stage.tier)):
                    self.start(sid, item)
                elif record['status'] in ('running', 'auditing'):
                    self.advance(sid, item)
            self.advance_apply(sid)
            minutes = (time.time() - entry.get('started', time.time())) / 60
            if minutes > self.budget(sid) and not self.accepted(sid):
                self.warn(f'{sid}: over its {self.budget(sid)}-minute budget')
        self.advance_repairs()
        self.save()

    def done(self):
        """(finished, failed items): everything accepted; or something failed and nothing is at work any more; or what is
        left is blocked videos whose cases wait (awaiting the upstream): nothing at work, queued or startable. A queued
        case counts as work once the main preparation is at rest (until then it waits for that, not the other way)."""
        records = [(f'{sid}/{item}', r['status']) for sid, e in self.state['stages'].items() for item, r in e['items'].items()]
        records += [(f'{sid}/apply', e['apply']['status']) for sid, e in self.state['stages'].items() if e.get('apply')]
        cases = list(self.state.get('repairs', {}).values())
        failed = [name for name, status in records if status == 'failed'] + \
            [f"upstream_review/{c['id']}" for c in cases if c['status'] == 'failed']
        busy = any(status in ('running', 'auditing') for _, status in records) or \
            any(c['status'] in ('reviewing', 'quiescing') or (c['status'] == 'queued' and self.settled()) for c in cases)
        if all(self.accepted(s) for s in self.order) or (failed and not busy):
            return True, failed
        blocked = any(status == 'blocked' for _, status in records) or \
            any(r['status'] == 'pending' and self.held(sid, item) for sid, e in self.state['stages'].items()
                for item, r in e['items'].items())
        return blocked and not busy and not self.startable(), failed

    def startable(self):
        """Some pending item whose stage's inputs are accepted (and that no case holds)."""
        return any(r['status'] == 'pending' and not self.held(sid, item) for sid in self.order
                   if all(self.accepted(n) for n in self.stages[sid].needs) for item, r in self.entry(sid)['items'].items())

    def moved(self):
        """The checkout batch.json now names (its code was pointed at another frozen snapshot while the loop ran), when
        that is not the one this loop runs from; else None."""
        path = ((read(self.root / 'batch.json') or {}).get('code') or {}).get('path')
        if not path or not (Path(path) / 'obj_retarget' / 'pipeline').is_dir():
            return None
        return None if Path(path).resolve() == REPO else str(Path(path).resolve())

    def follow(self, path):
        """Go on in another checkout: the same process (its pid, job and state) runs the loop again from `path`. Model
        tasks and computations run in sessions of their own and go on; the loop picks them up from the state, and every
        wrapper, prompt and computation it starts from now on names the new checkout."""
        self.save()
        keep = [p for p in os.environ.get('PYTHONPATH', '').split(os.pathsep) if p and Path(p).resolve() != REPO]
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([path] + keep))
        os.execve(sys.executable, [sys.executable, '-B', '-m', 'obj_retarget.pipeline'] + sys.argv[1:], env)

    def flagged_sessions(self):
        """The model sessions of this run that went over their context budget or had their cache rewritten
        (sessions.profile), for the finished record: what a run cost is checked when it ends, not found months later
        by reading logs. Never fails the run it reports on."""
        try:
            from .sessions import listing
            return [f"{r['stage']}/{r['item']}/{r['attempt']} process {r['process']}: {'; '.join(r['flags'])}"
                    for r in listing(self.folder, legs.limits(self.settings)[0]) if r.get('flags')]
        except Exception as error:                                           # noqa: BLE001
            return [f'not measured ({type(error).__name__}: {error})']

    def loop(self, every=5):
        """Step until everything is accepted or nothing can go on. every: seconds between steps; what a finished stage
        waits before the next one starts (at 15 s the fourteen stages of a main preparation and their attempts waited
        about three minutes of a run between them)."""
        self.check_models()               # pipeline.json is read when the loop starts: a change applies from a restart
        self.state.pop('finished', None)
        self.state['loop'] = dict(pid=os.getpid(), started=time.time())
        while True:
            self.step()
            finished, failed = self.done()
            if finished:
                self.state['finished'] = dict(at=time.time(), failed=failed, needs_review=self.needs_review(),
                                              **self.awaiting(), sessions_flagged=self.flagged_sessions())
                self.save()
                return failed
            path = self.moved()
            if path:
                self.follow(path)
            time.sleep(every)
