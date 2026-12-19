"""python -B -m obj_retarget.batch COMMAND ...   (BATCH: a batch name under the default root, or its folder)

  new NAME --videos V.mp4 ... [--ids a,b] [--gpus 0,1] [--root DIR] [--precompute P] [--environment E] [--mesh M]
      [--asset A] [--scale S] [--notes FILE]    what the main preparation already has (M: a generated mesh to fit);
                                                FILE's text goes into the main prompt
  new NAME --handoffs FILE [--gpus ...]        a batch whose main preparation is done ({id: handoff} or a list)
  collect BATCH --workflow ROOT [--asset DIR]   the handoffs of a prepared workflow (and the shared asset) into batch.json
  depth BATCH [--videos a,b]                    MoGe depth scaled onto the scene and an FP seed tracked on it, per video
  prompts BATCH [--videos a,b]                  prompts/main.md, prompts/<id>.md, prompts/LAUNCH.md, run.sh/job.sh
  status BATCH [--json]                         where every video stands
  assign BATCH VIDEO --gpu N                    move a video to another card
  exec BATCH VIDEO|main -- CMD ...              CMD with that conversation's GPU, Blender instance and the repository
  job BATCH VIDEO|main start NAME [--cpu] -- CMD ... | wait NAME [--timeout S] | status | log NAME [--lines N] [--chars C] | stop NAME
  issue BATCH [--video VIDEO] --title T --details D [--file F ...] [--severity blocker|wrong_result|friction]
  issues BATCH [--all] | resolve BATCH N --note T
  doctor BATCH [--start-blender]                cards, Blender instances, models and tools this batch needs
                                                (--start-blender: start the instance of every card that has none)"""
import argparse
import json
import os
import sys
from pathlib import Path

GIVEN = ('precompute', 'environment', 'mesh', 'asset', 'scale')    # what batch new can say the main preparation has


def out(value):
    print(json.dumps(value, ensure_ascii=False, indent=1, default=str))


def one_stream():
    """stdout and stderr are the same pipe (`2>&1 | ...`): a line added to either lands in what the caller parses."""
    try:
        a, b = os.fstat(1), os.fstat(2)
    except OSError:
        return False
    return (a.st_dev, a.st_ino) == (b.st_dev, b.st_ino) and not os.isatty(1)


def budget_notice(structured=False):
    """What the pipeline has to tell the task that runs this command: its session is over its context budget
    (pipeline.legs.notice, at most every few minutes). On stderr, so that a command's own output stays what it was.
    When the caller merged the two streams into a pipe, a line of its own would break what it parses: a command that
    prints one JSON value (structured) gets the text back to put into that value; any other command says nothing this
    time (the next command that keeps stderr apart carries it, and the pipeline's stop is the guarantee)."""
    merged = one_stream()
    if merged and not structured:
        return None
    try:
        from ..pipeline.legs import notice
        text = notice()
    except Exception:                          # noqa: BLE001 - a reminder must never break the command it rides on
        text = None
    if text and not merged:
        print(text, file=sys.stderr, flush=True)
        return None
    return text


def handoff_rows(path):
    """{id: handoff path} from a mapping, or from a list of {id|number|episode_id, handoff}."""
    from ..workflow.io import read
    value = read(path)
    if isinstance(value, dict) and 'videos' in value:
        value = value['videos']
    if isinstance(value, dict):
        return {str(k): v for k, v in value.items()}
    rows = {}
    for row in value:
        vid = row.get('id') or (f"video{int(row['number']):02d}" if 'number' in row else row['episode_id'])
        rows[vid] = row['handoff']
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(prog='python -B -m obj_retarget.batch', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    a = sub.add_parser('new'); a.add_argument('name'); a.add_argument('--videos', nargs='+'); a.add_argument('--handoffs')
    a.add_argument('--ids', help='comma-separated video ids, in the order of --videos (default: from the file names)')
    a.add_argument('--gpus', default='0'); a.add_argument('--root')
    for key in GIVEN:
        a.add_argument('--' + key)
    a.add_argument('--notes')
    a = sub.add_parser('collect'); a.add_argument('batch'); a.add_argument('--workflow', required=True); a.add_argument('--asset')
    a = sub.add_parser('depth'); a.add_argument('batch'); a.add_argument('--videos')
    a = sub.add_parser('prompts'); a.add_argument('batch'); a.add_argument('--videos')
    a = sub.add_parser('status'); a.add_argument('batch'); a.add_argument('--json', action='store_true')
    a = sub.add_parser('assign'); a.add_argument('batch'); a.add_argument('video'); a.add_argument('--gpu', required=True)
    a = sub.add_parser('exec'); a.add_argument('batch'); a.add_argument('video')
    a = sub.add_parser('job'); a.add_argument('batch'); a.add_argument('video'); a.add_argument('action', choices=['start', 'run', 'wait', 'status', 'log', 'stop'])
    a.add_argument('name', nargs='?'); a.add_argument('--cpu', action='store_true'); a.add_argument('--timeout', type=float, default=540)
    a.add_argument('--until-done', action='store_true', help='wait for a terminal job state without an internal timeout')
    a.add_argument('--lines', type=int, default=40)
    a.add_argument('--chars', type=int, default=6000, help='job log: at most this many characters of those lines (the end)')
    a = sub.add_parser('issue'); a.add_argument('batch'); a.add_argument('--video'); a.add_argument('--title', required=True)
    a.add_argument('--details', required=True); a.add_argument('--file', nargs='*', default=[]); a.add_argument('--severity', default='wrong_result')
    a = sub.add_parser('issues'); a.add_argument('batch'); a.add_argument('--all', action='store_true')
    a = sub.add_parser('resolve'); a.add_argument('batch'); a.add_argument('number', type=int); a.add_argument('--note', required=True)
    a = sub.add_parser('doctor'); a.add_argument('batch'); a.add_argument('--start-blender', action='store_true')
    a.add_argument('--runtime')
    a = sub.add_parser('cost', help='read-only accounting of a session and its Codex or Claude Code event streams')
    a.add_argument('--events', nargs='+', required=True); a.add_argument('--session', required=True)
    a.add_argument('--output', help='write full JSON accounting here instead of stdout')
    argv = list(sys.argv[1:] if argv is None else argv)
    command = []
    if '--' in argv:                                       # everything after -- is the command to run
        i = argv.index('--'); command = argv[i + 1:]; argv = argv[:i]
    a = p.parse_args(argv)
    if a.command == 'cost':
        from .cost import analyze
        value = analyze(a.events, a.session)
        if a.output:
            path = Path(a.output).resolve(); path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
            return out(dict(output=str(path), commands=value['commands'], usage=value['usage'],
                            usage_by_backend=value['usage_by_backend'], wall=value['wall']))
        return out(value)
    from .layout import Batch
    from . import issues, jobs, prompts, status
    if a.command == 'new':
        gpus = [g for g in a.gpus.split(',') if g]
        if a.handoffs:
            from ..workflow.io import read
            rows = handoff_rows(a.handoffs)
            batch = Batch.create(a.name, [read(h)['video']['path'] for h in rows.values()], gpus, a.root, ids=list(rows))
            for vid, h in rows.items():
                batch.videos[vid].update(handoff=str(Path(h).resolve()), episode_id=read(h)['episode_id'])
        elif a.videos:
            ids = a.ids.split(',') if a.ids else None
            if ids and len(ids) != len(a.videos):
                p.error('--ids needs one id per video')
            batch = Batch.create(a.name, a.videos, gpus, a.root, ids=ids)
        else:
            p.error('new needs --videos or --handoffs')
        batch.data['main'].update({k: getattr(a, k) for k in GIVEN if getattr(a, k)})
        if a.notes:
            batch.data['main']['notes'] = Path(a.notes).read_text().strip()
        batch.save()
        return out(dict(batch=str(batch.root), prompts=prompts.generate(batch)))
    batch = Batch(a.batch)
    if a.command == 'collect':
        from ..workflow.engine import Engine
        engine = Engine(a.workflow)
        by_episode = {row['episode_id']: vid for vid, row in batch.videos.items()}
        found, missing = [], []
        def change(data):
            data['main']['workflow'] = str(Path(a.workflow).resolve())
            if a.asset:
                data['main']['asset'] = str(Path(a.asset).resolve())
            for row in engine.status()['episodes']:
                vid = by_episode.get(row['episode_id'])
                if vid is None:
                    continue
                if row['handoff']:
                    data['videos'][vid]['handoff'] = row['handoff']; found.append(vid)
                else:
                    missing.append(vid)
        batch.update(change)
        return out(dict(collected=found, not_ready=missing, next='batch prompts ' + str(batch.root)))
    if a.command == 'depth':
        from . import depth
        return out(depth.run(batch, a.videos.split(',') if a.videos else None))
    if a.command == 'prompts':
        return out(prompts.generate(batch, a.videos.split(',') if a.videos else None))
    if a.command == 'status':
        value = status.summary(batch)
        return out(value) if a.json else print(status.table(value))
    if a.command == 'assign':
        from .gpus import card
        card(a.gpu)
        batch.update(lambda data: data['videos'][a.video].update(gpu=str(a.gpu)))
        prompts.generate(Batch(a.batch), [a.video])
        return out(dict(video=a.video, gpu=a.gpu))
    if a.command == 'exec':
        argv = command
        if not argv:
            p.error('exec needs a command after --')
        budget_notice()
        from .gpus import environment
        env, _ = environment(batch, a.video)
        if argv[0] in ('python', 'python3'):
            argv[0] = batch.python
        folder = batch.folder(a.video); folder.mkdir(parents=True, exist_ok=True)
        os.chdir(folder)
        os.execvpe(argv[0], argv, env)
    if a.command == 'job':
        told = budget_notice(structured=True)

        def show(value):                       # the streams are one pipe: the notice inside the JSON value, not beside it
            return out(dict(value, pipeline_notice=told) if told and isinstance(value, dict) else value)
        if a.action == 'status':
            return show(jobs.listing(batch, a.video) if not a.name else jobs.status(jobs.folder(batch, a.video, a.name)))
        if not a.name:
            p.error('job ' + a.action + ' needs a NAME')
        d = jobs.folder(batch, a.video, a.name)
        if a.action == 'start':
            return show(jobs.start(batch, a.video, a.name, command, gpu=not a.cpu))
        if a.action == 'run':
            value=jobs.run_to_completion(batch,a.video,a.name,command,gpu=not a.cpu)
            show(value)
            if value.get('exit_code',0):raise SystemExit(value['exit_code'])
            if value['state']!='done':raise SystemExit(1)
            return
        if a.action == 'wait':
            return show(jobs.wait(d, None if a.until_done else a.timeout, a.lines))
        if a.action == 'log':
            return print(jobs.tail(d, a.lines, a.chars))
        return show(jobs.stop(d))
    if a.command == 'issue':
        return out(issues.add(batch, a.video, a.title, a.details, a.file, a.severity))
    if a.command == 'issues':
        return out(issues.listing(batch, a.all))
    if a.command == 'resolve':
        return out(issues.resolve(batch, a.number, a.note))
    if a.command == 'doctor':
        from .doctor import check
        return out(check(batch, runtime=a.runtime, start_blender=a.start_blender))


if __name__ == '__main__':
    try:
        main()
    except (ValueError, KeyError, FileNotFoundError, FileExistsError, RuntimeError) as exc:
        print(json.dumps(dict(error=type(exc).__name__, message=str(exc)), ensure_ascii=False), file=sys.stderr)
        sys.exit(2)
