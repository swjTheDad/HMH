"""Prompts and command wrappers: the main conversation's, one per video, and LAUNCH.md with the one-line messages
that start them (Claude Code or Codex alike, opened at the repository root)."""
import os
import stat
from pathlib import Path

from . import CODE
from .layout import Batch
from ..video_task.contract import bound, scene_depth
from ..workflow.io import read

TEMPLATES = Path(__file__).with_name('templates')
INPUTS = dict(precompute='四个模型的结果清单（batch_environment precompute 的 paths.json）',
              environment='共享环境（场景和每个视频的配准）',
              mesh='物体的生成 mesh（固定：不再生成，资产从拟合开始）',
              asset='物体资产（带配色的 mesh）', scale='统一尺寸导出（shared_object_scale export）',
              workflow='主准备工作流')


def wrappers(batch, vid=None):
    """run.sh and job.sh in the video's folder (or main/)."""
    folder = batch.folder(vid); folder.mkdir(parents=True, exist_ok=True)
    who = vid or 'main'
    parts = [f'PYTHONPATH={CODE}${{PYTHONPATH:+:$PYTHONPATH}}']
    for key in ('OBJ_RETARGET_BLENDER_INSTANCES', 'OBJ_RETARGET_BLENDER_PORT_BASE'):
        val = os.environ.get(key)
        if val:
            parts.append(f'{key}={val}')
    env = ' '.join(parts)
    # run from the video's own folder: `python -m` puts the caller's folder first on sys.path, so a call made from inside
    # another checkout of the repository imported that checkout instead of CODE (paths given to the tools are absolute)
    home = f'cd {folder} &&'
    scripts = {
        'run.sh': f'#!/usr/bin/env bash\n# {who}: the command with this conversation\'s GPU, Blender instance and the repository on PYTHONPATH.\n'
                  f'# usage: run.sh python -B -m obj_retarget.video_task next ...\n'
                  f'{home} {env} exec {batch.python} -B -m obj_retarget.batch exec {batch.root} {who} -- "$@"\n',
        'job.sh': f'#!/usr/bin/env bash\n# {who}: background jobs. job.sh start NAME [--cpu] -- CMD... | wait NAME [--timeout S] | status | log NAME | stop NAME\n'
                  f'{home} {env} exec {batch.python} -B -m obj_retarget.batch job {batch.root} {who} "$@"\n'}
    for name, text in scripts.items():
        path = folder/name
        path.write_text(text)
        path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return [str(folder/name) for name in scripts]


def main_prompt(batch):
    hints = batch.data['main']
    inputs = '\n'.join(f'- {label}：{hints[key]}' if hints.get(key) else f'- {label}：（无）' for key, label in INPUTS.items())
    videos = '\n'.join(f'  - {vid}: {row["video"]}' for vid, row in batch.videos.items())
    notes = '\n\n' + hints['notes'] if hints.get('notes') else ''   # this batch's own inputs and constraints (batch new --notes)
    return (TEMPLATES/'main.md').read_text().format(
        name=batch.data['name'], code=CODE, root=batch.root, mdir=batch.folder('main'), count=len(batch.videos),
        videos=videos, gpus=', '.join(batch.data['gpus']), inputs=inputs, notes=notes)


def video_prompt(batch, vid):
    row = batch.video(vid)
    if not row.get('handoff'):
        raise ValueError(f'{vid} has no handoff yet (batch collect after the main preparation)')
    return (TEMPLATES/'video.md').read_text().format(
        name=batch.data['name'], vid=vid, video=row['video'], code=CODE, root=batch.root, vdir=batch.folder(vid),
        handoff=row['handoff'], gpu=row['gpu'],
        asset=batch.data['main'].get('asset') or '（未登记：object 阶段跳过 static_poses）')


def launch(batch):
    from ..pipeline.spec import CODEX_VIDEO
    sol_model, sol_effort = CODEX_VIDEO['model'], CODEX_VIDEO['effort']
    lines = [f'# Launch Pipeline (Default: Neon `agy` main prep + Sol `codex` {sol_model} {sol_effort} per-video)', '',
             f'From repository root {CODE}, launch the full automated pipeline (override via `--video-backend {{codex,agy,claude}}` or `HMH_SOL_MODEL` / `HMH_NEON_MODEL`):', '',
             f'    {batch.folder("main")}/run.sh python -B -m obj_retarget.pipeline init {batch.root} --backend agy --video-backend codex',
             f'    {batch.folder("main")}/job.sh start pipeline -- python -B -m obj_retarget.pipeline run {batch.root}', '',
             f'Or launch per-video Sol Codex (`{sol_model}`, `effort={sol_effort}`) sessions manually (after main prep completes):', '']
    for vid, row in batch.videos.items():
        path = batch.root/'prompts'/f'{vid}.md'
        if path.exists():
            lines.append(
                f'    # {vid} (GPU {row["gpu"]})\n'
                f'    codex exec -m {sol_model} -c model_reasoning_effort={sol_effort} '
                f'--dangerously-bypass-approvals-and-sandbox --skip-git-repo-check -C {CODE} '
                f'-c features.memories=false -c memories.use_memories=false '
                f'-c memories.generate_memories=false -c features.external_agent_memory_import=false '
                f'-c \'web_search="disabled"\' '
                f'"Read {path} and follow every instruction strictly."'
            )
    lines += ['', 'Check batch progress:', '', f'    {batch.folder("main")}/run.sh python -B -m obj_retarget.batch status {batch.root}', '']
    path = batch.root/'prompts'/'LAUNCH.md'
    path.write_text('\n'.join(lines))
    return str(path)


def revise(batch, vid):
    """A video whose session was started on another handoff than its current one (the main preparation redid what it
    reads: an upstream repair) gets its next folder (Batch.folder), and a new session there; the earlier session, its
    work and its evidence stay where they are. True when it did."""
    manifest = batch.session(vid)/'session.json'
    if not manifest.is_file() or read(manifest).get('input') == bound(batch.video(vid)['handoff']):
        return False
    batch.update(lambda d: d['videos'][vid].update(revision=int(d['videos'][vid].get('revision', 1)) + 1))
    return True


def generate(batch, vids=None):
    """Write the main prompt, the prompts of every video with a handoff (or of vids) and LAUNCH.md."""
    folder = batch.root/'prompts'; folder.mkdir(exist_ok=True)
    wrappers(batch)
    (folder/'main.md').write_text(main_prompt(batch))
    written, waiting, depth = [], [], []
    for vid, row in batch.videos.items():
        if vids and vid not in vids:
            continue
        if not row.get('handoff'):
            waiting.append(vid); continue
        if scene_depth(read(row['handoff'])) != 'moge3':  # video_task init would refuse it: no launch line yet
            (folder/f'{vid}.md').unlink(missing_ok=True)
            depth.append(vid); continue
        revise(batch, vid)
        wrappers(batch, vid)
        (folder/f'{vid}.md').write_text(video_prompt(batch, vid))
        written.append(vid)
    return dict(main=str(folder/'main.md'), videos=written, waiting_for_handoff=waiting, waiting_for_depth=depth,
                launch=launch(batch))
