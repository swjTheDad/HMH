"""Batch tools: layout, prompts, wrappers, status, issues and background jobs."""
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
import pytest
from obj_retarget.batch import gpus
from obj_retarget.batch.layout import Batch
from obj_retarget.workflow.io import read, write

CARDS = [dict(index='0', uuid='GPU-aaaa'), dict(index='1', uuid='GPU-bbbb')]


@pytest.fixture
def batch(tmp_path, monkeypatch):
    monkeypatch.setattr(gpus, 'cards', lambda: CARDS)
    videos = []
    for name in ('clip one.mp4', 'clip-two.mp4', 'three.mp4'):
        path = tmp_path/'videos'/name; path.parent.mkdir(exist_ok=True); path.write_bytes(b'video'); videos.append(path)
    return Batch.create('trial', videos, ['0', '1'], root=tmp_path/'batches')


def test_new_batch_names_videos_and_spreads_them_over_the_cards(batch):
    assert list(batch.videos) == ['clip_one', 'clip-two', 'three']
    assert [r['gpu'] for r in batch.videos.values()] == ['0', '1', '0']
    from obj_retarget.batch import CODE
    assert batch.data['code']['path'] == str(CODE)
    for sub in ('main', 'videos', 'prompts', 'issues'):
        assert (batch.root/sub).is_dir()
    with pytest.raises(FileExistsError):
        Batch.create('trial', [batch.videos['three']['video']], ['0'], root=batch.root.parent)


def test_prompts_need_a_handoff_and_launch_lists_one_line_per_video(batch, tmp_path):
    from obj_retarget.batch import prompts
    handoff = tmp_path/'handoff.json'
    write(handoff, dict(video=dict(path=batch.videos['three']['video']), episode_id='three', observations=dict(depth=dict(source='moge3'))))
    batch.update(lambda data: data['videos']['three'].update(handoff=str(handoff)))
    value = prompts.generate(Batch(batch.root))
    assert value['videos'] == ['three'] and value['waiting_for_handoff'] == ['clip_one', 'clip-two']
    text = (batch.root/'prompts/three.md').read_text()
    assert str(handoff) in text and str(batch.root/'videos/three') in text and '{' not in text.replace('{{', '')
    launch = (batch.root/'prompts/LAUNCH.md').read_text()
    assert f"Read {batch.root/'prompts/three.md'}" in launch and 'clip_one.md' not in launch
    main = (batch.root/'prompts/main.md').read_text()
    assert 'clip_one' in main and 'docs/MAIN_PREP.md' in main
    run = (batch.root/'videos/three/run.sh').read_text()
    assert run.startswith('#!/usr/bin/env bash') and f'exec {batch.root} three' in run.replace('batch exec ', 'exec ')
    assert f"cd {batch.root/'videos/three'} &&" in run      # not the caller's folder: another checkout there would shadow CODE


def test_a_handoff_with_da3_depth_gets_no_prompt_until_batch_depth(batch, tmp_path):
    from obj_retarget.batch import prompts
    handoff = tmp_path/'handoff.json'
    write(handoff, dict(video=dict(path=batch.videos['three']['video']), episode_id='three', observations={}))
    batch.update(lambda data: data['videos']['three'].update(handoff=str(handoff)))
    (batch.root/'prompts/three.md').write_text('a prompt written before the depth rule')
    value = prompts.generate(Batch(batch.root))
    assert value['videos'] == [] and value['waiting_for_depth'] == ['three']
    assert not (batch.root/'prompts/three.md').exists() and 'three.md' not in (batch.root/'prompts/LAUNCH.md').read_text()


def test_a_video_command_sees_its_card_and_blender_instance_the_main_sees_all(batch):
    env, card = gpus.environment(batch, 'clip-two', base={})
    assert env['CUDA_VISIBLE_DEVICES'] == 'GPU-bbbb' and env['BLENDER_PORT'] == '11001'
    assert env['OBJ_RETARGET_BLENDER_STATE'].endswith('GPU-bbbb') and env['OMP_NUM_THREADS'] == '1'
    env, card = gpus.environment(batch, 'main', base=dict(CUDA_VISIBLE_DEVICES='GPU-zzzz'))
    assert 'CUDA_VISIBLE_DEVICES' not in env and env['BLENDER_PORT'] == '11000'


def test_handoffs_of_an_earlier_main_preparation_start_a_batch(tmp_path, monkeypatch):
    from obj_retarget.batch.__main__ import handoff_rows, main
    monkeypatch.setattr(gpus, 'cards', lambda: CARDS)
    video = tmp_path/'a.mp4'; video.write_bytes(b'video')
    h = tmp_path/'h.json'; write(h, dict(video=dict(path=str(video)), episode_id='e0001_x', observations=dict(depth=dict(source='moge3'))))
    write(tmp_path/'list.json', dict(videos=[dict(number=7, episode_id='e0001_x', handoff=str(h))]))
    assert handoff_rows(tmp_path/'list.json') == {'video07': str(h)}
    main(['new', 'adopted', '--handoffs', str(tmp_path/'list.json'), '--gpus', '1', '--root', str(tmp_path/'b')])
    b = Batch(tmp_path/'b/adopted')
    assert b.videos['video07']['episode_id'] == 'e0001_x' and b.videos['video07']['gpu'] == '1'
    assert (b.root/'prompts/video07.md').is_file()


def test_a_rerun_fixes_its_mesh_and_its_notes_stay_in_the_main_prompt(tmp_path, monkeypatch):
    from obj_retarget.batch.__main__ import main
    from obj_retarget.batch import prompts
    monkeypatch.setattr(gpus, 'cards', lambda: CARDS)
    video = tmp_path/'a.mp4'; video.write_bytes(b'video')
    notes = tmp_path/'notes.md'; notes.write_text('## 固定输入\n- 不重新生成 {mesh}\n')
    main(['new', 'rerun', '--videos', str(video), '--root', str(tmp_path/'b'), '--mesh', '/fixed/mesh_lod.obj', '--notes', str(notes)])
    main(['new', 'plain', '--videos', str(video), '--root', str(tmp_path/'b')])
    rerun, plain = Batch(tmp_path/'b/rerun'), Batch(tmp_path/'b/plain')
    prompts.generate(rerun)                               # every rewrite keeps them
    text = (rerun.root/'prompts/main.md').read_text()
    assert '物体的生成 mesh（固定：不再生成，资产从拟合开始）：/fixed/mesh_lod.obj' in text
    assert text.index('/fixed/mesh_lod.obj') < text.index('## 固定输入\n- 不重新生成 {mesh}') < text.index('## 先读')
    text = (plain.root/'prompts/main.md').read_text()
    assert '物体的生成 mesh（固定：不再生成，资产从拟合开始）：（无）' in text and '固定输入' not in text

def test_issues_are_numbered_listed_and_resolved(batch):
    from obj_retarget.batch import issues
    first = issues.add(batch, 'three', 'a title', 'what happened', severity='friction')
    issues.add(batch, None, 'main problem', 'details')
    assert first['id'] == 1 and [i['id'] for i in issues.listing(batch)] == [1, 2]
    issues.resolve(batch, 1, 'fixed in the code')
    assert [i['id'] for i in issues.listing(batch)] == [2] and len(issues.listing(batch, True)) == 2
    with pytest.raises(ValueError):
        issues.add(batch, 'three', ' ', 'x')


def test_status_without_sessions(batch):
    from obj_retarget.batch import status
    value = status.summary(batch)
    assert value['delivered'] == 0 and {r['stage'] for r in value['videos']} == {'waiting for its handoff'}
    assert 'three' in status.table(value)


def test_an_exited_process_nobody_reaped_is_not_running():
    from obj_retarget.batch import jobs
    child = subprocess.Popen(['true'])
    deadline = time.monotonic() + 10
    while jobs.alive(child.pid) and time.monotonic() < deadline:
        time.sleep(.05)
    assert not jobs.alive(child.pid) and Path(f'/proc/{child.pid}').exists()      # a zombie, until reaped
    child.wait()


@pytest.mark.skipif(not shutil.which('nvidia-smi'), reason='jobs resolve the video card with nvidia-smi')
def test_a_job_outlives_its_starter_and_records_its_end(tmp_path):
    from obj_retarget.batch import jobs
    video = tmp_path/'v.mp4'; video.write_bytes(b'video')
    b = Batch.create('jobs', [video], [gpus.cards()[0]['index']], root=tmp_path/'batches')
    started = jobs.start(b, 'v', 'quick', [sys.executable, '-c', 'import time; time.sleep(1); print("hello")'], gpu=False)
    assert started['state'] == 'queued'
    with pytest.raises(FileExistsError):
        jobs.start(b, 'v', 'quick', ['true'], gpu=False)
    value = jobs.wait(started['job'], timeout=60)
    assert value['state'] == 'done' and value['exit_code'] == 0 and 'hello' in value['tail']
    failed = jobs.wait(jobs.start(b, 'v', 'broken', [sys.executable, '-c', 'raise SystemExit(3)'], gpu=False)['job'], timeout=60)
    assert failed['state'] == 'failed' and failed['exit_code'] == 3
    assert [j['name'] for j in jobs.listing(b, 'v')] == ['quick', 'broken']
    long = jobs.start(b, 'v', 'long', [sys.executable, '-c', 'import time; time.sleep(60)'], gpu=False)['job']
    deadline = time.monotonic() + 30
    while jobs.status(long)['state'] != 'running' and time.monotonic() < deadline:
        time.sleep(.2)
    jobs.stop(long)
    stopped = jobs.wait(long, timeout=60)
    assert stopped['state'] == 'stopped'                     # an agent's stop is a stop, not a dead runner


def test_depth_runs_keep_their_own_folder_when_a_video_goes_through_again(tmp_path):
    from obj_retarget.batch.depth import fresh
    assert fresh(tmp_path, 'v1') == tmp_path / 'v1'
    (tmp_path / 'v1').mkdir()
    assert fresh(tmp_path, 'v1') == tmp_path / 'v1_v002'
    (tmp_path / 'v1_v002').mkdir()
    assert fresh(tmp_path, 'v1') == tmp_path / 'v1_v003'


def test_a_spare_card_is_another_card_of_the_batch_nothing_holds(batch, tmp_path, monkeypatch):
    """gpus.spare: the environment of a card of the batch other than the caller's, held while the block runs; none
    when the others are held, when the batch has one card, or outside a batch."""
    import fcntl
    monkeypatch.setattr(gpus, 'LOCKS', tmp_path / 'locks')
    monkeypatch.delenv('OBJ_RETARGET_BATCH', raising=False)
    with gpus.spare() as found:
        assert found is None
    monkeypatch.setenv('OBJ_RETARGET_BATCH', str(batch.root))
    monkeypatch.setenv('OBJ_RETARGET_GPU_UUID', 'GPU-aaaa')
    with gpus.spare() as found:
        assert found['CUDA_VISIBLE_DEVICES'] == 'GPU-bbbb' and found['OBJ_RETARGET_GPU_INDEX'] == '1' and found['BLENDER_PORT'] == '11001'
        with gpus.spare() as second:                      # the only other card is held now
            assert second is None
    with open(tmp_path / 'locks' / 'GPU-bbbb.lock', 'a') as other:      # released with the block
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with gpus.spare() as found:                       # another job holds it
            assert found is None
    batch.update(lambda data: data.update(gpus=['0']))
    with gpus.spare() as found:
        assert found is None
