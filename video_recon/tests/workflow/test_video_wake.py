"""Compute waits do not ask a model to poll or consume its review retries."""
import json
from pathlib import Path

from obj_retarget.pipeline import agents
from obj_retarget.pipeline.orchestrator import Run
from obj_retarget.video_task.contract import bound
from obj_retarget.video_task import wake
from obj_retarget.workflow.io import read,write


def test_pipeline_waits_then_resumes_the_same_thread_once(tmp_path,monkeypatch):
    request=tmp_path/'request.json';write(request,{})
    job=tmp_path/'job';job.mkdir();write(job/'command.json',dict(argv=['compute']))
    write(job/'status.json',dict(state='running'))
    (job/'log.txt').write_text('{"packet":"next-decision"}\n')
    receipt=dict(schema='video-compute-await/v1',session=str(tmp_path/'session'),request=bound(request),
                 jobs=[dict(path=str(job),command=bound(job/'command.json'))])
    write(tmp_path/'await.json',receipt)
    engine=object.__new__(Run);engine.procs={};engine.stages={};engine.settings={}   # a stage outside the table: one session
    monkeypatch.setattr(agents,'poll',lambda *args:'completed')
    run=dict(thread='same-thread',tier='T2',prompt='prompt.md',rounds=2,failures=1)
    attempt=dict(dir=str(tmp_path),agent=run)
    resumed=[]
    def resume(sid,item,a,tier,prompt,kind,thread,message):
        resumed.append((thread,message));a[kind]=dict(thread=thread,rounds=0,failures=0)
    engine.agent=resume
    assert engine.watch_agent('video','sample',{},attempt,'agent') is None and not resumed
    write(job/'status.json',dict(state='done',exit_code=0,seconds=12))
    assert engine.watch_agent('video','sample',{},attempt,'agent') is None
    assert resumed[0][0]=='same-thread' and 'next-decision' in resumed[0][1]
    assert attempt['agent']['rounds']==2 and attempt['agent']['failures']==1
    assert engine.watch_agent('video','sample',{},attempt,'agent')=='done' and len(resumed)==1


def test_failed_compute_is_returned_without_becoming_a_delivery(tmp_path):
    request=tmp_path/'request.json';write(request,{})
    job=tmp_path/'job';job.mkdir();write(job/'command.json',dict(argv=['compute']))
    write(job/'status.json',dict(state='failed',exit_code=7));(job/'log.txt').write_text('calculation failed\n')
    path=tmp_path/'await.json'
    write(path,dict(schema='video-compute-await/v1',session=str(tmp_path),request=bound(request),
                    jobs=[dict(path=str(job),command=bound(job/'command.json'))]))
    value=wake.ready(path)
    assert value['jobs'][0]['exit_code']==7 and value['jobs'][0]['state']=='failed'
    assert 'delivery' not in value


def test_submit_saves_request_and_job_identity(tmp_path,monkeypatch):
    batch=type('Batch',(),dict(root=tmp_path,python='python',folder=lambda self,v:tmp_path/'video'))()
    monkeypatch.setenv('OBJ_RETARGET_BATCH',str(tmp_path));monkeypatch.setenv('OBJ_RETARGET_VIDEO','sample')
    monkeypatch.setattr(wake,'Batch',lambda root:batch)
    def start(b,v,n,command,gpu):
        folder=tmp_path/'video/jobs'/n;write(folder/'command.json',dict(argv=command))
        return dict(job=str(folder))
    monkeypatch.setattr(wake.jobs,'start',start)
    path=tmp_path/'attempt/await.json'
    value=wake.submit(tmp_path/'video/session',dict(op='baseline'),path)
    receipt=read(path)
    assert read(receipt['request']['path'])==dict(op='baseline') and value['status']=='submitted'
    assert Path(receipt['jobs'][0]['command']['path']).is_file()
