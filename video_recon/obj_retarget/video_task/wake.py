"""Park a model turn while durable computation runs; wake it only at completion."""
import os
from pathlib import Path
import sys
import uuid

from ..batch import jobs
from ..batch.layout import Batch
from ..workflow.io import read, write, under
from .contract import bound, verify


def submit(root, request, await_path, cpu=False):
    batch=Batch(os.environ['OBJ_RETARGET_BATCH'])
    video=os.environ['OBJ_RETARGET_VIDEO']
    root=under(root,batch.root)
    await_path=under(await_path,batch.root)
    name='step_'+uuid.uuid4().hex
    payload=root/'requests'/(name+'.json')
    write(payload,request)
    command=[sys.executable,'-B','-m','obj_retarget.video_task','step',str(root),str(payload)]
    # Preserve an isolated caller's explicitly selected checkout in its worker.
    if sys.flags.isolated:
        code=str(Path(__file__).resolve().parents[2])
        bootstrap='import runpy,sys;sys.path.insert(0,sys.argv.pop(1));runpy.run_module("obj_retarget.video_task",run_name="__main__")'
        command=[sys.executable,'-I','-B','-c',bootstrap,code,'step',str(root),str(payload)]
    queued=jobs.start(batch,video,name,command,gpu=not cpu)
    receipt=dict(schema='video-compute-await/v1',session=str(root),request=bound(payload),
                 jobs=[dict(path=queued['job'],command=bound(Path(queued['job'])/'command.json'))])
    write(await_path,receipt)
    return dict(await_file=str(await_path),job=queued['job'],status='submitted',
                next='End this model turn while waiting. The pipeline resumes the same thread with the completed packet.')


def ready(path):
    """None while any job runs; a compact completion message, including failures, otherwise: each job's outcome in
    brief (jobs.outcome), the whole of it in its log and in the packet it names."""
    receipt=read(path)
    if receipt.get('schema')!='video-compute-await/v1' or not receipt.get('jobs'):
        raise ValueError('Invalid computation wait receipt')
    verify(receipt['request'])
    rows=[]
    for item in receipt['jobs']:
        verify(item['command'])
        folder=Path(item['path']).resolve()
        if Path(item['command']['path']).resolve()!=folder/'command.json':
            raise ValueError('Wait receipt names another job command')
        value=jobs.status(folder)
        if value['state'] not in jobs.DONE:
            return None
        rows.append(dict(jobs.outcome(folder,5,value),job=str(folder),exit_code=value.get('exit_code')))
    return dict(await_file=str(Path(path).resolve()),session=receipt['session'],jobs=rows)
