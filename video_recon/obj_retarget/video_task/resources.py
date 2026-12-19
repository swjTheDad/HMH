"""A conversation owns one physical GPU and its own NVIDIA Blender bridge."""
from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
import time

from ..batch_environment.gpu_pool import inventory, devices
from ..cache import lock
from ..workflow.io import write, read, process_identity, alive


def pci_bus_id(value):
    # nvidia-smi uses hexadecimal bus/device numbers; Xorg expects decimal.
    domain, bus, rest = value.strip().split(':')
    device, function = rest.split('.')
    if int(domain, 16):
        return f'PCI:{int(bus,16)}@{int(domain,16)}:{int(device,16)}:{int(function,16)}'
    return f'PCI:{int(bus,16)}:{int(device,16)}:{int(function,16)}'


def blender_environment(device, root=None, port_base=11000):
    default_state = Path(os.environ.get('HMH_BLENDER_STATE', str(Path.home() / '.cache/hmh/blender-mcp')))
    root = root or os.environ.get('OBJ_RETARGET_BLENDER_INSTANCES', str(default_state / 'instances'))
    p = subprocess.run(['nvidia-smi','--query-gpu=index,uuid,pci.bus_id',
                        '--format=csv,noheader,nounits'],check=True,capture_output=True,text=True)
    rows = [list(map(str.strip,line.split(','))) for line in p.stdout.splitlines()]
    row = next((r for r in rows if device in r[:2]), None)
    if row is None:
        raise ValueError('Unknown physical GPU: '+str(device))
    index, uuid, bus = row
    state = Path(root).resolve()/uuid; state.mkdir(parents=True,exist_ok=True)
    config = state/'xorg.conf'
    config.write_text('''Section "ServerFlags"
 Option "AutoAddDevices" "False"
 Option "AutoEnableDevices" "False"
 Option "AutoAddGPU" "False"
EndSection
Section "Device"
 Identifier "GPU"
 Driver "nvidia"
 BusID "'''+pci_bus_id(bus)+'''"
 Option "AllowEmptyInitialConfiguration" "True"
 Option "UseDisplayDevice" "None"
 Option "ProbeAllGpus" "False"
EndSection
Section "Screen"
 Identifier "Screen"
 Device "GPU"
 DefaultDepth 24
 SubSection "Display"
  Virtual 1600 1000
 EndSubSection
EndSection
''')
    graphics = state/'graphics.json'
    write(graphics,dict(backend='nvidia',xorg_config=str(config),gpu_index=int(index),gpu_uuid=uuid))
    return dict(CUDA_VISIBLE_DEVICES=uuid,OBJ_RETARGET_GPU_UUID=uuid,
                OBJ_RETARGET_BLENDER_STATE=str(state),OBJ_RETARGET_BLENDER_GRAPHICS=str(graphics),
                BLENDER_HOST='127.0.0.1',BLENDER_PORT=str(port_base+int(index)))


@contextmanager
def lease(directory, requested='all', *, min_free_mb=18000, stop=lambda:False,
          inspect=inventory, poll_seconds=2, lock_dir='/tmp/obj-retarget-gpu-locks'):
    """Wait in ordinary Python, hold the UUID lock for the entire conversation.

    The same locks are used by batch precompute. Child numerical tools inherit
    CUDA_VISIBLE_DEVICES and run directly on local cuda:0 inside this lease.
    """
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    selected=devices(inspect(),requested)
    while not stop():
        for row in inspect():
            device=row['uuid']
            if device not in selected or row['free_mb']<min_free_mb:continue
            guard=lock(Path(lock_dir)/(device+'.lock'))
            try:guard.__enter__()
            except BlockingIOError:continue
            try:
                receipt=dict(gpu_uuid=device,pid=os.getpid(),identity=process_identity(os.getpid()),
                             status='held',created_at=time.time())
                write(directory/'gpu_lease.json',receipt)
                yield dict(receipt,path=str(directory/'gpu_lease.json'))
            finally:
                write(directory/'gpu_lease.json',dict(receipt,status='released',released_at=time.time()))
                guard.__exit__(None,None,None)
            return
        time.sleep(poll_seconds)
    raise InterruptedError('GPU wait cancelled')


CARD_LOCK = 'OBJ_RETARGET_CARD_LOCK'      # the lock file of this conversation's card, where its operations take it themselves
_card = dict(depth=0, stream=None)


@contextmanager
def card():
    """This conversation's card, held for what the block computes on it. A job that runs a video_task command does not
    hold its card from start to end (batch.jobs.run): it names the card's lock here, and each operation that computes
    on the card takes it for its own time. So what needs no card (an object solve is CPU work) neither waits for the
    card nor keeps another job of the video off it, and two steps of one video queue per operation, not per command.
    Where no lock is named (the job holds the card itself, or there is no batch) the block just runs."""
    import fcntl
    path = os.environ.get(CARD_LOCK)
    if not path:
        yield
        return
    if not _card['depth']:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        stream = open(path, 'a')
        fcntl.flock(stream, fcntl.LOCK_EX)
        _card['stream'] = stream
    _card['depth'] += 1
    try:
        yield
    finally:
        _card['depth'] -= 1
        if not _card['depth']:
            _card['stream'].close()
            _card['stream'] = None


def pinned_environment():
    path=os.environ.get('OBJ_RETARGET_GPU_LEASE')
    if not path:return None
    receipt=read(path)
    if (receipt.get('status')!='held' or not alive(receipt) or
            receipt['gpu_uuid']!=os.environ.get('CUDA_VISIBLE_DEVICES')):
        raise ValueError('Pinned GPU lease is stale or CUDA device was changed')
    return receipt


def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--directory',required=True);p.add_argument('--devices',default='all')
    p.add_argument('--min-free-mb',type=float,default=18000);p.add_argument('argv',nargs=argparse.REMAINDER)
    a=p.parse_args();argv=a.argv[1:] if a.argv[:1]==['--'] else a.argv
    if not argv:raise ValueError('Command argv required')
    if pinned_environment():raise SystemExit(subprocess.call(argv))
    with lease(a.directory,a.devices,min_free_mb=a.min_free_mb) as gpu:
        env={**os.environ,'CUDA_VISIBLE_DEVICES':gpu['gpu_uuid'],'OBJ_RETARGET_GPU_LEASE':gpu['path']}
        raise SystemExit(subprocess.call(argv,env=env))


if __name__=='__main__':main()
