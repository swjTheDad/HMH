"""Codex stdio entry: ensure a local Blender UI is alive, then run MCP."""
import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

ROOT=Path(os.environ.get('OBJ_RETARGET_BLENDER_MCP_ROOT', str(Path.home() / 'tools/blender-mcp')))
STATE=Path(os.environ.get('OBJ_RETARGET_BLENDER_STATE') or os.environ.get('HMH_BLENDER_STATE') or str(Path.home() / '.cache/hmh/blender-mcp'))
PORT=int(os.environ.get('BLENDER_PORT','9876'))

def listening():
    try:
        with socket.create_connection(('127.0.0.1',PORT),timeout=.25):return True
    except OSError:return False

def graphics_environment():
    """Use an explicitly configured backend; never silently fall back to CPU."""
    config_path=Path(os.environ.get('OBJ_RETARGET_BLENDER_GRAPHICS',str(ROOT/'graphics.json')))
    config=json.loads(config_path.read_text()) if config_path.exists() else {'backend':'software'}
    backend=config.get('backend','software')
    if backend not in ('nvidia','software'):
        raise ValueError('graphics.json backend must be nvidia or software')
    env=os.environ.copy()
    if backend=='nvidia':
        for key in ('LIBGL_ALWAYS_SOFTWARE','GALLIUM_DRIVER','MESA_LOADER_DRIVER_OVERRIDE'):
            env.pop(key,None)
        env['__GLX_VENDOR_LIBRARY_NAME']='nvidia'
    else:
        env['LIBGL_ALWAYS_SOFTWARE']='1'
    state_path=STATE/'graphics_runtime.json'
    old=json.loads(state_path.read_text()) if state_path.exists() else {}
    process=None
    display=old.get('display')
    pid=old.get('xserver_pid')
    reusable=False
    if old.get('backend')==backend and old.get('gpu_index')==config.get('gpu_index') and pid and display:
        proc=Path('/proc')/str(int(pid))/'cmdline'
        command=proc.read_bytes().split(b'\0') if proc.exists() else []
        expected=b'/usr/lib/xorg/Xorg' if backend=='nvidia' else b'/usr/bin/Xvfb'
        reusable=bool(command and command[0]==expected and display.encode() in command
                      and Path('/tmp/.X11-unix/X'+display[1:]).exists())
    if not reusable:
        with open('/tmp/obj-retarget-xdisplay.lock','a') as display_lock:
            fcntl.flock(display_lock,fcntl.LOCK_EX)
            number=next(n for n in range(107,140) if not Path(f'/tmp/.X11-unix/X{n}').exists() and not Path(f'/tmp/.X{n}-lock').exists())
            display=f':{number}'
            if backend=='nvidia':
                args=['/usr/lib/xorg/Xorg',display,'-config',config['xorg_config'],
                      '-logfile',str(STATE/'xorg-nvidia.log'),'-noreset','-nolisten','tcp','-novtswitch','-sharevts']
            else:
                args=['/usr/bin/Xvfb',display,'-screen','0','1600x1000x24','-nolisten','tcp']
            with (STATE/'graphics-server.log').open('ab') as log:
                process=subprocess.Popen(args,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
            pid=process.pid
            deadline=time.monotonic()+10
            while not Path('/tmp/.X11-unix/X'+display[1:]).exists():
                if process.poll() is not None or time.monotonic()>deadline:
                    raise RuntimeError('X server failed to create its display')
                time.sleep(.1)
    env['DISPLAY']=display
    deadline=time.monotonic()+15
    renderer=None
    while time.monotonic()<deadline:
        if process is not None and process.poll() is not None:
            raise RuntimeError(f"Graphics server stopped; see {STATE / 'graphics-server.log'}")
        if Path('/tmp/.X11-unix/X'+display[1:]).exists():
            if backend=='software':break
            probe=subprocess.run(['/usr/bin/glxinfo','-B'],env=env,capture_output=True,text=True,timeout=5)
            lines=[line for line in probe.stdout.splitlines() if line.startswith('OpenGL renderer string:')]
            if probe.returncode==0 and lines and 'NVIDIA' in lines[0]:
                renderer=lines[0].split(':',1)[1].strip();break
        time.sleep(.2)
    else:
        if process is not None:process.terminate()
        raise RuntimeError('Selected graphics backend is unavailable; no software fallback')
    meta=dict(backend=backend,display=display,xserver_pid=pid,renderer=renderer,gpu_index=config.get('gpu_index'))
    state_path.write_text(json.dumps(meta,indent=2)+'\n')
    return env,meta,process

def _adopt_running_blender(port: int, expected_gpu_uuid: str | None = None) -> dict | None:
    """Adopt an already-running local Blender MCP bridge listening on `port` for this GPU without touching external dirs."""
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit():
            continue
        try:
            cmd = (entry / 'cmdline').read_bytes().split(b'\0')
            if not cmd or b'blender' not in Path(cmd[0].decode('utf-8', 'ignore')).name.lower().encode():
                continue
            if not any(b'start_blender.py' in arg for arg in cmd):
                continue
            raw_env = (entry / 'environ').read_bytes().split(b'\0')
        except OSError:
            continue
        env_map = {}
        for kv in raw_env:
            if b'=' in kv:
                k, v = kv.split(b'=', 1)
                env_map[k.decode('utf-8', 'ignore')] = v.decode('utf-8', 'ignore')
        if env_map.get('BLENDER_PORT') != str(port):
            continue
        if expected_gpu_uuid and expected_gpu_uuid.startswith('GPU-'):
            cdev = env_map.get('CUDA_VISIBLE_DEVICES', '')
            if cdev and cdev != expected_gpu_uuid:
                continue
        return dict(
            blender_pid=int(entry.name),
            adopted=True,
            display=env_map.get('DISPLAY'),
            gpu_uuid=env_map.get('CUDA_VISIBLE_DEVICES'),
            host='127.0.0.1',
            port=port,
        )
    return None


def ensure_blender():
    STATE.mkdir(parents=True,exist_ok=True)
    for name in ['config','tmp']:(STATE/name).mkdir(exist_ok=True)
    with (STATE/'startup.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if listening():
            runtime=STATE/'runtime.json'
            if runtime.exists() and json.loads(runtime.read_text()).get('port')==PORT:
                return
            adopted=_adopt_running_blender(PORT, STATE.name if STATE.name.startswith('GPU-') else None)
            if adopted is not None:
                runtime.write_text(json.dumps(adopted,indent=2)+'\n')
                return
            raise RuntimeError('Port is occupied by another Blender instance')
        env,graphics,xproc=graphics_environment()
        env.update(DISABLE_TELEMETRY='true',BLENDER_HOST='127.0.0.1',BLENDER_PORT=str(PORT),BLENDER_USER_CONFIG=str(STATE/'config'),TMPDIR=str(STATE/'tmp'),OMP_NUM_THREADS='4')
        with (STATE/'blender.log').open('ab') as log:
            bproc=subprocess.Popen(['/usr/bin/blender','--factory-startup','-noaudio','--python',str(ROOT/'start_blender.py')],env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
        (STATE/'runtime.json').write_text(json.dumps(dict(blender_pid=bproc.pid,
            xvfb_pid=graphics['xserver_pid'] if graphics['backend']=='software' else None,
            xserver_pid=graphics['xserver_pid'],graphics_backend=graphics['backend'],
            graphics_renderer=graphics['renderer'],gpu_index=graphics['gpu_index'],
            display=graphics['display'],host='127.0.0.1',port=PORT),indent=2))
        deadline=time.monotonic()+45
        while not listening():
            if bproc.poll() is not None or time.monotonic()>deadline:
                if bproc.poll() is None:bproc.terminate()
                if xproc is not None:xproc.terminate()
                raise RuntimeError(f"Blender bridge did not start; see {STATE / 'blender.log'}")
            time.sleep(.2)

if __name__=='__main__':
    ensure_blender()
    if '--ensure-only' in sys.argv:
        print(f'Blender bridge ready on 127.0.0.1:{PORT}')
    else:
        env=os.environ.copy();env.update(DISABLE_TELEMETRY='true',BLENDER_HOST='127.0.0.1',BLENDER_PORT=str(PORT),TMPDIR=str(STATE/'tmp'),XDG_DATA_HOME=str(STATE/'share'))
        os.execve(str(ROOT/'.venv/bin/mcp-for-blender'),[str(ROOT/'.venv/bin/mcp-for-blender')],env)
