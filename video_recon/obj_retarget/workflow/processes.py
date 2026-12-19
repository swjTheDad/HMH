"""Cancellable subprocess ownership, including queued and detached GPU work."""
import os
from pathlib import Path
import signal
import subprocess
import time
from .io import write, process_identity, alive


def terminate(row, grace=3.):
    if not alive(row):
        return
    # Capture identities while the original owner is alive. Its children can
    # outlive a TERM-terminated leader; never signal an unrelated reused PID.
    members=[]
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit():continue
        try:
            pid=int(entry.name)
            if os.getpgid(pid)==row['pid']:members.append(dict(pid=pid,identity=process_identity(pid)))
        except ProcessLookupError:pass
    try:
        os.killpg(row["pid"], signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + grace
    while any(alive(member) for member in members) and time.monotonic() < deadline:
        time.sleep(.05)
    for member in members:
        if alive(member):
            try:os.kill(member['pid'],signal.SIGKILL)
            except ProcessLookupError:pass


def run(argv, *, cwd, env, log, process_file, paused=lambda: False):
    """Waits in an ordinary process; never wakes a model to poll GPU work."""
    if paused():
        raise InterruptedError("Workflow paused")
    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with log.open("w") as stream:
        proc = subprocess.Popen(list(map(str, argv)), cwd=cwd, env=env,
                                stdout=stream, stderr=subprocess.STDOUT,
                                start_new_session=True)
        row = dict(pid=proc.pid, identity=process_identity(proc.pid), started_at=time.time())
        write(process_file, row)
        try:
            while proc.poll() is None:
                if paused():
                    raise InterruptedError("Workflow paused")
                time.sleep(.25)
            if proc.returncode:
                raise RuntimeError(f"Command exited {proc.returncode}; inspect {log}")
        finally:
            terminate(row)
            proc.wait()
            write(process_file, dict(row, finished_at=time.time(), exit_code=proc.returncode,
                                     wall_seconds=time.monotonic()-start))
    return time.monotonic()-start


def module_command(module, *arguments):
    """argv that runs `python -m MODULE ARGUMENTS` with this interpreter from this checkout, whatever the caller's
    sys.path came from (an isolated interpreter, -I, does not hand its path to a child)."""
    import sys
    code = str(Path(__file__).resolve().parents[2])
    bootstrap = ('import runpy,sys;sys.path.insert(0,sys.argv.pop(1));module=sys.argv.pop(1);'
                 'sys.argv[0]=module;runpy.run_module(module,run_name="__main__",alter_sys=True)')
    return [sys.executable, '-B', '-c', bootstrap, code, module, *map(str, arguments)]

