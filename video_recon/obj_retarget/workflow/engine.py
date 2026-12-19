"""Durable main preparation of every video, up to its handoff."""
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import copy
import os
from pathlib import Path
import sys
import time
import uuid
from . import SCHEMA
from .graph import by_name, stages, ready, descendants
from .io import read, write, locked, stamp, stamps, unchanged, event, alive, process_identity
from .schema import configuration, identifier
from . import processes

CODE = Path(__file__).resolve().parents[2]


def gpu_devices(config):
    """The cards main preparation may use (older configs kept them under worker)."""
    devices=config.get('gpu_devices',config.get('precompute_devices',config.get('worker',{}).get('gpu_devices')))
    if isinstance(devices,str):devices=[d for d in devices.split(',') if d]
    if not devices:raise ValueError('Set gpu_devices: the cards this batch may use')
    return list(devices)


def create(root, config):
    root = Path(root).resolve()
    configuration(config)
    root.mkdir(parents=True, exist_ok=True)
    with locked(root/".lock"):
        if (root/"workflow.json").exists():
            if read(root/"workflow.json")["config"] != config:
                raise ValueError("Existing workflow configuration differs; use a new run or revision")
            return read(root/"workflow.json")
        task = dict(schema=SCHEMA, run_id=uuid.uuid4().hex[:12], created_at=time.time(),
                    config=copy.deepcopy(config), code_dir=str(CODE), paused=False)
        write(root/"workflow.json", task)
        for video in config["videos"]:
            ep = root/"episodes"/video["episode_id"]
            ep.mkdir(parents=True, exist_ok=True)
            write(ep/"input.json", video)
            write(ep/"state.json", dict(stages={}))
    return task


class Engine:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.task = read(self.root/"workflow.json")
        if self.task.get("schema") != SCHEMA:
            raise ValueError("Workflow ownership contract changed; create a new run, preserve historical runs")
        self.config = self.task["config"]
        self.by_name = by_name(self.config)
        self.stages = stages(self.config)
        self.videos = {v["episode_id"]: v for v in self.config["videos"]}

    def ep(self, episode):
        if episode not in self.videos:
            raise ValueError("Unknown episode")
        return self.root/"episodes"/identifier(episode)

    def paused(self):
        return read(self.root/"workflow.json").get("paused", False)

    def state(self, episode):
        return read(self.ep(episode)/"state.json")

    def update_stage(self, episode, stage, **fields):
        ep = self.ep(episode)
        with locked(ep/".state.lock"):
            state = read(ep/"state.json")
            state["stages"][stage] = dict(state["stages"].get(stage, {}), **fields)
            write(ep/"state.json", state)

    def result(self, episode, stage):
        row = self.state(episode)["stages"].get(stage, {})
        if row.get("status") != "complete":
            raise ValueError(f"{episode}/{stage} is not complete")
        return read(row["result"])

    def refresh(self, episode):
        """Invalidate changed artifacts and dependents, never silently overwrite history."""
        ep = self.ep(episode)
        with locked(ep/".state.lock"):
            state = read(ep/"state.json")
            stale = set()
            for name, row in state["stages"].items():
                if row.get("status") == "complete" and not unchanged(row.get("files", [])):
                    stale |= descendants(name, self.config)
            for name in stale:
                old = state["stages"].get(name, {})
                state["stages"][name] = dict(old, status="stale")
            if stale:
                write(ep/"state.json", state)
            return sorted(stale)

    def invalidate(self, episode, stage):
        if stage not in self.by_name:
            raise ValueError("Unknown stage")
        ep = self.ep(episode)
        with locked(ep/".state.lock"):
            state = read(ep/"state.json")
            for name in descendants(stage, self.config):
                row = state["stages"].get(name, {})
                state["stages"][name] = dict(row, status="stale")
            write(ep/"state.json", state)

    def spec(self, episode, stage, output):
        options=self.ep(episode)/"sam3_options.json"
        return dict(schema=SCHEMA, episode=self.videos[episode], stage=stage,
                    output=str(output), workflow_root=str(self.root), config=self.config,
                    dependencies={d:self.result(episode,d) for d in self.by_name[stage].dependencies},
                    imports=self.videos[episode].get("imports", {}),
                    sam3_options=read(options) if stage=="sam3" and options.exists() else {})

    def finish(self, episode, stage, output, result, elapsed):
        from .validation import validate_result, referenced_files
        validate_result(stage, result, self, episode)
        path = output/"result.json"
        write(path, result)
        files = [path, self.ep(episode)/"input.json", Path(self.videos[episode]["video"])]
        runtime=self.config.get("runtime")
        if runtime and isinstance(runtime,str):files.append(Path(runtime))
        options=self.ep(episode)/"sam3_options.json"
        if stage=="sam3" and options.exists():files.append(options)
        imported=self.videos[episode].get('imports',{}).get(stage)
        if isinstance(imported,str):files.append(Path(imported))
        files += referenced_files(stage, result)
        self.update_stage(episode, stage, status="complete", result=str(path),
                          files=stamps(files), finished_at=time.time(), wall_seconds=elapsed)
        event(self.root/"events.jsonl", "stage_complete", episode=episode, stage=stage,
              wall_seconds=elapsed, result=str(path))

    def execute(self, episode, stage):
        ep = self.ep(episode)
        with locked(ep/f".{stage}.lock"):
            row = self.state(episode)["stages"].get(stage, {})
            if row.get("status") == "complete":
                return
            if self.paused():
                return
            version = int(row.get("version", 0))+1
            output = ep/"preparation"/stage/f"v{version:04d}"
            while output.exists():
                version+=1;output=ep/"preparation"/stage/f"v{version:04d}"
            output.mkdir(parents=True, exist_ok=False)
            spec = self.spec(episode, stage, output)
            write(output/"request.json", spec)
            self.update_stage(episode, stage, status="running", version=version,
                              output=str(output), started_at=time.time(),owner=dict(pid=os.getpid(),identity=process_identity(os.getpid())))
            start = time.monotonic()
            try:
                imported = spec["imports"].get(stage)
                if stage=='sam3' and spec.get('sam3_options'):imported=None
                if imported is not None:
                    # Import is data reuse, not visual acceptance. Review stages
                    # still need explicit evidence-bearing records.
                    result = read(imported) if isinstance(imported, str) else imported
                    self.finish(episode, stage, output, result, time.monotonic()-start)
                    return
                if stage=='asset' and self.config.get('shared_object_scale'):
                    from ..video_task.contract import shared_asset
                    self.finish(episode,stage,output,shared_asset(self.config,episode),time.monotonic()-start)
                    return
                if self.by_name[stage].main_action:
                    from .requests import main_request
                    request = main_request(stage, spec)
                    write(output/"main_request.json", request)
                    self.update_stage(episode, stage, status="awaiting_main", request=str(output/"main_request.json"))
                    return
                args = [sys.executable, "-B", "-m", "obj_retarget.workflow.backend", "--request", str(output/"request.json")]
                env = os.environ.copy()
                env.update(PYTHONPATH=str(CODE)+os.pathsep+env.get("PYTHONPATH", ""),
                           PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="4", MUJOCO_GL="egl")
                if self.by_name[stage].gpu:
                    # One GPU per model run, leased with the same per-card locks as the per-video jobs.
                    devices=','.join(map(str,gpu_devices(self.config)))
                    args=[sys.executable,'-B','-m','obj_retarget.video_task.resources','--directory',str(output/'gpu'),
                          '--devices',devices,'--min-free-mb',str(self.config.get('gpu_min_free_mb',18000)),'--',*args]
                elapsed = processes.run(args, cwd=CODE, env=env, log=output/"run.log",
                                        process_file=output/"process.json", paused=self.paused)
                self.finish(episode, stage, output, read(output/"result.json"), elapsed)
            except BaseException as exc:
                self.update_stage(episode, stage, status="paused" if isinstance(exc, InterruptedError) else "failed",
                                  error_type=type(exc).__name__, message=str(exc), wall_seconds=time.monotonic()-start)
                event(self.root/"events.jsonl", "stage_failed", episode=episode, stage=stage,
                      error_type=type(exc).__name__, message=str(exc))
                if not isinstance(exc, Exception):
                    raise

    def set_scale(self, path, policy=None):
        """Add (or replace) the shared-size export after the asset and its size were fitted on this workflow's
        observations; every video's asset stage and its dependents are prepared again."""
        from .io import read as load
        if not Path(path).is_file() or 'videos' not in load(path):
            raise ValueError('Not a shared_object_scale export: '+str(path))
        with locked(self.root/".lock"):
            task=read(self.root/"workflow.json")
            task["config"]["shared_object_scale"]=str(Path(path).resolve())
            if policy:task["config"]["shared_scale_policy"]=policy
            write(self.root/"workflow.json",task)
        self.__init__(self.root)
        for episode in self.videos:
            self.invalidate(episode,"asset")
            row=self.state(episode)["stages"].get("asset",{})
            if row.get("status")=="awaiting_main":self.update_stage(episode,"asset",status="stale")
        return dict(shared_object_scale=self.config["shared_object_scale"],next="prepare")

    def provide(self, episode, stage, record):
        """Called by main after actual viewing/image generation, without user approval gates."""
        if stage not in self.by_name or not self.by_name[stage].main_action:
            raise ValueError("Only main-action stages accept a review/provider response")
        self.refresh(episode)
        for dependency in self.by_name[stage].dependencies:self.result(episode,dependency)
        row = self.state(episode)["stages"].get(stage, {})
        if row.get("status") != "awaiting_main":
            raise ValueError("Prepare dependencies before supplying this result")
        with locked(self.ep(episode)/f".{stage}.lock"):
            self.finish(episode, stage, Path(row["output"]), record, 0.)

    def prepare(self):
        # A single coordinator owns dependency transitions; models can run in
        # parallel without parallel main-agent conversations.
        with locked(self.root/".prepare.lock"):
            for episode in self.videos:
                for name,row in self.state(episode)["stages"].items():
                    if row.get("status")=="running" and not alive(row.get("owner",{})):
                        for p in Path(row["output"]).glob("*process.json"):
                            processes.terminate(read(p))
                        self.update_stage(episode,name,status="paused",message="Recovered interrupted owner; preserve old output and restart a new revision")
                self.refresh(episode)
            with ThreadPoolExecutor(max_workers=self.config.get("max_parallel_compute", 3)) as pool:
                futures={}
                while not self.paused():
                    queued=set(futures.values());jobs=[]
                    for eid in self.videos:
                        state=self.state(eid)["stages"]
                        jobs.extend((eid,s.name) for s in ready(state, self.config)
                                    if state.get(s.name,{}).get("status")!="awaiting_main" and (eid,s.name) not in queued)
                    for job in jobs:futures[pool.submit(self.execute,*job)]=job
                    if not futures:break
                    # Independent stages become runnable as soon as their own
                    # dependencies finish, not after every video's slowest model.
                    done,_=wait(futures,timeout=.5,return_when=FIRST_COMPLETED)
                    for future in done:future.result();del futures[future]
            return self.status()

    def handoff(self, episode):
        """The prepared handoff file of a video, or None while it is not ready."""
        row=self.state(episode)["stages"].get("handoff",{})
        return row["result"] if row.get("status")=="complete" else None

    def status(self):
        rows=[]
        for eid in self.videos:
            state=self.state(eid)
            rows.append(dict(episode_id=eid,video=Path(self.videos[eid]["video"]).name,
                             ready=state["stages"].get("handoff",{}).get("status")=="complete",
                             handoff=self.handoff(eid),
                             waiting=[dict(stage=k,request=v.get("request")) for k,v in state["stages"].items() if v.get("status")=="awaiting_main"],
                             failed=[dict(stage=k,message=v.get("message")) for k,v in state["stages"].items() if v.get("status")=="failed"]))
        return dict(paused=self.paused(),all_prepared=all(r["ready"] for r in rows),episodes=rows)
