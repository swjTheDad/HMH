"""Main preparation of a batch of videos, up to one handoff per video (docs/MAIN_PREP.md).

python -B -m obj_retarget.workflow --root ROOT create --config CONFIG | prepare | status | pause | resume
    provide --episode ID --stage STAGE --record JSON      (a main-action stage: source_overview, mask_review)
    invalidate --episode ID --stage STAGE
    select-masks --episode ID --record JSON | rerun-masks --episode ID --record JSON
    seed-board --episode ID [--frames 0,120,240]          (the FP+SAM3 seed against the source)
    set-scale --scale SHARED_SCALE.json [--policy fixed_prior]   (the shared size, once the asset is fitted)"""
import argparse
import json
from pathlib import Path
import sys
from .engine import Engine,create
from .io import read,write,locked


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter);p.add_argument("--root",required=True)
    sub=p.add_subparsers(dest="command",required=True)
    a=sub.add_parser("create");a.add_argument("--config",required=True)
    for name in ("prepare","status","pause","resume"):sub.add_parser(name)
    a=sub.add_parser("set-scale");a.add_argument("--scale",required=True);a.add_argument("--policy")
    for name in ("provide","invalidate","select-masks","rerun-masks","seed-board"):
        a=sub.add_parser(name);a.add_argument("--episode",required=True)
        if name in ("provide","invalidate"):a.add_argument("--stage",required=True)
        if name in ("provide","select-masks","rerun-masks"):a.add_argument("--record",required=True)
        if name=="seed-board":a.add_argument("--frames",help="comma-separated frames (default: first, middle, last, seed)")
    a=p.parse_args()
    if a.command=="create":
        value=create(a.root,read(a.config));return dict(root=str(Path(a.root).resolve()),run_id=value["run_id"],videos=len(value["config"]["videos"]))
    e=Engine(a.root)
    if a.command=="prepare":return e.prepare()
    if a.command=="status":return e.status()
    if a.command=="set-scale":return e.set_scale(a.scale,a.policy)
    if a.command=="provide":
        e.provide(a.episode,a.stage,read(a.record));return dict(episode_id=a.episode,stage=a.stage,status="complete")
    if a.command=="invalidate":
        e.invalidate(a.episode,a.stage);return dict(episode_id=a.episode,stage=a.stage,status="invalidated")
    if a.command=="select-masks":
        from .selection import select
        return select(e,a.episode,read(a.record))
    if a.command=="rerun-masks":
        record=read(a.record)
        if not record.get('notes'):raise ValueError('Explain the changed SAM target/person prompt or identity selection')
        e.invalidate(a.episode,'sam3');write(e.ep(a.episode)/'sam3_options.json',record)
        return dict(episode_id=a.episode,next='prepare; sampled source overview and independent DA3/Human3R predictions are retained')
    if a.command=="seed-board":
        from .seed_board import board
        return board(e,a.episode,[int(f) for f in a.frames.split(',')] if a.frames else None)
    if a.command=="pause":
        from . import processes
        from .io import alive
        with locked(e.root/".lock"):
            task=read(e.root/"workflow.json");task["paused"]=True;write(e.root/"workflow.json",task)
        # model runs use their own process groups; stop the registered owners
        for path in e.root.glob("episodes/**/*process.json"):
            row=read(path)
            if alive(row):processes.terminate(row)
        return dict(paused=True,episodes=len(e.videos))
    if a.command=="resume":
        with locked(e.root/".lock"):
            task=read(e.root/"workflow.json");task["paused"]=False;write(e.root/"workflow.json",task)
        return dict(paused=False,next="prepare")


if __name__=="__main__":
    try:print(json.dumps(main(),ensure_ascii=False,indent=2))
    except (ValueError,KeyError,FileNotFoundError,RuntimeError) as exc:
        print(json.dumps(dict(error=type(exc).__name__,message=str(exc)),ensure_ascii=False),file=sys.stderr);sys.exit(2)
