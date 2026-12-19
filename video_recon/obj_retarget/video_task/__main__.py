"""One video: prepared handoff -> semantics, object, hands, humanfit, result video, delivery.

python -B -m obj_retarget.video_task init HANDOFF SESSION | next SESSION | run SESSION REQUEST |
    record SESSION REQUEST | hands SESSION REQUEST | finalize SESSION REQUEST | handoff SESSION OUT |
    carry SESSION STAGE...   (record stale stages again after a semantics revision they do not read)"""
import argparse
import json
from pathlib import Path
from ..workflow.io import read


def logged(root, execute, request):
    """Keep model/runtime chatter out of the compact orchestration response."""
    import contextlib
    import traceback
    import uuid
    folder=Path(root)/'logs';folder.mkdir(parents=True,exist_ok=True)
    log=folder/(uuid.uuid4().hex+'.log');error=None
    with log.open('x') as stream,contextlib.redirect_stdout(stream),contextlib.redirect_stderr(stream):
        try:result=execute(root,request)
        except Exception as exc:
            traceback.print_exc();error=str(exc)
    if error is not None:
        print(json.dumps(dict(error=error,log=str(log)),ensure_ascii=False,separators=(',',':')))
        raise SystemExit(1)
    return dict(result,log=str(log))


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('init');a.add_argument('handoff');a.add_argument('output')
    a=sub.add_parser('next');a.add_argument('session')
    a=sub.add_parser('prepare-config');a.add_argument('request');a.add_argument('output')
    for name in ('run','record','finalize','hands'):
        a=sub.add_parser(name);a.add_argument('session');a.add_argument('request')
    a=sub.add_parser('step',help='one transaction, inline artifacts and the next decision packet')
    a.add_argument('session');a.add_argument('request',nargs='?');a.add_argument('--json',dest='inline')
    a=sub.add_parser('submit',help='compute in the background and park this pipeline model turn')
    a.add_argument('session');a.add_argument('request',nargs='?');a.add_argument('--json',dest='inline')
    a.add_argument('--await-file',required=True);a.add_argument('--cpu',action='store_true')
    a=sub.add_parser('handoff');a.add_argument('session');a.add_argument('output')
    a=sub.add_parser('carry');a.add_argument('session');a.add_argument('stages',nargs='+')
    a=p.parse_args()
    from . import session
    if a.command=='prepare-config':
        from .preparation import configuration
        r=configuration(read(a.request),a.output)
    elif a.command=='init':r=session.init(a.handoff,a.output)
    elif a.command=='next':r=session.next_step(a.session)
    elif a.command=='handoff':
        if Path(a.output).exists():raise FileExistsError('Choose a new handoff path')
        session.child_handoff(a.session,a.output);r=dict(handoff=a.output)
    elif a.command=='record':r=session.record(a.session,session.absolute(read(a.request),a.session))
    elif a.command=='carry':r=session.carry(a.session,a.stages)
    elif a.command=='hands':
        from .hands import execute
        r=logged(a.session,execute,session.absolute(read(a.request),a.session))
    elif a.command in ('step','submit'):
        import sys
        from .step import step
        value=json.loads(a.inline) if a.inline else (json.load(sys.stdin) if a.request=='-' else read(a.request) if a.request else {})
        value=session.absolute(value,a.session)        # paths as receipts write them: from $S and $V
        if a.command=='submit':
            from .wake import submit
            r=submit(a.session,value,a.await_file,a.cpu)
        else:r=logged(a.session,step,value)
    elif a.command=='run':
        from .operations import execute
        r=logged(a.session,execute,session.absolute(read(a.request),a.session))
    else:
        from .delivery import finalize
        r=finalize(a.session,session.absolute(read(a.request),a.session))
    print(json.dumps(r,ensure_ascii=False,separators=(',',':'),allow_nan=False))


if __name__=='__main__':main()
