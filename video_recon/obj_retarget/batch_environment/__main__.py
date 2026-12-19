"""Compact chat entry: python -m obj_retarget.batch_environment --help."""
import argparse
import json
from pathlib import Path
from ..workflow.io import read
from . import session


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('init'); a.add_argument('session'); a.add_argument('manifest')
    a=sub.add_parser('prepare'); a.add_argument('request'); a.add_argument('output')
    a=sub.add_parser('precompute'); a.add_argument('request'); a.add_argument('output')
    a=sub.add_parser('mask-review'); a.add_argument('paths'); a.add_argument('answers'); a.add_argument('output')
    a=sub.add_parser('scan'); a.add_argument('videos'); a.add_argument('output'); a.add_argument('--recursive',action='store_true')
    for cmd in ('run','read'):
        a=sub.add_parser(cmd); a.add_argument('session'); a.add_argument('request')
    for cmd in ('status','next'):
        a=sub.add_parser(cmd); a.add_argument('session')
    a=sub.add_parser('adopt-registration'); a.add_argument('session'); a.add_argument('stage'); a.add_argument('reading'); a.add_argument('output')
    args=p.parse_args()
    try:
        if args.command=='init': value=session.init(args.session,args.manifest)
        elif args.command=='prepare':
            from .preparation import prepare
            value=prepare(read(args.request),args.output)
        elif args.command=='precompute':
            from .precompute import run
            value=run(read(args.request),args.output)
        elif args.command=='mask-review':
            from .precompute import review_masks
            value=review_masks(args.paths,read(args.answers),args.output)
        elif args.command=='scan':
            from .preparation import scan
            value=scan(args.videos,args.output,args.recursive)
        elif args.command=='run': value=session.run(args.session,read(args.request))
        elif args.command=='read': value=session.record(args.session,read(args.request))
        elif args.command=='adopt-registration':
            from .preparation import adopt
            value=adopt(args.session,args.stage,args.reading,args.output)
        else: value=session.status(args.session)
        print(json.dumps(value,ensure_ascii=False,separators=(',',':')))
    except (ValueError,KeyError,FileNotFoundError,RuntimeError) as exc:
        p.exit(2,json.dumps(dict(error=type(exc).__name__,message=str(exc)),ensure_ascii=False)+'\n')


if __name__=='__main__': main()
