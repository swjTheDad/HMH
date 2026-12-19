import argparse
import json
from pathlib import Path
from .session import initialize, solve, inputs
from ..workflow.io import read


def main():
    p = argparse.ArgumentParser(description='Fixed-asset joint object trajectory refinement')
    sub = p.add_subparsers(dest='command', required=True)
    a = sub.add_parser('batch-next'); a.add_argument('manifest')
    a = sub.add_parser('batch-finalize'); a.add_argument('manifest'); a.add_argument('output')
    a = sub.add_parser('init'); a.add_argument('request'); a.add_argument('session')
    a = sub.add_parser('solve'); a.add_argument('session'); a.add_argument('request', nargs='?')
    for name in ('candidates','apply','adjust','compare','observe','select','compose','identity','repair','branches','point-track'):
        a=sub.add_parser(name);a.add_argument('session');a.add_argument('request')
    a = sub.add_parser('next'); a.add_argument('session')
    a = sub.add_parser('status'); a.add_argument('session'); a.add_argument('--full',action='store_true')
    a = sub.add_parser('inspect'); a.add_argument('handoff'); a.add_argument('output'); a.add_argument('--frames', nargs='+', type=int)
    a = sub.add_parser('priors-template', help='environment priors template: scene faces as planes, asset parts as groups')
    a.add_argument('handoff'); a.add_argument('output')
    a = sub.add_parser('preview'); a.add_argument('session'); a.add_argument('run'); a.add_argument('--frames', nargs='+', type=int)
    a = sub.add_parser('review'); a.add_argument('session'); a.add_argument('answer')
    a = sub.add_parser('export'); a.add_argument('session'); a.add_argument('run'); a.add_argument('--candidate-only',action='store_true')
    a = sub.add_parser('timeline-review'); a.add_argument('definition'); a.add_argument('answer',nargs='?')
    a = sub.add_parser('audit', help='lean, depth and statics findings of a run, with candidates and boards')
    a.add_argument('session'); a.add_argument('run'); a.add_argument('--limitations', help='JSON {finding id: reason with evidence}')
    a.add_argument('--no-candidates', action='store_true', help='measure only; solve no mirrored candidate')
    a.add_argument('--held', help='held points (npz: frame, point_world, gap, sigma, weight), e.g. humanfit body OUT/held_points.npz')
    args = p.parse_args()
    if args.command in ('batch-next','batch-finalize'):
        from .batch import status,finalize
        result=status(args.manifest) if args.command=='batch-next' else finalize(args.manifest,args.output)
    elif args.command == 'audit':
        from .audit import audit
        result=audit(args.session,args.run,args.limitations,not args.no_candidates,args.held)
    elif args.command == 'timeline-review':
        from .timeline_review import record,template
        result=record(args.definition,args.answer) if args.answer else template(args.definition)
    elif args.command == 'next':
        from .work import next_step
        result = next_step(args.session)
    elif args.command in ('observe','select'):
        from . import work
        result = getattr(work,args.command)(args.session,args.request)
    elif args.command == 'point-track':
        from .point_tracks import make
        result = make(args.session,args.request)
    elif args.command == 'compare':
        from .boards import compare
        result = compare(args.session,args.request)
    elif args.command == 'adjust':
        from .adjust import adjust
        result=adjust(args.session,args.request)
    elif args.command == 'compose':
        from .compose import compose
        result=compose(args.session,args.request)
    elif args.command == 'repair':
        from . import repair
        r=read(args.request)
        result={'boards':repair.key_boards,'view':repair.view,'keys':repair.fix_keys,'video':repair.video}.get(
            r.get('action'),repair.repair)(args.session,r)
    elif args.command == 'branches':
        from .branches import command
        result=command(args.session,args.request)
    elif args.command == 'identity':
        from . import identity, observations
        r=read(args.request)
        from . import flow
        result={'propose':identity.propose,'register':identity.register,'remove':identity.remove,
                'observe':observations.observe,'flow':flow.track}[r['action']](args.session,r)
    elif args.command in ('candidates','apply'):
        from . import visual
        result=getattr(visual,args.command)(args.session,args.request)
    elif args.command == 'priors-template':
        from .priors import template
        result=template(args.handoff,args.output)
    elif args.command == 'inspect':
        from .review import inspect_source
        result=inspect_source(args.handoff,args.output,args.frames)
    elif args.command == 'init': result = initialize(args.request, args.session)
    elif args.command == 'solve': result = solve(args.session, args.request)
    elif args.command == 'status':
        s,_ = inputs(args.session)
        rows=[]
        for x in sorted((Path(args.session)/'runs').glob('*/result.json')):
            value=read(x);rows.append(dict(run=str(x.parent),**(value if args.full else {k:value[k] for k in ('status','seconds') if k in value})))
        result = dict(**s['summary'],runs=rows)
    else:
        from . import review
        if args.command == 'preview': result = review.preview(args.session,args.run,args.frames)
        elif args.command == 'review': result = review.record(args.session,args.answer)
        else: result = review.export(args.session,args.run,candidate_only=args.candidate_only)
    print(json.dumps(result, ensure_ascii=False, separators=(',', ':'), allow_nan=False))


if __name__ == '__main__': main()
