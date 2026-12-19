"""Independent source contact audit: prepare, screen, snapshot, compare, boards, adjudicate."""
import argparse
import json
from pathlib import Path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    c = sub.add_parser('prepare', help='source-only packet for a fresh model instance')
    c.add_argument('config'); c.add_argument('output')
    c = sub.add_parser('screen', help='source readings/masks -> window-selection cues')
    c.add_argument('observations'); c.add_argument('readings'); c.add_argument('output')
    c.add_argument('--source-size', required=True, help='WIDTH,HEIGHT in original pixels')
    c = sub.add_parser('validate', help='validate a returned blind annotation and its evidence')
    c.add_argument('annotation')
    c = sub.add_parser('snapshot', help='native semantics, handseq plan and final SMPL-X geometry')
    c.add_argument('session'); c.add_argument('output'); c.add_argument('--run'); c.add_argument('--lines')
    c.add_argument('--device', default='cuda')
    c = sub.add_parser('plan', help='compare a native line file before solving hands')
    c.add_argument('annotation'); c.add_argument('lines'); c.add_argument('output')
    c = sub.add_parser('compare')
    c.add_argument('annotation'); c.add_argument('snapshot'); c.add_argument('output'); c.add_argument('--region-map')
    c = sub.add_parser('boards', help='same source crops and a non-source camera for contradictions')
    c.add_argument('comparison'); c.add_argument('output'); c.add_argument('--findings', help='comma-separated IDs')
    c.add_argument('--device', default='cuda')
    c = sub.add_parser('adjudicate')
    c.add_argument('request'); c.add_argument('output')
    c = sub.add_parser('regions', help='source/overlay/opposite views of explicit native region expressions')
    c.add_argument('snapshot'); c.add_argument('output'); c.add_argument('--expressions', required=True, help='semicolon-separated')
    c.add_argument('--frame', required=True, type=int); c.add_argument('--bbox', help='source X0,Y0,X1,Y1')
    c.add_argument('--device', default='cuda')
    a = p.parse_args(argv)
    if a.command == 'prepare':
        from .source import prepare
        value = prepare(a.config, a.output)
    elif a.command == 'screen':
        from .native import screen
        value = screen(a.observations, a.readings, [int(v) for v in a.source_size.split(',')], a.output)
    elif a.command == 'validate':
        from .source import validate_annotation
        annotation, packet = validate_annotation(a.annotation)
        value = dict(valid=True, events=len(annotation['events']), frame_count=packet['frame_count'])
    elif a.command == 'snapshot':
        from .native import snapshot
        value = snapshot(a.session, a.output, a.run, a.lines, a.device)
    elif a.command == 'plan':
        from .source import validate_annotation
        from .native import plan_claims
        from ..video_task.contract import bound
        from ..workflow.io import read, write
        _, packet = validate_annotation(a.annotation)
        out = Path(a.output).resolve(); out.mkdir(parents=True, exist_ok=False)
        snap = dict(schema='contact-delivery-snapshot/v1', source_sha256=packet['source_sha256'],
                    frame_count=packet['frame_count'], layers=dict(handseq=plan_claims(read(a.lines), packet['frame_count'])),
                    inputs=[bound(a.lines)], region_masks={})
        write(out / 'snapshot.json', snap)
        from .compare import compare
        report = compare(a.annotation, out / 'snapshot.json', out / 'comparison')
        value = dict(comparison=str(out / 'comparison' / 'comparison.json'), findings=len(report['findings']), coverage=report['coverage'])
    elif a.command == 'compare':
        from .compare import compare
        report = compare(a.annotation, a.snapshot, a.output, a.region_map)
        value = dict(comparison=str(Path(a.output).resolve() / 'comparison.json'), status=report['status'],
                     findings=len(report['findings']), coverage=report['coverage'])
    elif a.command == 'boards':
        from .native import boards
        value = boards(a.comparison, a.output, a.findings.split(',') if a.findings else None, a.device)
    elif a.command == 'regions':
        from .native import region_board
        value = region_board(a.snapshot, a.expressions.split(';'), a.output, a.frame,
                             [int(v) for v in a.bbox.split(',')] if a.bbox else None, a.device)
    else:
        from .compare import adjudicate
        report = adjudicate(a.request, a.output)
        value = dict(adjudication=str(Path(a.output).resolve()), status=report['status'])
    print(json.dumps(value, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
