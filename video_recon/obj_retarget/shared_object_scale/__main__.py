"""Compact commands; outputs are explicit immutable version directories."""
import argparse
import json
from . import workflow


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for command in ('prepare', 'fit', 'validate', 'profile', 'render'):
        p = sub.add_parser(command); p.add_argument('input'); p.add_argument('output')
        if command in ('validate', 'profile'):
            p.add_argument('--workers', type=int, default=4)
        if command == 'profile':
            p.add_argument('--scales', type=float, nargs='+')
        if command == 'render':
            p.add_argument('--samples', nargs='+')
    p = sub.add_parser('review'); p.add_argument('render'); p.add_argument('answer'); p.add_argument('output')
    p = sub.add_parser('export'); p.add_argument('result'); p.add_argument('review'); p.add_argument('output'); p.add_argument('--draft', action='store_true')
    p = sub.add_parser('extend', help='add registered videos with no usable sample to an export (registration_only)')
    p.add_argument('scale'); p.add_argument('request'); p.add_argument('output')
    p = sub.add_parser('audit'); p.add_argument('result'); p.add_argument('output'); p.add_argument('--workers', type=int, default=4)
    p.add_argument('--no-stability', action='store_true', help='skip the repeated fits (statics, lean and evidence only)')
    p = sub.add_parser('metric', help='the shared size in metres: from the person (SMPL-X), or measured lengths')
    p.add_argument('scale'); p.add_argument('output'); p.add_argument('--workflow'); p.add_argument('--measured')
    p = sub.add_parser('status'); p.add_argument('output')
    a = parser.parse_args()
    if a.command == 'prepare': result = workflow.prepare(a.input, a.output)
    elif a.command == 'fit': result = workflow.numerical(a.input, a.output)
    elif a.command == 'validate': result = workflow.validate(a.input, a.output, a.workers)
    elif a.command == 'profile': result = workflow.profile(a.input, a.output, a.scales, a.workers)
    elif a.command == 'render':
        from .review import render
        result = render(a.input, a.output, a.samples)
    elif a.command == 'review':
        from .review import review
        result = review(a.render, a.answer, a.output)
    elif a.command == 'export': result = workflow.export(a.result, a.review, a.output, a.draft)
    elif a.command == 'extend': result = workflow.extend(a.scale, a.request, a.output)
    elif a.command == 'metric':
        from .metric import metric
        result = metric(a.scale, a.output, a.workflow, a.measured)
    elif a.command == 'audit':
        from .audit import audit
        result = audit(a.result, a.output, a.workers, not a.no_stability)
    else:
        from pathlib import Path
        path = Path(a.output)/'summary.json'
        result = workflow.read(path) if path.exists() else dict(status='incomplete', output=a.output)
    print(json.dumps(result, ensure_ascii=False, separators=(',', ':')))


if __name__ == '__main__':
    main()
