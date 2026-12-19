"""Have a set of images looked at by a fresh viewer, outside this conversation's context (docs/LOOK.md).

python -B -m obj_retarget.look new LOOK --ask QUESTION [--images P ...] [--glob PATTERN ...] [--packet PACKET.json]
        [--match TEXT ...] [--session S] [--kind KIND ...] [--legend TEXT|@FILE] [--context TEXT|@FILE] [--each TEXT]
        [--findings AUDIT.json] [--video VIDEO] [--per N] [--extra N]
python -B -m obj_retarget.look check LOOK [--all] [--part ANSWER_NAME]
python -B -m obj_retarget.look kinds
"""
import argparse
import json
from pathlib import Path


def text(value):
    if value and value.startswith('@'):
        return Path(value[1:]).read_text()
    return value or ''


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    a = sub.add_parser('new', help='write a look: the images, the question, one task per viewer')
    a.add_argument('look')
    a.add_argument('--ask', required=True, help='what the viewer checks, and what would count as wrong')
    a.add_argument('--images', nargs='*', default=[])
    a.add_argument('--glob', nargs='*', default=[], help='patterns, quoted')
    a.add_argument('--packet', help="a step's packet.json: its boards")
    a.add_argument('--match', nargs='*', help='keep only the paths that contain one of these')
    a.add_argument('--session', help='a video_task session: the clip\'s semantics become the background, its video the source')
    a.add_argument('--kind', nargs='*', default=[], help='what the images are (look kinds)')
    a.add_argument('--legend', help='how to read these images, where --kind does not say it (text or @file)')
    a.add_argument('--context', help='what the viewer should know beyond the session\'s semantics (text or @file)')
    a.add_argument('--each', help='a question to answer for every image')
    a.add_argument('--findings', help='the audit (or packet.json) whose findings these boards were drawn for: listed per board')
    a.add_argument('--video', help='the source video, for the viewer to take frames from')
    a.add_argument('--run', help='the run.sh to prefix commands with (default: the session folder\'s)')
    a.add_argument('--per', type=int, help='images per viewer at most')
    a.add_argument('--extra', type=int, help='source lookups each viewer may add of its own (0: none)')
    a = sub.add_parser('check', help='verify and bind the answers; print the verdicts in brief')
    a.add_argument('look')
    a.add_argument('--all', action='store_true', help='print every image, not only those that are not ok')
    a.add_argument('--part', help='only this answer file (the viewer\'s own check)')
    sub.add_parser('kinds', help='the image kinds a look can name, and what a viewer is told about each')
    a = p.parse_args()
    from . import packet
    if a.command == 'kinds':
        print('\n'.join(f'{k}: {v}' for k, v in packet.LEGENDS.items()))
        return
    try:
        if a.command == 'new':
            images = packet.collect(a.images, a.glob, a.packet, a.match)
            value = packet.new(a.look, a.ask, images, context=text(a.context), legend=text(a.legend), kinds=a.kind,
                               each=a.each or '', session=a.session, video=a.video, run=a.run, per=a.per or packet.PER_VIEWER,
                               extra=packet.EXTRA if a.extra is None else a.extra,
                               findings=a.findings or (a.packet if a.packet and (packet.read(a.packet).get('humanfit') or {}).get('findings') else None))
            print(json.dumps(value, ensure_ascii=False, indent=1))
        elif a.part:
            packet.check(a.look, a.part)
            print('ok: the answer is complete; reply with its path and one sentence')
        else:
            print(packet.brief(packet.check(a.look), a.all))
    except (ValueError, FileExistsError) as exc:
        print(str(exc))
        raise SystemExit(1)


if __name__ == '__main__':
    main()
