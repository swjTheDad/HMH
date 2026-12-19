"""python -B -m obj_retarget.humanfit run OUT --session SESSION --object MOTION [--contacts JSON] [--options JSON]
python -B -m obj_retarget.humanfit body OUT --session SESSION [--depth OBS] [--contacts JSON]   (the person alone)
python -B -m obj_retarget.humanfit review OUT       (audit and boards again)
python -B -m obj_retarget.humanfit video OUT OUT.mp4 [--frames A B]   (the result video)
python -B -m obj_retarget.humanfit status OUT
python -B -m obj_retarget.humanfit keys OUT --session SESSION --object MOTION --body-only BODY [--contacts JSON] [--options JSON]
python -B -m obj_retarget.humanfit key OUT KEY [--ops JSON]   (the hand keys' workbench, keys.py: boards and an agent's edits;
                                                                 a run takes the hands left there with --options '{"key_hands": OUT}')
python -B -m obj_retarget.humanfit holds OUT                    (after keys: each hold's candidates and board, holds.py)
python -B -m obj_retarget.humanfit hold OUT HOLD --choose NAME --why TEXT [--phases NAME@A-B,NAME@C-D]   (an agent's choice)
python -B -m obj_retarget.humanfit timeline OUT [--side S]      (each hold from approach to release, timeline.py)
python -B -m obj_retarget.humanfit regions OUT                  (the object's named faces, edges and bands, regions.py)
python -B -m obj_retarget.humanfit relate OUT HOLD --relation JSON   (where each part holds, on what evidence, holds.relate)
python -B -m obj_retarget.humanfit keyframe OUT FROM FRAME [--name NAME]   (a bench hand carried to any frame, keys.derive)
python -B -m obj_retarget.humanfit carry OUT NAME [--frames A B] [--compare N2,N3]   (a bench hand over its hold, carry.py)
python -B -m obj_retarget.humanfit local RUN NEW --edits JSON   (refit the body on frame windows of a finished run, local.py:
                                                                 the rest stays; audit again, compare: NEW/local.json)
python -B -m obj_retarget.humanfit repair RUN NEW [--options JSON]   (fixed-grip bone-path/wrist repair, then all audits)

Inside a video_task session use its stages instead (op:humanfit, op:humanfit_review, op:humanfit_local, op:humanfit_repair, op:humanfit_body,
op:render)."""
import argparse
import json
import sys
from pathlib import Path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=['run', 'body', 'review', 'video', 'status', 'keys', 'key', 'holds', 'hold', 'timeline', 'regions',
                                       'relate', 'keyframe', 'carry', 'local', 'repair'])
    p.add_argument('out')
    p.add_argument('mp4', nargs='?', help='video: the MP4 to write; key, carry: the bench entry; hold, relate: the hold; keyframe: FROM')
    p.add_argument('frame', nargs='?', type=int, help='keyframe: the frame')
    p.add_argument('--name', help='keyframe: the new entry (default SIDE_FRAME)')
    p.add_argument('--side', help='timeline: one hand only')
    p.add_argument('--relation', help='relate: JSON {"parts": {PART: REGION | "free"}, "hidden": {PART: BY}, "basis": seen|propagated|'
                                      'inferred, "evidence": [FRAME, ...], "why": TEXT, "alternatives": [...]}')
    p.add_argument('--phases', help='hold: NAME@FIRST-LAST,... in order (the hand turns or shifts on the object between them)')
    p.add_argument('--compare', help='carry: other bench entries for the curves')
    p.add_argument('--reference-frame', type=int, action='append', help='regions: reference frame for numbered source anchors')
    p.add_argument('--frames', type=int, nargs=2, help='video: first and last frame')
    p.add_argument('--session', help='video_task session (semantics and baseline recorded)')
    p.add_argument('--object', help="accepted object motion: a run's object_motion.npz or a delivery's object_motion_source.npz")
    p.add_argument('--contacts', help='contact estimates per hand key: {"keys": {KEY: {"contact": [...], "free": [...]}}}, '
                                      'or a handkeys summary.json')
    p.add_argument('--depth', help='observations with the depth map (MoGe on the scene) for the body-only pass')
    p.add_argument('--body-only', help="keys: the body-only pass's motion.npz (the person's size)")
    p.add_argument('--ops', help='key: edits, a JSON list (touchup.KeyHand.apply)')
    p.add_argument('--options', default='{}', help='JSON options (scale, grip, fit sections)')
    p.add_argument('--edits', help='local: a JSON list of edits, or a path to one (local.py validate)')
    p.add_argument('--dense-model', choices=('anyhand', 'hamer'), help='body/run: dense hand reader (default anyhand)')
    p.add_argument('--device', default='cuda')
    p.add_argument('--choose', help='hold: the candidate (or any bench entry) to hold with')
    p.add_argument('--why', help='hold: the reason, from the boards')
    a = p.parse_args(argv)
    options = json.loads(a.options)
    if a.dense_model:
        if a.command not in ('body', 'run'):
            p.error('--dense-model is only available for body and run')
        if options.get('dense') is False:
            p.error('--dense-model conflicts with dense:false')
        options['dense'] = dict(options.get('dense') or {}, model=a.dense_model)
    if a.command in ('holds', 'hold', 'relate'):
        from . import holds
        if a.command == 'holds':
            rows = holds.prepare(a.out, a.device, json.loads(a.options).get('holds'))
            print(json.dumps([dict(id=h['id'], board=h['board'], choice=h['choice'],
                                   candidates=[(c['name'], c['image'], c['verdict'], c['grasp'], c.get('relation', {}).get('ok'))
                                               for c in h['candidates']]) for h in rows], indent=1))
        elif a.command == 'relate':
            if not (a.mp4 and a.relation):
                p.error('relate needs HOLD and --relation')
            print(json.dumps(holds.relate(a.out, a.mp4, json.loads(a.relation), a.device), indent=1, default=str))
        else:
            if not (a.mp4 and (a.choose or a.phases) and a.why):
                p.error('hold needs HOLD, --choose (or --phases) and --why')
            phases = None
            if a.phases:
                phases = []
                for item in a.phases.split(','):
                    name, _, span = item.strip().partition('@')
                    first, _, last = span.partition('-')
                    phases.append((name, int(first), int(last)))
            print(json.dumps(holds.choose(a.out, a.mp4, a.choose or phases[0][0], a.why, phases), indent=1, default=str))
        return
    if a.command in ('timeline', 'regions', 'keyframe', 'carry'):
        from . import tools
        if a.command == 'timeline':
            print(json.dumps(tools.timelines(a.out, a.side, a.device), indent=1))
        elif a.command == 'regions':
            print(json.dumps(tools.regions(a.out, a.device, a.reference_frame), indent=1))
        elif a.command == 'keyframe':
            if not (a.mp4 and a.frame is not None):
                p.error('keyframe needs FROM and FRAME')
            from .keys import derive
            print(json.dumps(derive(a.out, a.mp4, a.frame, a.name, a.device), indent=1, default=str))
        else:
            if not a.mp4:
                p.error('carry needs the bench entry')
            print(json.dumps(tools.carried(a.out, a.mp4, a.frames, (a.compare or '').split(',') if a.compare else [], a.device), indent=1))
        return
    if a.command in ('keys', 'key'):
        from . import keys
        if a.command == 'keys':
            if not (a.session and a.object and a.body_only):
                p.error('keys needs --session, --object and --body-only')
            o = json.loads(a.options)
            rows = keys.prepare(a.out, a.session, a.object, a.body_only, a.contacts, o.get('skip_keys', ()), a.device, o.get('touchup'))
            print(json.dumps([dict(key=r['key'], board=r['board'], measure=r['measure']) for r in rows], indent=1))
        else:
            if not a.mp4:
                p.error('key needs the key')
            print(json.dumps(keys.edit(a.out, a.mp4, json.loads(a.ops or '[]'), a.device), indent=1))
        return
    if a.command == 'local':
        if not (a.mp4 and a.edits):
            p.error('local needs RUN NEW --edits JSON')
        from .local import repair
        edits = json.loads(Path(a.edits).read_text()) if Path(a.edits).is_file() else json.loads(a.edits)
        record = repair(a.out, a.mp4, edits, options.get('local'), a.device)
        print(json.dumps({k: record[k] for k in ('findings_before', 'findings_after', 'kept_frames_max_shift_m')} |
                         dict(edits=[dict(frames=e['edit']['frames'], verdict=e['verdict'], because=e['because'], board=e['board'])
                                     for e in record['edits']]), indent=1, default=str))
        return
    from . import pipeline
    if a.command == 'repair':
        if not a.mp4:
            p.error('repair needs RUN NEW')
        result = pipeline.repair_run(a.out, a.mp4, options, a.device)
    elif a.command == 'run':
        if not (a.session and a.object):
            p.error('run needs --session and --object')
        if a.contacts:
            options['contacts'] = str(Path(a.contacts).resolve())
        result = pipeline.run(a.out, a.session, a.object, options, a.device)
    elif a.command == 'body':
        if not a.session:
            p.error('body needs --session')
        if a.contacts:
            options['contacts'] = str(Path(a.contacts).resolve())
        result = pipeline.body_only(a.out, a.session, a.depth, options, a.device)
    elif a.command == 'review':
        result = pipeline.reaudit(a.out, a.device)
    elif a.command == 'video':
        if not a.mp4:
            p.error('video needs OUT.mp4')
        from .video import render
        print(json.dumps(render(a.out, a.mp4, a.frames, a.device)))
        return
    else:
        result = json.loads((Path(a.out) / 'summary.json').read_text())
    keys = ('keys', 'scale', 'terms', 'size', 'keypoint_px', 'iou', 'hands', 'fit', 'grips', 'audit', 'boards', 'seconds')
    print(json.dumps({k: result[k] for k in keys if k in result}, indent=1, default=str))


if __name__ == '__main__':
    sys.exit(main())
