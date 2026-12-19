"""Sequence hands from the command line (docs/HANDSEQ.md has the agent's steps).

python -B -m obj_retarget.humanfit.handseq bench BENCH --session SESSION --object MOTION --body-only BODY
    a bare keys bench in BENCH (no key placed): the clip as the other commands read it; a keys run's folder works too
python -B -m obj_retarget.humanfit.handseq strips BENCH OUT [--lines LINES] [--hand left] [--first A --last B] [--n N]
    time strips per hand in OUT/strips/ (the whole clip unless --first/--last), with the solved hands of OUT when there
python -B -m obj_retarget.humanfit.handseq solve BENCH LINES OUT [--options JSON] [--object-masks] [--readings FILE]
        [--start SIDE=NPZ ... --mode full|refine|replay] [--hand SIDE]
    every hand LINES names, solved: OUT/<side>.npz/.json (HandTrack v1: OUT is humanfit's hand_tracks), OUT/report.json,
    OUT/candidates/<side>@<candidate>.npz; with both hands named and another card of the batch free, the second hand is
    solved beside the first (the same files; options {"beside": false}: in turn); --hand: that hand alone
    (OUT/report.<hand>.json, as the solve beside writes it);
    the readings are the body-only pass's dense ones unless FILE (another reader's anyhand_result.json) is given
python -B -m obj_retarget.humanfit.handseq check BENCH LINES OUT
    OUT/timeline.json (per line: evidence and flags), OUT/check/signals_<side>.npz/.jpg
python -B -m obj_retarget.humanfit.handseq turn BENCH SOLVE OUT --hand SIDE --first A --last B --deg D [--about surface|camera]
    a start where a hand's turn on the object is wrong and the readings cannot set it: SOLVE's hand turned D degrees
    (+ clockwise as the camera sees it) about its palm over frames A..B, into OUT (review it, then solve --start)
python -B -m obj_retarget.humanfit.handseq review BENCH OUT [--who agent|solver] [--hand SIDE --first A --last B]
    a board per flag of OUT/timeline.json in OUT/review/ (or one board for the frames given)"""
import argparse
import json
from pathlib import Path


def main(argv=None):
    p = argparse.ArgumentParser(prog='python -B -m obj_retarget.humanfit.handseq', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=['bench', 'strips', 'solve', 'check', 'review', 'turn', 'import-key'])
    p.add_argument('bench', help='a keys bench folder (keys.json)')
    p.add_argument('rest', nargs='*', help='solve/check: LINES OUT; strips/review: OUT')
    p.add_argument('--session'); p.add_argument('--object'); p.add_argument('--body-only')
    p.add_argument('--contact-mesh', help="bench: what hands touch, a collision proxy of the object's mesh in its frame and units "
                                          '(e.g. its convex decomposition); the regions keep the mesh\'s names')
    p.add_argument('--lines', help='strips: caption the frames inside each line')
    p.add_argument('--hand', choices=['left', 'right'])
    p.add_argument('--first', type=int); p.add_argument('--last', type=int)
    p.add_argument('--n', type=int, help='strips: frames per strip (default 28 over the whole clip, 14 over a range)')
    p.add_argument('--options', help='solve: solver options over run.VIDEO, JSON')
    p.add_argument('--object-masks', action='store_true', help="solve: also weigh the object's own masks")
    p.add_argument('--readings', help="solve: the dense readings' file (default: the body-only pass's)")
    p.add_argument('--start', action='append', default=[], metavar='SIDE=NPZ',
                   help='solve: begin that hand from a hand (frame_ids, rotation, position, rows: a candidate, a stage, an earlier '
                        "solve of this bench) instead of the readings; the priors stay on the readings")
    p.add_argument('--mode', default='full', choices=['full', 'refine', 'replay'],
                   help='solve with --start: every stage from it (full), only layout + close + carry (refine), or no step: '
                        "the start's own energies (replay)")
    p.add_argument('--who', default='agent', choices=['agent', 'solver'])
    p.add_argument('--deg', type=float, help='turn: degrees, + clockwise as the camera sees it')
    p.add_argument('--about', default='surface', choices=['surface', 'camera'],
                   help="turn: round the object's normal under the palm (the palm stays on that face) or the camera's ray")
    p.add_argument('--device', default='cuda')
    p.add_argument('--source-annotation', help='solve: independent source-only annotation from a fresh model instance')
    p.add_argument('--source-region-map', help='solve: reviewed source-region to mesh-region correspondence')
    p.add_argument('--source-adjudication', help='solve: reviewed source ambiguity for this exact hand plan')
    p.add_argument('--fallback', help='import-key: existing SMPL-X seed, reverified before fallback')
    a = p.parse_args(argv)
    if a.command == 'bench':
        if not (a.session and a.object and a.body_only):
            p.error('bench needs --session, --object and --body-only')
        from ..keys import Bench
        bench = Bench(a.session, a.object, a.body_only, a.bench, device=a.device, contact_mesh=a.contact_mesh)
        (Path(a.bench) / 'keys.json').write_text(json.dumps(dict(sources=bench.sources, settings={}, keys=[], not_holding=[],
                                                                 note='a bare bench: no key placed'), indent=1))
        print(json.dumps(dict(bench=str(Path(a.bench).resolve()), frames=len(bench.K), size=bench.size), indent=1))
        return
    need = 2 if a.command in ('solve', 'check', 'turn', 'import-key') else 1
    if len(a.rest) != need:
        p.error(f"{a.command} needs {'LINES OUT' if need == 2 else 'OUT'}")
    if a.command == 'import-key':
        if a.first is None or a.last is None:
            p.error('import-key needs KEY OUT --first --last')
        from .run import import_key
        report = import_key(a.bench, a.rest[0], a.rest[1], a.first, a.last, a.fallback, a.device)
        print(json.dumps(report, indent=1))
        return
    if a.command == 'turn':
        if not (a.hand and a.first is not None and a.last is not None and a.deg is not None):
            p.error('turn needs SOLVE OUT --hand --first --last --deg')
        from .run import turn
        print(json.dumps(turn(a.bench, a.rest[0], a.rest[1], a.hand, a.first, a.last, a.deg, a.about, a.device), indent=1))
        return
    if a.command == 'solve':
        from .run import solve
        starts = dict(x.split('=', 1) for x in a.start)
        if set(starts) - {'left', 'right'}:
            p.error('--start takes left=NPZ or right=NPZ')
        report = solve(a.bench, a.rest[0], a.rest[1], json.loads(a.options) if a.options else None, a.object_masks, device=a.device,
                       readings=a.readings, starts=starts or None, mode=a.mode, source_annotation=a.source_annotation,
                       source_region_map=a.source_region_map, source_adjudication=a.source_adjudication, hand=a.hand)
        print(json.dumps({s: dict(chosen=r.get('chosen'), health=r['health'], track=r['track']) for s, r in report.items()}, indent=1,
                         default=float))
        return
    if a.command == 'check':
        from .checks import check
        timeline = check(a.bench, a.rest[0], a.rest[1], a.device, log=lambda *x: None)
        print(json.dumps({s: [dict(span=g['span'], flags=[(f['who'], f['what'], f['frames']) for f in g['flags'] if not f['confirmed']])
                              for g in segs]
                          for s, segs in timeline['hands'].items()}, indent=1))
        return
    if a.command == 'review' and a.hand and (a.first is None or a.last is None):
        p.error('review --hand needs --first and --last')
    from ..keys import open_bench
    from . import boards
    _, bench = open_bench(a.bench, a.device)
    out = Path(a.rest[0])
    if a.command == 'strips':
        lines = json.loads(Path(a.lines).read_text()) if a.lines else []
        folder = out / 'strips'; folder.mkdir(parents=True, exist_ok=True)
        first, last = a.first if a.first is not None else 0, a.last if a.last is not None else len(bench.K) - 1
        n = a.n or (14 if a.first is not None or a.last is not None else 28)
        made = []
        for side in [a.hand] if a.hand else ['left', 'right']:
            path = folder / f'{side}_{first}-{last}.jpg'
            boards.strip(bench, side, path, first, last, out / f'{side}.npz', n, lines)
            made.append(str(path))
        print('\n'.join(made))
        return
    if a.hand:                                                         # review: one board for the frames given
        (out / 'review').mkdir(parents=True, exist_ok=True)
        path = out / 'review' / f'{a.hand}_{a.first}-{a.last}.jpg'
        boards.review(bench, a.hand, a.first, a.last, path, {s: out / f'{s}.npz' for s in ('left', 'right')})
        print(path)
        return
    print('\n'.join(boards.review_flags(bench, out, a.who)))


if __name__ == '__main__':
    main()
