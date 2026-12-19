"""python -m obj_retarget.shape_patch profile|run|publish|rebase (+ measure|chords|apply|check) ...

See docs/SHAPE_PATCH.md. Every command prints compact JSON or one line per item.
"""
import argparse
import json
from pathlib import Path


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=1, ensure_ascii=False))
    return str(path)


def measure(args):
    from . import boards, rods
    from .source import ObjectTrack
    tracks, rows, report = {}, [], dict(axis=args.axis, span=args.span, limits=rods.LIMITS, sessions={})
    for session in args.sessions:
        track = ObjectTrack(session)
        rod = rods.Rod(track.vertices, args.axis, args.span)
        found = [dict(r, session=track.session) for r in rods.samples(track, rod)]
        tracks[track.session], rows = track, rows + found
        report['sessions'][track.session] = dict(mesh=track.mesh_path, video=track.video,
                                                 mesh_section_ratios=rod.section_ratios(), **rods.summary(found))
        print(Path(session).parent.name, {k: report['sessions'][track.session][k]
                                          for k in ('samples', 'diameter_ratio', 'mesh_to_observed')})
    report['pooled'] = rods.summary(rows)
    report['board'] = boards.rod_samples(rows, tracks, Path(args.out) / 'rod_samples.jpg')
    print('pooled', {k: report['pooled'][k] for k in ('samples', 'frames', 'diameter_ratio', 'diameter_ratio_90', 'mesh_to_observed')})
    write(Path(args.out) / 'rod.json', dict(report, samples=rows))


def chords(args):
    import numpy as np
    from . import chords as ch
    from .source import ObjectTrack
    report = dict(axis=args.axis, span=args.span, direction=args.direction, sessions={})
    for session in args.sessions:
        track = ObjectTrack(session)
        rows = ch.samples(track, args.axis, args.span, args.direction)
        ratios = np.array([r['ratio'] for r in rows])
        report['sessions'][track.session] = dict(
            samples=len(rows), ratio=float(np.median(ratios)) if len(rows) else None,
            ratio_iqr=[float(x) for x in np.percentile(ratios, [25, 75])] if len(rows) else None, rows=rows)
        print(Path(session).parent.name, {k: report['sessions'][track.session][k] for k in ('samples', 'ratio', 'ratio_iqr')})
    write(Path(args.out) / f"chords_axis{args.axis}_{args.span[0]:g}-{args.span[1]:g}_dir{args.direction}.json", report)


def apply(args):
    import numpy as np
    import trimesh
    from . import deform
    from ..object_refinement.storage import sha
    spec = json.loads(Path(args.patch).read_text())
    mesh = trimesh.load(args.mesh, force='mesh', process=False)
    vertices, reports = deform.apply(np.asarray(mesh.vertices), spec['ops'])
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    target = deform.save_like(args.mesh, out / Path(args.mesh).name, vertices)
    record = dict(schema='shape-patch/v1', source_mesh=str(Path(args.mesh).resolve()), source_sha256=sha(args.mesh),
                  patch=str(Path(args.patch).resolve()), ops=spec['ops'], reports=reports,
                  evidence=spec.get('evidence', {}), mesh=target, mesh_sha256=sha(target),
                  extents_before=np.ptp(mesh.vertices, 0).tolist(), extents_after=np.ptp(vertices, 0).tolist())
    print(write(out / 'patch_record.json', record))
    for r in reports:
        print({k: v for k, v in r.items() if k != 'pivot'})


def check(args):
    import numpy as np
    import trimesh
    from . import boards
    from .silhouette import agreement
    from .source import ObjectTrack
    track = ObjectTrack(args.session)
    patched = np.asarray(trimesh.load(args.mesh, force='mesh', process=False).vertices)
    if patched.shape != track.vertices.shape:
        raise ValueError('Patched mesh must keep the session mesh topology')
    rows = {name: agreement(track, v, step=1) for name, v in (('original', track.vertices), ('patched', patched))}
    gain = np.array([b['iou'] - a['iou'] for a, b in zip(rows['original'], rows['patched'])])
    order = np.argsort(gain)
    picks = [order[0], order[len(order) // 4], order[len(order) // 2], order[3 * len(order) // 4], order[-1]]
    items = [(rows['original'][k]['index'], f"f{rows['original'][k]['frame']} IoU {rows['original'][k]['iou']:.3f}"
                                            f" -> {rows['patched'][k]['iou']:.3f}") for k in picks]
    board = boards.outlines(track, items, [('magenta = original mesh', track.vertices, (220, 60, 220)),
                                           ('blue = patched mesh', patched, (255, 160, 0))],
                            Path(args.out) / 'outlines.jpg', columns=5)
    summary = dict(session=track.session, mesh=str(Path(args.mesh).resolve()), frames=len(gain),
                   iou_original=float(np.median([r['iou'] for r in rows['original']])),
                   iou_patched=float(np.median([r['iou'] for r in rows['patched']])),
                   iou_gain_median=float(np.median(gain)), better_frames=int((gain > 0).sum()),
                   worse_frames=int((gain < 0).sum()), board=board)
    write(Path(args.out) / 'check.json', dict(summary, rows=rows))
    print({k: v for k, v in summary.items() if k != 'rows'})


def profile(args):
    from .profile import profile as run_profile
    rows, image = run_profile(args.mesh, args.out, args.axis)
    jumps = [r for a, r in zip(rows, rows[1:]) if any(abs(r[k] / max(a[k], 1e-9) - 1) > .25 for k in r if k.startswith('extent_'))]
    print(json.dumps(dict(image=image, table=str(Path(args.out) / 'profile.json'),
                          section_changes_at=[r['t'] for r in jumps]), ensure_ascii=False))


def run(args):
    from .plan import run as run_plan
    print(json.dumps(run_plan(args.plan, args.out), ensure_ascii=False, indent=1))


def publish(args):
    from .publish import publish as run_publish
    print(json.dumps(run_publish(args.review, args.asset), ensure_ascii=False))


def rebase(args):
    from .publish import rebase as run_rebase
    print(run_rebase(args.definition, args.mesh, args.out, args.seed))


def main():
    parser = argparse.ArgumentParser(prog='python -m obj_retarget.shape_patch')
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('measure', help='diameter of a rod part from the source videos of one or more sessions')
    p.add_argument('out'); p.add_argument('sessions', nargs='+')
    p.add_argument('--axis', type=int, default=2); p.add_argument('--span', type=float, nargs=2, default=(.35, .85))
    p = sub.add_parser('chords', help='observed/mesh mask chord of a part along a canonical direction')
    p.add_argument('out'); p.add_argument('sessions', nargs='+')
    p.add_argument('--axis', type=int, default=2); p.add_argument('--span', type=float, nargs=2, required=True)
    p.add_argument('--direction', type=int, required=True)
    p = sub.add_parser('apply', help='apply a patch spec to a mesh (same topology, new OBJ + record)')
    p.add_argument('mesh'); p.add_argument('patch'); p.add_argument('out')
    p = sub.add_parser('check', help='object-mask IoU of the original vs patched mesh at the accepted poses')
    p.add_argument('session'); p.add_argument('mesh'); p.add_argument('out')
    p = sub.add_parser('profile', help='cross-section extents along an axis + ruler image, to choose part ranges')
    p.add_argument('mesh'); p.add_argument('out'); p.add_argument('--axis', type=int, default=2)
    p = sub.add_parser('run', help='plan -> measure every part in every source, gated edits, apply, check, boards')
    p.add_argument('plan'); p.add_argument('out')
    p = sub.add_parser('publish', help='accepted review -> new immutable asset version')
    p.add_argument('review'); p.add_argument('asset')
    p = sub.add_parser('rebase', help='object_refinement init inputs for a new mesh from an accepted definition')
    p.add_argument('definition'); p.add_argument('mesh'); p.add_argument('out')
    p.add_argument('--seed', choices=['accepted', 'original'], default='accepted')
    args = parser.parse_args()
    {'measure': measure, 'chords': chords, 'apply': apply, 'check': check, 'profile': profile, 'run': run,
     'publish': publish, 'rebase': rebase}[args.command](args)


if __name__ == '__main__':
    main()
