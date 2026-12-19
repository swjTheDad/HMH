"""One command from a plan: measure every part in every accepted trajectory, propose gated edits,
apply them to the canonical mesh, check the result against the object masks, write review boards.

Plan (schema shape-patch-plan/v1, absolute paths):
  {"mesh": "/abs/mesh_centered.obj",            canonical mesh shared by all sources
   "sources": ["/abs/definition.json" | "/abs/video_task_session", ...],
   "axis": 2,                                   part ranges are fractions along this axis
   "parts": [
     {"name": "handle", "range": [A, B], "measure": "rod", "span": [A2, B2], "round": true},
     {"name": "blade", "range": [C, D], "measure": "chords", "directions": [0, 1],
      "anchor": [.5, .5, 0], "unmeasured": "keep"}],
   "gates": {"min_samples": 40, "min_sources": 3, "max_spread": .1, "min_change": .03, "bounds": [.7, 1.3]}}

rod parts are measured from colour profiles across the projected rod (rods.py) and
become `radial` edits (diameter / length, optionally made round); chord parts are
measured from object-mask chords along the listed canonical directions (chords.py)
and become per-axis `scale` edits about `anchor` (fractions of the part's box);
"unmeasured": "uniform" gives unmeasured directions the mean measured factor,
"keep" leaves them. The proposed value is the median of the per-source medians
(at least min_sources sources with min_samples each); a source further than max_spread from it is
named as an outlier, more than a third of outliers leaves the part alone, and the
change must be at least min_change (rods: or the section must be made round) and
inside bounds. The record says why every part was edited or kept.
"""
import json
from pathlib import Path

import numpy as np
import trimesh

from . import boards, chords, deform, rods
from .silhouette import agreement
from .source import ObjectTrack
from ..object_refinement.storage import sha

GATES = dict(min_samples=40, min_sources=3, max_spread=.1, min_change=.03, bounds=(.7, 1.3))


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=1, ensure_ascii=False))
    return str(path)


def gate(per_source, current, gates, allow_shape=False):
    """Decide one measured ratio from per-source medians: returns (value or None, reason, verdict).

    The value is the median over sources; a source more than max_spread away from it
    is named as an outlier, and more than a third of outliers means the sources disagree.
    verdict: change, insufficient, disagree, outside_bounds or below_min_change.
    """
    usable = {s: r['value'] for s, r in per_source.items()
              if r['samples'] >= gates['min_samples'] and r['value'] is not None}
    need = min(gates['min_sources'], len(per_source))
    if len(usable) < need:
        return None, f"only {len(usable)} sources with >= {gates['min_samples']} samples (need {need})", 'insufficient'
    value = float(np.median(list(usable.values())))
    outliers = [f'{s} ({v / value:.2f}x)' for s, v in usable.items() if abs(v / value - 1) > gates['max_spread']]
    note = f"{len(usable)} sources" + (f", outliers {', '.join(outliers)}" if outliers else ', consistent')
    if len(outliers) > len(usable) // 3:
        return None, 'sources disagree: ' + note, 'disagree'
    gain = value / current
    if not gates['bounds'][0] <= gain <= gates['bounds'][1]:
        return None, f"change x{gain:.2f} outside bounds {gates['bounds']} ({note})", 'outside_bounds'
    if abs(gain - 1) < gates['min_change'] and not allow_shape:
        return None, f'change x{gain:.3f} below min_change ({note})', 'below_min_change'
    return value, f'change x{gain:.3f} ({note})', 'change'


def measure_rod(part, tracks, axis, gates):
    rod = rods.Rod(tracks[0].vertices, axis, part.get('span', part['range']))
    rows, per_source = [], {}
    for track in tracks:
        found = [dict(r, session=track.session) for r in rods.samples(track, rods.Rod(track.vertices, axis, rod.span))]
        rows += found
        s = rods.summary(found)
        per_source[Path(track.video).name] = dict(samples=s['samples'], value=s.get('diameter_ratio'), summary=s)
    current = rod.section_ratios()
    result = dict(kind='rod', current_section_ratios=current, pooled=rods.summary(rows),
                  per_source={k: v['summary'] for k, v in per_source.items()})
    if not rows:
        return result, None, rows, 'no accepted samples'
    elliptic = max(current) / min(current) - 1 >= gates['min_change'] and part.get('round', True)
    value, reason, _ = gate(per_source, float(np.mean(current)), gates, allow_shape=elliptic)
    if value is None:
        return result, None, rows, reason
    op = dict(op='radial', axis=axis, range=part['range'], diameter_ratio=value, round=part.get('round', True),
              max_radius=part.get('max_radius', 1.6), blend=part.get('blend', .01))
    return result, op, rows, reason


def measure_chords(part, tracks, axis, gates):
    result, factors, reasons, measured = dict(kind='chords', directions={}), [1., 1., 1.], [], []
    for d in part['directions']:
        per_source = {}
        for track in tracks:
            found = chords.samples(track, axis, part['range'], d)
            ratios = [r['ratio'] for r in found]
            per_source[Path(track.video).name] = dict(samples=len(found),
                                                      value=float(np.median(ratios)) if found else None)
        result['directions'][str(d)] = dict(per_source=per_source)
        value, reason, _ = gate(per_source, 1., gates)
        reasons.append(f'direction {d}: {reason}')
        if value is not None:
            factors[d] = value; measured.append(d)
    if not measured:
        return result, None, '; '.join(reasons)
    if part.get('unmeasured', 'keep') == 'uniform':
        mean = float(np.exp(np.mean(np.log([factors[d] for d in measured]))))
        factors = [factors[d] if d in measured else mean for d in range(3)]
    op = dict(op='scale', axis=axis, range=part['range'], factors=factors, anchor=part.get('anchor', [.5, .5, .5]),
              blend=part.get('blend', .006))
    return result, op, '; '.join(reasons)


def part_boards(part, tracks, original, patched, out):
    """Per source: two frames centred on the part, mask vs original vs patched outlines."""
    import cv2
    paths = []
    for k, track in enumerate(tracks):
        rows = chords.samples(track, part.get('axis', 2), part['range'], (part.get('directions') or [0])[0], step=6)
        if not rows:
            continue
        rows.sort(key=lambda r: r['frame'])
        items = [(rows[len(rows) // 4]['index'], f"{Path(track.video).name} f{rows[len(rows) // 4]['frame']}"),
                 (rows[3 * len(rows) // 4]['index'], f"{Path(track.video).name} f{rows[3 * len(rows) // 4]['frame']}")]
        paths.append(boards.outlines(track, items, [('magenta = original', original, (220, 60, 220)),
                                                    ('blue = patched', patched, (255, 160, 0))],
                                     Path(out) / f"_{part['name']}_{k}.jpg", part=(part.get('axis', 2), part['range']),
                                     columns=2))
    if not paths:
        return None
    images = [cv2.imread(p) for p in paths]
    width = max(i.shape[1] for i in images)
    images = [cv2.copyMakeBorder(i, 0, 0, 0, width - i.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for i in images]
    rows = [np.concatenate(images[i:i + 2], 1) if i + 1 < len(images) else
            np.concatenate([images[i], np.full_like(images[i], 255)], 1) for i in range(0, len(images), 2)]
    target = Path(out) / f"part_{part['name']}.jpg"
    cv2.imwrite(str(target), np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 90])
    for p in paths:
        Path(p).unlink()
    return str(target)


def run(plan_path, out):
    plan = json.loads(Path(plan_path).read_text())
    gates = dict(GATES, **plan.get('gates', {}))
    axis, out = plan.get('axis', 2), Path(out)
    if out.exists() and any(out.iterdir()):
        raise ValueError(f'{out} is not empty; use a new output folder')
    out.mkdir(parents=True, exist_ok=True)
    mesh = trimesh.load(plan['mesh'], force='mesh', process=False)
    original = np.asarray(mesh.vertices)
    tracks = [ObjectTrack(s) for s in plan['sources']]
    for t in tracks:
        if t.vertices.shape != original.shape or not np.allclose(t.vertices, original, atol=1e-7):
            raise ValueError(f'{t.session} uses another mesh than the plan mesh')
    record = dict(schema='shape-patch/v1', plan=str(Path(plan_path).resolve()), plan_content=plan, gates=gates,
                  source_mesh=str(Path(plan['mesh']).resolve()), source_sha256=sha(plan['mesh']), parts={}, ops=[])
    board_paths, rod_rows = [], {}
    for part in plan['parts']:
        part = dict(part, axis=axis)
        if part['measure'] == 'rod':
            result, op, rows, reason = measure_rod(part, tracks, axis, gates)
            rod_rows[part['name']] = rows
        elif part['measure'] == 'chords':
            result, op, reason = measure_chords(part, tracks, axis, gates)
        else:
            raise ValueError(f"Unknown measure {part['measure']!r}")
        record['parts'][part['name']] = dict(result, op=op, decision='edit' if op else 'keep', reason=reason)
        if op:
            record['ops'].append(op)
        print(part['name'], 'edit' if op else 'keep', '-', reason)
    patched, reports = deform.apply(original, record['ops'])
    target = deform.save_like(plan['mesh'], out / Path(plan['mesh']).name, patched)
    record.update(reports=reports, mesh=target, mesh_sha256=sha(target),
                  extents_before=np.ptp(original, 0).tolist(), extents_after=np.ptp(patched, 0).tolist())
    record['check'] = {}
    for track in tracks:
        before, after = agreement(track, original, step=1), agreement(track, patched, step=1)
        gain = np.array([b['iou'] - a['iou'] for a, b in zip(before, after)])
        record['check'][track.session] = dict(frames=len(gain), iou_original=float(np.median([r['iou'] for r in before])),
                                              iou_patched=float(np.median([r['iou'] for r in after])),
                                              better_frames=int((gain > 1e-4).sum()), worse_frames=int((gain < -1e-4).sum()))
        print(Path(track.video).name, 'IoU', round(record['check'][track.session]['iou_original'], 3), '->',
              round(record['check'][track.session]['iou_patched'], 3))
    for part in plan['parts']:
        if part['name'] in rod_rows and rod_rows[part['name']]:
            board_paths.append(boards.rod_samples(rod_rows[part['name']], {t.session: t for t in tracks},
                                                  out / f"rod_{part['name']}.jpg"))
        if record['parts'][part['name']]['op']:
            p = part_boards(dict(part, axis=axis), tracks, original, patched, out)
            if p:
                board_paths.append(p)
    record['boards'] = board_paths
    record_path = write(out / 'patch_record.json', record)
    write(out / 'review.template.json', dict(
        schema='shape-patch-review/v1', patch_record=record_path, patch_record_sha256=sha(record_path),
        actually_viewed=False, reviewer='', viewed_images=[],
        parts={name: dict(decision='accept' if p['op'] else 'keep', note='') for name, p in record['parts'].items()},
        decision='accept | reject', note=''))
    return dict(record=record_path, boards=board_paths, ops=len(record['ops']),
                next='open every board, fill a copy of review.template.json, then publish')
