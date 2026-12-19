"""Compare independent source observations with explicitly separate claim layers.

Two things come before any agreement counts. Target: a source event says what its hand touches, and only a contact
with the target object is evidence about the delivery's hand-object contact; a hand seen on the person's own body or
clothing, on the scene or on another thing is seen off the object. Coverage: it is read from the delivery's side, not
only from the frames an annotation happens to cite: every contact interval a claim layer delivers, and each of its
starts and stops, needs a source sample, and what has none is listed as unassessed (the delivery then says so in its
limitations). A comparison that measured no contact sample at all is `not_assessed`: it gets no receipt.
"""
from collections import defaultdict
from pathlib import Path
import re

import numpy as np

from ..video_task.contract import bound, verify
from ..workflow.io import read, write
from .source import DIGITS, SIDES, validate_annotation

CONTACT = {'contact', 'touch', 'hold', 'slide', 'press', 'support', 'pinch', 'push'}
FREE = {'free', 'approach'}
CLAIMS = ('semantics', 'handseq')      # the layers that declare contact intervals (the final skin is a measurement)
BOUNDARY_SECONDS = .5                  # a start or stop is assessed by a source sample measured within this of it


def contact(state):
    return True if state in CONTACT else False if state in FREE else None


def object_contact(event):
    """What a source event observes of the hand on the TARGET OBJECT: True only for a contact its annotator saw on the
    object; False for a free hand and for a contact with something else (the hand is seen elsewhere); None when the
    state, or what is touched, is unknown."""
    seen = contact(event['state'])
    if seen is True:
        return True if event['target'] == 'object' else None if event['target'] == 'unknown' else False
    return seen


def delivered_intervals(claims, side, n):
    """[(first, last)] of the maximal runs of frames on which a layer's claims have this hand in contact."""
    on = np.zeros(n + 2, bool)
    for c in claims:
        if c['side'] == side and c.get('contact', contact(c.get('state'))) is True:
            on[c['span'][0] + 1:c['span'][1] + 2] = True
    edges = np.flatnonzero(on[1:] != on[:-1])
    return [(int(a), int(b) - 1) for a, b in zip(edges[::2], edges[1::2])]


def delivery_coverage(layer, claims, known, n, window):
    """What the source did not sample of what a claim layer delivers: (summary, unassessed rows). known: {side: sorted
    frames with a measured contact sample}. A contact interval needs a sample inside it; a start or a stop (not the
    clip's own first or last frame) needs one within `window` frames of it."""
    rows, intervals, boundaries = [], 0, 0
    for side in SIDES:
        frames = np.asarray(sorted(known.get(side, ())), int)
        near = lambda a, b: bool(len(frames)) and bool(np.any((frames >= a) & (frames <= b)))
        for a, b in delivered_intervals(claims, side, n):
            intervals += 1
            base = dict(layer=layer, side=side, event='delivery', field='coverage', interval=[a, b])
            if not near(a, b):
                rows.append(dict(base, frame=a, kind='contact_interval',
                                 why='no source sample was measured inside this delivered contact interval'))
            for kind, f in (('start', a), ('stop', b)):
                if (kind == 'start' and a == 0) or (kind == 'stop' and b == n - 1):
                    continue                                    # the clip begins or ends in contact: no transition seen
                boundaries += 1
                if not near(f - window, f + window):
                    rows.append(dict(base, frame=f, kind=kind,
                                     why=f'no source sample was measured within {window} frames of this delivered contact {kind}'))
    return dict(contact_intervals=intervals, boundaries=boundaries,
                intervals_without_sample=sum(r['kind'] == 'contact_interval' for r in rows),
                boundaries_without_sample=sum(r['kind'] != 'contact_interval' for r in rows)), rows


def part_name(part):
    """Compare anatomical digits without pretending a pad measurement sees its back."""
    base = str(part).split('.')[0]
    return base if base in (*DIGITS, 'palm') else None


def matching_part(observed, native):
    """A named fingertip cannot be validated by another digit touching the face."""
    if observed == 'hand':
        return True
    if observed == 'fingers':
        return part_name(native) in DIGITS[1:]
    if part_name(observed) != part_name(native):
        return False
    if observed.endswith('.tip'):
        return native.endswith('.2') or native.endswith('.1-2')
    source = observed.split('.')
    actual = native.split('.')
    return len(source) < 2 or len(actual) < 2 or source[1] == actual[1]


def region_mask(expr, masks):
    """Evaluate the native region union/intersection grammar on one sampled surface."""
    result = set()
    for alt in re.split(r'[|,](?![^()]*\))', str(expr)):
        here = None
        for atom in alt.split('&'):
            atom = atom.strip()
            if atom == '*':
                return None
            match = re.fullmatch(r'B(\d+)-B?(\d+)', atom)
            if match:
                bands = [f'B{i}' for i in range(int(match[1]), int(match[2]) + 1)]
                if not bands or any(b not in masks for b in bands):
                    return None
                selected = set().union(*(set(masks[b]) for b in bands))
                here = selected if here is None else here & selected
                continue
            if atom not in masks:
                return None
            selected = set(masks[atom])
            here = selected if here is None else here & selected
        result |= here or set()
    return result


def known_region(expressions, masks):
    if not expressions:
        return None
    merged = set()
    for expr in expressions:
        part = region_mask(expr, masks)
        if part is None:
            return None
        merged |= part
    return merged or None


def claim_at(claims, side, frame):
    matches = [c for c in claims if c['side'] == side and c['span'][0] <= frame <= c['span'][1]]
    if len(matches) > 1:
        raise ValueError('Overlapping delivery claims; resolve the native input before comparing')
    return matches[0] if matches else None


def validate_snapshot(snapshot):
    if snapshot.get('schema') != 'contact-delivery-snapshot/v1':
        raise ValueError('Expected contact-delivery-snapshot/v1')
    if snapshot.get('frame_count', 0) < 2 or not snapshot.get('source_sha256'):
        raise ValueError('Snapshot requires source identity and timeline')
    for layer, claims in snapshot['layers'].items():
        if layer not in ('semantics', 'handseq', 'smplx'):
            raise ValueError('Unsupported delivery layer')
        occupied = {s: set() for s in SIDES}
        for c in claims:
            a, b = c['span']
            if c['side'] not in SIDES or not (0 <= a <= b < snapshot['frame_count']):
                raise ValueError('Claim outside source timeline')
            ids = set(range(a, b + 1))
            if occupied[c['side']] & ids:
                raise ValueError('Overlapping delivery claims')
            occupied[c['side']].update(ids)


def compare(annotation, snapshot, output, region_map=None):
    a, packet = validate_annotation(annotation)
    d = read(snapshot) if isinstance(snapshot, (str, Path)) else snapshot
    validate_snapshot(d)
    if d['source_sha256'] != packet['source_sha256'] or d['frame_count'] != packet['frame_count']:
        raise ValueError('Source video or source timeline mismatch')
    # Every native numerical input is bound: an old comparison cannot bless a new fit.
    for ref in d.get('inputs', []):
        verify(ref)
    mapping = read(region_map) if isinstance(region_map, (str, Path)) else (region_map or {})
    if mapping:
        if mapping.get('annotation') != (bound(annotation) if isinstance(annotation, (str, Path)) else mapping.get('annotation')):
            raise ValueError('Region correspondence must bind this source annotation')
        from ..video_task.session import visual
        visual(mapping['review'])
    masks = d.get('region_masks', {})
    region_maps = mapping.get('regions', {})
    measured, unassessed, differences = [], [], []
    finger_samples = defaultdict(list)
    for e in a['events']:
        side = e['side']
        # A source-observed slide cannot be a hand frozen in the object's frame.
        # Rotation and articulation are retained in these landmarks, so a wrist
        # turning in place is not mistaken for a completely locked hand.
        if e.get('type') == 'slide' and e['visibility'] != 'occluded' and e['target'] == 'object':
            for layer, claims in d['layers'].items():
                rows = [(f, claim_at(claims, side, f)) for f in e['source_frames']]
                rows = [(f, c) for f, c in rows if c is not None and c.get('contact') is True and c.get('motion_points_object_mm')]
                if len(rows) >= 2:
                    points = np.asarray([c['motion_points_object_mm'] for _, c in rows])
                    travel = float(np.max(np.linalg.norm(points - points[:1], axis=-1)))
                    if travel <= d.get('settings', {}).get('contact_mm', 3.):
                        for f, _ in rows:
                            differences.append(dict(layer=layer, side=side, frame=f, event=e['id'], field='motion',
                                source='slide', delivered='hand fixed in object coordinates',
                                route='inspect source slide; use surface and fit the observed contact path'))
        for f in e['source_frames']:
            at_boundary = (('start_range' in e and f < e['start_range'][1]) or
                           ('end_range' in e and f > e['end_range'][0]))
            observed = None if at_boundary or e['visibility'] == 'occluded' else object_contact(e)
            for layer, claims in d['layers'].items():
                base = dict(layer=layer, side=side, frame=f, event=e['id'])
                c = claim_at(claims, side, f)
                if c is None:
                    unassessed.append(dict(base, field='contact', why='delivery layer has no measurement'))
                    continue
                predicted = c.get('contact', contact(c.get('state')))
                if predicted is not None and not isinstance(predicted, bool):
                    raise ValueError('Predicted contact must be boolean or null')
                if observed is None or predicted is None:
                    unassessed.append(dict(base, field='contact', why='source boundary/occlusion/state/target or result geometry unknown'))
                else:
                    measured.append(dict(base, field='contact'))
                    if observed != predicted:
                        differences.append(dict(base, field='contact', source=observed, delivered=predicted,
                                                source_target=e['target'],
                                                route='edit interval; check anatomical side; split a regrip'))
                # A hidden contact or a non-object target (self/shoe/environment) cannot validate target-object facing or grip curl.
                if e['visibility'] == 'occluded' or e.get('target', 'object') != 'object':
                    continue
                for field, route in (
                    ('facing', 'check the visible palm/back and turn the wrist or edit the facing'),
                    ('occlusion_order', 'inspect the source overlap and the side view, then change the contact side or depth'),
                ):
                    expected, actual = e.get(field), c.get(field)
                    if expected in (None, 'unknown'):
                        continue
                    if actual in (None, 'unknown'):
                        unassessed.append(dict(base, field=field, why='the delivered relation is unresolved'))
                        continue
                    measured.append(dict(base, field=field))
                    if actual != expected:
                        differences.append(dict(base, field=field, source=expected, delivered=actual, route=route))
                if observed is True and predicted is True:
                    expected_type = e.get('type')
                    actual_type = c.get('motion', c.get('state'))
                    if expected_type == 'slide' and actual_type in ('hold', 'attach'):
                        differences.append(dict(base, field='motion', source='slide', delivered=actual_type,
                                                route='surface for sliding; split where contact layout changes'))
                    # A surface constraint permits a stationary grip too; it does not assert sliding.
                    src_parts = {part_name(p) for p in e.get('body_parts', [])} - {None}
                    dst_parts = {part_name(p) for p in c.get('body_parts', [])} - {None}
                    if src_parts and dst_parts:
                        measured.append(dict(base, field='body_parts'))
                        absent = ({part_name(p) for p in c['absent_body_parts']} if 'absent_body_parts' in c else
                                  src_parts - dst_parts if c.get('parts_exhaustive', False) else set())
                        if src_parts & absent:
                            differences.append(dict(base, field='body_parts', source=sorted(src_parts), delivered=sorted(dst_parts),
                                                    route='edit contact body parts on the line or key'))
                        elif not src_parts <= dst_parts:
                            unassessed.append(dict(base, field='body_parts', why='positive contact plan is not exhaustive, or patch separation uncertain'))
                    wanted = known_region(region_maps.get(e.get('region')), masks)
                    for observed_part in e.get('body_parts') or ['hand']:
                        if 'part_surface_samples' in c:
                            selected = [ids for name, ids in c['part_surface_samples'].items() if matching_part(observed_part, name)]
                            got = set().union(*(set(ids) for ids in selected)) or None
                        elif 'part_regions' in c:
                            expressions = [expr for name, exprs in c['part_regions'].items()
                                           if matching_part(observed_part, name) for expr in exprs]
                            got = known_region(expressions, masks)
                        else:
                            got = (set(c['surface_samples']) or None) if 'surface_samples' in c else known_region(c.get('regions'), masks)
                        if wanted is None or got is None:
                            unassessed.append(dict(base, field='region', body_part=observed_part,
                                                   why='source part/region or explicit source-to-mesh correspondence unknown'))
                        else:
                            measured.append(dict(base, field='region', body_part=observed_part))
                            if not wanted & got:
                                differences.append(dict(base, field='region', body_part=observed_part, source=e['region'],
                                    delivered=c.get('regions'), route='edit region/facing; inspect source, overlay and non-source view'))
                for digit in DIGITS:
                    expected = e['fingers'][digit]
                    actual = c.get('fingers', {}).get(digit, 'unknown')
                    if expected == 'unknown' or actual == 'unknown':
                        unassessed.append(dict(base, field='finger:' + digit, why='source finger or delivered articulation unresolved'))
                    else:
                        measured.append(dict(base, field='finger:' + digit))
                        if expected != actual:
                            differences.append(dict(base, field='finger:' + digit, source=expected, delivered=actual,
                                                    route='inspect visible digit; edit hand key/line and re-fit'))
                    flex = c.get('finger_flex_deg', {}).get(digit)
                    if expected != 'unknown' and flex is not None:
                        finger_samples[layer, side, digit].append((f, expected, float(flex), e['id']))
    # Cross-time check for a shape frozen despite independently observed opening/closing.
    for (layer, side, digit), rows in finger_samples.items():
        if len({r[1] for r in rows}) > 1 and np.ptp([r[2] for r in rows]) < d.get('finger_static_deg', 15.):
            for f, expected, _, event in rows:
                differences.append(dict(layer=layer, side=side, frame=f, event='visible_finger_change', source_event=event,
                                        field='finger_static:' + digit,
                                        source='visible opening/closing', delivered='unchanging articulation',
                                        route='re-fit the finger transition using the visible source phases'))
    # Group evidence samples by event and field, without claiming unsampled gaps were seen.
    grouped = defaultdict(list)
    for row in differences:
        grouped[row['layer'], row['side'], row['event'], row['field']].append(row)
    findings = []
    for i, (key, rows) in enumerate(sorted(grouped.items())):
        frames = sorted({r['frame'] for r in rows})
        findings.append(dict(id=f'contradiction_{i:04d}', layer=key[0], side=key[1], event=key[2], field=key[3],
                             interval=[frames[0], frames[-1]], source_frames=frames, examples=rows[:3],
                             route=rows[0]['route'], decision='pending'))
    coverage = {}
    window = max(1, round(float(packet.get('fps') or 30.) * d.get('settings', {}).get('boundary_seconds', BOUNDARY_SECONDS)))
    for layer in d['layers']:
        source_known = {(r['side'], r['frame']) for r in measured if r['layer'] == layer and r['field'] == 'contact'}
        delivered = None
        if layer in CLAIMS:             # read from the delivery's side: what it claims and no source sample met
            known = {s: [f for side, f in source_known if side == s] for s in SIDES}
            delivered, missing = delivery_coverage(layer, d['layers'][layer], known, packet['frame_count'], window)
            unassessed += missing
        coverage[layer] = dict(contact_samples=len(source_known), total_hand_frames=2 * packet['frame_count'],
                               fraction=len(source_known) / (2 * packet['frame_count']),
                               measured_facing=sum(r['layer'] == layer and r['field'] == 'facing' for r in measured),
                               measured_occlusion_order=sum(r['layer'] == layer and r['field'] == 'occlusion_order' for r in measured),
                               unassessed_fields=sum(r['layer'] == layer for r in unassessed),
                               **({'delivered': delivered} if delivered else {}))
    assessed = sum(c['contact_samples'] + c['measured_facing'] + c['measured_occlusion_order']
                   for c in coverage.values())
    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    report = dict(schema='contact-source-comparison/v1', source_sha256=packet['source_sha256'],
                  annotation=bound(annotation) if isinstance(annotation, (str, Path)) else None,
                  snapshot=bound(snapshot) if isinstance(snapshot, (str, Path)) else None,
                  region_map=bound(region_map) if isinstance(region_map, (str, Path)) else None,
                  status='contradictions' if findings else 'no_measured_contradiction' if assessed else 'not_assessed',
                  visual_acceptance=False, findings=findings, coverage=coverage, unassessed=unassessed,
                  boundary_window_frames=window,
                  note='Sampled source evidence only; missing evidence and unknowns never count as passed. '
                       'not_assessed: no contact, facing or depth-order sample was measured.')
    write(out / 'comparison.json', report)
    write(out / 'adjudication.template.json', dict(comparison=bound(out / 'comparison.json'),
          review=dict(actually_viewed=False, reviewer='', notes='', images=[]),
          decisions=[dict(id=f['id'], decision='pending', notes='') for f in findings], limitations=[]))
    return report


def adjudicate(request, output):
    """The agent resolves contradictions; a metric cannot accept its own assumptions."""
    from ..video_task.session import visual
    value = read(request)
    verify(value['comparison'])
    report = read(value['comparison']['path'])
    for field in ('annotation', 'snapshot', 'region_map'):
        if report.get(field):
            verify(report[field])
    if report.get('snapshot'):
        for ref in read(report['snapshot']['path']).get('inputs', []):
            verify(ref)
    visual(value['review'])
    if report.get('status') == 'not_assessed' or not any(c.get('contact_samples') for c in report['coverage'].values()):
        raise ValueError('Not assessed: the source annotation measured no contact sample of the target object against '
                         'this delivery, so there is nothing to give a receipt for. Have a fresh instance annotate a packet '
                         'that samples where the delivery has contact; a clip whose hands cannot be seen at all is '
                         'delivered as unassessed (review.contact_source_unassessed), not as reviewed')
    boards_manifest = Path(value['comparison']['path']).parent / 'boards' / 'boards.json'
    if report['findings'] and report.get('snapshot') and read(report['snapshot']['path']).get('run'):
        if not boards_manifest.is_file():
            raise ValueError('Render the source/overlay/non-source boards before adjudication')
        board_refs = read(boards_manifest)['images']
        inspected = {(r['path'], r['sha256']) for r in value['review']['images']}
        if {r['finding'] for r in board_refs} != {f['id'] for f in report['findings']}:
            raise ValueError('Boards must cover every contradiction')
        if any((r['path'], r['sha256']) not in inspected for r in board_refs):
            raise ValueError('Actually inspect and bind every contradiction board')
    found = {f['id'] for f in report['findings']}
    decisions = value['decisions']
    if len(decisions) != len(found) or {d['id'] for d in decisions} != found:
        raise ValueError('Adjudicate every contradiction once')
    for d in decisions:
        if d.get('decision') not in ('source_ambiguous', 'delivery_error', 'measurement_error') or not d.get('notes'):
            raise ValueError('Each adjudication requires evidence and a valid decision')
    if report['unassessed'] and not value.get('limitations'):
        raise ValueError('Describe the scope of unassessed source evidence')
    value.update(schema='contact-source-adjudication/v1',
                 status='needs_revision' if any(d['decision'] == 'delivery_error' for d in decisions) else 'reviewed_with_limits')
    write(output, value)
    return value
