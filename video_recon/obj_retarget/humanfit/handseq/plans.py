"""Explicit alternatives for an interaction interval, using the native line grammar."""
import re

from .spec import SIDES, intent, is_free


def span_of(value, n):
    if not (isinstance(value, list) and len(value) == 2 and all(type(x) is int for x in value)
            and 0 <= value[0] <= value[1] < n):
        raise ValueError('Use an inclusive [first, last] interval inside the source timeline')
    return value


def validate_lines(lines, n, *, structured):
    if not isinstance(lines, list):
        raise ValueError('Hand lines must be a list')
    end = {}
    for line in sorted(lines, key=lambda row: span_of(row['span'], n)):
        side, (a, b) = line['hand'], line['span']
        if side not in SIDES or a <= end.get(side, -1):
            raise ValueError('Use anatomical left/right and nonoverlapping lines per hand')
        end[side] = b
        segment = intent(line)
        if structured:
            if line.get('motion', 'surface') not in ('hold', 'attach', 'surface', 'free'):
                raise ValueError('Use hold, attach, surface or free')
            if line.get('facing') not in (None, 'palm', 'back'):
                raise ValueError('Facing must be palm or back')
            if bool(segment['contacts']) == is_free(line) or is_free(line) and line.get('facing'):
                raise ValueError('A contact line needs a contact patch. A free line has empty contact and no facing.')


def replace(lines, side, span, new):
    """Keep both neighbours of an explicitly replaced interval and cover free gaps."""
    a, b = span
    before, after = [], []
    for row in lines:
        x, y = row['span']
        if y < a:
            before.append(row)
        elif x > b:
            after.append(row)
        else:
            if x < a:
                before.append(dict(row, span=[x, a - 1]))
            if y > b:
                after.append(dict(row, span=[b + 1, y]))
    # Even if the hand has no other lines, coverage overrides legacy body-fit
    # contact for the part of the event explicitly left free.
    middle, cursor = [], a
    for row in sorted(new, key=lambda r: r['span']):
        x, y = row['span']
        if not a <= x <= y <= b:
            raise ValueError('Replacement lines must stay inside the candidate interval')
        if x > cursor:
            middle.append(dict(hand=side, span=[cursor, x - 1], contact='', motion='free'))
        middle.append(row)
        cursor = y + 1
    if cursor <= b:
        middle.append(dict(hand=side, span=[cursor, b], contact='', motion='free'))
    return sorted(before + middle + after, key=lambda r: r['span'])


def by_hand(lines, side):
    return [r for r in lines if r['hand'] == side]


def evidence(value, n):
    frames = value.get('source_frames', [])
    if not isinstance(frames, list) or any(type(f) is not int or not 0 <= f < n for f in frames):
        raise ValueError('source_frames must be source decode indices')
    for name in ('observed', 'inferred', 'unknown'):
        if not isinstance(value.get(name), str) or not value[name].strip():
            raise ValueError("Evidence needs observed, inferred and unknown text. Use 'none' where appropriate.")
    if not frames:
        raise ValueError('Evidence must cite source_frames')
    return value


def expand(value, n):
    """Return the baseline and complete candidate plans, in the agent's budget order."""
    if not isinstance(value, dict):
        raise ValueError('Candidate plans need an object with lines and candidates')
    lines = value['lines']
    validate_lines(lines, n, structured=True)
    baseline = dict(id='baseline', lines=lines, evidence=evidence(value['evidence'], n) if 'evidence' in value else {},
                    changed_hands=[])
    plans, ids = [baseline], {'baseline'}
    source_plans = value.get('candidates', [])
    if not isinstance(source_plans, list):
        raise ValueError('candidates must be a list')
    for row in source_plans:
        name, span, hands = row['id'], span_of(row['span'], n), row['hands']
        if not isinstance(name, str) or not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}', name) or name in ids:
            raise ValueError('Use distinct candidate IDs of letters, numbers, hyphens or underscores')
        if not isinstance(hands, dict) or not hands or set(hands) - set(SIDES):
            raise ValueError('hands must give replacement lines for left, right, or both')
        ids.add(name)
        merged, changed = [], []
        for side in SIDES:
            original = by_hand(lines, side)
            patched = original
            if side in hands:
                new = [dict(l, hand=side) for l in hands[side]]
                if any(l.get('hand', side) != side for l in hands[side]):
                    raise ValueError('Replacement hand disagrees with its hand key')
                validate_lines(new, n, structured=True)
                patched = replace(original, side, span, new)
            if [intent(l) for l in patched] != [intent(l) for l in original]:
                changed.append(side)
            merged.extend(patched)
        plans.append(dict(id=name, span=span, lines=merged, changed_hands=changed,
                          evidence=evidence(row['evidence'], n)))
    return plans


def describe(plan):
    from ..pixel_regions import alternatives
    lines = [dict(hand=l['hand'], motion=l.get('motion', 'surface'), **intent(l)) for l in plan['lines']]
    unions = {c['region'] for l in lines for c in l['contacts'] if len(alternatives(c['region'])) > 1}
    return dict({k: v for k, v in plan.items() if k != 'lines'}, compiled=lines, region_unions=sorted(unions))
