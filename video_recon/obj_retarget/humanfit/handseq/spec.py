"""The agent's one-line semantics compiled into the solver's spec (and shown back for the agent to confirm).

One line per span and hand:
  {"span": [a, b], "hand": "left", "contact": "palm <-> index/middle/ring/pinky.pad.1-2 @ B3-B4; thumb.pad.1-2 @ B3-B4",
   "motion": "surface", "why": "..."}
contact: clauses separated by ';'. A clause "<parts> @ <region>" puts each part on the region; "<parts> <-> <parts> @
<region>" also makes each part of the left group oppose each part of the right group (pushing from opposite sides:
holding something between them; leave it out for a push, a press, a support). Use
"<parts> @ <region> <-> <parts> @ <region>" to name each group's surface separately. Parts: palm, <digit>.pad|side|back
[.<k>|.<a>-<b>] (the finger's palm side, its sides, its back: handtrack.py patches), several digits joined by '/',
'fingers' for index/middle/ring/pinky; without segments a part means the middle and tip segments (1-2). A part may say
how it lies on the region (handtrack.SPREADS): ':flat' (over the part: a palm or flat fingers on a face), ':strip'
(along it: a palm across a pole), ':point' or nothing (somewhere on the part: a fingertip, or not known).
facing (optional): 'palm' or 'back', the side of the hand the camera sees over the span.
motion: surface (the hand may slide or turn on the object), hold (it keeps its grip: contacts on the surface, each patch
keeping its place on the object over the line; it may settle as a whole), or attach (each patch stays where it took hold,
on the surface).
why, confidence, alternatives and any other field: the agent's own record, kept in the timeline; confirmed (optional):
the check flags the agent looked at and accepts for this line (checks.py).
Region names are the object's (regions.py: B bands along the long axis, F faces, edges F2/F4, ...), or '*' for anywhere
on the object."""
import re

FINGERS = ('index', 'middle', 'ring', 'pinky')


SPREADS = ('point', 'strip', 'flat')
SIDES = ('left', 'right')


def spreads_of(group):
    """{part: spread} of a group's parts that declare one (':flat', ':strip', ':point')."""
    out = {}
    for token in re.split(r'\s*,\s*', group.strip()):
        if ':' not in token:
            continue
        token, spread = token.rsplit(':', 1)
        if spread not in SPREADS:
            raise ValueError(f'unknown spread {spread!r} in {token}:{spread} (point, strip, flat)')
        for part in parts_of(token):
            if spread != 'point' and '.side' in part:
                raise ValueError(f'{token}:{spread}: a side patch holds both sides of the finger; declare a spread on '
                                 'palm, pad or back only')
            out[part] = spread
    return out


def parts_of(group):
    out = []
    for token in re.split(r'\s*,\s*', group.strip()):
        token = token.split(':', 1)[0]
        if not token:
            continue
        if token == 'palm':
            out.append('palm')
            continue
        m = re.fullmatch(r'([a-z/]+)\.(pad|side|back)(?:\.(\d(?:-\d)?))?', token)
        if not m:
            raise ValueError(f'unknown hand part {token!r} (palm, <digit>.pad[.k|.a-b], index/middle.pad, fingers.pad)')
        digits = FINGERS if m[1] == 'fingers' else tuple(m[1].split('/'))
        for d in digits:
            if d not in ('thumb',) + FINGERS:
                raise ValueError(f'unknown digit {d!r} in {token!r}')
            out.append(f'{d}.{m[2]}.{m[3] or "1-2"}')
    return out


def compile_line(line, mode=None):
    """One line (dict) -> a solver segment (dict) with its contacts and oppositions."""
    contacts, oppose = [], []
    motion = mode or line.get('motion', 'surface')
    still = motion == 'hold'
    motion = 'surface' if still else motion
    for clause in filter(None, (c.strip() for c in line['contact'].split(';'))):
        groups = clause.split('<->')
        if len(groups) > 2:
            raise ValueError(f'{clause!r}: one <-> per clause')
        if '@' not in groups[-1]:
            raise ValueError(f'{clause!r}: missing "@ region"')
        groups[-1], shared = (x.strip() for x in groups[-1].rsplit('@', 1))
        separate = len(groups) == 2 and '@' in groups[0]
        if separate:
            left, region = (x.strip() for x in groups[0].rsplit('@', 1))
            specifications = [(left, region), (groups[1], shared)]
        else:
            specifications = [(group, shared) for group in groups]
        from ..pixel_regions import alternatives, parsed
        parts = []
        # Legacy clauses share a region and keep the first declaration of each patch.
        combined_spreads = {} if separate else {k: v for group in groups for k, v in spreads_of(group).items()}
        for group, region in specifications:
            if not region:
                raise ValueError(f'{clause!r}: empty contact region')
            for atoms in alternatives(region):
                for atom in atoms:
                    if atom.startswith(('pin', 'anchor', 'image_disk')) and not parsed(atom):
                        raise ValueError('Invalid pixel contact')
            names = parts_of(group)
            spread = spreads_of(group) if separate else combined_spreads
            for part in names:
                existing = next((c for c in contacts if c['part'] == part), None)
                if existing is not None:
                    if separate and existing['region'] != region:
                        raise ValueError(f'{part}: two regions in one line. Use distinct patches or split the span.')
                    continue
                contacts.append(dict(part=part, region=region, mode=motion,
                                     **({'spread': spread[part]} if spread.get(part, 'point') != 'point' else {})))
            parts.append(names)
        if len(parts) == 2:
            oppose += [[a, b] for a in parts[0] for b in parts[1]]
    return dict(span=[int(line['span'][0]), int(line['span'][1])], contacts=contacts, oppose=oppose, still=still,
                source='agent', note=line.get('why', ''), line=line['contact'],
                facing=line.get('facing'), **({'free': True} if motion == 'free' else {}))


def describe(segment):
    """What the compiled segment asks for, in words, for the agent to confirm."""
    on = {}
    for c in segment['contacts']:
        on.setdefault(c['region'], []).append(c['part'] + (f" ({c['spread']})" if c.get('spread') else ''))
    words = '; '.join(f"{', '.join(v)} on {r}" for r, v in on.items())
    opp = ', '.join(f'{a} against {b}' for a, b in segment['oppose'])
    return f"frames {segment['span'][0]}-{segment['span'][1]}: {words}" + (f'; holding between {opp}' if opp else '; no opposition')


def intent(line):
    """The fields that drive the solver, including the boundary between consecutive holds."""
    result = compile_line(line)
    return {k: v for k, v in result.items() if k not in ('source', 'note', 'line')}


def is_free(line):
    return line.get('motion') == 'free'
