"""Proposed parts from the canonical mesh profile: rods (long runs of small constant section)
and wide parts (blocks much wider than the rods). The agent names them, marks the parts
hands interact with, and may drop or add parts; ranges are fractions along canonical z.
"""
import numpy as np


def propose(vertices, axis=2, rod_max=.06, rod_min_length=.1, wide_factor=3.):
    from ..shape_patch.profile import table
    rows = table(np.asarray(vertices), axis, step=.01)
    others = [k for k in range(3) if k != axis]
    width = np.array([max(r[f'extent_{k}'] for k in others) for r in rows])
    t = np.array([r['t'] for r in rows])
    rod = width <= rod_max
    parts, start = [], None
    for i in range(len(t) + 1):
        inside = i < len(t) and rod[i]
        if inside and start is None:
            start = i
        elif not inside and start is not None:
            a, b = t[start], t[i - 1] + .01
            if b - a >= rod_min_length:
                pad = .1 * (b - a)
                parts.append(dict(name=f'rod_{len(parts) + 1}', range=[round(a, 3), round(b, 3)], measure='rod',
                                  span=[round(a + pad, 3), round(b - pad, 3)], section='fit', interaction=False))
            start = None
    rod_width = np.median(width[rod]) if rod.any() else np.median(width)
    wide = width >= wide_factor * rod_width
    start = None
    for i in range(len(t) + 1):
        inside = i < len(t) and wide[i]
        if inside and start is None:
            start = i
        elif not inside and start is not None:
            a, b = t[start], t[i - 1] + .01
            anchor = [.5, .5, 0.] if a <= .02 else [.5, .5, 1.] if b >= .98 else [.5, .5, .5]
            parts.append(dict(name=f'block_{len(parts) + 1}', range=[round(a, 3), round(b, 3)], measure='chords',
                              directions=[others[0], others[1]], anchor=anchor, unmeasured='keep', interaction=False))
            start = None
    return sorted(parts, key=lambda p: p['range'][0])


def template(out):
    """OUT/plan.template.json: proposed parts of the canonical mesh, for the agent to edit."""
    from pathlib import Path
    from .sets import mesh_of
    from .task import load, write
    task = load(out)
    parts = propose(mesh_of(task['canonical_mesh']).vertices)
    path = write(Path(out) / 'plan.template.json', dict(
        schema='asset-fit-plan/v1', axis=2, parts=parts, gates={},
        profile=str(Path(out) / 'profile' / 'profile.jpg'),
        notes='Ranges are fractions along canonical z (see the profile image). Rename the parts, drop or add '
              'parts, set interaction: true for parts hands touch (survey contact frames), and give rods the '
              'span to measure (clear of attachments). measure: rod (straight constant-section part) or chords '
              '(wider part; directions are the other canonical axes).'))
    return dict(plan_template=path, parts=parts)
