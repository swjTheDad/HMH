"""What the asset's one size rests on: the calibration record's `size_basis` (asset-size-basis/v1), read by the
acceptance, the published asset, the shared-size export, the audit and the handoff.

One image cannot size an object: bigger and farther looks the same. The depth map gives a first value; a contact with a
known scene surface fixes it (a set that touches its support, at its image pose, implies the size at which it does).
So the size has a basis only where a fitted frame touches a surface from a view that sizes it, ends on it, and the
image confirms the pose it was measured in. Three verdicts, never two:

  verified    a fitted contact gives the size, and the videos that give one agree;
  unverified  nothing does. Either no fitted frame touches a known surface (source "depth": the size is the depth
              map's and is not fitted, since only the one-sided "no penetration" term would move it), or the frames
              that touch one do not fit the image, so their contact was measured in a pose nobody confirmed. Not
              wrong: not measured. A reviewed solution's poses were chosen by a review from the object's structure
              (source "reviewed"): a whole-silhouette number does not overrule it (a part that bends away from the
              rigid mesh lowers the IoU of a right pose), so its contacts count and its numbers are only recorded;
  conflict    the videos' contacts imply sizes more than max_spread apart and there is no majority to side with:
              the size lies between them and fits neither.

Nothing here renders: the numbers come from the fit's contact report and its image agreement, so every rule is tested
on the CPU (tests/workflow/test_asset_size_basis.py).
"""
import numpy as np

SCHEMA = 'asset-size-basis/v1'
MIN_IOU = 2 / 3         # the audit's absolute floor: under it over a third of the visible union is unmatched
ROUTE = ('P9 seeds_review: when the source shows the object standing on a scene surface in some frames (at rest, or a '
         'hand on it while it stands there), send a calibration edit whose request names those frames in `rests` (mode '
         'rest or lean, with the support) and, as `bearing`, the region it stands on there: a segment the survey did '
         'not sample gets a contact frame of its own. When it never stands on a known surface, record the finding as a '
         'limitation: the size is the depth map\'s, and every length that follows from it (reach, grip width) carries '
         'that uncertainty')
ROUTE_IMAGE = ('P9 seeds_review: open the pose boards of the sets named. A wrong pose: landmarks -> supported solution, or '
               'a calibration edit (bearing region, how the segment is held); a wrong shape: a shape or plan edit. Then '
               'the size is fitted again on a pose the image confirms; otherwise record the limitation')
ROUTE_CONFLICT = ('P9 seeds_review: one object has one size, so a registration or a rest pose is off. Open each named '
                  'video\'s rest boards and its registration (reopen the scene stage for the video that is off), or '
                  'name how its segment is really held in a calibration edit; do not average them')


def implied(points, eye, top, normal):
    """The factor about the camera at `eye` at which `points` ((n, 3), the bearing points at their image pose) first
    touch the plane through `top` with unit `normal`: every point slides along its own ray, so the image stays the
    same. None when no ray descends towards the plane (the camera is in it or below it: size and distance trade off
    there). numpy or torch, the same operations either way."""
    along = (points - eye) @ normal
    ok = along < -1e-9
    if not bool(ok.any()):
        return None
    return float(((top - eye) @ normal / along[ok]).min())


def start(per_video, max_spread):
    """Where the shared size starts, from the factors each video's fitted rests imply ({video: [factor, ...]}, about
    the depth map's size): dict(factor, medians, disagree, no_consensus, sizes, basis). A video's median is its size;
    one more than max_spread from the median of all disagrees with the scene (its registration or its sets), is named
    and left out; when every video is that far (two videos far apart) there is no majority: all are kept and
    no_consensus says so. basis: whether any fitted rest implies a size at all."""
    medians = {v: float(np.median(x)) for v, x in per_video.items()}
    factor = float(np.median(list(medians.values()))) if medians else 1.
    disagree = sorted(v for v, m in medians.items() if abs(m / factor - 1) > max_spread)
    no_consensus = len(disagree) == len(medians) > 0       # e.g. two videos far apart: no majority to agree with
    if no_consensus:
        disagree = []                                      # all kept and fitted together; the review sees the spread
    elif disagree:
        factor = float(np.median([m for v, m in medians.items() if v not in disagree]))
    sizes = {v: dict(factor=m / factor, sets=[f / factor for f in per_video[v]], disagrees=v in disagree,
                     no_consensus=no_consensus) for v, m in medians.items()}
    return dict(factor=factor, medians=medians, disagree=disagree, no_consensus=no_consensus, sizes=sizes,
                basis=bool(medians))


def missing_footprint(contact):
    stability = contact.get('stability') or {}
    if stability.get('bearing_over_support') is False:
        return 'its bearing geometry is outside the finite support'
    components = stability.get('components') or []
    if ('bearing_over_support' not in stability and stability.get('inference') == 'named_bearing'
            and components and all(part.get('over_support') is False for part in components)):
        return 'its recorded bearing vertices miss the finite support and edge or face coverage was not measured'
    return None


def samples(contacts, fitted, roles, settings):
    """(the fitted still sets that give the size its basis, why the others do not): a rest or lean on a support that
    implies a size from its view (support_report's implied), whose bearing region ends on it (gap within
    support_gap_sigma contact sigmas) and nothing of which goes deeper into anything. roles: {set: mode} of a request;
    a set it does not name is held as the fit recorded it (the contact's mode)."""
    based, refused = [], []
    limit = settings['support_gap_sigma']
    for k, c in contacts.items():
        mode = roles.get(k) or c.get('mode') or 'rest'
        if k not in fitted or mode not in ('rest', 'lean') or not c.get('support'):
            continue
        footprint = missing_footprint(c)
        if mode == 'lean' and (not c.get('lean') or abs(c.get('lean_gap_sigma', np.inf)) > limit):
            where = 'no surface within reach' if not c.get('lean') else f"{c.get('lean_gap', 0.):+.4f} from {c['lean']}"
            refused.append(f'{k}: it is said to lean, but nothing it leans on touches it ({where})')
        elif c.get('inside_object'):
            refused.append(f"{k}: part of {', '.join(c['inside_object'])} lies inside the object as it rests")
        elif footprint:
            refused.append(f'{k}: {footprint}')
        elif c.get('implied') is None:
            refused.append(f'{k}: its support says nothing about the size from this view (the size and the distance trade off)')
        elif abs(c.get('gap_sigma', 0.)) > limit or c.get('penetration', 0.) > limit * c.get('sigma', 0.):
            refused.append(f"{k}: it does not end on its support ({c.get('gap', 0.):+.4f} from it, {c.get('penetration', 0.):.4f} "
                           f"deep; sigma {c.get('sigma', 0.):.4f})")
        else:
            based.append(k)
    return based, refused


def confirmed(iou, outline, max_outline):
    """Whether the image confirms a pose: its silhouette IoU reaches the absolute floor, or its outline stays within
    the audit's local misfit (a thin object's IoU is low at a right pose; its outline is not far off). Unknown
    numbers refuse nothing."""
    if iou is None and outline is None:
        return True
    return (iou is not None and iou >= MIN_IOU) or (outline is not None and outline < max_outline)


def build(contacts, fitted, roles, settings, size, agreement=None, outline=None, sources=None):
    """The record's size_basis. contacts: the calibration's {set: support_report row}; fitted: the set ids the size was
    fitted on; roles: a request's {set: mode}; settings: support_gap_sigma; size: dict(start, shared, per_video,
    disagree, no_consensus, fitted (False: the optimiser was not given the size; None: an older record), given (a
    reviewed solution's poses and size, taken as they are: the image check records, it does not refuse));
    agreement: {set: IoU at the published state}; outline: {set: its local outline misfit, a share of the mask's
    diagonal}; sources: {set: video}."""
    from .outline import MISFIT
    agreement, outline, sources = agreement or {}, outline or {}, sources or {}
    based, refused = samples(contacts, fitted, roles, settings)
    rows, seen, unseen = [], [], []
    for k, c in contacts.items():
        if k not in fitted or not c.get('support'):
            continue
        ok = bool(size.get('given')) or confirmed(agreement.get(k), outline.get(k), MISFIT)
        if k in based:
            (seen if ok else unseen).append(k)
        rows.append(dict(set=k, source=sources.get(k), mode=roles.get(k) or c.get('mode'), support=c.get('support'),
                         implied=c.get('implied'), gap=c.get('gap'), gap_sigma=c.get('gap_sigma'),
                         penetration=c.get('penetration'), containment_unknown=c.get('containment_unknown',{}),
                         bearing_over_support=(c.get('stability') or {}).get('bearing_over_support'),
                         sigma=c.get('sigma'), iou=agreement.get(k),
                         outline=outline.get(k), ends_on_support=k in based, image_confirms=bool(ok),
                         basis=k in based and ok))
    refused = refused + [f'{k}: it ends on its support, but the image does not confirm its pose (IoU '
                         f"{_number(agreement.get(k), '.2f')}, outline {_number(outline.get(k), '.1%')} off)" for k in unseen]
    known = size.get('start') and size.get('shared')          # a record without its sizes says nothing of the change
    change = size['shared'] / size['start'] if known else 1.
    moved = size.get('fitted')
    moved = bool(abs(change - 1) > 1e-9) if moved is None else bool(moved)
    conflict = bool(size.get('no_consensus'))
    verdict = 'conflict' if conflict else 'verified' if seen else 'unverified'
    source = 'reviewed' if size.get('given') else 'contact' if based else 'depth'
    what = 'a reviewed solution\'s, taken as it is' if size.get('given') else f'x{change:.3f} the depth map\'s'
    if conflict:
        spread = {v: round(r['factor'], 3) for v, r in (size.get('per_video') or {}).items()}
        reason = (f'the videos\' rests imply sizes that differ by more than the gate with no majority (factors about their '
                  f'median: {spread}); the size lies between them')
    elif seen:
        reason = (f"{len(seen)} fitted set(s) end on their support ({', '.join(sorted({contacts[k]['support'] for k in seen}))}) "
                  f'and size the object; the size is {what}')
    elif based:
        reason = (f"the set(s) that touch a surface ({', '.join(based)}) do not fit the image, so the contact was measured in "
                  f'a pose nobody confirmed; the size ({what}) rests on it')
    elif size.get('given'):
        reason = ('no set of the reviewed solution touches a known surface from a view that sizes it: its size is taken as '
                  'it is, with no contact to check it')
    else:
        reason = ('no fitted frame touches a known surface from a view that sizes it: the size is the depth map\'s' +
                  (f', and was fitted without a basis (x{change:.3f}: only the "no penetration" term and noise moved it)'
                   if moved else ' (not fitted)'))
    return dict(schema=SCHEMA, verdict=verdict, source=source, fitted=moved, depth_size=size.get('start'),
                size=size.get('shared'),
                change=change, basis=seen, unconfirmed=unseen, samples=rows, refused=refused,
                per_video=size.get('per_video') or {}, disagree=list(size.get('disagree') or []), no_consensus=conflict,
                reason=reason)


def _number(value, form):
    return '?' if value is None else format(value, form)


def of(record, settings=None, outline=None, refresh=False):
    """size_basis of a calibration record: the one it carries; for a record written before the field existed (or with
    refresh, to judge it again with the audit's outline misfits), built from its contacts, its fitted sets and its
    image agreement."""
    from .correct import SETTINGS
    from .poses import record_sets
    if record.get('held_scale_basis'):
        held = record['held_scale_basis']
        return dict(record.get('size_basis') or {}, schema=SCHEMA, verdict='verified', source='reviewed_hands',
                    reason='Independent body-only surface correspondences agreed on disjoint held-out frames.',
                    held_scale=held)
    earlier = record.get('size_basis') or {}
    if earlier and not refresh and not any(missing_footprint((record.get('contacts') or {}).get(k, {}))
                                            for k in earlier.get('basis', ())):
        return earlier
    if record.get('schema') != 'asset-fit-scene-fit/v1':
        return None
    left_out = set(record.get('misfaced') or []) | set((record.get('size') or {}).get('disagree') or [])
    sets = record_sets(record)
    role = {k: v.get('role') for k, v in (record.get('set_agreement') or {}).items()}     # as the fit itself took them
    fitted = {s['id'] for s in sets if (role.get(s['id']) or s.get('role', 'fit')) == 'fit' and s['id'] not in left_out
              and s['source'] not in left_out and s['id'] in (record.get('contacts') or {})}
    agreement = {k: (v.get('calibrated') or {}).get('iou') for k, v in (record.get('set_agreement') or {}).items()}
    sources, contacts = {s['id']: s['source'] for s in sets}, {}
    for k, c in (record.get('contacts') or {}).items():
        if c.get('support') and 'implied' not in c:
            # an older record kept the support's name but no contact report: its video's rests did imply sizes when
            # the fit started (size.per_video), so the contact counts and its numbers are unknown
            implied = bool((((record.get('size') or {}).get('per_video') or {}).get(sources.get(k)) or {}).get('sets'))
            c = dict(c, implied=1. if implied else None, report='not recorded (an older record)')
        contacts[k] = c
    if outline is None:
        outline = {r['set']: r.get('outline') for r in earlier.get('samples', [])}
    size = dict(record['size'], fitted=earlier.get('fitted', record['size'].get('fitted')),
                given=bool((record.get('options') or {}).get('frozen')))
    return build(contacts, fitted, (record.get('options') or {}).get('roles') or {},
                 dict(SETTINGS, **(settings or {})), size, agreement, outline, sources)


def summary(basis):
    """The field as the published asset, the shared-size export and the handoff carry it: the verdict and what it
    rests on, without the per-sample rows (those stay in the calibration record)."""
    if not basis:
        return None
    return {k: basis[k] for k in ('schema', 'verdict', 'source', 'fitted', 'depth_size', 'size', 'change', 'basis',
                                  'unconfirmed', 'refused', 'disagree', 'no_consensus', 'reason')}


def line(basis):
    """One line for an acceptance, a limitation or a prompt."""
    if not basis:
        return 'size basis: not recorded'
    return f"size {basis['verdict']} ({basis['source']}): {basis['reason']}"


def findings(basis, boards=()):
    """Audit findings of a size basis: no contact, a contact the image does not confirm, videos in conflict."""
    if not basis or basis['verdict'] == 'verified':
        return []
    common = dict(angle='scale', severity='high', size_basis={k: basis[k] for k in (
        'verdict', 'source', 'fitted', 'depth_size', 'size', 'change', 'basis', 'unconfirmed', 'refused', 'per_video')},
                  boards=list(boards))
    if basis['verdict'] == 'conflict':
        return [dict(common, id='size-no-consensus', message='The size has no agreed basis: ' + basis['reason'],
                     route=ROUTE_CONFLICT)]
    if basis['unconfirmed']:
        return [dict(common, id='size-basis-image', sets=basis['unconfirmed'],
                     message='The size is unverified: ' + basis['reason'], route=ROUTE_IMAGE)]
    return [dict(common, id='size-basis', message='The size is unverified: ' + basis['reason'] +
                 ('; ' + '; '.join(basis['refused']) if basis['refused'] else ''), route=ROUTE)]
