"""A few-frame correction of the generated mesh: its section proportions and its one size in the shared scene, from
a handful of clear views chosen automatically (asset_fit correct).

The generated mesh has the right parts; what it gets wrong are their proportions (one front view hides the depth)
and the size. A few numbers fix those, and a few views measure them. Per-frame object poses are each video's own
later work, so this step poses only the frames it measures.
  - Frames (choose()): every video's static sets (a rest touches a known surface, which fixes the size) and sharp
    moving frames (they turn the object and show other sides), one frame each. Videos take turns, so every video
    gives a view before any gives a second: rests first, up to `rests`, then the frames whose mask angle and
    elongation differ most from what that video has given. `holdout_videos` whole videos are only posed and checked;
    a batch too small to spare whole videos holds out frames instead (`holdout_frames` per video: its clearest moving
    frame, its candidates within `holdout_gap` (a third of a second) left out of the fit, so no fitted frame is its
    neighbour). With nothing held out the correction is "unverified", never accepted by default.
  - Poses: the pose search with the generated mesh (fit.py: the outline and the faces the normal maps show). A frame
    whose outline is off by more than `max_contour` of its mask's diagonal plus the outline's own resolution
    (`contour_floor_px`: the same share of the object at any image size and any distance, and never finer than a
    binary mask can be traced; outline_limit()), or that shows other faces (normals.WRONG_POSE), is left out; near
    ties take the lowest loss. When every frame is left out for its outline, the best one (a rest first) still fits
    the size, the proportions stay as generated, and the acceptance is "uncorrected" (size_only).
  - Fit: scene_fit.measure() on those frames: the proportions, the size and the poses together, a change kept only
    where the fits without a part of the videos agree. A correction its checks do not accept (held-out frames fit worse,
    or nothing held out) is not published: the size alone is fitted again on the same frames, "uncorrected".
  - Acceptance: "accept" (corrected and checked) or "uncorrected" (proportions as generated, the size fitted) are
    published; the seeds review sees which. A batch of fewer videos than min_sources needs only the videos it has.
    What the size rests on is judged apart from the shape (`size_basis`, size_basis.py: verified, unverified or
    conflict): an unverified size is published as what it is, and the audit sends it on with what to do.
Without a plan the object is one part whose two section directions are measured.
"""
from pathlib import Path

import numpy as np

from ..object_refinement.storage import sha
from . import normals
from . import size_basis as basis_of_size
from .task import load, read, write

SETTINGS = dict(fit_frames=16, rests=10, holdout_videos=3, holdout_frames=1,
                holdout_gap=10,         # reference frames (1/30 s, timing.py): a third of a second
                max_contour=.0125,      # of the mask's diagonal: the mean outline distance a frame may have to be
                contour_floor_px=.5,    # measured on, over the half pixel a binary mask's outline is traced to
                                        # (together 3 px on an object 200 px across, 1.75 px on one 100 px across)
                max_contour_px=None,    # the whole limit as a number of observation pixels, only where a request gives it
                holdout_tolerance=.01,
                support_gap_sigma=3.)   # fixed-shape: a rest sizes the object when its bearing region ends this close to
                                        # its support (in contact sigmas), nothing deeper in it
PLAN = dict(schema='asset-fit-plan/v1', axis=2, parts=[dict(name='body', range=[0., 1.], measure='chords',
                                                            directions=[0, 1], why='one part (no plan given)')])
SIZE_ONLY = dict(schema='asset-fit-plan/v1', axis=2, parts=[dict(
    name='body', range=[0., 1.], measure='chords', directions=[],
    why='size only: no frame\'s outline came within the outline gate, so no proportion is measured')])


def candidates(task, settings=None, request=None):
    """{video: [set]}: its static sets and sharp moving frames (survey.py), each with one frame (its sharpest).
    request: a calibration request (support_roles); a segment it says rests or leans on a surface that the survey did
    not sample gets a contact frame of its own (contact_frames)."""
    from .survey import SETTINGS as SURVEY, at_clock, frame_stats, load_survey, moving_frames, static_sets
    survey = dict(SURVEY, **(task.get('survey') or {}), **(settings or {}))
    found = {}
    for source in task['sources']:
        obs = load_survey(source['observations'])
        timed = at_clock(survey, obs)
        rows = frame_stats(obs, timed)
        rests = static_sets(rows, obs['masks'], source['id'], timed, source.get('supported'))
        asked = contact_frames(rows, rests, source['id'], timed, request)
        found[source['id']] = [dict(c, frames=[c['representative']], use=True, fps=timed['fps'])
                               for c in rests + asked + moving_frames(rows, rests, source['id'], timed)]
    return found


def contact_frames(rows, rests, source, settings, request):
    """Contact frames a review asked for: a `rests` entry of the request (mode rest or lean) whose frames hold no
    still set of the survey gets one frame of its own, the sharpest of its range in which the object is whole in the
    image and can be posed. The review saw the object on that surface there (at rest in a run too short or too hidden
    for the survey, or held by a hand while it stands on it); a person next to it is expected, and the pose and the
    measurements leave out what the person hides. It is a still set like the survey's: the request says how it is
    held and on what, its contact sizes the object. Raises when no frame of the range can be posed."""
    from .survey import posable
    out = []
    for j, r in enumerate((request or {}).get('rests') or []):
        if r.get('mode') not in ('rest', 'lean') or r.get('video') not in (None, source):
            continue
        a, b = r['frames']
        if any(a <= s['representative'] <= b for s in rests):
            continue                                    # the survey sampled it: that set takes the entry
        inside = [x for x in rows if a <= x['frame'] <= b]
        if not inside:
            continue                                    # another video's frames
        clear = [x for x in inside if 'box' in x and not x['border'] and posable(x, settings)]
        if not clear:
            raise ValueError(f"{source}: the request says the object {r['mode']}s on a surface in frames {a}-{b}, but no "
                             'frame there can be posed (the object is cut by the image edge, too small, or has no '
                             'reliable depth): name frames in which it is whole in the image')
        best = max(clear, key=lambda x: x['sharpness'])
        out.append(dict(id=f'{source}_r{j + 1}', source=source, kind='static', run=[best['frame'], best['frame']],
                        frames=[best['frame']], representative=best['frame'], area=best['area'],
                        angle_deg=round(best['angle_deg'], 1), elongation=round(best['elongation'], 2),
                        sharpness=round(best['sharpness'], 1), use=True, role='fit', touched=best.get('person_px', 0) > 0,
                        requested=dict(frames=[int(a), int(b)], mode=r['mode'], support=r.get('support'))))
    return out


def diagonals(slices, sets):
    """{set: its mask's diagonal at its representative frame (observation px)}: the object's size in the image, which
    the outline gate is a share of (outline.misfit measures the same diagonal)."""
    out = {}
    for s in sets:
        obs, where = slices[s['source']]
        ys, xs = np.nonzero(obs['masks'][where[s['representative']]] > 0)
        out[s['id']] = float(np.hypot(np.ptp(xs), np.ptp(ys))) if len(xs) > 1 else 0.
    return out


def outline_limit(diagonal, settings):
    """The mean outline distance (observation px) above which a frame is no pose to measure on: max_contour of its
    mask's diagonal, so a large object in the image and a small one are held to the same share of themselves, plus
    contour_floor_px: the outline of a binary mask is traced to about half a pixel whatever the object's size, and a
    limit under that would refuse every frame of a small or distant object. A request's max_contour_px (a number of
    pixels, as earlier runs gave it) takes the whole limit's place where given."""
    if settings.get('max_contour_px') is not None:
        return float(settings['max_contour_px'])
    return float(settings.get('contour_floor_px', 0.)) + float(settings['max_contour']) * float(diagonal)


def held_frames(cands, settings):
    """(held, left out) of a video when whole videos cannot be held out: its clearest moving frames held out, and the
    candidates within holdout_gap frames of one left out of the fit (a fitted neighbour would check nothing new); only
    while two candidates stay for the fit. Rests are never held out (they fix the size)."""
    from .timing import source_frames
    at = lambda c: c.get('representative', (c.get('frames') or [0])[0])
    gap = source_frames(settings['holdout_gap'], cands[0].get('fps', 30.)) if cands else settings['holdout_gap']
    held, near = [], []
    for c in sorted((c for c in cands if c['kind'] != 'static'), key=lambda c: -c['area']):
        if len(held) >= settings['holdout_frames']:
            break
        if c in near:
            continue
        mine = [o for o in cands if o is not c and o not in held and o not in near
                and abs(at(o) - at(c)) < gap]
        if any(o['kind'] == 'static' for o in mine):         # a rest is never given up for a check
            continue
        if len(cands) - len(held) - len(near) - 1 - len(mine) >= 2:
            held.append(c)
            near += mine
    return held, near


def difference(c, given):
    """How differently `c` shows the object from the views given: mask angle (fraction of 90 degrees) plus the
    change in elongation (log), from the nearest one."""
    if not given:
        return 0.
    turn = lambda g: min(abs(c['angle_deg'] - g['angle_deg']) % 180, 180 - abs(c['angle_deg'] - g['angle_deg']) % 180) / 90
    return min(turn(g) + abs(np.log(c['elongation'] / g['elongation'])) for g in given)


def choose(found, settings):
    """(fit sets, holdout sets) from {video: [candidate]} (see the module docstring)."""
    videos = sorted(v for v, c in found.items() if c)
    k = settings['holdout_videos']
    rested = [v for v in videos if any(c['kind'] == 'static' for c in found[v])]
    pool = rested if len(rested) > k + 3 else videos
    held = [pool[int(i)] for i in np.linspace(0, len(pool) - 1, k + 2)[1:-1]] if k and len(pool) > k + 3 else []
    best = lambda cs: max(cs, key=lambda c: (c['kind'] == 'static', c['area']))
    holdout = [dict(best(found[v]), role='holdout') for v in held]
    if not held and settings.get('holdout_frames', 0):           # too few videos to spare: hold out frames
        found = {v: list(c) for v, c in found.items()}
        for v in videos:
            frames, near = held_frames(found[v], settings)
            holdout += [dict(c, role='holdout') for c in frames]
            found[v] = [c for c in found[v] if c not in frames and c not in near]
    given, fit = {v: [] for v in videos if v not in held}, []
    while len(fit) < settings['fit_frames']:
        before = len(fit)
        for v, mine in given.items():
            left = [c for c in found[v] if c not in mine]
            if not left or len(fit) >= settings['fit_frames']:
                continue
            rests = [c for c in left if c['kind'] == 'static']
            if rests and sum(c['kind'] == 'static' for c in fit) < settings['rests']:
                pick = max(rests, key=lambda c: c['area'])
            else:
                pick = max([c for c in left if c['kind'] != 'static'] or left, key=lambda c: (difference(c, mine), c['area']))
            mine.append(pick)
            fit.append(dict(pick, role='fit'))
        if len(fit) == before:
            break
    return fit, holdout


def size_only(sets, fits, dropped, settings, diagonal=None):
    """When no frame's outline is close enough to measure proportions (a thin or curved object, a generated mesh far
    from the real shape): the frame to fit only the size on, the best outline among those left out for their outline
    only (as a share of its mask's diagonal where `diagonal` {set: px} gives it), a rest first (it fixes the size), and
    why. The proportions stay as generated; the acceptance says "uncorrected". Raises when no frame was posed at all
    (wrong faces or nothing to pose: the survey and the masks come first)."""
    outline = [s for s in sets if fits[s['source']]['rows'][s['id']]['contour_px'] is not None
               and dropped.get(s['id'], '').startswith('outline') and 'other faces' not in dropped[s['id']]]
    if not outline:
        raise ValueError(f'no frame could be posed with the generated mesh ({dropped or "no candidate frames"}): '
                         'look at the survey and the masks before anything else')
    px = lambda s: fits[s['source']]['rows'][s['id']]['contour_px']
    known = lambda s: bool(diagonal and diagonal.get(s['id']))
    share = lambda s: px(s) / outline_limit(diagonal[s['id']], settings) if known(s) else px(s)    # of its own limit
    best = min(outline, key=lambda s: (s['kind'] != 'static', share(s)))
    limit = (f"{settings['max_contour_px']} px" if settings.get('max_contour_px') is not None else
             f"{settings.get('contour_floor_px', 0.):g} px plus {settings['max_contour']:.2%} of its mask's diagonal")
    # the size is fitted on it, so it is fitted, whatever role it had (a held-out frame checks nothing here)
    return dict(best, role='fit'), dict(set=best['id'], contour_px=px(best),
                                        contour_over_limit=share(best) if known(best) else None,
                                        reason=f"no frame's outline came within {limit}: the "
                                               'proportions stay as generated and only the size is fitted, on the '
                                               'frame that fits best')


def correct(out, scene, plan_path=None, name='correct_v001', settings=None, options=None, frames=None, log=print):
    """Choose frames, pose them, fit (see the module docstring). Writes OUT/NAME/frames.json (candidates, the chosen
    frames, their poses and agreement, the frames left out), NAME/plan.json when none is given, and NAME/fit
    (scene_fit.measure). `frames`: an earlier frames.json of this task, whose frames and poses are fitted again."""
    from . import scene_fit
    from .poses import plain
    from .sets import agreement, fit_sets, mesh_of, observation_slices
    out, settings = Path(out), dict(SETTINGS, **(settings or {}))
    task, target = load(out), out / name
    if target.exists():
        raise ValueError(f'{target} exists; use a new name')
    if frames:
        earlier = read(frames)
        found, sets = earlier['candidates'], earlier['sets']
        fits = {v: dict(f, poses={k: np.asarray(p) for k, p in f['poses'].items()}) for v, f in earlier['fits'].items()}
        slices = observation_slices(task, sets)
    else:
        found = candidates(task)
        fit, holdout = choose(found, settings)
        sets = fit + holdout
        log(dict(stage='frames', candidates=sum(map(len, found.values())), fit=len(fit), holdout=len(holdout),
                 rests=sum(s['kind'] == 'static' for s in fit), videos=len({s['source'] for s in sets})))
        slices = observation_slices(task, sets)
        fits = fit_sets(task, sets, mesh_of(task['canonical_mesh']), slices)
        found = {v: len(c) for v, c in found.items()}
    dropped, diagonal = {}, diagonals(slices, sets)
    for s in sets:                     # every reason a frame is left out: a size fallback takes outline-only ones
        row = fits[s['source']]['rows'][s['id']]
        faces = row.get('faces')
        why = []
        limit = outline_limit(diagonal[s['id']], settings)
        if row['contour_px'] is None or row['contour_px'] > limit:
            why.append(f"outline off by {row['contour_px']} px (more than {limit:.2f}" + (
                ')' if settings.get('max_contour_px') is not None or row['contour_px'] is None
                else f": {settings.get('contour_floor_px', 0.):g} px plus {settings['max_contour']:.2%} of the mask's "
                     f"diagonal, {diagonal[s['id']]:.0f} px)"))
        if faces and faces['wrong'] > normals.WRONG_POSE:
            why.append(f"{faces['wrong']:.0%} of the object on other faces than the video shows")
        if why:
            dropped[s['id']] = '; '.join(why)
    kept = [s for s in sets if s['id'] not in dropped]
    fallback = None
    if not kept:
        best, fallback = size_only(sets, fits, dropped, settings, diagonal)
        kept = [best]
        dropped.pop(best['id'])
    posed = {v: dict(f, poses={k: np.asarray(p) for k, p in f['poses'].items() if k not in dropped}) for v, f in fits.items()}
    posed = {v: f for v, f in posed.items() if f['poses']}
    target.mkdir(parents=True)
    if fallback:
        plan_path = write(target / 'plan.json', SIZE_ONLY)
    elif plan_path is None:
        plan_path = write(target / 'plan.json', PLAN)
    frames = write(target / 'frames.json', dict(
        schema='asset-fit-correct-frames/v1', settings=settings, candidates=found, sets=sets, dropped=dropped,
        mask_diagonal_px=diagonal, outline_limit_px={k: outline_limit(d, settings) for k, d in diagonal.items()},
        agreement=agreement(fits), fits=plain(fits), reused=str(Path(frames).resolve()) if frames else None,
        fallback=fallback))
    log(dict(stage='poses', kept=len(kept), dropped=dropped, fallback=fallback))
    result = scene_fit.measure(out, kept, posed, task['canonical_mesh'], dict(frames=frames, frames_sha256=sha(frames)),
                               plan_path, scene, target / 'fit', options, log)
    acceptance = accept(result['calibration'], kept, dropped, target / 'acceptance.json', settings, fallback)
    if not fallback and read(acceptance)['decision'] != 'accept':
        # the proportion correction failed its own checks (held-out frames fit worse) or could not be checked: no
        # unchecked shape goes on; the proportions stay as generated and only the size is fitted, on the same frames
        first = read(acceptance)
        Path(acceptance).rename(target / 'acceptance_correction.json')
        fallback = dict(set=None, contour_px=None, correction=str(target / 'acceptance_correction.json'),
                        reason=f"the proportion correction was not accepted ({first['decision']}: "
                               f"{'; '.join(first['refused'])}): the proportions stay as generated and only the size is fitted")
        log(dict(stage='size only', why=fallback['reason']))
        kept = [dict(s, role='fit') for s in kept]      # the size alone needs no held-out check: every frame fits it
        result = scene_fit.measure(out, kept, posed, task['canonical_mesh'], dict(frames=frames, frames_sha256=sha(frames)),
                                   write(target / 'plan_size_only.json', SIZE_ONLY), scene, target / 'fit_size_only', options, log)
        acceptance = accept(result['calibration'], kept, dropped, target / 'acceptance.json', settings, fallback)
    return dict(result, frames=frames, dropped=dropped, acceptance=acceptance, fallback=fallback)


FIXED = dict(schema='asset-fit-plan/v1', axis=2, parts=[dict(
    name='body', range=[0., 1.], measure='chords', directions=[],
    why='fixed shape: a reviewed shape (or the generated one) as it is; only its size and the poses are fitted')])


def ups(task, sets, scene):
    """{set id: the scene's up in the camera of its representative frame}."""
    from ..task_data import similarity
    from .scene_fit import scene_boxes
    _, up = scene_boxes(scene)
    out = {}
    for source in task['sources']:
        mine = [s for s in sets if s['source'] == source['id']]
        if not mine:
            continue
        r = read(source['registration'])
        R = similarity(r['source_to_task_scale'], r['source_to_task_rigid'])[1][:3, :3]
        with np.load(source['observations'], allow_pickle=False) as z:
            lookup, c2w = {int(f): i for i, f in enumerate(z['frame_ids'])}, z['c2w']
        for s in mine:
            out[s['id']] = c2w[lookup[s['representative']]][:3, :3].T @ (R.T @ np.asarray(up, float))
    return out


def lean_intos(task, sets, slices, scene, req):
    """{set id: camera-frame direction into its lean surface} for sets whose request mode is `lean`."""
    from ..task_data import similarity
    from . import support_roles
    from .scene_fit import scene_boxes
    boxes, _ = scene_boxes(scene)
    out = {}
    for source in task['sources']:
        mine = [s for s in sets if s['source'] == source['id'] and s['kind'] == 'static'
                and support_roles.mode_of(req, s) == 'lean']
        if not mine or source['id'] not in slices or not source.get('registration'):
            continue
        obs, where = slices[source['id']]
        r = read(source['registration'])
        k, M = similarity(r['source_to_task_scale'], r['source_to_task_rigid'])
        R = M[:3, :3]
        world_boxes = [dict(b, centre=R.T @ (b['centre'] - M[:3, 3]) / k, R=R.T @ b['R'], half=b['half'] / k)
                       for b in boxes]
        with np.load(source['observations'], allow_pickle=False) as z:
            lookup, c2w = {int(f): i for i, f in enumerate(z['frame_ids'])}, z['c2w']
        for s in mine:
            f_idx = where[s['representative']]
            mask = obs['masks'][f_idx] > 0
            if not mask.any():
                continue
            ys, xs = np.nonzero(mask)
            K = obs['K'][f_idx]
            ray_cam = np.array([(float(xs.mean()) + .5 - K[0, 2]) / K[0, 0],
                                (float(ys.mean()) + .5 - K[1, 2]) / K[1, 1], 1.], float)
            valid = (obs['reliable'][f_idx] > 0) & mask & np.isfinite(obs['depth'][f_idx]) & (obs['depth'][f_idx] > 0)
            depth = float(np.median(obs['depth'][f_idx][valid])) if valid.any() else 2.
            T_c2w = c2w[lookup[s['representative']]]
            R_c2w, eye = T_c2w[:3, :3], T_c2w[:3, 3]
            point = R_c2w @ (ray_cam * depth) + eye
            ray_world = R_c2w @ ray_cam
            named = support_roles.lean_of(req, s)
            sup = support_roles.support_of(req, s)
            if named:
                choices = [b for b in world_boxes if b['name'] == named or b['name'].startswith(named + '/')]
            else:
                choices = [b for b in world_boxes if b.get('role') != 'support'
                           and (not sup or (b['name'] != sup and not b['name'].startswith(sup + '/')))]
            if not choices:
                continue
            target_box = min(choices, key=lambda b: float(np.linalg.norm(
                np.maximum(np.abs((point - b['centre']) @ b['R']) - b['half'], 0.))))
            out[s['id']] = R_c2w.T @ support_roles.lean_direction(eye, ray_world, point, target_box)
    return out


def calibrate(out, scene, request=None, name='calibrate_v001', settings=None, options=None, log=print, solution=None):
    """The asset's shape as it is (a reviewed shape, or the generated one): only its one size and the poses fitted,
    under a calibration request (support_roles: the region it bears its weight on, the parts that never bear, how each
    still segment is held). A still set that rests starts from its bearing region turned against the scene's up, every
    turn about it tried in the image; its contact and the size it implies use that region alone. No outline gate (the
    shape is not on trial here) and no size-only fallback: every set posed with the faces the video shows is used, and
    the held-out sets are posed from the image alone. Writes OUT/NAME like correct(), acceptance.json with decision
    accept (a rest on a support gives the size its basis) or unverified (nothing does). A segment the request says
    rests or leans on a surface, which the survey did not sample (too short, a hand on the object), gets a contact
    frame of its own (contact_frames): the way to give a size its basis when the survey found no rest.

    solution: a reviewed landmark solution (landmark-solution/v1, landmarks.py) on this mesh: the still sets it covers
    take its poses and its size as they are (the scene fit measures them, fits nothing), the others are left out; what
    the review saw is what is published."""
    from . import scene_fit, support_roles
    from .poses import plain
    from .sets import agreement, fit_sets, mesh_of, observation_slices
    out, settings = Path(out), dict(SETTINGS, **(settings or {}))
    task, target = load(out), out / name
    if target.exists():
        raise ValueError(f'{target} exists; use a new name')
    mesh = mesh_of(task['canonical_mesh'])
    sources = [s for s in (task.get('shape_source'), (task.get('frozen') or {}).get('mesh')) if isinstance(s, dict) and s.get('sha256')]
    req = support_roles.load(request, mesh.vertices, sha(task['canonical_mesh']), sources) if request else None
    found = candidates(task, request=req)
    fit, holdout = choose(found, settings)
    sets = fit + holdout
    slices = observation_slices(task, sets)
    roles = {s['id']: support_roles.mode_of(req, s) for s in sets if s['kind'] == 'static'}
    turns = {}
    if req and req['bearing_ids']:
        normal, up = support_roles.outward(mesh.vertices, mesh.faces, req['bearing_ids']), ups(task, sets, scene)
        into = lean_intos(task, sets, slices, scene, req)
        for s in sets:
            if roles.get(s['id']) == 'rest':
                turns[s['id']] = support_roles.orientations(normal, up[s['id']], range(0, 360, 10))
            elif roles.get(s['id']) == 'lean':
                turns[s['id']] = support_roles.lean_orientations(normal, up[s['id']], into.get(s['id']))
    log(dict(stage='frames', fit=len(fit), holdout=len(holdout), standing=len(turns), roles=roles))
    dropped = {}
    if solution:
        fits, covered = solution_fits(task, sets, solution, mesh, slices)
        dropped = {s['id']: 'the reviewed solution has no pose for it' for s in sets if s not in covered}
        sets = covered
        options = dict(options or {}, frozen=True)
    else:
        fits = fit_sets(task, sets, mesh, slices, orientations=turns)
    for s in sets:
        row = fits[s['source']]['rows'][s['id']]
        faces = row.get('faces')
        if row['contour_px'] is None:
            dropped[s['id']] = 'not posed'
        elif faces and faces['wrong'] > normals.WRONG_POSE and not solution:
            dropped[s['id']] = f"{faces['wrong']:.0%} of the object on other faces than the video shows"
    kept = [s for s in sets if s['id'] not in dropped]
    if not kept:
        raise ValueError(f'no frame could be posed with this shape: {dropped}')
    posed = {v: dict(f, poses={k: np.asarray(p) for k, p in f['poses'].items() if k not in dropped}) for v, f in fits.items()}
    posed = {v: f for v, f in posed.items() if f['poses']}
    target.mkdir(parents=True)
    plan_path = write(target / 'plan.json', FIXED)
    frames = write(target / 'frames.json', dict(
        schema='asset-fit-correct-frames/v1', mode='fixed_shape', settings=settings, candidates={v: len(c) for v, c in found.items()},
        sets=sets, dropped=dropped, agreement=agreement(fits), fits=plain(fits), reused=None, fallback=None,
        request=str(Path(request).resolve()) if request else None, roles=roles, standing=sorted(turns),
        solution=dict(path=str(Path(solution).resolve()), sha256=sha(solution)) if solution else None))
    supports = {s['id']: support_roles.support_of(req, s) for s in sets if support_roles.support_of(req, s)} if req else {}
    leans = {s['id']: support_roles.lean_of(req, s) for s in sets if support_roles.lean_of(req, s)} if req else {}
    excluded = req['exclude_ids'] if req else []
    o = dict(options or {}, bearing=(req['bearing_ids'] or None) if req else None, exclude=excluded, roles=roles, supports=supports,
             leans=leans, holdout_contact=False)
    result = scene_fit.measure(out, kept, posed, task['canonical_mesh'], dict(frames=frames, frames_sha256=sha(frames)),
                               plan_path, scene, target / 'fit', o, log)
    fitted = {x['id'] for x in kept if x.get('role', 'fit') == 'fit'}
    if solution and read(solution).get('basis_kind') == 'unsupported_grasp':
        from .held_scale import checked_basis
        source_basis = checked_basis(read(solution))
        calibrated_record = read(result['calibration'])
        calibrated_record['held_scale_basis'] = source_basis
        calibrated_record['size_basis'] = basis_of_size.of(calibrated_record)
        write(result['calibration'], calibrated_record)
    acceptance = fixed_acceptance(target / 'acceptance.json', result['calibration'], fitted, roles, settings,
                                  dropped=dropped, request=str(Path(request).resolve()) if request else None,
                                  solution=dict(path=str(Path(solution).resolve()), sha256=sha(solution)) if solution else None)
    return dict(result, frames=frames, dropped=dropped, acceptance=acceptance, fallback=None)


def solution_fits(task, sets, solution, mesh, slices):
    """(fit_sets' layout, the still sets covered) of a reviewed landmark solution: each still set of its video whose
    run overlaps a solved interval takes that interval's pose (in the world, so in its representative frame's camera)
    at the solution's scale; measured where it stands, not fitted. The solution must be on this mesh and its cameras
    this video's."""
    from .sets import agreement_at
    record = read(solution)
    if record.get('schema') != 'landmark-solution/v1':
        raise ValueError(f'{solution}: not a landmark-solution/v1')
    import trimesh
    other = trimesh.load(record['mesh'], force='mesh', process=False)
    theirs = np.asarray(other.vertices)
    if theirs.shape != mesh.vertices.shape or not np.allclose(theirs, mesh.vertices, atol=1e-6 * float(np.ptp(mesh.vertices, 0).max())) \
            or np.asarray(other.faces).shape != np.asarray(mesh.faces).shape or not np.array_equal(other.faces, mesh.faces):
        raise ValueError('the solution was made on another mesh than this asset\'s (a stretched one: make the shape edit '
                         'first, then solve on its candidate)')
    if record.get('motion_sha256') and sha(record['motion']) != record['motion_sha256']:
        raise ValueError('the solution\'s motion changed since it was written')
    video = (record.get('inputs') or {}).get('video') or {}
    source = next((s for s in task['sources'] if video.get('sha256') and sha(s['video']) == video['sha256']), None)
    if source is None:
        raise ValueError('the solution\'s video is none of this asset\'s sources')
    with np.load(source['observations'], allow_pickle=False) as z:
        c2w, lookup = z['c2w'], {int(f): i for i, f in enumerate(z['frame_ids'])}
        K_obs, width_obs = z['K'] if 'K' in z.files else None, float(z['masks'].shape[2]) if 'masks' in z.files else None
    with np.load(record['motion'], allow_pickle=False) as z:
        held_world = ({int(f): pose for f, pose in zip(z['frame_ids'], z['poses_world'])}
                      if record.get('basis_kind') == 'unsupported_grasp' and record.get('supported') else {})
        theirs_c2w = {int(f): z['camera_to_world'][i] for i, f in enumerate(z['frame_ids'])} if 'camera_to_world' in z.files else {}
        theirs_K = {int(f): z['intrinsics'][i] for i, f in enumerate(z['frame_ids'])} if 'intrinsics' in z.files else {}
        width = float(z['image_size'][0]) if 'image_size' in z.files else None
    poses, covered = {}, []
    for s in sets:
        if s['source'] != source['id'] or (not held_world and s.get('kind') != 'static'):
            continue
        a, b = s.get('run') or [min(s['frames']), max(s['frames'])]
        group = next((g for g in record['groups'] if 'pose_world' in g and min(g['frames']) <= b and max(g['frames']) >= a), None)
        rep = int(s['representative'])
        if group is None and rep not in held_world:
            continue
        mine = c2w[lookup[rep]]
        if rep in theirs_c2w and not np.allclose(theirs_c2w[rep], mine, atol=1e-4 * max(1., float(np.abs(mine[:3, 3]).max()))):
            raise ValueError(f"the solution's camera at frame {rep} is not this video's (another world or registration)")
        if rep in theirs_K and K_obs is not None and width_obs:      # the intrinsics, per image width (any resolution)
            a = np.asarray(theirs_K[rep], float)[:2] / (width or 2 * float(theirs_K[rep][0, 2]))
            b = np.asarray(K_obs[lookup[rep]], float)[:2] / width_obs
            if not np.allclose(a, b, atol=2e-3):
                raise ValueError(f"the solution's camera intrinsics at frame {rep} are not this video's observations'")
        poses[s['id']] = np.linalg.inv(mine) @ (held_world[rep] if rep in held_world else np.asarray(group['pose_world'], float))
        covered.append(s)
    if not covered:
        raise ValueError('the solution covers none of the still sets of its video (its intervals and the sets\' runs '
                         'do not overlap)')
    fits = {source['id']: dict(scale=float(record['scale']), depth_rescale=1., poses=poses, alternatives={})}
    fits[source['id']]['rows'] = {k: dict(v, source='solution') for k, v in agreement_at(task, covered, mesh, fits, slices).items()}
    return fits, covered


def size_basis(contacts, fitted, roles, settings):
    """(the fitted still sets that end on a support that sizes the object, why the others do not): size_basis.samples."""
    return basis_of_size.samples(contacts, fitted, roles, settings)


def image_numbers(record):
    """{set: its silhouette IoU at the published state and its role}: what the images say of every pose, recorded with
    an acceptance whether or not it is a gate there."""
    return {k: dict(iou=(v.get('calibrated') or {}).get('iou'), role=v.get('role'))
            for k, v in (record.get('set_agreement') or {}).items()}


def fixed_acceptance(path, calibration, fitted, roles, settings, **checks):
    """acceptance.json of a fixed-shape calibration, in the form the publisher reads (asset-fit-acceptance/v1 bound
    to the record): accept with a size basis (size_basis), uncorrected when an explicit calibration request declares
    every fitted still set suspended or held (no load-bearing scene contact; depth size honestly kept as unverified),
    or unverified otherwise (not published automatically)."""
    record = read(calibration)
    from .static_audit import publication_checks, refusal_reasons
    physics = publication_checks(record)
    failures = refusal_reasons(physics)
    based, refused = size_basis(record['contacts'], fitted, roles, settings)
    basis = basis_of_size.of(record, settings)
    ambiguous = record.get('static_pose_audit', {}).get('ambiguous', [])
    if record.get('held_scale_basis') and not failures:
        based.extend(record['held_scale_basis']['heldout'])
    fitted_static = [k for k in sorted(fitted) if k in roles]
    all_unsupported = (
        bool(checks.get('request'))
        and bool(fitted_static)
        and all(roles.get(k) in ('suspended', 'held') for k in fitted_static)
        and not refused
        and not failures
        and (basis or {}).get('verdict') != 'conflict'
    )
    if not based:
        if all_unsupported:
            refused.insert(
                0,
                'all fitted still sets are declared suspended or held (no scene support sizes the object): '
                'published uncorrected with depth size (size_basis=unverified)',
            )
        else:
            refused.insert(0, 'no fitted still set ends on a support that gives the size its basis: unverified')
    decision = 'accept' if based else 'uncorrected' if all_unsupported else 'unverified'
    accepted_by = (
        'asset_fit fixed-shape: explicit suspended/held calibration request (no support contact; depth size '
        'recorded as unverified), unreviewed'
        if decision == 'uncorrected'
        else 'asset_fit fixed-shape: its own checks (a fitted rest on its support sizes it), unreviewed'
    )
    # the decision is whether a contact sizes the object (as before), or an explicit suspended/held request confirms
    # no load-bearing support exists; whether the image confirms the pose is the size basis' own verdict, published
    # with it and raised by the audit
    return write(path, dict(
        schema='asset-fit-acceptance/v1', record=str(calibration), record_sha256=sha(calibration), mode='fixed_shape',
        decision=decision, fallback=None, refused=refused,
        size=basis['verdict'] if basis else None, size_basis=basis,
        accepted_by=accepted_by,
        checks=dict(size_basis=based, contacts=record['contacts'], roles=roles, ambiguous=ambiguous,
                    static_physics=physics['samples'], static_failures=failures, static_findings=physics['findings'],
                    image=image_numbers(record),
                    holdout={k: v['calibrated'] for k, v in record['set_agreement'].items() if v['role'] != 'fit'}, **checks)))


def accept(calibration, kept, dropped, path, settings, fallback=None):
    """acceptance.json of the correction: accepted unless the held-out videos or frames fit worse at the corrected
    shape (median IoU down by more than holdout_tolerance) or fewer than min_sources videos were measured; with
    nothing held out it is "unverified" (not accepted: a review or more views must decide). The decision is about the
    shape. What the size rests on is `size_basis` (verified, unverified or conflict), and the proportions the fit
    would change but could not verify are `checks.unverified_proportions`: both published as what they are."""
    from .calibrate import GATES
    from .scene_fit import unverified_changes
    record = read(calibration)
    from .static_audit import publication_checks, refusal_reasons
    physics = publication_checks(record)
    failures = refusal_reasons(physics)
    holdout = [a for a in record['set_agreement'].values() if a['role'] == 'holdout']
    iou = [float(np.median([a[k]['iou'] for a in holdout])) for k in ('generated', 'calibrated')] if holdout else None
    misfaced = set(record.get('misfaced') or [])      # frames the fit itself left out for wrong faces fitted nothing
    measured = sorted({s['source'] for s in kept if s.get('role', 'fit') == 'fit' and s['id'] not in misfaced}
                      - set(record['size']['disagree']))
    gates = dict(GATES, **record['plan_content'].get('gates', {}))
    videos = len(read(record['task'])['sources']) if record.get('task') and Path(record['task']).is_file() else gates['min_sources']
    need = min(gates['min_sources'], videos)          # a batch of one video measures that one, as calibrate counts
    refused = []
    ambiguous = record.get('static_pose_audit', {}).get('ambiguous', [])
    if iou and iou[1] < iou[0] - settings['holdout_tolerance']:
        refused.append(f'the held-out videos fit worse at the corrected shape (median IoU {iou[0]:.3f} -> {iou[1]:.3f})')
    if len(measured) < need:
        refused.append(f"only {len(measured)} videos measured (need {need})")
    unverified = not holdout and not refused and not fallback
    if unverified:
        refused.append('nothing was held out (no video or frame to check the corrected shape on): unverified')
    unfitted = bool(fallback) and not measured     # uncorrected claims the size was fitted: it needs a fitted frame
    if fallback:
        refused.insert(0, fallback['reason'] + (f" (best {fallback['contour_px']:.1f} px, set {fallback['set']})"
                                                if fallback.get('contour_px') is not None else ''))
    if unfitted:
        refused.insert(0, 'no frame was fitted, so the size was not measured either')
    basis = basis_of_size.of(record, settings)
    return write(path, dict(
        schema='asset-fit-acceptance/v1', record=calibration, record_sha256=sha(calibration),
        decision='reject' if unfitted else 'uncorrected' if fallback else 'unverified' if unverified
        else 'reject' if refused else 'accept',
        refused=refused, fallback=fallback, size=basis['verdict'] if basis else None, size_basis=basis,
        accepted_by='asset_fit correct: its own checks (held-out videos or frames, videos measured), unreviewed',
        checks=dict(holdout_iou=iou, holdout_sets=len(holdout), measured_videos=measured, dropped=dropped, misfaced=record['misfaced'],
                    ambiguous=ambiguous, static_physics=physics['samples'], static_failures=failures,
                    static_findings=physics['findings'], image=image_numbers(record),
                    unverified_proportions=unverified_changes(record['decisions'], record['plan_content'], gates),
                    disagree=record['size']['disagree'],
                    decisions={k: dict(verdict=r['verdict'], value=r['value']) for k, r in record['decisions'].items()})))
