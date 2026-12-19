"""Audit of a shared-scale fit or validation from general angles, before anyone compares runs.
Every check is a number with a tolerance; findings name the samples and say what to change.

- alignment: every sample's image residual at the shared scale; one far above the others (the
  model visibly off its object) is refit from its pose turned about the object's long axis
  (multistart): a single start can stop in a wrong turn. If a start fits, that is the cause and its
  pose is the sample's seed; only otherwise do its image and its scene constraints disagree there.
- statics: every sample can rest as posed among the scene boxes (gravity along -up): it touches
  its support, goes through nothing, and its centre of mass lies over what it touches. A pose
  that would tip with nothing on that side leans the wrong way; one that tips towards an object
  it does not touch needs that contact (`contacts` in the request). A held sample (`held`: the
  person holds the object in that frame) need not rest: the hand holds it; only what it goes
  through counts, and its lean comes from its image and declared contacts alone.
- lean: each sample is refit at the same scale from its mirrored lean (the far end on the same
  camera ray, towards <-> away from the camera). When the image barely prefers either, the
  lean comes from contacts, not from the fit.
- evidence: the scale at which each contact closes (the far end's ray meets the contact face at
  the length of the object) against the fitted scale.
- stability: the fit repeated without each kind of evidence and from a smaller and larger
  starting scale. A scale one kind of evidence decides on its own needs a second one.
"""
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import copy
import json
import time

import numpy as np
from scipy.spatial.transform import Rotation

from ..workflow.io import read, write
from .geometry import mirrored_lean, plane, project, ray_point, rigid, unit
from .statics import assess, face_towards, leaning_on, scene_boxes, surface_centroid
from ..corrections import load_plugin
from .fitting import ScaleCorrection
from .workflow import code_records, finish, frozen_sample, load_result, numerical, operation, stamp

# touch, margin, friction, reach: fractions of the object diagonal; scale: relative; lean_ratio: mirrored over
# current objective; implausible: share of the samples that cannot rest, above which a stability fit is no evidence
# misfit: a sample's image residual over the median of all samples (and at least misfit_floor)
TOLERANCES = dict(touch=.015, margin=.01, friction=.03, reach=.25, scale=.015, lean_ratio=1.5, implausible=.2,
                  misfit=3., misfit_floor=1.5)
TURNS = (45., 90., 135., 180., -45., -90., -135.)  # multistart: degrees about the long axis through the centre
KINDS = ('axis', 'extent', 'point')  # feature kinds; silhouette and contacts are sample fields


def _fit(inputs, output):
    return numerical(inputs, output)['shared_scale']


def variants(request):
    """{name: modified prepared request} for the stability fits: each kind of evidence left out
    (when every fit sample keeps some image measurement), and the start scale moved by 5 %."""
    fit = [s for s in request['samples'] if s['role'] == 'fit']
    present = {f['kind'] for s in fit for f in s.get('features', [])}
    out = {}
    for kind in KINDS:
        if kind in present:
            r = copy.deepcopy(request)
            for s in r['samples']:
                s['features'] = [f for f in s.get('features', []) if f['kind'] != kind]
            out[f'without_{kind}'] = r
    for field in ('silhouette', 'contacts'):
        if any(s.get(field) for s in fit):
            r = copy.deepcopy(request)
            for s in r['samples']:
                s.pop(field, None)
            out[f'without_{field}'] = r
    for name, factor in (('start_-5%', .95), ('start_+5%', 1.05)):
        out[name] = dict(copy.deepcopy(request), initial_scale=request.get('initial_scale', 1.) * factor)
    usable = lambda r: all(s.get('features') or s.get('silhouette') for s in r['samples'])
    return {k: v for k, v in out.items() if usable(v)}


def sample_statics(s, row, mesh, scale, boxes, up, tol, mirror=True):
    """Statics of one sample, its far end (farthest from the support contact) and its mirrored lean."""
    v = np.asarray(mesh.vertices); P = rigid(s['pose_shared'])
    world = v @ P[:3, :3].T * scale + P[:3, 3]
    centre = surface_centroid(v, mesh.faces) @ P[:3, :3].T * scale + P[:3, 3]
    support = row.get('support')
    up = up if up is not None else unit(plane(support)[0])
    here = assess(world, centre, boxes, up, tol['touch'], tol['margin'], tol['friction'])
    n = plane(support)[0]; pivot = world[np.argmin(world @ n)]
    far = int(np.argmax(np.linalg.norm(world - pivot, axis=1)))
    uv, _ = project(v[far:far+1], scale, P, row['K'], row['C'])
    out = dict(here, far_vertex=far, far_pixel=np.round(uv[0], 1).tolist(), centre=centre.tolist(), pivot=pivot.tolist(),
               support=support.get('scene_box'), held=bool(row.get('held')))
    if not here['stable'] and here['tip'] is not None:
        out['towards'], out['towards_gap'] = leaning_on(world, centre, boxes, here['tip'], tol['reach'], [support.get('scene_box')])
    mirror = mirrored_lean(v, scale, P, support, row['K'], row['C'], far) if mirror else None
    if mirror is not None:
        mw = v @ mirror[:3, :3].T * scale + mirror[:3, 3]
        mc = surface_centroid(v, mesh.faces) @ mirror[:3, :3].T * scale + mirror[:3, 3]
        m = assess(mw, mc, boxes, up, tol['touch'], tol['margin'], tol['friction'])
        if not m['stable'] and m['tip'] is not None:
            m['towards'], m['towards_gap'] = leaning_on(mw, mc, boxes, m['tip'], tol['reach'], [support.get('scene_box')])
        out['mirror'] = dict(m, pose_shared=mirror.tolist())
    return out


def turned(pose, mesh, scale, degrees):
    """The pose turned about the object's long axis (largest mesh extent) through its centre."""
    v = np.asarray(mesh.vertices); P = rigid(pose); axis = int(np.argmax(np.ptp(v, 0)))
    centre = scale * P[:3, :3] @ surface_centroid(v, mesh.faces) + P[:3, 3]
    Q = Rotation.from_rotvec(P[:3, axis] * np.radians(degrees)).as_matrix()
    out = P.copy(); out[:3, :3] = Q @ P[:3, :3]; out[:3, 3] = Q @ (P[:3, 3] - centre) + centre
    return out


def candidate_contacts(st, row):
    """Contacts to test the scale with: the declared ones, else the object the pose tips towards,
    else the one its mirrored lean rests on."""
    if row.get('contacts'):
        return list(row['contacts'])
    mirror = st.get('mirror') or {}
    name = st.get('towards') or mirror.get('towards') or next(
        (c for c in mirror.get('contacts', []) if c != st['support']), None)
    return [dict(scene_box=name)] if name else []


def implied_scale(row, scale, statics, contact, boxes):
    """Scale at which the point resting on the contact face, kept on its camera ray, reaches the face: its distance
    from the support contact over the distance it would need (the same for both leans). That point is the vertex of
    the far half (from the support contact) nearest the face: a rod's far end, but a wide box's upper corner on the
    face's side, not the opposite corner farther away."""
    if contact.get('normal') is not None:
        m, e, _ = plane(contact)
    else:
        box = next(b for b in boxes if b['name'] == contact['scene_box'])
        axis, sign = face_towards(box, statics['centre'])
        m = box['R'][:, axis] * sign; e = -float(m @ (box['centre'] + m * box['half'][axis]))
    world, pivot = statics['world'], np.asarray(statics['pivot'])
    reach = np.linalg.norm(world - pivot, axis=1); far = np.flatnonzero(reach >= .5 * reach.max())
    touch = world[far[np.argmin(np.abs(world[far] @ m + e))]]
    C = rigid(row['C']); camera = (touch - C[:3, 3]) @ C[:3, :3]; pixel = (row['K'] @ camera)[:2] / camera[2]
    try:
        target = ray_point(row['K'], row['C'], pixel, m, e)
    except ValueError:
        return None
    return float(scale * np.linalg.norm(target - pivot) / np.linalg.norm(touch - pivot))


def audit(result_path, output, workers=4, stability=True):
    result, request, mesh, plugin = load_result(result_path)
    out, cached = operation(output, dict(kind='audit', result=stamp(result_path), stability=stability, code=code_records()))
    if cached:
        return cached
    started = time.monotonic()
    S = result['shared_scale']; v = np.asarray(mesh.vertices)
    diagonal = float(np.linalg.norm(np.ptp(v, 0))) * S
    tol = dict(TOLERANCES, **{k: TOLERANCES[k] * diagonal for k in ('touch', 'margin', 'friction', 'reach')})
    boxes, up = scene_boxes(request['scene'])
    rows = {s['id']: dict(s, K=np.asarray(s['K'], float), C=rigid(s['camera_shared'])) for s in request['samples']}
    samples = {}
    for s in result['samples']:
        st = sample_statics(s, rows[s['id']], mesh, S, boxes, up, tol)
        P = rigid(s['pose_shared'])
        st['world'] = v @ P[:3, :3].T * S + P[:3, 3]
        st['pose_shared'] = s['pose_shared']
        samples[s['id']] = st

    # lean: refit each sample at the same scale from its pose and from its mirrored lean
    seeds = {s['id']: s for s in result['samples']}

    def refit(sid, pose):
        original = next(x for x in request['samples'] if x['id'] == sid)
        correction = load_plugin(request['plugin'])[0] if request.get('plugin') else ScaleCorrection()
        return frozen_sample(request, mesh, correction, original, S, {sid: dict(pose_shared=pose)})
    jobs = [(sid, 'current', seeds[sid]['pose_shared']) for sid in samples]
    jobs += [(sid, 'mirror', st['mirror']['pose_shared']) for sid, st in samples.items() if st.get('mirror')]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        fits = list(pool.map(lambda j: (j[0], j[1], refit(j[0], j[2])), jobs))
    for sid, which, r in fits:
        samples[sid][f'{which}_objective'] = r['objective']
        if which == 'mirror':
            samples[sid]['mirror']['refit_pose_shared'] = r['pose_shared']

    # multistart: a sample far off its image is refit from turns about its long axis
    objectives = [st['current_objective'] for st in samples.values()]
    limit = max(tol['misfit'] * float(np.median(objectives)), tol['misfit_floor'])
    jobs = [(sid, turn, turned(seeds[sid]['pose_shared'], mesh, S, turn)) for sid, st in samples.items()
            if st['current_objective'] > limit for turn in TURNS]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        fits = list(pool.map(lambda j: (j[0], j[1], refit(j[0], j[2].tolist())), jobs))
    seeds_out = {}
    for sid in {j[0] for j in jobs}:
        tried = [(turn, r) for s_, turn, r in fits if s_ == sid]
        turn, best = min(tried, key=lambda t: t[1]['objective'])
        samples[sid]['multistart'] = dict(limit=limit, best_turn=turn, best_objective=best['objective'],
                                          fits=best['objective'] <= limit and all(best['gates'].values()),
                                          tried={str(t): round(r['objective'], 3) for t, r in tried})
        if samples[sid]['multistart']['fits']:
            seeds_out[sid] = best['pose_shared']
    if seeds_out:
        write(out / 'multistart_seeds.json', seeds_out)

    # evidence: the scale at which each declared contact, or the object a tipping pose leans towards, closes
    implied = {}
    for sid, st in samples.items():
        # a held object leans where the hand puts it: only the contacts it declares say anything
        for c in (rows[sid].get('contacts') or []) if st['held'] else candidate_contacts(st, rows[sid]):
            k = implied_scale(rows[sid], S, st, c, boxes)
            if k is not None:
                implied.setdefault(sid, []).append(dict(contact=c.get('scene_box', 'plane'), scale=k))
    values = [x['scale'] for xs in implied.values() for x in xs]
    evidence = dict(fitted=S, contact_implied=dict(median=float(np.median(values)), samples=len(implied),
                                                   p25=float(np.percentile(values, 25)), p75=float(np.percentile(values, 75)))
                    if values else None, per_sample=implied)

    stab = None
    if stability:
        inputs = read(result['inputs']['path'])
        folder = out / 'stability'; folder.mkdir()
        paths = {}
        for name, r in variants(inputs).items():
            p = folder / f'{name}.inputs.json'; write(p, r); paths[name] = p
        with ProcessPoolExecutor(max_workers=max(1, min(workers, len(paths)))) as pool:
            done = {name: pool.submit(_fit, str(p), str(folder / name)) for name, p in paths.items()}
            scales = {name: f.result() for name, f in done.items()}
        # A fit whose poses cannot rest is no competing answer (without contacts a thin object may lean
        # either way): only physically plausible fits count towards the spread.
        resting = {}
        for name in scales:
            fitted = read(folder / name / 'result.json')
            states = [sample_statics(x, rows[x['id']], mesh, fitted['shared_scale'], boxes, up, tol, mirror=False)
                      for x in fitted['samples']]
            resting[name] = sum(st['stable'] or st['held'] for st in states) / len(states)
        stab = dict(scales=scales, change={k: x / S - 1 for k, x in scales.items()}, resting=resting,
                    implausible=sorted(k for k, r in resting.items() if r < 1 - tol['implausible']))

    findings = judge(samples, rows, evidence, stab, S, tol)
    boards = [statics_board(out / 'statics.jpg', samples, rows, mesh, S, boxes, up, tol['reach'])]
    if stab:
        boards.append(stability_board(out / 'stability.jpg', stab, S, tol['scale']))
    report = dict(schema='shared-object-scale-audit/v1', result=stamp(result_path), shared_scale=S, tolerances=tol,
                  samples={sid: {k: x for k, x in st.items() if k not in ('world',)} for sid, st in samples.items()},
                  evidence=evidence, stability=stab, findings=findings,
                  status='clean' if not findings else 'findings', boards=[str(b) for b in boards],
                  seconds=time.monotonic() - started)
    write(out / 'audit.json', json.loads(json.dumps(report, default=lambda x: np.asarray(x).tolist())))
    return finish(out, audit=str(out / 'audit.json'), status=report['status'], findings=len(findings),
                  seconds=report['seconds'], next='read the findings: each names its samples and the change to make; '
                                                   'fix them in a new request, fit and audit again')


def judge(samples, rows, evidence, stab, S, tol):
    """Findings, grouped by kind, each with samples, numbers and a route."""
    found = []
    pct = lambda x: f'{100 * x:+.1f}%'
    residual = {sid: st['current_objective'] for sid, st in samples.items() if st.get('current_objective') is not None}
    if residual:
        median = float(np.median(list(residual.values())))
        off = [dict(sample=sid, objective=round(x, 3), median=round(median, 3), multistart=samples[sid].get('multistart'))
               for sid, x in residual.items() if x > max(tol['misfit'] * median, tol['misfit_floor'])]
        if off:
            fixed = [o['sample'] for o in off if (o['multistart'] or {}).get('fits')]
            found.append(dict(id='alignment:image', angle='alignment', severity='medium', samples=off,
                              message=f'{len(off)} samples fit their image far worse than the others (residual over '
                                      f"{tol['misfit']}x the median {median:.2f}): the model is likely off its object there"
                                      + (f"; {', '.join(fixed)} fit from another turn about the long axis (multistart)" if fixed else ''),
                              route='first the starts: a sample whose multistart fits stopped in a wrong turn; give it that pose '
                                    '(multistart_seeds.json: replace the request sample\'s pose_camera_source by pose_shared) and fit '
                                    'again. Otherwise add an image point at a visible end (scale-request --far-point, or a point feature) and fit again. Only if '
                                    'it still fits badly: open its comparison at full size, check the support and contact pixels '
                                    'on the source board, then the video registration (do the scene surfaces sit where the image '
                                    'shows them?); a sample whose scene and image disagree leaves the fit (role validation) with '
                                    'the reason, rather than bending the shared size.'))
    wrong_lean, needs_contact, no_contact, through = [], {}, [], {}
    for sid, st in samples.items():
        for name, depth in st['penetration'].items():
            through.setdefault(name, []).append(dict(sample=sid, depth=depth))
        if st['stable'] or st.get('held'):  # a held object need not rest: the hand holds it
            continue
        mirror = st.get('mirror') or {}
        image_tie = st.get('mirror_objective') is not None and st['mirror_objective'] <= tol['lean_ratio'] * st['current_objective'] + 1
        rests_mirrored = mirror.get('stable') or mirror.get('towards')
        if not st.get('towards') and rests_mirrored and image_tie:
            leans = candidate_contacts(st, {})  # nothing besides the support: the mirror balances on it
            wrong_lean.append(dict(sample=sid, rests_on=leans[0]['scene_box'] if leans else st['support'], pixel=st['far_pixel'],
                                   objective=st['current_objective'], mirror_objective=st['mirror_objective']))
        elif st.get('towards'):
            needs_contact.setdefault(st['towards'], []).append(dict(sample=sid, gap=st['towards_gap'], pixel=st['far_pixel']))
        else:
            no_contact.append(dict(sample=sid, tip=st['tip'], image_tie=image_tie))
    if wrong_lean:
        found.append(dict(id='statics:wrong_lean', angle='statics', severity='high', samples=wrong_lean,
                          message=f'{len(wrong_lean)} samples would tip with nothing to lean on; their mirrored lean (same image '
                                  'within the lean ratio) rests on the scene: the fit leaned them the wrong way',
                          route='declare what each rests on: contacts [{scene_box: <rests_on>, pixel: <where it touches>}] in '
                                'these samples (pixel: the far end, check it on the source board); the contact seed '
                                'leans them to that side. Fit, validate and audit again.'))
    for name, items in needs_contact.items():
        if all(rows[i['sample']].get('contacts') for i in items):
            continue
        found.append(dict(id=f'statics:not_touching:{name}', angle='statics', severity='high', samples=items,
                          message=f"{len(items)} samples lean towards {name} without touching it (gap up to "
                                  f"{max(i['gap'] for i in items):.4f} shared units)",
                          route=f'declare contacts [{{scene_box: {name}, pixel: <where it touches>}}] in these samples; fit, '
                                'validate and audit again'))
    if no_contact:
        found.append(dict(id='statics:unsupported', angle='statics', severity='high', samples=no_contact,
                          message=f'{len(no_contact)} samples would tip and neither lean rests on the scene',
                          route='check the support and the scene (a missing box?) on the source boards; '
                                'choose frames where the object rests on known surfaces'))
    for name, items in through.items():
        found.append(dict(id=f'statics:through:{name}', angle='statics', severity='high', samples=items,
                          message=f'{len(items)} samples go through {name} (up to {max(i["depth"] for i in items):.4f})',
                          route='declare that face as a contact or support, or check the scale and registration'))
    ties = [sid for sid, st in samples.items() if (st['stable'] or st.get('held')) and st.get('mirror_objective') is not None
            and st['mirror_objective'] <= tol['lean_ratio'] * st['current_objective'] + 1
            and (st.get('held') or st['mirror'].get('stable') or st['mirror'].get('towards')) and not rows[sid].get('contacts')]
    if ties:
        found.append(dict(id='lean:undecided', angle='stability', severity='medium', samples=ties,
                          message=f'{len(ties)} samples rest (or are held) in both leans and the image cannot tell them apart',
                          route='declare the contact each rests on (contacts with pixel), or accept the lean as a limitation'))
    implied = (evidence or {}).get('contact_implied')
    if implied and abs(implied['median'] / S - 1) > tol['scale']:
        found.append(dict(id='evidence:contacts', angle='evidence', severity='high',
                          numbers=dict(fitted=S, contact_implied=implied),
                          message=f"the contacts close at scale {implied['median']:.5g} ({pct(implied['median'] / S - 1)} from the "
                                  f"fit, {implied['samples']} samples): image and scene disagree",
                          route='declare the contacts so the fit uses them; if they are declared, check the registration '
                                'and the contact pixels on the source boards'))
    counted = {k: x for k, x in (stab or {}).get('change', {}).items() if k not in stab.get('implausible', [])} if stab else {}
    if counted:
        worst = max(counted, key=lambda k: abs(counted[k]))
        how = (f"without the {worst[8:]} evidence" if worst.startswith('without_') else
               f"starting {worst[6:].lstrip('+-')} {'smaller' if '-' in worst else 'larger'}")
        if abs(counted[worst]) > tol['scale']:
            found.append(dict(id='stability:scale', angle='stability', severity='high' if 'without' in worst else 'medium',
                              numbers=stab, message=f"the scale moves {pct(counted[worst])} {how}: "
                                                    'that evidence alone decides it, or the fit has several minima',
                              route='add independent evidence (contacts where the object leans, more samples) or check '
                                    'the deciding evidence on its boards; a start-dependent result needs better seeds'))
    return found


def statics_board(path, samples, rows, mesh, S, boxes, up, reach):
    """Side views (horizontal viewing direction across, up upwards) of every sample: the object as
    posed (green: rests, red: would tip), its mirrored lean (dashed), and the slice of every scene
    object within `reach` through the object's width."""
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from scipy.spatial import ConvexHull
    v = np.asarray(mesh.vertices); ids = list(samples); cols = 5; nrows = (len(ids) + cols - 1) // cols
    grid = np.stack(np.meshgrid(*[np.linspace(-1, 1, 15)] * 3), -1).reshape(-1, 3)
    fig, axes = plt.subplots(nrows, cols, figsize=(3.2 * cols, 3.4 * nrows), squeeze=False)
    for ax, sid in zip(axes.ravel(), ids):
        st = samples[sid]; row = rows[sid]
        u = up if up is not None else unit(plane(row['support'])[0])
        pivot = np.asarray(st['pivot']); view = pivot - row['C'][:3, 3]; h = unit(view - u * (view @ u)); w = np.cross(u, h)
        flat = lambda x: np.c_[(x - pivot) @ h, (x - pivot) @ u]
        P = rigid(st['pose_shared']); world = v @ P[:3, :3].T * S + P[:3, 3]
        q = flat(world); k = ConvexHull(q).vertices
        ax.fill(q[k, 0], q[k, 1], color='#3b6fb6' if st['held'] else '#2a9d5c' if st['stable'] else '#d1495b', alpha=.75)
        if st.get('mirror'):
            M = rigid(st['mirror']['pose_shared']); m = flat(v @ M[:3, :3].T * S + M[:3, 3])
            k = ConvexHull(m).vertices; ax.plot(np.r_[m[k, 0], m[k[0], 0]], np.r_[m[k, 1], m[k[0], 1]], '--', color='#555', lw=.8)
        size = np.ptp(q, 0).max(); across = (world - pivot) @ w
        ax.axhline(0, color='#555', lw=1.2)  # the support the object rests on
        for b in boxes:
            near = min(st['gaps'].get(b['name'], np.inf), (st.get('mirror') or {}).get('gaps', {}).get(b['name'], np.inf))
            if b['name'] == st['support'] or near > reach:
                continue
            inside = b['centre'] + (grid * b['half']) @ b['R'].T
            inside = inside[np.abs((inside - pivot) @ w - across.mean()) <= np.ptp(across) / 2 + .02 * size]
            if len(inside) < 3:
                continue
            c = flat(inside)
            try:
                k = ConvexHull(c).vertices
            except Exception:
                continue
            ax.fill(c[k, 0], c[k, 1], color='#7d8a99', alpha=.45, lw=0)
            ax.text(c[:, 0].mean(), .5 * size, b['name'], rotation=90, fontsize=7, ha='center', va='center', color='#333')
        com = flat(np.asarray(st['centre'])[None])[0]
        ax.plot(*com, 'k.', ms=6)
        ax.set_xlim(q[:, 0].min() - .35 * size, q[:, 0].max() + .35 * size); ax.set_ylim(-.08 * size, 1.12 * size)
        ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
        what = ('held, touches ' + (', '.join(st['contacts']) or 'nothing')) if st['held'] else ('rests on ' + ', '.join(st['contacts'])) if st['stable'] else (
            f"tips to {st['towards']} (gap {st['towards_gap']:.3f})" if st.get('towards') else 'tips, nothing there')
        ax.set_title(f'{sid}\n{what}', fontsize=8)
    for ax in axes.ravel()[len(ids):]:
        ax.axis('off')
    fig.suptitle('Side views: camera on the left, up is up. Green rests, red would tip, blue is held by the person; dashed: mirrored lean; grey: scene objects within reach', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, .97)); fig.savefig(path, dpi=80); plt.close(fig)
    return path


def stability_board(path, stab, S, tol):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    names = list(stab['change']); values = [100 * stab['change'][k] for k in names]
    out = set(stab.get('implausible', []))
    fig, ax = plt.subplots(figsize=(7, .45 * len(names) + 1.4))
    ax.barh([k + (' (cannot rest)' if k in out else '') for k in names], values,
            color=['#9aa5b1' if k in out else '#d1495b' if abs(x) > 100 * tol else '#2a9d5c' for k, x in zip(names, values)])
    ax.axvspan(-100 * tol, 100 * tol, color='#2a9d5c', alpha=.12)
    ax.axvline(0, color='k', lw=.8); ax.set_xlabel(f'scale change from {S:.5g} (%)')
    ax.set_title('Fit repeated without each kind of evidence and from other start scales\n'
                 '(grey: its poses cannot rest, so it is no competing answer)', fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=90); plt.close(fig)
    return path
