"""Decision records (decision/v1): one judgment each, with its candidates, the images it rests on and why.

A stage attempt keeps them in decisions/*.json. Downstream stages and later runs read these records, never a
conversation. Fields (docs/design/STAGED_PIPELINE.md 1.4):
  id, stage, scope (a video id or "batch"), point, question, kind, policy, reason, viewed [{path, sha256}],
  look (optional: the folder of a look, or a list; the images a viewer looked at for this decision join viewed),
  confidence (high | medium | low), decided_by {role, agent, ...}, and by kind:
  choose     candidates [{id, summary, metrics, evidence}], choice (an id or a list of ids)
  approve    checks {name: true/false}, verdict (accept | reject)
  annotate   annotations [{what, value, snapped: true/false}]   (positions snapped to a detected edge/corner when possible)
  describe   content {...}
  exception  failed_checks [...], why, impact
  reopen     target {stage, scope}, why; a reopen of the asset carries edits: openings, a calibration (openings may
             follow it), a shape with its calibration, or one plan (edit_problems). scope: "batch", or one video of a
             per-video stage: then only that video's item is redone
"""
import hashlib
import math
import json
from pathlib import Path

import numpy as np

KINDS = ('choose', 'approve', 'annotate', 'describe', 'exception', 'reopen')
POLICIES = ('rule', 'agent', 'agent_override', 'agent+audit')
NEEDS = dict(choose=('candidates', 'choice'), approve=('checks', 'verdict'), annotate=('annotations',),
             describe=('content',), exception=('failed_checks', 'why', 'impact'), reopen=('target', 'why'))


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def problems(record):
    """What makes a record invalid (empty: valid). Viewed images must exist; a given sha256 must still match."""
    out = []
    need = lambda *keys: [f'{record.get("id", "?")}: missing {k}' for k in keys if record.get(k) in (None, '', [], {})]
    out += need('id', 'stage', 'scope', 'point', 'question', 'kind', 'policy')
    if record.get('schema') != 'decision/v1':
        out.append(f'{record.get("id", "?")}: schema must be decision/v1')
    kind, policy = record.get('kind'), record.get('policy')
    if kind not in KINDS or policy not in POLICIES:
        return out + [f'{record.get("id", "?")}: kind one of {KINDS}, policy one of {POLICIES}']
    out += need(*NEEDS[kind])
    if policy != 'rule':  # a model's judgment says why and on what
        out += need('reason', 'viewed') if kind != 'describe' else need('viewed')
    if kind == 'choose' and record.get('candidates'):
        ids = {c.get('id') for c in record['candidates']}
        chosen = record['choice'] if isinstance(record.get('choice'), list) else [record.get('choice')]
        if None in ids or not set(chosen) <= ids:
            out.append(f'{record["id"]}: every candidate has an id and the choice names candidates')
    if kind == 'approve' and record.get('verdict') not in (None, 'accept', 'reject'):
        out.append(f'{record["id"]}: verdict is accept or reject')
    if kind == 'reopen' and not {'stage', 'scope'} <= set(record.get('target') or {}):
        out.append(f'{record["id"]}: target names a stage and a scope')
    if kind == 'reopen' and record.get('edits') is not None:
        out += edit_problems(record)
    for v in record.get('viewed') or []:
        path = Path(v.get('path', ''))
        if not path.is_file():
            out.append(f'{record["id"]}: viewed image missing: {path}')
        elif v.get('sha256') and v['sha256'] != sha256(path):
            out.append(f'{record["id"]}: {path} changed since it was viewed')
    return out


PLAN_SETTINGS = ('max_contour', 'max_contour_px')   # what a plan edit may change in the asset correction, with its why:
                                                    # the outline gate as a share of the mask's diagonal, or in pixels
OPENING_SETTINGS = ('grid_step_mm',)                # what an opening edit may set: the body grid's step (person's mm)


def edit_problems(record):
    """A reopen of the asset carries what the asset stage is to do differently (it is a computation: the same inputs
    give the same asset): openings to carve into the asset it has [{"kind": "opening", "request": path of an
    asset-opening-request/v1}, ...], or one part plan to correct it with [{"kind": "plan", "plan": path of an
    asset-fit-plan/v1, "settings": {"max_contour": share of the mask's diagonal} (optional), "why": what the boards
    show}]. Not both: a plan changes the mesh the opening requests were written on. An opening may carry "settings":
    {"grid_step_mm": n} when its lip is thinner than humanfit's default body grid resolves. What does not conflict goes
    in one reopen: a calibration keeps the shape (only the size and the poses are fitted again), so openings written
    on that shape may follow it; a shape edit changes the mesh, so only its own calibration goes with it."""
    edits, rid = record.get('edits'), record.get('id', '?')
    if (record.get('target') or {}).get('stage') != 'asset':
        return [f'{rid}: edits only go with a reopen of the asset']
    if not isinstance(edits, list) or not edits:
        return [f'{rid}: edits is a list of openings or one plan']
    kinds = [(e or {}).get('kind') for e in edits]
    if 'plan' in kinds and (len(edits) > 1):
        return [f'{rid}: a plan edit goes alone (it changes the mesh the openings would be carved into)']
    if 'shape' in kinds and (set(kinds) - {'shape', 'calibration'} or kinds.count('shape') > 1
                             or kinds.count('calibration') > 1 or kinds[0] != 'shape'):
        return [f'{rid}: a shape edit and its calibration go alone (shape first, then calibration; one each): it changes '
                'the mesh opening requests were written on, so openings and plans are other rounds']
    if 'calibration' in kinds and 'shape' not in kinds and (set(kinds) - {'calibration', 'opening'}
                                                            or kinds.count('calibration') > 1 or kinds[0] != 'calibration'):
        return [f'{rid}: one calibration, written first; openings may follow it in the same reopen (they are carved into '
                'the asset as calibrated: its shape is the one their requests were written on); a plan is another round']
    out = []
    for e in edits:
        e = e or {}
        if e.get('kind') == 'opening':
            out += file_schema(rid, e.get('request'), 'asset-opening-request/v1', 'edit request')
            extra = set(e.get('settings') or {}) - set(OPENING_SETTINGS)
            if extra:
                out.append(f'{rid}: an opening edit may set only {OPENING_SETTINGS} (not {sorted(extra)})')
            step = (e.get('settings') or {}).get('grid_step_mm')
            if step is not None and not (isinstance(step, (int, float)) and not isinstance(step, bool)
                                         and math.isfinite(step) and step > 0):
                out.append(f'{rid}: grid_step_mm is a positive number of millimetres, not {step!r}')
        elif e.get('kind') == 'plan':
            out += file_schema(rid, e.get('plan'), 'asset-fit-plan/v1', 'plan')
            extra = set(e.get('settings') or {}) - set(PLAN_SETTINGS)
            if extra:
                out.append(f'{rid}: a plan edit may set only {PLAN_SETTINGS} (not {sorted(extra)})')
            gate = (e.get('settings') or {}).get('max_contour_px')
            if gate is not None and not (isinstance(gate, (int, float)) and not isinstance(gate, bool)
                                         and math.isfinite(gate) and gate > 0):
                out.append(f'{rid}: max_contour_px is a positive number of pixels, not {gate!r}')
            share = (e.get('settings') or {}).get('max_contour')
            if share is not None and not (isinstance(share, (int, float)) and not isinstance(share, bool)
                                          and math.isfinite(share) and 0 < share < 1):
                out.append(f'{rid}: max_contour is a share of the mask\'s diagonal between 0 and 1, not {share!r}')
            if not str(e.get('why', '')).strip():
                out.append(f'{rid}: a plan edit says why: what the boards show about the parts')
        elif e.get('kind') == 'calibration':
            out += file_schema(rid, e.get('request'), 'asset-calibration-request/v1', 'calibration request')
            if not str(e.get('why', '')).strip():
                out.append(f'{rid}: a calibration edit says why: what the source shows the object bears on')
            if e.get('solution') is not None:
                out += solution_problems(rid, e)
        elif e.get('kind') == 'shape':
            out += shape_problems(rid, e)
        else:
            out.append(f'{rid}: unknown edit kind {e.get("kind")!r} (opening, plan, shape, calibration)')
    return out


def shape_problems(rid, e):
    """A shape edit: a shape_patch apply record (shape-patch/v1: its source mesh, its ops, the candidate mesh) and a
    shape-only review of exactly that candidate (shape-patch-review/v2), the aspect normalised (the size is P7's)."""
    out = file_schema(rid, e.get('record'), 'shape-patch/v1', 'shape patch record') + \
        file_schema(rid, e.get('review'), 'shape-patch-review/v2', 'shape review')
    if not str(e.get('why', '')).strip():
        out.append(f'{rid}: a shape edit says why: what the source shows about the proportions')
    if out:
        return out
    record, review = json.loads(Path(e['record']).read_text()), json.loads(Path(e['review']).read_text())
    mesh = Path(record.get('mesh') or '')
    if not mesh.is_file() or sha256(mesh) != record.get('mesh_sha256'):
        out.append(f'{rid}: the shape record\'s candidate mesh is missing or changed since the record')
    if review.get('patch_record_sha256') != sha256(e['record']) or review.get('candidate_mesh_sha256') != record.get('mesh_sha256'):
        out.append(f'{rid}: the shape review is not of this record and its candidate (patch_record_sha256, candidate_mesh_sha256)')
    if review.get('scope') != 'shape_only' or review.get('decision') != 'accept' or review.get('actually_viewed') is not True:
        out.append(f'{rid}: the shape review accepts the shape alone: scope shape_only, decision accept, actually_viewed true')
    if review.get('size_policy') != 'refit_shared':
        out.append(f'{rid}: the shape review leaves the size to P7 (size_policy refit_shared)')
    images = review.get('viewed_images') or []
    if not images or any(not Path(i.get('path', '')).is_file() or i.get('sha256') != sha256(i['path']) for i in images):
        out.append(f'{rid}: the shape review lists the images it viewed (viewed_images, each with its current sha256)')
    if mesh.is_file():
        import trimesh
        v = np.asarray(trimesh.load(mesh, force='mesh', process=False).vertices)
        if np.abs((v.min(0) + v.max(0)) / 2).max() > 1e-6 * float(np.ptp(v, 0).max()):
            out.append(f'{rid}: the candidate is off its box centre: change the shape about the box centre (the canonical '
                       'origin), so the asset keeps its frame')
    before, after = (np.asarray(record.get(k) or [1, 1, 1], float) for k in ('extents_before', 'extents_after'))
    if before.shape == after.shape == (3,) and np.all(before > 0) and abs(np.prod(after / before) - 1) > 1e-3:
        out.append(f'{rid}: the shape edit changes the size (extents product x{np.prod(after / before):.4f}): normalise the '
                   'aspect to a product of 1; P7 fits the one size')
    return out


def solution_problems(rid, e):
    """A calibration that publishes a reviewed landmark solution (asset_fit landmarks: landmark-solution/v1) as it is:
    the solution unchanged since the review (solution_sha256) and its own files as it wrote them, made under this
    calibration request, and the review's verdict on it (viewed images, the holdout residuals it read)."""
    out = file_schema(rid, e.get('solution'), 'landmark-solution/v1', 'landmark solution')
    if out:
        return out
    if e.get('solution_sha256') != sha256(e['solution']):
        out.append(f'{rid}: solution_sha256 is not the solution\'s current sha256 (it changed since the review, or is missing)')
    record = json.loads(Path(e['solution']).read_text())
    for key in ('mesh', 'motion'):
        path, bound = Path(str(record.get(key) or '')), record.get(f'{key}_sha256')
        if not path.is_file() or not bound or sha256(path) != bound:
            out.append(f'{rid}: the solution\'s {key} is missing or changed since it was written: {record.get(key)}')
    inputs = record.get('inputs') or {}
    for key in ('request', 'mesh', 'motion', 'support', 'scene'):     # what it was solved from, as it was then
        row = inputs.get(key)
        if not row or not Path(str(row.get('path') or '')).is_file() or sha256(row['path']) != row.get('sha256'):
            out.append(f'{rid}: the solution\'s input {key} is missing or changed since it was solved ({(row or {}).get("path")})')
    support = inputs.get('support') or {}
    if not support or Path(str(support.get('path'))).resolve() != Path(e['request']).resolve() or \
            support.get('sha256') != sha256(e['request']):
        out.append(f'{rid}: the solution was not made under this calibration request as it is now (inputs.support)')
    if record.get('basis_kind') == 'unsupported_grasp':
        from ..asset_fit.held_scale import checked_basis
        try:
            checked_basis(record)
        except (KeyError, OSError, ValueError) as error:
            out.append(f'{rid}: {error}')
    if not record.get('supported'):
        out.append(f'{rid}: publish a supported variant (pose_supported or shape_supported): its rests stand on their '
                   'supports and its size is measured; a free variant keeps the motion\'s scale')
    return out


def file_schema(rid, path, schema, name):
    path = Path(str(path or ''))
    if not path.is_file():
        return [f'{rid}: {name} missing: {path}']
    try:
        found = json.loads(path.read_text()).get('schema')
    except (json.JSONDecodeError, AttributeError):
        found = None
    return [] if found == schema else [f'{rid}: {path} is not an {schema}']


def looked(row):
    """A decision that names a look ("look": its folder, or a list: docs/LOOK.md) rests on the images the look bound as
    well as those it lists: they join its viewed, the look's bound review stays in the record. Returns what is wrong
    with the look, as problems."""
    names = row.get('look') if isinstance(row, dict) else None
    names = [names] if isinstance(names, str) else names
    if not names or not all(isinstance(x, str) for x in names):
        return []
    from ..look.packet import review_of
    try:
        reviews = [review_of(x) for x in names]
    except (OSError, ValueError) as error:
        return [f'{row.get("id", "?")}: {error}']
    have = {str(Path(v.get('path', '')).resolve()) for v in row.get('viewed') or []}
    row['viewed'] = list(row.get('viewed') or []) + [dict(i) for r in reviews for i in r['images'] if i['path'] not in have]
    row['look'] = [r['review'] for r in reviews]
    return []


def load(folder):
    """(records, problems) of an attempt's decisions/*.json; the sha256 of every viewed image is filled in, and the
    images of a look a decision names join its viewed (looked)."""
    records, found = [], []
    for path in sorted(Path(folder).glob('*.json')):
        try:
            record = json.loads(path.read_text())
        except json.JSONDecodeError as error:
            found.append(f'{path.name}: not JSON ({error})')
            continue
        for row in record if isinstance(record, list) else [record]:
            found += looked(row)
            found += problems(row)
            for v in row.get('viewed') or []:
                if Path(v.get('path', '')).is_file():
                    v.setdefault('sha256', sha256(v['path']))
            records.append(row)
    ids = [r.get('id') for r in records]
    found += [f'duplicate decision id {i}' for i in sorted({i for i in ids if ids.count(i) > 1})]
    return records, found


def missing(records, points, videos):
    """Decision points without a record: per-video points need one for every video."""
    out = []
    for p in points:
        mine = [r for r in records if r.get('point') == p.name]
        if not mine:
            out.append(f'no {p.kind} decision for {p.name}')
        elif p.per_video:
            covered = {r.get('scope') for r in mine}
            out += [f'no {p.name} decision for {v}' for v in videos if v not in covered]
    return out
