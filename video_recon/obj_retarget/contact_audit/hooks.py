"""Workflow entry/exit hooks; independent observations remain agent-supplied."""
from pathlib import Path

import numpy as np

from ..video_task.contract import bound, verify
from ..workflow.io import read, write


def required(session):
    path = Path(session) / 'session.json'
    return path.is_file() and read(path).get('contact_source_audit_required', False)


def entry(session, body, output):
    """Prepare the blind task at the handseq entrance, before writing hand lines."""
    from .native import screen
    from .source import prepare
    h = read(Path(session) / 'input.json')
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    readings = Path(body).parent / 'dense' / 'prediction' / 'anyhand_result.json'
    signals = out / 'screen.npz'
    screen(h['observations']['path'], readings, h['frames']['size'], signals)
    # Fixed source-only crop includes all read hands and the observed object extent.
    boxes = [r['bbox_xyxy'] for r in read(readings)['items'] if r.get('basis') == 'source_frame']
    with np.load(h['observations']['path'], allow_pickle=False) as z:
        masks = z['masks'] > 0
    size = np.asarray(h['frames']['size'])
    factor = size / np.asarray(masks.shape[:0:-1])
    for mask in masks:
        y, x = np.nonzero(mask)
        if len(x):
            boxes.append(np.r_[np.array([x.min(), y.min()]) * factor, np.array([x.max() + 1, y.max() + 1]) * factor].tolist())
    b = np.asarray(boxes)
    box = np.r_[np.maximum(0, b[:, :2].min(0) - 24), np.minimum(size, b[:, 2:].max(0) + 24)].astype(int).tolist()
    # Which thing the annotator is asked about: the asset's name and the object's own mask at one frame.
    info = Path(h['asset']['mesh']).with_name('asset.json') if (h.get('asset') or {}).get('mesh') else None
    name = (read(info).get('object') if info and info.is_file() else None) or 'the outlined object'
    config = dict(video=h['video']['path'], signals=str(signals), bbox_xyxy=box)
    if masks.any():
        config['target'] = dict(name=str(name), observations=h['observations']['path'])
    write(out / 'config.json', config)
    return prepare(config, out / 'source')


def before_solve(bench, lines_path, output, annotation=None, region_map=None, adjudication=None, *, report_only=False,
                 claims=None, inputs=()):
    """A new session cannot solve a plan without its independent source check."""
    from .native import plan_claims, region_masks
    from .compare import compare
    session = bench.sources['session']
    if not annotation:
        if required(session):
            raise ValueError('Independent source annotation required: give --source-annotation from the fresh source-only task')
        return dict(status='unassessed_legacy_session')
    h = read(Path(session) / 'input.json')
    out = Path(output)
    snap = dict(schema='contact-delivery-snapshot/v1', source_sha256=h['video']['sha256'], frame_count=len(bench.K),
                inputs=[bound(p) for p in (lines_path, Path(session) / 'input.json', *inputs)],
                layers=dict(handseq=plan_claims(read(lines_path), len(bench.K)) if claims is None else claims),
                region_masks=region_masks(bench.regions) if region_map or not report_only else {})
    write(out / 'source_snapshot.json', snap)
    report = compare(annotation, out / 'source_snapshot.json', out / 'source_comparison', region_map)
    if report['findings'] and not report_only:
        if adjudication:
            receipt = read(adjudication)
            verify(receipt['comparison'])
            old = read(receipt['comparison']['path'])
            verify(old['snapshot'])
            if (receipt.get('schema') != 'contact-source-adjudication/v1' or receipt.get('status') != 'reviewed_with_limits' or
                    old.get('annotation') != bound(annotation) or old.get('region_map') != report.get('region_map') or
                    read(old['snapshot']['path']) != snap):
                raise ValueError('Source adjudication does not cover this exact hand plan')
            from .compare import adjudicate
            import tempfile
            with tempfile.TemporaryDirectory() as tmp:
                adjudicate(adjudication, Path(tmp) / 'checked.json')
        else:
            raise ValueError('Independent source contradicts hand lines; edit interval/region/facing/split, or adjudicate the saved source_comparison')
    return dict(comparison=str(out / 'source_comparison' / 'comparison.json'), status=report['status'],
                coverage=report['coverage'], findings=report['findings'])


def unassessed(review):
    """The delivery says its independent contact audit assessed nothing (review.contact_source_unassessed)."""
    return bool(review.get('contact_source_unassessed')) and not review.get('contact_source_audit')


def delivery_check(session, fit, review):
    """Bind the independent pre-delivery check to the exact final motion and plan. Either a receipt
    (review.contact_source_audit), or, when the comparison of the final run measured no contact sample at all (its
    status not_assessed: no receipt exists), that comparison itself as review.contact_source_unassessed {comparison:
    {path, sha256}, why}: the delivery then says so in its limitations and asks for a person's review (finalize)."""
    ref = review.get('contact_source_audit')
    if not ref and review.get('contact_source_unassessed'):
        given = review['contact_source_unassessed']
        verify(given['comparison'])
        report = read(given['comparison']['path'])
        if report.get('status') != 'not_assessed':
            raise ValueError('Only a comparison that assessed nothing is delivered as unassessed; adjudicate this one')
        if not str(given.get('why') or '').strip() or not review.get('limitations'):
            raise ValueError('An unassessed contact audit says why no source sample could be measured, and the delivery '
                             'limitations say that the contacts were not checked independently')
        ref = None
    elif not ref:
        if required(session):
            raise ValueError('Pre-delivery independent contact audit required; run contact_audit snapshot/compare/boards/adjudicate')
        return []
    else:
        verify(ref)
        receipt = read(ref['path'])
        if receipt.get('schema') != 'contact-source-adjudication/v1' or receipt.get('status') != 'reviewed_with_limits':
            raise ValueError('Resolve independent source contact contradictions before delivery')
        verify(receipt['comparison'])
        report = read(receipt['comparison']['path'])
    for key in ('annotation', 'snapshot', 'region_map'):
        if report.get(key):
            verify(report[key])
    snapshot = read(report['snapshot']['path'])
    fit_summary = read(Path(fit['run']) / 'summary.json') if (Path(fit['run']) / 'summary.json').is_file() else {}
    expected_layers = {'semantics', 'handseq', 'smplx'} if (fit_summary.get('options') or {}).get('hand_tracks') else {'semantics', 'smplx'}
    if (Path(snapshot['run']).resolve() != Path(fit['run']).resolve()
            or not (expected_layers <= set(snapshot['layers']) <= {'semantics', 'handseq', 'smplx'})):
        raise ValueError('Independent audit must compare semantics, (handseq when used,) and the current final SMPL-X run')
    inputs = snapshot['inputs']
    for item in inputs:
        verify(item)
    if bound(fit['motion']) not in inputs:
        raise ValueError('Independent audit does not bind the final delivered motion')
    current = read(Path(session) / 'session.json').get('stages', {}).get('semantics')
    if current and bound(current['record']) not in inputs:
        raise ValueError('Independent audit does not bind the current semantic timeline')
    if snapshot['source_sha256'] != read(Path(session) / 'input.json')['video']['sha256']:
        raise ValueError('Independent audit belongs to another source video')
    if ref is None:
        return [review['contact_source_unassessed']['comparison']['path'], *[r['path'] for r in inputs]]
    # Revalidate the receipt, including opened contradiction boards, instead of trusting its status string.
    from .compare import adjudicate
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        adjudicate(ref['path'], Path(tmp) / 'checked.json')
    if report['unassessed'] and not review.get('limitations'):
        raise ValueError('Carry unassessed independent contact evidence into delivery limitations')
    return [ref['path'], receipt['comparison']['path'], *[r['path'] for r in inputs]]
