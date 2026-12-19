"""Discover report-only hand review work when resuming a video checkpoint."""
from pathlib import Path

from ..workflow.io import read, unchanged
from .contract import bound


def review_status(root, manifest):
    """Expose the latest complete comparison on the current inputs, including old receipts."""
    from .operations import OPDEPS

    stages = manifest['stages']
    needs = OPDEPS['handseq_solve']
    if any(stages.get(stage, {}).get('status') != 'complete' for stage in needs):
        return None
    root = Path(root)
    operations = root / 'operations'
    receipts = sorted(operations.glob('*/result.json'), key=lambda p: (p.stat().st_mtime_ns, p), reverse=True)
    dependencies = {stage: stages[stage]['id'] for stage in needs}
    for path in receipts:
        directory = path.parent
        try:
            if read(directory / 'request.json')['op'] != 'handseq_solve':
                continue
            result = read(path)
            if not result.get('candidate_comparison') or not result.get('boards'):
                continue
            if read(directory / 'inputs.json')['dependencies'] != dependencies:
                continue
            files = read(directory / 'completion.json')['files']
            comparison = Path(result['candidate_comparison']).resolve()
            names = {Path(item['path']).resolve() for item in files}
            views = {Path(view).resolve() for view in result['boards']}
            if not ({path.resolve(), comparison} | views) <= names or not unchanged(files):
                continue
            object_motion = read(stages['object']['record'])['result']['motion']
            if read(comparison)['object']['sha256'] != bound(object_motion)['sha256']:
                continue
            source = read(root / 'input.json')['video']['path']
        except (OSError, KeyError, ValueError):
            # Interrupted or stale operations are retained for diagnosis.
            continue
        prior = recorded(operations, bound(comparison), source)
        if prior:
            return dict(status='recorded', comparison=str(comparison), frame_review=str(prior))
        return dict(status='pending', mode='report_only', comparison=str(comparison), candidate_receipt=str(path.resolve()),
                    source=source, boards=result['boards'],
                    request=dict(op='handseq_review', options=dict(comparison=str(comparison))),
                    next='Review the source and camera overlays now, even if there is no feasible plan. '
                         'Run the review request with video_task run, then submit the frame-level findings as '
                         'described in docs/HANDSEQ.md. Use undetermined for details you cannot see.')
    return None


def recorded(operations, comparison, source):
    for path in operations.glob('*/frame_review.json'):
        try:
            review = read(path)
            if (review.get('mode') == 'report_only' and review.get('comparison') == comparison
                    and review.get('source') == bound(source)
                    and unchanged(read(path.parent / 'completion.json')['files'])):
                return path.resolve()
        except (OSError, KeyError, ValueError):
            continue
    return None
