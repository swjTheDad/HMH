"""Frame-level visual findings alongside a completed candidate comparison."""
from pathlib import Path

from ...video_task.contract import bound
from ...workflow.io import read, write

CONCLUSIONS = dict(visible_conflict='可见冲突', visible_compatible='可见相容', undetermined='无法判断')
DESCRIPTION = ('For each finding, name the candidate, inclusive source frame span, hand and visible part, object part, '
               'and how their relative motion looks in the source and the candidate. Cite the source frames inspected. '
               'Use visible_conflict only for a discrepancy supported by the source at those frames. '
               'Use undetermined for occluded details or when a view cannot resolve the relation.')
TEXT_FIELDS = ('visible_part', 'object_part', 'source_motion', 'candidate_motion')


def input_paths(comparison, source, object_motion, review=None):
    """The reviewed media and current object are implicit inputs of the video operation."""
    report = read(comparison)
    reading = read(review) if isinstance(review, str) else review
    files = [] if reading is None else [item['path'] for item in reading.get('images', ())]
    return [source, object_motion, *report.get('boards', ()), *files]


def findings(value, candidates, frame_count):
    if not isinstance(value, list):
        raise ValueError('findings must be a list of frame-level observations')
    rows = []
    for item in value:
        if not isinstance(item, dict):
            raise ValueError('Each finding must be an object')
        candidate, hand = item.get('candidate'), item.get('hand')
        if not isinstance(candidate, str) or hand not in candidates.get(candidate, ()):
            raise ValueError('A finding must name a candidate and hand from the comparison')
        span, observed = item.get('span'), item.get('source_frames')
        if (not isinstance(span, list) or len(span) != 2 or not all(type(f) is int for f in span)
                or not 0 <= span[0] <= span[1] < frame_count):
            raise ValueError('A finding needs a valid inclusive source frame span')
        if (not isinstance(observed, list) or not observed or any(type(f) is not int for f in observed)
                or observed != sorted(set(observed)) or any(not span[0] <= f <= span[1] for f in observed)):
            raise ValueError('Cite distinct source frames inside the finding span in increasing order')
        conclusion = item.get('conclusion')
        if not isinstance(conclusion, str) or conclusion not in CONCLUSIONS:
            raise ValueError('Use a frame review conclusion from the request')
        text = {key: item.get(key) for key in TEXT_FIELDS}
        if any(not isinstance(v, str) or not v.strip() for v in text.values()):
            raise ValueError('A finding needs the visible part, object part, source motion and candidate motion')
        rows.append(dict(candidate=candidate, hand=hand, span=span, source_frames=observed,
                         conclusion=conclusion, label=CONCLUSIONS[conclusion], **text))
    return rows


def review_comparison(comparison, source, object_motion, frame_count, output, review=None):
    from ...video_task.session import visual

    obj = bound(object_motion)
    report = read(comparison)
    if report['object']['sha256'] != obj['sha256']:
        raise ValueError('The candidate comparison uses another object trajectory')
    candidates = {p['id']: sorted(p['hands']) for p in report['plans'] if p.get('hands')}
    evidence = dict(comparison=bound(comparison), source=bound(source), object=obj, mode='report_only')
    if review is None:
        path = Path(output) / 'frame_review_request.json'
        write(path, dict(schema='handseq-frame-review-request/v1', **evidence, frame_count=frame_count,
                         candidates=candidates, boards=[bound(p) for p in report.get('boards', ())],
                         conclusions=CONCLUSIONS, instruction=DESCRIPTION))
        return dict(frame_review_request=str(path), mode=evidence['mode'],
                    next='Read the source and the candidate review boards, then attach the viewed review to handseq_review.')

    value = read(review) if isinstance(review, str) else review
    if any(value.get(key) != evidence[key] for key in ('comparison', 'source')):
        raise ValueError('Bind the review to the requested source and candidate comparison')
    visual(value)
    rows = findings(value.get('findings'), candidates, frame_count)
    path = Path(output) / 'frame_review.json'
    write(path, dict(schema='handseq-frame-review/v1', **evidence, actually_viewed=True, reviewer=value['reviewer'],
                     notes=value['notes'], images=value['images'], findings=rows))
    return dict(frame_review=str(path), mode=evidence['mode'], findings=len(rows))
