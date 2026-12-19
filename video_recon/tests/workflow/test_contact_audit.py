"""Independent observations find semantic errors that geometric feasibility cannot."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest

from obj_retarget.contact_audit.compare import compare, region_mask, adjudicate
from obj_retarget.contact_audit.source import select_windows, validate_annotation, DIGITS
from obj_retarget.video_task.contract import bound
from obj_retarget.workflow.io import write, read


def test_source_packet_schema_names_native_fields_and_missing_fields_together(tmp_path):
    from obj_retarget.contact_audit.source import annotation_schema, SIDES, STATES
    event=annotation_schema()['properties']['events']['items']
    assert event['properties']['side']['enum']==list(SIDES)
    assert set(event['properties']['state']['enum'])==STATES
    assert event['properties']['fingers']['required']==list(DIGITS)
    review=annotation_schema()['properties']['review']['properties']
    assert review['images']['items']['required']==['path','sha256']
    _,annotation,_=source(tmp_path)
    annotation['events'][0]['hand']=annotation['events'][0].pop('side')
    annotation['events'][0].pop('fingers')
    with pytest.raises(ValueError,match='fingers, side'):
        validate_annotation(annotation)


def test_source_review_reports_incomplete_image_reference(tmp_path):
    _,annotation,_=source(tmp_path)
    ref=annotation['review']['images'][0]
    for entry in (ref['path'], {'path':ref['path']}, {'path':[],'sha256':ref['sha256']}):
        annotation['review']['images']=[entry]
        with pytest.raises(ValueError,match=r'review.images.*path and sha256'):
            validate_annotation(annotation)


def source(tmp_path):
    image = tmp_path / 'source.jpg'
    image.write_bytes(b'synthetic pixels: provenance contract fixture')
    manifest = tmp_path / 'manifest.json'
    write(manifest, dict(source_sha256='synthetic-source', frame_count=12,
                         images=[dict(**bound(image), frames=list(range(12)))]))
    annotation = dict(schema='contact-source-annotation/v1', packet=bound(manifest),
        annotator=dict(instance='fresh-synthetic-instance', fresh_context=True, saw_delivery=False),
        review=dict(actually_viewed=True, reviewer='synthetic', notes='Synthetic contract fixture, no visual claim', images=[bound(image)]),
        regions={'upper': 'an observed upper surface'}, events=[])
    for side in ('left', 'right'):
        for a, b, state in ((0, 2, 'free'), (3, 7, 'hold'), (8, 11, 'free')):
            state = state if side == 'left' else 'free'
            annotation['events'].append(dict(id=f'{side}_{a}', side=side, span=[a, b], state=state, target='object',
                 type=state, visibility='clear', body_parts=['index.pad'] if state == 'hold' else [],
                 region='upper' if state == 'hold' else 'unknown', fingers={d: 'unknown' for d in DIGITS},
                 source_frames=list(range(a, b + 1)), unknowns=[], notes='Synthetic source states'))
    path = tmp_path / 'annotation.json'
    write(path, annotation)
    return path, annotation, image


def snapshot(annotation):
    claims = [dict(side=e['side'], span=e['span'], state=e['state'],
                   motion='hold' if e['state'] == 'hold' else 'unknown', regions=['F1'],
                   body_parts=e['body_parts'], parts_exhaustive=True) for e in annotation['events']]
    return dict(schema='contact-delivery-snapshot/v1', source_sha256='synthetic-source', frame_count=12,
                inputs=[], layers={'handseq': claims}, region_masks={'F1': [0, 1], 'F2': [2, 3]})


def correspondence(tmp_path, annotation, image):
    return dict(annotation=bound(annotation), regions={'upper': ['F1']},
                review=dict(actually_viewed=True, reviewer='synthetic', notes='Synthetic source-to-mesh mapping', images=[bound(image)]))


@pytest.mark.parametrize('error', ['wrong_hand', 'wrong_region', 'early_contact', 'late_release'])
def test_semantic_mutations_detected_separately_from_geometry(tmp_path, error):
    path, a, image = source(tmp_path)
    d = snapshot(a)
    rows = d['layers']['handseq']
    if error == 'wrong_hand':
        for c in rows:
            c['side'] = 'right' if c['side'] == 'left' else 'left'
    elif error == 'wrong_region':
        rows[1]['regions'] = ['F2']
    elif error == 'early_contact':
        rows[0]['span'][1] = 0; rows[1]['span'][0] = 1
    else:
        rows[1]['span'][1] = 9; rows[2]['span'][0] = 10
    report = compare(path, d, tmp_path / 'result', correspondence(tmp_path, path, image))
    fields = {f['field'] for f in report['findings']}
    assert ('region' if error == 'wrong_region' else 'contact') in fields
    assert report['visual_acceptance'] is False


def test_frozen_fingers_need_visible_independent_change(tmp_path):
    path, a, _ = source(tmp_path)
    a['events'][0]['fingers']['index'] = 'open'
    a['events'][1]['fingers']['index'] = 'curled'
    write(path, a)
    d = snapshot(a)
    for c in d['layers']['handseq']:
        c.update(fingers={'index': 'open'}, finger_flex_deg={'index': 12.})
    report = compare(path, d, tmp_path / 'result')
    assert any(f['field'] == 'finger_static:index' for f in report['findings'])
    assert any(f['field'] == 'finger:index' for f in report['findings'])
    static = [f for f in report['findings'] if f['field'] == 'finger_static:index' and f['side'] == 'left']
    assert len(static) == 1 and static[0]['interval'] == [0, 7]


def test_sliding_regrip_hidden_continuation_and_gradual_boundary(tmp_path):
    path, a, _ = source(tmp_path)
    a['events'][1].update(state='slide', type='slide', start_range=[3, 4], end_range=[6, 7])
    a['events'][4].update(state='unknown', visibility='occluded')
    write(path, a)
    d = snapshot(a)
    d['layers']['handseq'][1]['motion'] = 'surface'
    # A split/shift within the observed gradual boundary is not a discrete mismatch.
    d['layers']['handseq'][0]['span'][1] = 3
    d['layers']['handseq'][1]['span'][0] = 4
    d['layers']['handseq'][4]['state'] = 'hold'
    report = compare(path, d, tmp_path / 'result')
    assert not report['findings']
    assert report['status'] == 'no_measured_contradiction'
    assert report['unassessed']
    assert report['coverage']['handseq']['contact_samples'] < 24


def test_wrong_lock_on_real_slide_is_not_silently_allowed(tmp_path):
    path, a, _ = source(tmp_path)
    a['events'][1].update(state='slide', type='slide'); write(path, a)
    d = snapshot(a)
    d['layers']['handseq'][1]['motion'] = 'hold'
    report = compare(path, d, tmp_path / 'result')
    assert any(f['field'] == 'motion' for f in report['findings'])


def test_visible_facing_and_occlusion_order_are_source_contradictions(tmp_path):
    path, a, _ = source(tmp_path)
    a['events'][1].update(facing='back', occlusion_order='object_in_front')
    write(path, a)
    d = snapshot(a)
    d['layers']['handseq'][1].update(facing='palm', occlusion_order='hand_in_front')
    report = compare(path, d, tmp_path / 'result')
    assert {x['field'] for x in report['findings']} == {'facing', 'occlusion_order'}
    assert all(x['source_frames'] == [3, 4, 5, 6, 7] for x in report['findings'])


def test_contact_boundary_uncertainty_does_not_hide_visible_fingers(tmp_path):
    path, a, _ = source(tmp_path)
    a['events'][1].update(start_range=[3, 7], fingers={d: 'open' for d in DIGITS}); write(path, a)
    d = snapshot(a)
    d['layers']['handseq'][1].update(fingers={d: 'curled' for d in DIGITS})
    report = compare(path, d, tmp_path / 'result')
    assert any(f['field'] == 'finger:index' for f in report['findings'])
    assert not any(f['field'] == 'contact' for f in report['findings'])


def test_occluded_is_not_free_and_unopened_evidence_is_rejected(tmp_path):
    path, a, _ = source(tmp_path)
    a['events'][0]['visibility'] = 'occluded'; write(path, a)
    with pytest.raises(ValueError, match='Occlusion'): validate_annotation(path)
    a['events'][0].update(state='unknown', visibility='partial', source_frames=[99]); write(path, a)
    with pytest.raises(ValueError, match='actually viewed'): validate_annotation(path)


def test_source_provenance_and_exact_delivery_binding(tmp_path):
    path, a, _ = source(tmp_path)
    d = snapshot(a); d['source_sha256'] = 'different-source'
    with pytest.raises(ValueError, match='mismatch'): compare(path, d, tmp_path / 'result')
    native = tmp_path / 'native.json'; write(native, snapshot(a)); d = read(native)
    input_file = tmp_path / 'motion.npz'; input_file.write_bytes(b'original'); d['inputs'] = [bound(input_file)]
    input_file.write_bytes(b'changed')
    with pytest.raises(ValueError, match='Frozen artifact'): compare(path, d, tmp_path / 'result')


def test_uniform_covers_silent_regions_and_all_signal_families_select():
    n = 80
    signals = dict(frame_ids=np.arange(n), relative_motion=np.zeros((n, 2)),
                   finger_open=np.zeros((n, 2, 5)), visibility=np.ones((n, 2)))
    signals['relative_motion'][15:] = 2
    signals['finger_open'][38:] = 60
    signals['visibility'][61:] = np.nan
    windows = select_windows(n, 25, signals, uniform=4, per_signal=1)
    assert {r for w in windows for r in w['reasons']} == {'uniform', 'relative_motion', 'finger_open', 'visibility'}
    assert windows[0]['span'][0] == 0 and windows[-1]['span'][1] == n - 1


def test_region_grammar_and_unknown_are_not_fake_disagreements():
    masks = {'B1': [0], 'B2': [1], 'F1': [0, 2], 'F2': [1, 3], 'pin(10,120,240,18)': [2, 3]}
    assert region_mask('F1&B1-B2,F2&B2', masks) == {0, 1}
    assert region_mask('pin(10,120,240,18)|F1&B1', masks) == {0, 2, 3}
    assert region_mask('*', masks) is None
    assert region_mask('F99', masks) is None


def test_contact_of_another_digit_cannot_hide_wrong_surface(tmp_path):
    path, a, image = source(tmp_path)
    a['events'][1]['body_parts'] = ['index.tip']; write(path, a)
    d = snapshot(a)
    d['layers']['handseq'][1].update(surface_samples=[0, 2],
         part_surface_samples={'thumb.pad.2': [0], 'index.pad.2': [2]})
    report = compare(path, d, tmp_path / 'result', correspondence(tmp_path, path, image))
    assert any(f['field'] == 'region' and f['examples'][0]['body_part'] == 'index.tip' for f in report['findings'])


def test_adjudication_cannot_accept_known_delivery_error_or_stale_input(tmp_path):
    from obj_retarget.contact_audit.hooks import delivery_check
    path, a, image = source(tmp_path)
    d = snapshot(a)
    run = tmp_path / 'run'; run.mkdir()
    motion = run / 'motion.npz'; motion.write_bytes(b'synthetic motion')
    d.update(run=str(run), inputs=[bound(motion)])
    d['layers'].update(semantics=copy.deepcopy(d['layers']['handseq']), smplx=copy.deepcopy(d['layers']['handseq']))
    snap = tmp_path / 'snapshot.json'; write(snap, d)
    report = compare(path, snap, tmp_path / 'result')
    request = read(tmp_path / 'result/adjudication.template.json')
    request['review'].update(actually_viewed=True, reviewer='synthetic', notes='Synthetic evidence contract', images=[bound(image)])
    request['limitations'] = ['Source digit and region evidence is unassessed']
    req = tmp_path / 'request.json'; write(req, request)
    receipt = tmp_path / 'receipt.json'; adjudicate(req, receipt)
    review = dict(contact_source_audit=bound(receipt), limitations=request['limitations'])
    # The current stage record is checked as well as immutable numerical input hashes.
    write(tmp_path / 'session.json', dict(stages={}))
    motion.write_bytes(b'mutated later')
    with pytest.raises(ValueError, match='Frozen artifact'):
        delivery_check(tmp_path, dict(run=str(run), motion=str(motion)), review)


def test_new_workflow_requires_source_receipt(tmp_path):
    from obj_retarget.contact_audit.hooks import delivery_check
    write(tmp_path / 'session.json', dict(contact_source_audit_required=True))
    with pytest.raises(ValueError, match='independent contact audit required'):
        delivery_check(tmp_path, {}, {})


def test_positive_plan_constraints_do_not_assert_other_skin_is_separated(tmp_path):
    from obj_retarget.contact_audit.native import plan_claims
    path, a, _ = source(tmp_path)
    a['events'][1]['body_parts'] = ['palm']; write(path, a)
    d = snapshot(a)
    d['layers']['handseq'] = plan_claims([dict(hand='left', span=[3, 7], contact='index.pad @ F1', motion='hold')], 12)
    assert not compare(path, d, tmp_path / 'plan_result')['findings']
    assert any(r['field'] == 'body_parts' for r in read(tmp_path / 'plan_result/comparison.json')['unassessed'])
    for c in d['layers']['handseq']:
        if c.get('contact'):
            c.update(parts_exhaustive=True, absent_body_parts=['palm'])
    assert any(f['field'] == 'body_parts' for f in compare(path, d, tmp_path / 'measured_result')['findings'])


def test_source_mask_occlusion_changes_screening_even_with_confident_reader(tmp_path):
    from obj_retarget.contact_audit.native import screen
    people = np.zeros((6, 40, 60), bool); people[:, 10:30, 10:30] = True
    masks = np.zeros_like(people); masks[3:, 10:30, 10:30] = True
    obs = tmp_path / 'observations.npz'; np.savez(obs, people=people, masks=masks, frame_ids=np.arange(6))
    pred = tmp_path / 'reading.npz'; np.savez(pred, joints_input_camera=np.zeros((21, 3)))
    readings = tmp_path / 'readings.json'
    write(readings, dict(items=[dict(frame=f, side='left', basis='source_frame', bbox_xyxy=[20,20,60,60],
                                    confidence=.99, prediction=str(pred)) for f in range(6)]))
    out = tmp_path / 'signals.npz'; screen(obs, readings, [120, 80], out)
    with np.load(out) as z:
        assert z['visibility'][0, 0] > .9 and z['visibility'][3, 0] == 0
        assert np.isnan(z['visibility'][:, 1]).all()


def test_final_skin_is_measured_on_free_frames_and_invalid_is_unknown(monkeypatch):
    """An unlabelled physical touch must be found even with no planned contacts."""
    from types import SimpleNamespace
    import trimesh
    from obj_retarget.contact_audit.native import final_claims
    from obj_retarget.humanfit import handtrack
    from obj_retarget.humanfit.hands import openpose_of_body
    cube = trimesh.creation.box()
    class Patch:
        area_cm2 = 1.
        def sample(self, v): return v
    class Patches:
        def __getitem__(self, name):
            if name != 'palm': raise ValueError('no such patch in synthetic hand')
            return Patch()
    monkeypatch.setattr(handtrack, 'patches', lambda hand: Patches())
    vertices = np.zeros((3, 64, 3))
    vertices[:, :32, 0] = np.array([.501, 2., .501])[:, None]
    vertices[:, 32:, 0] = 3.
    joints = np.zeros((3, 127, 3))
    for side in ('left', 'right'):
        ids = openpose_of_body(side)
        for d in range(5):
            joints[:, ids[1 + 4 * d:5 + 4 * d], 0] = np.arange(1, 5) * .02
    clip = SimpleNamespace(n=3, object_vertices=cube.vertices, object_faces=cube.faces,
           object_pose=np.repeat(np.eye(4)[None], 3, axis=0), surface_at=lambda f, geo: geo,
           hands={'left': ['free'] * 3, 'right': ['free'] * 3})
    hands = {'left': SimpleNamespace(vertices=np.arange(32)), 'right': SimpleNamespace(vertices=np.arange(32, 64))}
    scene = SimpleNamespace(clip=clip, body=SimpleNamespace(hands=hands))
    motion = dict(vertices_camera=vertices, joints_camera=joints, global_scale=1., human_valid=np.array([True, True, False]))
    rows, settings = final_claims(scene, motion, SimpleNamespace(points=np.asarray(cube.vertices)))
    assert [r['contact'] for r in rows[:3]] == [True, False, None]
    assert settings['semantic_gating'] is False


def held(span, **claim):
    """A delivery snapshot: the left hand free, the right as given over `span`, free outside it."""
    a, b = span
    rows = [dict(side='left', span=[0, 11], state='free', contact=False)]
    rows += [dict(side='right', span=[lo, hi], state='free', contact=False) for lo, hi in ((0, a - 1), (b + 1, 11)) if lo <= hi]
    rows.append(dict(side='right', span=[a, b], **claim))
    return dict(schema='contact-delivery-snapshot/v1', source_sha256='synthetic-source', frame_count=12, inputs=[],
                layers={'handseq': rows}, region_masks={'F1': [0, 1]})


def seen(tmp_path, events):
    path, a, image = source(tmp_path)
    a['regions'] = {'clothing': "the person's own clothing, not the target object", 'upper': 'an upper surface'}
    a['events'] = [dict(id=f'e{i}', side='right', span=[lo, hi], state=state, target=target, type=state, visibility='clear',
                        body_parts=['palm'] if state != 'free' else [], region=region, fingers={d: 'unknown' for d in DIGITS},
                        source_frames=list(range(lo, hi + 1)), unknowns=[], notes='Synthetic source states')
                   for i, (lo, hi, state, target, region) in enumerate(events)]
    write(path, a)
    return path, image


GRIP = dict(state='contact', contact=True, motion='hold', regions=['F1'], body_parts=['palm'])


def test_a_hand_on_something_else_is_no_contact_with_the_object(tmp_path):
    """What is touched decides: a hand resting on the person's own clothing agrees with a delivery that has it off the
    object, contradicts one that has it holding the object, and is never counted as an observed object contact."""
    path, _ = seen(tmp_path, [(0, 11, 'contact', 'self', 'clothing')])
    free = compare(path, held((0, 11), state='free', contact=False), tmp_path / 'free')
    assert free['status'] == 'no_measured_contradiction' and free['coverage']['handseq']['contact_samples'] == 12
    grip = compare(path, held((0, 11), **GRIP), tmp_path / 'grip')
    assert grip['status'] == 'contradictions'
    example = grip['findings'][0]['examples'][0]
    assert (example['field'], example['source'], example['delivered'], example['source_target']) == ('contact', False, True, 'self')
    assert not any(r['field'] == 'region' for r in read(tmp_path / 'grip/comparison.json')['unassessed'])
    path, _ = seen(tmp_path / 'u', [(0, 11, 'contact', 'unknown', 'unknown')]) if (tmp_path / 'u').mkdir() is None else None
    unknown = compare(path, held((0, 11), **GRIP), tmp_path / 'unknown')
    assert unknown['status'] == 'not_assessed' and unknown['coverage']['handseq']['contact_samples'] == 0


def test_an_event_says_what_it_touches(tmp_path):
    path, a, _ = source(tmp_path)
    a['events'][0].pop('target'); write(path, a)
    with pytest.raises(ValueError, match='target'): validate_annotation(path)
    a['events'][0]['target'] = 'trousers'; write(path, a)
    with pytest.raises(ValueError, match='target is one of'): validate_annotation(path)


def test_an_annotation_that_measured_nothing_gets_no_receipt(tmp_path):
    path, a, image = source(tmp_path)
    a['events'] = []; write(path, a)
    snap = tmp_path / 'snapshot.json'; write(snap, held((0, 11), **GRIP))
    report = compare(path, snap, tmp_path / 'result')
    assert report['status'] == 'not_assessed' and report['coverage']['handseq']['fraction'] == 0
    assert [(r['kind'], r['interval']) for r in report['unassessed']] == [('contact_interval', [0, 11])]
    request = read(tmp_path / 'result/adjudication.template.json')
    request['review'].update(actually_viewed=True, reviewer='synthetic', notes='Synthetic contract', images=[bound(image)])
    request['limitations'] = ['nothing was sampled']
    write(tmp_path / 'request.json', request)
    with pytest.raises(ValueError, match='Not assessed'):
        adjudicate(tmp_path / 'request.json', tmp_path / 'receipt.json')
    assert not (tmp_path / 'receipt.json').exists()


def test_coverage_is_read_from_what_the_delivery_claims(tmp_path):
    """A delivered contact interval and each of its starts and stops need a source sample: what has none is listed as
    unassessed, whatever the annotation chose to cite."""
    path, image = seen(tmp_path, [(0, 1, 'free', 'object', 'unknown')])          # the source saw only the first frames
    far = dict(held((4, 9), **GRIP), settings=dict(boundary_seconds=1 / 30))     # a start or stop: within one frame
    report = compare(path, far, tmp_path / 'far')
    assert report['status'] == 'no_measured_contradiction' and not report['findings'] and report['boundary_window_frames'] == 1
    kinds = sorted((r['kind'], r['frame']) for r in report['unassessed'] if r['field'] == 'coverage')
    assert kinds == [('contact_interval', 4), ('start', 4), ('stop', 9)]
    assert report['coverage']['handseq']['delivered'] == dict(contact_intervals=1, boundaries=2, intervals_without_sample=1,
                                                             boundaries_without_sample=2)
    request = read(tmp_path / 'far/adjudication.template.json')
    request['review'].update(actually_viewed=True, reviewer='synthetic', notes='Synthetic contract', images=[bound(image)])
    write(tmp_path / 'request.json', request)
    with pytest.raises(ValueError, match='unassessed'):                           # the gap is carried as a limitation
        adjudicate(tmp_path / 'request.json', tmp_path / 'receipt.json')
    (tmp_path / 'near').mkdir()
    path, _ = seen(tmp_path / 'near', [(0, 4, 'free', 'object', 'unknown'), (5, 11, 'hold', 'object', 'upper')])
    covered = compare(path, held((5, 11), **GRIP), tmp_path / 'covered')          # sampled through the start, to the end
    assert not [r for r in covered['unassessed'] if r['field'] == 'coverage'] and covered['status'] == 'no_measured_contradiction'
    assert covered['coverage']['handseq']['delivered']['boundaries'] == 1          # the clip ends in contact: no stop


def test_the_packet_names_and_outlines_the_target_object_and_nothing_else(tmp_path):
    import cv2
    from obj_retarget.contact_audit.source import prepare, TASK
    video = tmp_path / 'clip.avi'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'MJPG'), 10, (96, 64))
    for _ in range(12):
        writer.write(np.full((64, 96, 3), 90, np.uint8))
    writer.release()
    masks = np.zeros((12, 32, 48), np.uint8); masks[:, 8:20, 10:30] = 1; masks[7, 6:24, 8:36] = 1
    observations = tmp_path / 'observations.npz'; np.savez(observations, masks=masks, frame_ids=np.arange(12))
    out = prepare(dict(video=str(video), target=dict(name='a box', observations=str(observations))), tmp_path / 'out')
    manifest = read(Path(out['packet']) / 'manifest.json')
    assert manifest['target']['name'] == 'a box' and manifest['target']['outline']['frame'] == 7     # its largest mask
    outline = [r for r in manifest['images'] if r.get('role') == 'target']
    assert len(outline) == 1 and outline[0]['frames'] == [] and Path(outline[0]['path']).is_file()
    assert 'target' in TASK and 'observations' not in json.dumps(manifest)       # no path to the masks, no readings
    schema = read(Path(out['packet']) / 'annotation.schema.json')
    assert 'target' in schema['properties']['events']['items']['required']
    # the outline must be opened like the context: every event says whether that object is touched
    a = read(Path(out['packet']) / 'annotation.template.json')
    a['annotator']['instance'] = 'fresh'
    a['review'].update(actually_viewed=True, reviewer='synthetic', notes='context only',
                       images=[dict(path=r['path'], sha256=r['sha256']) for r in manifest['images'] if r.get('role') != 'target'])
    with pytest.raises(ValueError, match='target object outline'):
        validate_annotation(a)


def test_a_delivery_whose_contacts_could_not_be_assessed_says_so_and_asks_for_review(tmp_path):
    from obj_retarget.contact_audit.hooks import delivery_check, unassessed
    path, a, image = source(tmp_path)
    a['events'] = []; write(path, a)
    d = held((0, 11), **GRIP)
    run = tmp_path / 'run'; run.mkdir()
    motion = run / 'motion.npz'; motion.write_bytes(b'synthetic motion')
    d.update(run=str(run), inputs=[bound(motion)])
    d['layers'].update(semantics=copy.deepcopy(d['layers']['handseq']), smplx=copy.deepcopy(d['layers']['handseq']))
    snap = tmp_path / 'snapshot.json'; write(snap, d)
    assert compare(path, snap, tmp_path / 'result')['status'] == 'not_assessed'
    write(tmp_path / 'session.json', dict(stages={}, contact_source_audit_required=True))
    write(tmp_path / 'input.json', dict(video=dict(sha256='synthetic-source')))
    fit = dict(run=str(run), motion=str(motion))
    given = dict(comparison=bound(tmp_path / 'result/comparison.json'), why='both hands are behind the object throughout')
    with pytest.raises(ValueError, match='limitations'):
        delivery_check(tmp_path, fit, dict(contact_source_unassessed=given))
    review = dict(contact_source_unassessed=given, limitations=['hand contacts were not checked independently'])
    assert str(tmp_path / 'result/comparison.json') in delivery_check(tmp_path, fit, review) and unassessed(review)
    with pytest.raises(ValueError, match='audit required'):
        delivery_check(tmp_path, fit, dict(limitations=['x']))


def test_final_claims_facing_occlusion_and_blind_geometric_involution_control(tmp_path, monkeypatch):
    """Verify final_claims measures both `facing` and ray-cast `occlusion_order` on SMPL-X meshes, and that
    purely geometric involutions (object-plane reflection + 180-deg wrist flip) reverse both verdicts against
    a blind source annotation without any manual label leakage."""
    from types import SimpleNamespace
    import trimesh
    from obj_retarget.contact_audit.native import final_claims
    from obj_retarget.humanfit import handtrack
    from obj_retarget.humanfit.hands import openpose_of_body

    box = trimesh.creation.box(extents=[0.4, 0.4, 0.2])  # z in [-0.1, +0.1] in object frame
    pose = np.eye(4)
    pose[2, 3] = 1.5  # object centered at z = 1.5m in camera space (front wall z=1.4, back wall z=1.6)

    class Patch:
        area_cm2 = 1.0
        def sample(self, v): return v

    class Patches:
        def __getitem__(self, name):
            if name != 'palm':
                raise ValueError('synthetic palm-only fixture')
            return Patch()

    monkeypatch.setattr(handtrack, 'patches', lambda hand: Patches())

    # Build a 2-frame clip where right hand starts on the wrong back wall (z=1.601, palm facing camera -> 'palm', 'object_in_front')
    grid_xy = np.stack(np.meshgrid(np.linspace(-0.04, 0.04, 6), np.linspace(-0.04, 0.04, 6)), -1).reshape(-1, 2)[:32]
    v_wrong = np.zeros((2, 64, 3))
    v_wrong[:, :32] = [0.6, 0.0, 1.5]  # left hand clear of object
    v_wrong[:, 32:, :2] = grid_xy
    v_wrong[:, 32:, 2] = 1.601         # right hand behind object back wall (z=1.601 > front wall 1.4)

    joints = np.zeros((2, 127, 3))
    for side in ('left', 'right'):
        ids = openpose_of_body(side)
        for d in range(5):
            joints[:, ids[1 + 4 * d:5 + 4 * d], 0] = np.arange(1, 5) * 0.02

    # rotvec: wrist rotation turning rest palm [0, -1, 0] to face camera [0, 0, -1] (+90 deg about +x: [0,-1,0] -> [0,0,-1])
    rotvec_wrong = np.zeros((2, 53, 3))
    rotvec_wrong[:, 21] = [np.pi / 2, 0.0, 0.0]

    clip = SimpleNamespace(
        n=2, object_vertices=box.vertices, object_faces=box.faces,
        object_pose=np.repeat(pose[None], 2, axis=0), surface_at=lambda f, geo: geo,
        hands={'left': ['free'] * 2, 'right': ['hold'] * 2},
    )
    hands = {
        'left': SimpleNamespace(vertices=np.arange(32), palm_normal=np.array([0., -1., 0.])),
        'right': SimpleNamespace(vertices=np.arange(32, 64), palm_normal=np.array([0., -1., 0.])),
    }
    scene = SimpleNamespace(clip=clip, body=SimpleNamespace(hands=hands))
    regions = SimpleNamespace(points=np.asarray(box.vertices))

    claims_wrong, _ = final_claims(scene, dict(vertices_camera=v_wrong, joints_camera=joints, rotvec=rotvec_wrong,
                                               global_scale=1.0, human_valid=np.ones(2, bool)), regions)
    r_wrong = [c for c in claims_wrong if c['side'] == 'right']
    assert all(c.get('facing') == 'palm' and c.get('occlusion_order') == 'object_in_front' for c in r_wrong)

    # Geometric involution control: reflect hand across object z-midplane (1.5) to front wall (z=1.399) and flip wrist 180 deg
    v_inv = v_wrong.copy()
    v_inv[:, 32:, 2] = 2.0 * pose[2, 3] - v_wrong[:, 32:, 2]  # 1.399 (flush on front wall z=1.4!)
    rotvec_inv = rotvec_wrong.copy()
    rotvec_inv[:, 21] = [-np.pi / 2, 0.0, 0.0]                # rest palm [0,-1,0] -> [0,0,+1] (dorsal/back faces camera!)

    claims_inv, _ = final_claims(scene, dict(vertices_camera=v_inv, joints_camera=joints, rotvec=rotvec_inv,
                                             global_scale=1.0, human_valid=np.ones(2, bool)), regions)
    r_inv = [c for c in claims_inv if c['side'] == 'right']
    assert all(c.get('facing') == 'back' and c.get('occlusion_order') == 'hand_in_front' for c in r_inv)

    # Compare both against a blind source annotation observing `back` + `hand_in_front` on frames 0..1
    image = tmp_path / 'src.jpg'
    image.write_bytes(b'blind-source')
    manifest = tmp_path / 'manifest.json'
    write(manifest, dict(source_sha256='inv-source', frame_count=2, images=[dict(**bound(image), frames=[0, 1])]))
    ann_path = tmp_path / 'ann.json'
    write(ann_path, dict(
        schema='contact-source-annotation/v1', packet=bound(manifest),
        annotator=dict(instance='blind-annotator', fresh_context=True, saw_delivery=False),
        review=dict(actually_viewed=True, reviewer='blind', notes='source shows dorsal hand in front', images=[bound(image)]),
        regions={'front': 'camera-facing wall'},
        events=[dict(id='e_r', side='right', span=[0, 1], state='hold', target='object', type='hold',
                     visibility='clear', facing='back', occlusion_order='hand_in_front',
                     body_parts=['palm'], region='front', fingers={d: 'unknown' for d in DIGITS},
                     source_frames=[0, 1], unknowns=[], notes='dorsal hand visible in front of box')],
    ))
    rep_wrong = compare(ann_path, dict(schema='contact-delivery-snapshot/v1', source_sha256='inv-source',
                                       frame_count=2, inputs=[], layers={'smplx': claims_wrong}, region_masks={}),
                        tmp_path / 'cmp_wrong')
    rep_inv = compare(ann_path, dict(schema='contact-delivery-snapshot/v1', source_sha256='inv-source',
                                     frame_count=2, inputs=[], layers={'smplx': claims_inv}, region_masks={}),
                      tmp_path / 'cmp_inv')
    assert rep_wrong['coverage']['smplx']['measured_facing'] == 2
    assert rep_wrong['coverage']['smplx']['measured_occlusion_order'] == 2
    assert {f['field'] for f in rep_wrong['findings']} == {'facing', 'occlusion_order'}
    assert rep_inv['findings'] == [] and rep_inv['status'] == 'no_measured_contradiction'
