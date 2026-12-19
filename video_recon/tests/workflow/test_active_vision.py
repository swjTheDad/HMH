"""Source observation scheduling; synthetic data, no GPU or image generator."""
import copy
import json

import cv2
import numpy as np
import pytest

from obj_retarget.active_vision import session as av


def row(side, frame, phase='a', **kw):
    return dict(side=side,frame=frame,phase=phase,state='hold',visibility='clear',
                confidence='high',notes='Synthetic known state',**kw)


def event(side='left', a=0, b=17):
    return dict(id=side+'_event',side=side,interval=[a,b],single_transition=True,meaning='Synthetic contact change')


@pytest.fixture
def root(tmp_path):
    video=tmp_path/'source.avi';w=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'MJPG'),10.,(96,64))
    assert w.isOpened()
    for f in range(18):w.write(np.full((64,96,3),f*10,np.uint8))
    w.release();dest=tmp_path/'active'
    av.init(dict(video=str(video),overview_count=4),dest)
    return dest


def answer(root, board_path, rows, **kw):
    return dict(board=av.bound(board_path),actually_viewed=True,reviewer='synthetic-test',rows=rows,**kw)


def overview(root):
    b=root/'boards/overview_00/board.json';frames=av.read(b)['frames']
    rows=[row(s,f,('a' if f<8 else 'b') if s=='left' else 'steady') for s in av.SIDES for f in frames]
    a=answer(root,b,rows,summary=dict(left='changes once',right='steady at sampled frames'),events=[event()],
             anchors=[dict(side='right',frame=0,reason='Synthetic clear representative')])
    av.record(root,a);return a


def test_independent_bisection_and_local_verification():
    e=event();rows={('left',f):row('left',f,'a' if f<8 else 'b') for f in (0,6,11,17)}
    r=av.locate(e,rows,18);assert r['status']=='bisect' and r['frames']==[8]
    rows['left',8]=row('left',8,'b');assert av.locate(e,rows,18)['frames']==[7]
    rows['left',7]=row('left',7,'a');assert av.locate(e,rows,18)['status']=='verify_neighbors'
    rows['left',9]=row('left',9,'b');r=av.locate(e,rows,18)
    assert r['status']=='localized' and r['first_after_frame']==8 and r['interval']==[7,8]
    rows['right',0]=row('right',0,'x');rows['right',17]=row('right',17,'y')
    assert av.locate(event('right'),rows,18)['interval']==[0,17]


def test_unknown_is_not_a_binary_vote_and_third_states_require_rescan():
    rows={('left',f):row('left',f,'a' if f==0 else 'b') for f in (0,17)}
    rows['left',8]=dict(row('left',8),state='unknown',visibility='occluded')
    r=av.locate(event(),rows,18)
    assert r['status']=='uncertain_interval' and r['interval']==[0,17] and r['frames']==[7,9]
    rows['left',8]=row('left',8,'transient')
    assert av.locate(event(),rows,18)['status']=='rescan_nonmonotone'
    rows['left',8]=row('left',8,'b');rows['left',9]=row('left',9,'a')
    assert av.locate(event(),rows,18)['status']=='rescan_nonmonotone'
    assert av.locate(dict(event(),single_transition=False),rows,18)['status']=='rescan_multiple_or_gradual'


def test_overview_and_evidence_are_required_and_immutable(root):
    assert av.next_step(root)['status']=='overview_required'
    a=overview(root);r=av.record(root,a);assert av.record(root,a)==r
    assert av.next_step(root)['events'][0]['status']=='bisect'
    with pytest.raises(FileExistsError):av.board(root,dict(id='overview_00',frames=[0]))
    bad=copy.deepcopy(a);bad['actually_viewed']=False
    with pytest.raises(ValueError,match='Actual viewing'):av.record(root,bad)
    bad=copy.deepcopy(a);bad['rows'][0]['frame']=100
    with pytest.raises(ValueError,match='out-of-board'):av.record(root,bad)
    b=av.read(a['board']['path']);p=b['images'][0]['path']
    with open(p,'ab') as f:f.write(b'changed')
    with pytest.raises(ValueError,match='Evidence file changed'):av.next_step(root)


def test_source_crops_and_request_do_not_fabricate_generated_images(root):
    with pytest.raises(ValueError,match='overview'):av.enhancement(root,dict(id='early',side='right',frame=0,bbox_xyxy=[0,0,96,64]))
    overview(root)
    r=av.enhancement(root,dict(id='right_v001',side='right',frame=0,bbox_xyxy=[12,8,76,56]))
    j=av.read(r['request']);args=j['imagegen_arguments']
    assert j['profile']=='temporal_source_v1'
    assert args['referenced_image_paths']==[j['edit_canvas']['path'],j['context']['image']['path'],j['source']['path']]
    assert j['source_to_crop']==[[1,0,-12],[0,1,-8],[0,0,1]]
    assert cv2.imread(j['crop']['path']).shape[:2]==(48,64)
    template=av.read(r['review_template'])
    assert template['actually_viewed'] is False
    assert template['checks']=={k:'uncertain' for k in (*av.REFERENCE_CHECKS,'same_framing','landmark_alignment')}
    with pytest.raises(ValueError,match='anchor'):av.enhancement(root,dict(id='unselected',side='left',frame=0,bbox_xyxy=[0,0,96,64]))
    with pytest.raises(ValueError,match='Crop outside'):av.crop_box([0,0,97,64],[96,64])
    with pytest.raises(ValueError,match='outside source'):av.source_frames(root,[18])


def test_required_reference_comparison_binds_actual_output_and_leaves_review_empty(root):
    overview(root)
    r=av.enhancement(root,dict(id='bound_job',side='right',frame=0,bbox_xyxy=[12,8,76,56],review_comparison_required=True))
    job=av.read(r['request'])
    # Synthetic stand-in for a tool output, solely testing provenance gates.
    image=root/'synthetic_output.png';cv2.imwrite(str(image),cv2.imread(job['edit_canvas']['path']))
    result=av.reference_image(root,dict(id='attachment',job=av.bound(r['request']),image=av.bound(image)))
    answer=av.read(result['review_template'])
    assert not answer['actually_viewed'] and not answer['viewed_images']
    answer.update(actually_viewed=True,reviewer='synthetic-test',notes='Synthetic fixture',decision='pass',
        checks={k:'pass' for k in answer['checks']},bbox_xyxy=[20,20,80,80],confidence=.5)
    with pytest.raises(ValueError,match='inspect'):av.reference_review(root,answer)
    answer['viewed_images']=[result['image']]
    av.reference_review(root,answer)
    assert ('right',0) in av.selected_references(root)
    other=root/'different_output.png';cv2.imwrite(str(other),np.ones((100,100,3),np.uint8))
    answer['image']=av.bound(other)
    with pytest.raises(ValueError,match='another image'):av.reference_review(root,answer)


def test_hands_queue_reuses_generation_and_returns_rejection_for_rework(root):
    from obj_retarget.video_task.hands import reference_queue
    overview(root)
    r=av.enhancement(root,dict(id='queued_job',side='right',frame=0,bbox_xyxy=[12,8,76,56],review_comparison_required=True))
    queue=reference_queue(root)
    assert queue['pending'][0]['job']==r['request']
    job=av.read(r['request']);image=root/'output.png';cv2.imwrite(str(image),cv2.imread(job['edit_canvas']['path']))
    result=av.reference_image(root,dict(id='queued_image',job=av.bound(r['request']),image=av.bound(image)))
    assert reference_queue(root)['pending'][0]['next']=='inspect_reference_comparison'
    answer=av.read(result['review_template']);answer.update(actually_viewed=True,reviewer='synthetic-test',
        decision='reject',notes='Wrong visible pose in synthetic fixture',viewed_images=[result['image']])
    av.reference_review(root,answer)
    item=reference_queue(root)['pending'][0]
    assert item['next']=='reference-enhance' and item['previous_decision']=='reject'


@pytest.mark.parametrize('options',[{},dict(profile='temporal_source_v1')])
def test_temporal_reference_profile_and_bound_context(root,tmp_path,options):
    from obj_retarget.active_vision.temporal_reference import context_frames
    assert context_frames(17,18)==[11,14,17]
    assert context_frames(1,3)==[0,1,2]
    overview(root)
    r=av.enhancement(root,dict(id='temporal_v1',side='right',frame=0,bbox_xyxy=[12,8,76,56],**options))
    j=av.read(r['request']);args=j['imagegen_arguments']
    assert args['referenced_image_paths']==[j['edit_canvas']['path'],j['context']['image']['path'],j['source']['path']]
    original=cv2.imread(j['crop']['path']);canvas=cv2.imread(j['edit_canvas']['path'])
    assert original.shape[:2]==(48,64) and canvas.shape[:2]==(768,1024)
    assert np.array_equal(canvas,cv2.resize(original,(1024,768),interpolation=cv2.INTER_CUBIC))
    canvas_corners=np.array([[12,8,1],[76,56,1]])@np.array(j['edit_canvas']['source_to_canvas']).T
    assert np.allclose(canvas_corners[:,:2],[[0,0],[1024,768]])
    assert j['context']['frames']==[0,3,6]
    assert cv2.imread(j['context']['image']['path']).shape[:2]==(960,1440)
    # The highlighted box must map the source edit crop, not the whole context
    # tile. Broad phase notes must not leak into this frame's edit instruction.
    tile=next(t for t in j['context']['tiles'] if t['frame']==0)
    corners=np.array([[12,8,1],[76,56,1]])@np.array(tile['source_to_board']).T
    assert np.allclose(np.array(tile['edit_crop_board_xyxy']).reshape(2,2),corners[:,:2],atol=.5)
    assert all('edit_crop_board_xyxy' not in t for t in j['context']['tiles'] if t['frame']!=0)
    assert j['composition']['source_crop_xyxy']==[12,8,76,56]
    assert j['composition']['context_use']=='interpretation_only' and j['composition']['context_images']==[2,3]
    assert 'Synthetic known state' not in args['prompt']
    assert 'ONLY edit canvas' in args['prompt'] and 'Current-frame state: hold' in args['prompt']
    image=tmp_path/'result.png';cv2.imwrite(str(image),np.zeros((128,128,3),np.uint8))
    a=dict(job=av.bound(r['request']),image=av.bound(image),actually_viewed=True,reviewer='synthetic-test',notes='Test only',decision='uncertain')
    av.validate_reference(root,a)
    # A usable-looking hand cannot pass without source-crop correspondence.
    passed=dict(a,decision='pass',checks={k:'pass' for k in ('same_pose','side_identity','finger_anatomy','object_and_occlusion')},
                bbox_xyxy=[0,0,128,128],confidence=.8)
    with pytest.raises(ValueError,match='all visual checks'):av.validate_reference(root,passed)
    passed['checks'].update(same_framing='pass',landmark_alignment='pass')
    av.validate_reference(root,passed)
    passed['checks']['landmark_alignment']='fail'
    with pytest.raises(ValueError,match='all visual checks'):av.validate_reference(root,passed)
    Path=__import__('pathlib').Path
    canvas_path=Path(j['edit_canvas']['path']);saved=canvas_path.read_bytes()
    canvas_path.write_bytes(b'changed')
    with pytest.raises(ValueError,match='changed'):av.validate_reference(root,a)
    canvas_path.write_bytes(saved)
    Path(j['context']['sources'][1]['path']).write_bytes(b'changed')
    with pytest.raises(ValueError,match='changed'):av.validate_reference(root,a)


@pytest.mark.parametrize('options',[{},dict(profile='source_crop_v1')])
def test_reference_review_and_anyhand_export(root,tmp_path,options):
    overview(root)
    job=av.enhancement(root,dict(id='right_v001',side='right',frame=0,bbox_xyxy=[0,0,96,64],**options))
    packet=av.read(job['request'])
    if options:
        assert packet['imagegen_arguments']['referenced_image_paths']==[packet['source']['path'],packet['crop']['path']]
    checks=av.read(job['review_template'])['checks']
    image=tmp_path/'synthetic_reference.png';cv2.imwrite(str(image),np.zeros((128,128,3),np.uint8))
    a=dict(job=av.bound(job['request']),image=av.bound(image),actually_viewed=True,reviewer='synthetic-test',
           decision='pass',checks={k:'pass' for k in checks},
           bbox_xyxy=[10,10,110,110],confidence=.8,notes='Synthetic protocol check only')
    bad=copy.deepcopy(a);bad['checks']['finger_anatomy']='fail'
    with pytest.raises(ValueError,match='all visual checks'):av.reference_review(root,bad)
    av.reference_review(root,a)
    r=av.export(root,tmp_path/'export_v001');items=av.read(r['generated_hands'])['items']
    assert len(items)==1 and items[0]['side']=='right' and items[0]['frame']==0
    assert items[0]['generated_detail_is_estimate'] is True
    assert av.read(r['semantics'])['complete_timeline_claim'] is False
    av.reference_review(root,dict(a,decision='reject',notes='Later anatomy rejection'))
    assert av.export(root,tmp_path/'export_v002')['items']==0


def test_a_later_reading_withdraws_an_anchor_and_its_reference(root,tmp_path):
    overview(root)
    job=av.enhancement(root,dict(id='right_v001',side='right',frame=0,bbox_xyxy=[0,0,96,64]))
    image=tmp_path/'synthetic_reference.png';cv2.imwrite(str(image),np.zeros((128,128,3),np.uint8))
    av.reference_review(root,dict(job=av.bound(job['request']),image=av.bound(image),actually_viewed=True,
        reviewer='synthetic-test',decision='pass',checks={k:'pass' for k in av.read(job['review_template'])['checks']},
        bbox_xyxy=[10,10,110,110],confidence=.8,notes='Synthetic protocol check only'))
    b=root/'boards/overview_00/board.json';frames=av.read(b)['frames']
    withdrawn=dict(side='right',frame=0,reason='Enlarged: the other forearm hides the hand',withdrawn=True)
    av.record(root,answer(root,b,[row('left',f,'a' if f<8 else 'b') for f in frames],anchors=[withdrawn]))
    assert av.knowledge(root)['anchors']==[]                    # no new session needed
    with pytest.raises(ValueError,match='anchor'):
        av.enhancement(root,dict(id='right_v002',side='right',frame=0,bbox_xyxy=[0,0,96,64]))
    assert av.export(root,tmp_path/'export_v001')['items']==0   # its reference goes with it


def test_frame_decode_and_summary_both_hands(root):
    paths=av.source_frames(root,[3,4]);assert abs(float(cv2.imread(str(paths[3])).mean())-30)<3
    b=av.board(root,dict(id='left_detail',side='left',frames=[3,4],bbox_xyxy=[0,0,32,32]))
    a=answer(root,b['board'],[row('right',3)])
    with pytest.raises(ValueError,match='Wrong side'):av.record(root,a)
    a=answer(root,b['board'],[row('left',3)])
    av.record(root,a);assert av.next_step(root)['status']=='overview_required'


def test_uncertain_boundary_stops_and_hidden_midpoint_requests_new_evidence():
    rows={('left',f):row('left',f,'a' if f<8 else 'b') for f in (6,7,8,9)}
    rows['left',9]['confidence']='low'
    assert av.locate(event(a=6,b=8),rows,18)['status']=='uncertain_boundary'
    rows={('left',f):row('left',f,'a' if f==0 else 'b') for f in (0,17)}
    for f in (7,8,9):rows['left',f]=dict(row('left',f),state='unknown')
    r=av.locate(event(),rows,18)
    assert r['status']=='uncertain_interval' and r['frames']==[4,13]


def test_export_revalidates_visual_checks_and_rejects_stale_observations(root,tmp_path):
    a=overview(root)
    job=av.enhancement(root,dict(id='right_v001',side='right',frame=0,bbox_xyxy=[0,0,96,64]))
    ref=dict(job=av.bound(job['request']),image=av.bound(root/'source/f000000.png'),
             actually_viewed=True,reviewer='synthetic-test',decision='pass',
             checks={k:'pass' for k in av.read(job['review_template'])['checks']},
             bbox_xyxy=[0,0,96,64],confidence=.5,notes='Synthetic test')
    p=av.reference_review(root,ref)['review']
    bad=copy.deepcopy(ref);bad['checks']['same_pose']='fail';av.write(p,bad)
    with pytest.raises(ValueError,match='all visual checks'):av.export(root,tmp_path/'tampered')
    av.write(p,ref)
    a['notes']='New source reading supersedes the reference basis';av.record(root,a)
    assert av.export(root,tmp_path/'stale')['items']==0


def test_finger_spread_finds_the_reading_nearest_the_others():
    import numpy as np
    from scipy.spatial.transform import Rotation
    from obj_retarget.video_task.hands import finger_spread
    rng = np.random.default_rng(0)
    base = Rotation.from_rotvec(rng.normal(0, .4, (15, 3)))
    near = [(Rotation.from_rotvec(rng.normal(0, .02, (15, 3))) * base).as_matrix() for _ in range(2)]
    far = (Rotation.from_rotvec(np.tile([0., 0., 1.2], (15, 1))) * base).as_matrix()   # one candidate bends every joint ~70 deg
    angle, medoid, spread = finger_spread([near[0], far, near[1]])
    assert medoid in (0, 2) and angle[0, 2] < 5 < 60 < angle[0, 1] and np.allclose(angle, angle.T)
    assert 60 < spread                                     # two of three pairs disagree
