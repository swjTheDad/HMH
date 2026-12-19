"""Temporal contradictions must survive fast carry and constant grip errors."""
import copy

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from obj_retarget.humanfit.handseq.hold_consistency import assess


def example(kind='hold', fps=30):
    t=np.arange(4*fps+1)/fps;n=len(t)
    joints=np.zeros((21,3));joints[:,0]=np.linspace(-.04,.04,21)
    joints[:,1]=.02*np.sin(np.arange(21));joints[:,2]=.01*np.cos(np.arange(21))
    pose=np.tile(np.c_[np.eye(3),[0.,0.,2.]],(n,1,1))
    if kind=='fast':pose[:,:,:3]=Rotation.from_euler('y',t*900,degrees=True).as_matrix()
    elif kind!='return':pose[:,:,:3]=Rotation.from_euler('y',20*np.sin(np.pi*t/t[-1]),degrees=True).as_matrix()
    K=np.array([[1200.,0.,640.],[0.,1200.,480.],[0.,0.,1.]])
    candidate=np.broadcast_to(joints,(n,21,3)).copy();actual=candidate.copy()
    if kind=='slide':actual[:,:,0]+=.06*t[:,None]/t[-1]
    if kind in ('return','coupled_return'):actual[:,:,0]+=.08*np.sin(np.pi*t[:,None]/t[-1])**4
    if kind=='fingers':
        tips=[4,8,12,16,20]
        actual[:,tips,1]+=.08*np.sin(np.pi*t[:,None]/t[-1])
    cam=np.einsum('tij,tkj->tki',pose[:,:,:3],actual)+pose[:,None,:,3]
    uv=cam@K.T;uv=uv[:,:,:2]/uv[:,:,2:]
    uv+=np.random.default_rng(271).normal(0,.3,uv.shape)
    readings=[[dict(source='reader',uv=x,uv_sigma_px=.5)] for x in uv]
    return t,readings,candidate,pose,K,[dict(id='grip',span_index=[0,n],mode='hold')]


@pytest.mark.parametrize('kind',['hold','fast','fingers'])
def test_real_motion_and_finger_adjustment_do_not_break_a_hold(kind):
    args=example(kind);report,_=assess(*args)
    assert report['events'][0]['state']=='feasible'


def test_orientation_flip_is_not_misused_as_a_joint_image_contradiction():
    args=list(example())
    for i,frame in enumerate(args[1]):
        frame[0]['R_cam']=Rotation.from_euler('x',160 if .7<args[0][i]<1 else 0,degrees=True).as_matrix()
    report,_=assess(*args)
    assert report['events'][0]['state']=='feasible'


@pytest.mark.parametrize('kind,reason',[('slide','persistent_directional_drift'),('return','coherent_departure_and_return')])
def test_coherent_motion_of_palm_has_localized_conditional_conflict(kind,reason):
    report,arrays=assess(*example(kind));event=report['events'][0]
    assert event['state']=='incompatible'
    source=event['sources'][0]
    assert source['reasons']==[reason] and source['confidence']>0
    assert len(source['hypotheses'])==2
    assert source['interval']['span_index']==[0,121]
    assert arrays['event_0_source_0_static_residual_z'].shape==(121,5,2)


def test_constant_wrong_candidate_does_not_imply_real_sliding():
    args=list(example('fast'));args[2]+=[.04,-.03,.02]
    report,_=assess(*args);event=report['events'][0]
    assert event['state']=='ambiguous'
    assert event['sources'][0]['reasons']==['candidate_misaligned_but_a_static_palm_explains_images']


def test_correlated_object_and_hand_motion_can_exceed_simple_temporal_models():
    # The nuisance fit partially absorbs this motion, leaving several lobes.
    # The current detector must expose its missed alternative, not claim hold.
    report,_=assess(*example('coupled_return'))
    event=report['events'][0]
    assert event['state']=='ambiguous'
    assert event['sources'][0]['reasons']==['residual_without_decisive_temporal_structure']


def test_two_sources_with_incompatible_readings_remain_ambiguous():
    moving=example('slide');fixed=example('hold')
    for a,b in zip(moving[1],fixed[1]):
        other=copy.deepcopy(b[0]);other['source']='peer';a.append(other)
    report,_=assess(*moving);event=report['events'][0]
    assert {s['state'] for s in event['sources']}=={'feasible','incompatible'}
    assert event['state']=='ambiguous'


def test_missing_evidence_and_unobserved_middle_are_not_fabricated():
    args=list(example('slide'))
    for i in range(15,106):args[1][i]=[]
    report,_=assess(*args);source=report['events'][0]['sources'][0]
    assert len(source['support_intervals'])==2
    assert source['support_intervals'][0]['span_index']==[0,15]
    # A contradiction can be bracketed by two ends, but not localized in the gap.
    if source['state']=='incompatible':assert 'unobserved gaps' in source['interval']['localization']
    for i in range(106,121):args[1][i]=[]
    report,_=assess(*args)
    assert report['events'][0]['state']=='ambiguous'


def test_same_adopted_images_cannot_identify_reading_bias_versus_motion():
    args=example('slide');original=copy.deepcopy(args[1]);report,_=assess(*args)
    hypotheses=report['events'][0]['sources'][0]['hypotheses']
    assert 'adopted_image_readings_or_object_calibration_incorrect' in hypotheses
    for a,b in zip(original,args[1]):np.testing.assert_array_equal(a[0]['uv'],b[0]['uv'])
    assert report['confidence_kind']=='uncalibrated_diagnostic_score'


def test_time_units_and_coordinate_changes_preserve_the_diagnostic():
    args=list(example('slide'));before,_=assess(*args)
    Q=Rotation.from_euler('xyz',[31,-47,18],degrees=True).as_matrix();offset=np.array([.2,-.1,.3])
    R=args[3][:,:,:3].copy()
    args[2]=args[2]@Q.T+offset
    args[3][:,:,:3]=R@Q.T
    args[3][:,:,3]-=np.einsum('tij,j->ti',args[3][:,:,:3],offset)
    after,_=assess(*args)
    assert before['events'][0]['state']==after['events'][0]['state']=='incompatible'
    high,_=assess(*example('slide',fps=60))
    assert high['events'][0]['state']=='incompatible'


def test_bad_alignment_is_rejected_and_no_readings_means_ambiguous():
    args=list(example());args[0][1]=args[0][0]
    with pytest.raises(ValueError,match='Increasing'):assess(*args)
    args=list(example());args[1]=[[] for _ in args[1]]
    report,_=assess(*args)
    assert report['events'][0]['state']=='ambiguous'
