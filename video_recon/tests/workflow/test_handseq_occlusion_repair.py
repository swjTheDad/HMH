import numpy as np
import pytest
import torch

from obj_retarget.humanfit.handseq.occlusion import visible_in_front
from obj_retarget.humanfit.handseq.occlusion_repair import inputs, new_geometry_failures, taper
from obj_retarget.video_task.contract import bound
from obj_retarget.workflow.io import write


def test_foreground_uses_depth_and_requires_hand_coverage():
    hand = torch.tensor([0., 1., 3., 1., 2.])
    obj = torch.tensor([0., 0., 2., 2., 2.])
    assert visible_in_front(hand, obj).tolist() == [False, True, False, True, False]


def test_taper_protects_both_sides_of_reviewed_interval():
    gain = taper(np.arange(11), [4, 6], [2, 8])
    np.testing.assert_allclose(gain, [0, 0, 0, .5, 1, 1, 1, .5, 0, 0, 0])


def test_trial_binds_the_finding_to_the_reviewed_comparison(tmp_path):
    source = tmp_path / 'source'
    source.write_text('source')
    comparison = tmp_path / 'comparison.json'
    track = tmp_path / 'track.npz'
    write(comparison, dict(plans=[dict(id='original', hands={'left': dict(track=str(track))})]))
    review = tmp_path / 'review.json'
    finding = dict(candidate='original', hand='left', conclusion='visible_conflict')
    write(review, dict(schema='handseq-frame-review/v1', actually_viewed=True, source=bound(source),
                       comparison=bound(comparison), findings=[finding]))
    evidence = tmp_path / 'evidence.json'
    write(evidence, dict(schema='source-background-evidence/v1', source=bound(source),
                         review=bound(review), finding_index=0))
    assert inputs(evidence)[2:] == (finding, track)
    write(comparison, {})
    with pytest.raises(ValueError, match='comparison changed'):
        inputs(evidence)


def test_a_failed_contact_does_not_hide_new_penetration():
    gap = dict(frame=4, check='gap_mm', contact=dict(id='c0'), status='fail')
    skin = dict(frame=4, check='skin_mm', part='palm', status='fail')
    def assessment(*rows):
        return dict(checks=dict(geometry=dict(conflicts=rows)))
    assert new_geometry_failures(assessment(gap), assessment(gap, skin)) == [skin]
