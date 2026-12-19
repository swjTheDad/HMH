import numpy as np

from human2robot.retarget.gait.reference import GaitReference

from .contact_evidence import grounded_evidence


def evidence(flight_height):
    n = 15
    human = np.zeros((n, 16, 3))
    human[:, 0, 2] = 1.0
    human[:, [14, 15], 2] = 0.03
    human[5:10, 14:16, 2] += flight_height
    contacts = np.tile([True, False], (n, 1))
    contacts[5:10] = False
    confidence = np.tile([0.95, 0.01], (n, 1))
    confidence[5:10] = [1e-6, 1e-8]  # Both feet appear very fast.
    return GaitReference(
        contacts,
        confidence,
        [],
        np.full((n, 2), -1),
        np.zeros((n, 2, 3)),
        np.zeros((n, 2)),
        human,
        {"source_floor_z_m": 0.03},
    )


def test_fast_near_ground_feet_do_not_prove_flight():
    gait = evidence(0.005)
    human = gait.human.copy()
    result = grounded_evidence(gait, 24)
    assert result.contacts[:, 0].all()
    assert not result.contacts[:, 1].any()
    assert result.report["contact_frames_changed"] == 5
    assert result.segments == [{"side": 0, "start": 0, "end": 15}]
    np.testing.assert_array_equal(result.segment_ids >= 0, result.contacts)
    np.testing.assert_array_equal(result.human, human)


def test_observed_flight_is_retained_for_explicit_model_handling():
    gait = evidence(0.10)
    contacts = gait.contacts.copy()
    assert grounded_evidence(gait, 24) is gait
    np.testing.assert_array_equal(gait.contacts, contacts)
