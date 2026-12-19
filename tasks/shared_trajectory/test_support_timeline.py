import numpy as np

from human2robot.retarget.gait.reference import GaitReference

from .support_timeline import resample_support


def test_resampling_cannot_invent_flight_or_shift_contact_before_source_time():
    contacts = np.array([[1, 0], [1, 0], [0, 1], [0, 1]], bool)
    gait = GaitReference(
        contacts,
        contacts.astype(float),
        [],
        np.zeros((4, 2), int),
        np.zeros((4, 2, 3)),
        np.zeros((4, 2)),
        np.zeros((4, 16, 3)),
        {},
    )
    out = resample_support(gait, 24, 50, 7)
    assert out.contacts.any(1).all()
    assert out.contacts[:5, 0].all()  # first right support at >= 2/24 s
    assert out.contacts[5:, 1].all()
    assert np.all(out.positions[..., 2][out.contacts] == 0.035)
    for s in range(2):
        np.testing.assert_array_equal(out.segment_ids[:, s] >= 0, out.contacts[:, s])
