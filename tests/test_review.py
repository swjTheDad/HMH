import pytest

from human2robot.understanding.review import signature, validate_review


def test_task_review_binds_geometry_and_rewards(tray_task):
    validate_review(tray_task)
    changed = tray_task.model_copy(deep=True)
    changed.object.mass_kg += 1
    assert signature(changed) != signature(tray_task)
    with pytest.raises(ValueError):
        validate_review(changed)
    changed = tray_task.model_copy(deep=True)
    changed.training.iterations = 2
    assert signature(changed) == signature(tray_task)
