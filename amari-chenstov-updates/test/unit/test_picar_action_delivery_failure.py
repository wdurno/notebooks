import pytest

from numerical_experiment.picar_action_delivery.failure import failure_summary


def test_partial_failure_requires_a_real_stop_guard_not_merely_fewer_than_24_episodes():
    with pytest.raises(ValueError, match="has not established"):
        failure_summary([{"runtime_rows": [{"fallback": None, "full_service_seconds": .3}]}])
    result = failure_summary([{"runtime_rows": [
        {"fallback": "startup"}, {"fallback": "inference_pending"},
        {"fallback": "inference_expired", "full_service_seconds": 1.1},
        {"fallback": "inference_pending"}]}])
    assert result["passed"] is False
    assert result["early_failure"] and not result["panel_complete"]
    assert result["episodes"] == 1 and result["planned_episodes"] == 24
    assert result["maximum_fallback_streak"] == 3
    assert result["new_training_observations"] == 0
