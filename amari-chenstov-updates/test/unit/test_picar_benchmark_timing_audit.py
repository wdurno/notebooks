import pytest

from numerical_experiment.picar_benchmark import teacher, timing_audit
from src.robotics.protocol import Control


def test_hold_last_has_only_the_startup_fallback():
    pytest.importorskip("pybullet")
    capture_times = []
    action = Control(drive_mps=.12)

    def policy(observation, instruction):
        assert instruction == "far"
        if capture_times:
            assert observation.executed_controls == action
        capture_times.append(observation.physical_time_s)
        return action

    row = timing_audit.hold_last(teacher.layout(42, "stop"), "far", policy)
    assert len(capture_times) > 2
    assert capture_times == pytest.approx(list(range(len(capture_times))))
    assert row["fallback_physics_ticks"] == round(
        timing_audit.DELAY_S / teacher.config("stop").physics_dt_s)


def test_timing_summary_counts_gains_and_losses_on_the_same_starts():
    def row(gap, hold):
        return {"choice": "right", "nominal": {"success": True}, "neutral_gap": {"success": gap},
                "hold_last": {"success": hold, "reason": "complete" if hold else "deadline"}}

    right = timing_audit.summarize([row(True, False), row(False, True), row(False, True)])["right"]
    assert right["n"] == 3
    assert right["successes"] == {"nominal": 3, "neutral_gap": 1, "hold_last": 2}
    assert right["hold_minus_gap_pairs"] == {"gained": 2, "lost": 1}
    assert right["hold_failures"] == {"deadline": 1}
