import pytest

from numerical_experiment.picar_benchmark import phase3_sim, teacher
from src.robotics.protocol import Control


def test_post_issue_fit_runs_once_under_an_accepted_command_not_on_refresh():
    pytest.importorskip("pybullet")
    seen = []
    scene = teacher.layout(81, "stop")
    with teacher.environment("stop", scene) as env:
        captured = env.reset(seed=scene.seed)
        schedule = phase3_sim.AuditedSchedule(env)
        command = Control(drive_mps=.15)

        def fit():
            receipt = schedule.current_receipt
            assert receipt.accepted and receipt.observation_id == captured.observation_id
            assert receipt.executed_controls == command
            assert schedule.deadline > schedule.ticks
            seen.append(schedule.ticks)

        after = schedule.frame(captured, command, 3, after_issue=fit)
        assert after is not None
        assert seen == [3]
        assert schedule.renewals == 3


def test_post_issue_fit_never_runs_if_delivery_misses_the_lease():
    pytest.importorskip("pybullet")
    scene = teacher.layout(81, "stop")
    with teacher.environment("stop", scene) as env:
        captured = env.reset(seed=scene.seed)
        schedule = phase3_sim.AuditedSchedule(env)
        after = schedule.frame(captured, Control(drive_mps=.15), schedule.refresh,
                               after_issue=lambda: pytest.fail("No command was accepted"))
        assert after is None
        assert schedule.current_receipt is None
        assert not schedule.armed and schedule.lease_misses == 1


def test_work_after_the_next_capture_is_not_hidden():
    assert phase3_sim.fit_spill_s(1., .22, .545) == 0.
    assert phase3_sim.fit_spill_s(1., .22, .82) == pytest.approx(.04)
