import pytest

from demo.picar.service import FakeDriver, RobotService
from numerical_experiment.picar_benchmark import teacher, timing_campaign, timing_runtime
from src.robotics.protocol import Control, RobotCommand


def test_simulated_lease_refresh_and_expiry_match_fake_service():
    pytest.importorskip("pybullet")
    token = "timing-test-fake-driver-only-000000000000"
    now = [0.]
    driver = FakeDriver()
    service = RobotService(driver=driver, token=token, clock=lambda: now[0])
    session = service.connect(token, run_id="lease-test")["session_id"]
    service.arm(token, session_id=session)
    physical_obs = service.observe(token)
    control = Control(drive_mps=.15)
    scene = teacher.layout(81, "stop")
    with teacher.environment("stop", scene) as env:
        obs = env.reset(seed=scene.seed)
        model = timing_runtime.Schedule(env)

        def issue(i):
            assert model.apply((control, obs), refresh=bool(i))
            now[0] = env.time_s
            command = RobotCommand("lease-test", session, i + 1, physical_obs.observation_id,
                                   control, now[0], timing_runtime.LEASE_S, model.deadline * model.dt)
            result = service.command(token, command)
            assert result.accepted
            assert result.execution_deadline_s == pytest.approx(model.deadline * model.dt)

        issue(0)
        model.advance_to(model.refresh)
        issue(1)
        expires = model.deadline
        model.advance_to(expires - 1)
        now[0] = env.time_s
        assert service.status(token)["armed"] and model.armed
        assert driver.controls == control
        model.advance_to(expires)
        now[0] = env.time_s
        assert not service.status(token)["armed"] and not model.armed
        assert not model.apply((control, obs))
        assert model.lease_misses == 1
        assert driver.controls.drive_mps == env.observe().executed_controls.drive_mps == 0
    service.close()


def test_both_timing_profiles_must_qualify_and_cannot_hide_a_lease_miss():
    result = dict(counts=dict.fromkeys(("near", "far", "left", "right"), (45, 50)),
                  missed=0, inference_p99_s=.002)
    assert timing_campaign.passes({"nominal": result, "jitter": result}, 50)
    assert not timing_campaign.passes({"nominal": result, "jitter": {**result, "missed": 1}}, 50)
    assert not timing_campaign.passes({"nominal": result}, 50)
