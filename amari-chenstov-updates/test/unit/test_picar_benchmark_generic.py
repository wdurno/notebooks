import numpy as np
import pytest
import torch

from numerical_experiment.picar_benchmark import foundation, generic, readiness
from src.robotics.protocol import Control, RobotObservation


def observation(i, barrier=False):
    image = np.full((96, 128, 3), 80, dtype=np.uint8)
    if barrier:
        image[58:64, 60:82] = (22, 54, 150)
    return RobotObservation("id", "session", f"obs-{i}", i, i, i, i, 30-i, 128, 96,
                            image.tobytes(), Control(), "normal", "simulator_seconds")


def test_generic_default_uses_pixels_not_the_preference():
    assert generic.owner_neutral_route(observation(0)) == "near"
    assert generic.owner_neutral_route(observation(0, barrier=True)) == "left"
    model = foundation.Student().eval()
    policy = generic.make_policy(model, "cpu")
    with pytest.raises(ValueError, match="common cue"):
        policy(observation(0), "right")


def test_reusable_context_matches_the_deployed_policy():
    torch.set_num_threads(2)
    model = foundation.Student().eval()
    cached = generic.StudentContext(model, "cpu")
    original = foundation.make_policy(model, "cpu")
    for i in range(6):
        obs = observation(i, i % 2 == 0)
        cached.observe(obs)
        _, control = cached.predict("left")
        reference = original(obs, "left")
        assert control.steering_rad == pytest.approx(reference.steering_rad, abs=1e-6)
        assert control.drive_mps == pytest.approx(reference.drive_mps, abs=1e-6)


def test_gate_checks_visible_task_coverage_at_both_timings():
    scores = {"counts": {"stop": [47, 50], "passage": [43, 50]}, "expiry": 0}
    assert readiness.passed({"nominal": scores, "jitter": scores})
    bad = dict(scores, counts={"stop": [50, 50], "passage": [39, 50]})
    assert not readiness.passed({"nominal": scores, "jitter": bad})
    assert not readiness.passed({"nominal": scores, "jitter": dict(scores, expiry=1)})
