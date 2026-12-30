import numpy as np
import pytest
import torch

from numerical_experiment.picar_benchmark import foundation, incumbent, teacher, teaching
from src.robotics.protocol import Control


def test_incumbent_starts_as_exact_zero_residual_and_accepts_attainable_actions():
    learner = incumbent.create(16, torch.device("cpu"))
    residual = learner.choose(torch.zeros(96), explore=False)
    base = Control(steering_rad=.06, drive_mps=.14)
    assert incumbent.control_from_residual(base, residual) == base
    wanted = Control(steering_rad=-.13, drive_mps=.16)
    supervised = incumbent.logits(wanted, "cpu") - incumbent.logits(base, "cpu")
    mapped = incumbent.control_from_residual(base, supervised)
    assert mapped.steering_rad == pytest.approx(wanted.steering_rad, abs=1e-6)
    assert mapped.drive_mps == pytest.approx(wanted.drive_mps, abs=1e-6)


def test_docking_evidence_is_bounded_and_does_not_write_the_ball_settings():
    memory = teaching.Preferences()
    memory.learn("stop", [1., 1.])
    previous = memory.state.copy()
    memory.learn("dock", [9.] * 10)
    assert memory.state == dict(previous, dock=4.)
    assert memory.choose("dock") == "far"
    memory.learn("passage", [0., -2.])
    assert memory.choose("passage") == "left"


def test_opposing_hidden_test_choices_do_not_change_unassisted_actions():
    pytest.importorskip("pybullet")
    torch.set_num_threads(2)
    model = foundation.Student().eval()
    scene = teacher.layout(104, "stop")
    outcomes = [teaching.rollout(model, "cpu", scene, choice, teaching.Preferences(),
                                 np.random.default_rng(10))
                for choice in ("near", "far")]
    for field in ("clearance_m", "speed_mps", "elapsed_s", "selected", "settled_band"):
        assert outcomes[0][field] == outcomes[1][field]
    assert outcomes[0]["delivered_labels"] == outcomes[1]["delivered_labels"] == 0
