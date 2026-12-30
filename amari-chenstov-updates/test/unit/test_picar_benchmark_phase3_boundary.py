from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from numerical_experiment.picar_benchmark import phase3_sim as sim
from numerical_experiment.picar_benchmark.phase3_protocol import verify_trace
from numerical_experiment.picar_benchmark.phase3_screen import operational, tuning_candidate
from numerical_experiment.picar_benchmark.phase3_types import Frame, project
from src.robotics.protocol import Control


def test_phase3_feedback_requires_an_accepted_matching_execution():
    capture = SimpleNamespace(observation_id="frame-1", session_id="s", run_id="r")
    cmd = Control(steering_rad=.05, drive_mps=.13)
    weights = sim.canonical(cmd)
    receipt = SimpleNamespace(**vars(capture), executed_controls=cmd, accepted=True, duplicate=False)
    assert torch.isfinite(sim.executed_label(receipt, capture, weights, fresh=True)).all()
    for changed in ({"accepted": False}, {"duplicate": True}, {"observation_id": "frame-2"},
                    {"session_id": "other"}, {"executed_controls": Control()}):
        reject = SimpleNamespace(**{**vars(receipt), **changed})
        assert sim.executed_label(reject, capture, weights, fresh=True) is None
    assert sim.executed_label(receipt, capture, weights, fresh=False) is None


def test_phase3_teacher_window_schedule_charges_whole_attempts():
    assert sum(sim.attention_opportunity(i, "teach") for i in range(3000)) == 480
    assert sum(sim.attention_opportunity(i, "dock") for i in range(600)) == 120
    assert not any(sim.attention_opportunity(i, "evaluation") for i in range(30))


def test_phase3_trace_rejects_unpaid_and_duplicate_samples():
    event = dict(takeover=True, watched=True, sampled=True, accepted=True, sequence=1,
                 capture="f", delivered_capture="f")
    row = dict(trace=[event], invalid=0, trained=1)
    assert verify_trace(row)
    assert not verify_trace({**row, "trace": [event, event]})
    assert not verify_trace({**row, "trace": [{**event, "watched": False}]})


def test_phase3_public_reward_is_symmetric_and_project_respects_the_actuator():
    f = Frame("stop", torch.zeros(2, 96), torch.zeros(2, 2), .02, None, 0.)
    v = replace(f, red_span=.05, elapsed_s=1.)
    assert sim.public_reward(f, v) == pytest.approx(.038)
    assert sim.public_reward(f, v, bumper=True) == pytest.approx(-.062)
    assert torch.equal(project(torch.tensor([[1., .25], [-.7, -.3]])), torch.tensor([[.25, .25], [0., -.3]]))


def test_delivery_kpi_cannot_be_diluted_by_frozen_evaluations():
    base = dict(invalid=0, p99_s=.004)
    training = dict(**base, ticks=100, late=2, expiry=2)
    evaluation = dict(**base, ticks=900, late=0, expiry=0)
    pooled = dict(**base, ticks=1000, late=2, expiry=2)
    assert operational({"cost": pooled})
    assert not operational({"cost": {**pooled, "training_runtime": training, "evaluation_runtime": evaluation}})
    training.update(late=1, expiry=1)
    assert operational({"cost": {**pooled, "training_runtime": training, "evaluation_runtime": evaluation}})


def test_incumbent_gate_needs_retained_lift_and_timing():
    high_start = dict(variant=0, initial=.90, retained=.90, dock=.75, operational=True, seconds=3.)
    missed_timing = dict(variant=1, initial=.30, retained=.85, dock=.78, operational=False, seconds=2.)
    assert tuning_candidate([high_start, missed_timing], require_lift=True) is None
    low_start = {**missed_timing, "operational": True, "retained": .40}
    assert tuning_candidate([high_start, low_start], require_lift=True) is low_start
