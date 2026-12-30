"""Synthetic public frames exercise B/E without a simulator or hardware."""

from dataclasses import replace
import json

import pytest
import torch

from numerical_experiment.picar_benchmark.phase3_corrections import Corrections, Settings, SettingsConfig
from numerical_experiment.picar_benchmark.phase3_types import Frame, Transition


def frame(task="stop", *, elapsed=3., width=.12, blue=None):
    controls = ((-.48, .8), (.48, .8)) if task == "passage" else ((0., .65), (0., 0.))
    return Frame(task, torch.linspace(-1, 1, 192).reshape(2, 96), torch.tensor(controls),
                 width, blue, elapsed)


def transition(obs, *, action=(0., 0.), coached=True, terminal=True, **after):
    next_obs = replace(obs, **{"elapsed_s": obs.elapsed_s + 1, **after})
    return Transition(obs, torch.tensor(action), next_obs, 0., 0. if terminal else .99, coached)


def test_b_fits_executed_controls_instead_of_latent_actions_or_rewards():
    b, relabelled = Corrections("cpu", 5), Corrections("cpu", 5)
    obs = frame()
    row = transition(obs, action=(.12, .28))  # Neither frozen candidate.
    assert torch.equal(b.act(obs, explore=False), obs.controls[0])
    before = b.act(obs, explore=True)
    for _ in range(40):
        b.observe(row)
        relabelled.observe(replace(row, reward=999., latent=torch.ones(8)))
    assert torch.equal(b.act(obs, explore=False), relabelled.act(obs, explore=True))
    assert (b.act(obs, explore=False) - row.action).square().sum() < .01 * (before - row.action).square().sum()
    assert torch.equal(b.act(frame("dock"), explore=False), frame("dock").controls[0])
    assert b.stats()["labels_by_task"] == {"stop": 40, "passage": 0, "dock": 0}
    assert b.stats()["prior_examples_used"] == 0
    json.dumps(b.stats(), allow_nan=False)


@pytest.mark.parametrize("learner", [Corrections, Settings])
def test_rejects_invalid_or_unmatched_takeovers_and_ignores_ordinary_actions(learner):
    model = learner("cpu", 2)
    obs = frame()
    model.observe(transition(obs, coached=False))
    model.observe(transition(obs, action=(.6, .1)))  # This pair would be clipped by the action map.
    model.observe(transition(obs, action=(float("nan"), 0.)))
    model.observe(transition(obs, elapsed_s=obs.elapsed_s))  # No new capture after execution.
    row = transition(obs)
    model.observe(replace(row, next_obs=frame("dock", elapsed=4.)))
    assert model.stats()["rejected_labels"] == 4
    assert model.stats()["updates"] == 0
    assert torch.equal(model.act(obs, explore=False), obs.controls[0])


def test_b_resume_keeps_parameters_and_exact_next_update():
    model = Corrections("cpu", 2)
    obs = frame("passage")
    row = transition(obs, action=(.55, .75))
    with torch.inference_mode():
        model.observe(row)
        model.observe(row)
    checkpoint = model.state_dict()
    restored = Corrections("cpu", 9)
    restored.load_state_dict(checkpoint)
    assert torch.equal(model.act(obs, explore=False), restored.act(obs, explore=False))
    for x in model, restored:
        x.observe(row)
    assert torch.equal(model.state_dict()["weights"], restored.state_dict()["weights"])
    assert not torch.equal(model.state_dict()["weights"], checkpoint["weights"])
    assert model.stats() == restored.stats()


def test_e_distances_are_physical_and_docking_has_independent_memory():
    model = Settings("cpu", 2)
    far, near = frame(width=.12), frame(width=.205)
    # Missing, intermediate or unstable target; startup and moving controls.
    for row in (transition(frame(width=0.)), transition(frame(width=.16)),
                transition(far, red_span=.205), transition(frame(elapsed=.5)),
                transition(far, action=(0., .20))):
        model.observe(row)
    assert model.stats()["abstained_labels"] == 5
    model.observe(transition(far))
    assert torch.equal(model.act(far, explore=False), far.controls[0])
    model.observe(transition(far))
    assert torch.equal(model.act(far, explore=True), far.controls[1])

    dock = frame("dock")
    assert torch.equal(model.act(dock, explore=False), dock.controls[0])
    for _ in range(5):
        model.observe(transition(dock))
        model.observe(transition(near))
    assert model.stats()["votes_by_task"] == {"stop": -3, "passage": 0, "dock": 3}
    assert torch.equal(model.act(far, explore=False), far.controls[0])
    assert torch.equal(model.act(dock, explore=False), dock.controls[1])
    json.dumps(model.stats(), allow_nan=False)


def test_e_detects_opposite_turns_and_abstains_on_peripheral_barriers():
    model = Settings("cpu", 2, config=SettingsConfig(min_votes=1))
    centered = frame("passage", blue=.03)
    peripheral = replace(centered, blue_center=-.8)
    model.observe(transition(peripheral, action=(.48, .8), blue_center=-.95))
    assert model.stats()["updates"] == 0
    model.observe(transition(centered, action=(.48, .8), blue_center=-.34))
    assert torch.equal(model.act(centered, explore=False), centered.controls[1])
    directions_only = replace(centered, blue_center=None)
    for _ in range(2):
        model.observe(transition(directions_only, action=(-.48, .8)))
    assert torch.equal(model.act(centered, explore=False), centered.controls[0])
    assert model.stats()["evidence_by_source"] == dict(stop_width=0, passage_motion=1,
                                                         passage_controls=2, dock_width=0)


def test_e_resumes_with_bounded_evidence_per_episode():
    original, restored = Settings("cpu", 2), Settings("cpu", 3)
    start = frame(elapsed=3.)
    original.observe(transition(start, terminal=False))
    restored.load_state_dict(original.state_dict())
    for model in original, restored:
        model.observe(transition(start, terminal=False))  # Same clock: not a new label.
        model.observe(transition(replace(start, elapsed_s=4.), terminal=False))
        assert model.stats()["updates"] == 1
        assert model.stats()["rejected_labels"] == 1
        assert torch.equal(model.act(start, explore=False), start.controls[0])
        model.observe(transition(replace(start, elapsed_s=5.), coached=False))  # Episode ends.
        model.observe(transition(start))
        assert torch.equal(model.act(start, explore=False), start.controls[1])
    assert original.stats() == restored.stats()
