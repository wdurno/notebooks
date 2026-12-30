"""Phase 3 D conditioning and executed-evidence contract."""

import io
import json
from dataclasses import replace

import pytest
import torch

from numerical_experiment.picar_benchmark.phase3_objective import TASKS, Objective, build_policy
from numerical_experiment.picar_benchmark.phase3_types import Frame, Transition, project


def frame(task="stop", controls=((-0.4, 0.7), (0.5, 0.8))):
    return Frame(task, torch.zeros(2, 96), torch.tensor(controls), 0.04, None, 1.)


def event(obs, action, *, coached=True):
    return Transition(obs, torch.as_tensor(action, dtype=torch.float32), obs, 0., 0., coached)


def learner(**kwargs):
    return Objective("cpu", 7, policy=build_policy(frame(task) for task in TASKS), **kwargs)


def same_state(left, right):
    assert left.stats() == right.stats()
    for key in ("evidence", "counts"):
        assert torch.equal(left.state_dict()[key], right.state_dict()[key])


def test_offline_fit_includes_prior_support_and_exact_endpoints():
    stop, passage, dock = (frame(task) for task in TASKS)
    # A transition contributes only its current frame, not its successor or
    # action label. Coincident candidates do not establish controllability.
    unchanged = frame("dock", ((0., 0.2), (0., 0.2)))
    prior = build_policy([stop, replace(event(passage, passage.controls[0]), next_obs=dock), unchanged])
    assert prior["prior_frames"].tolist() == [1, 1, 1]
    assert prior["informative_prior_frames"].tolist() == [1, 1, 0]
    assert float(prior["fit_mse"].max()) < 1e-20
    assert float(prior["scale"][0, 0]) > 0.12
    agent = Objective("cpu", 1, policy=prior)
    for obs in (stop, passage, dock):
        assert torch.equal(agent.conditioned_control(obs, 0.), obs.controls[0])
        assert torch.equal(agent.conditioned_control(obs, 1.), obs.controls[1])
        torch.testing.assert_close(agent.conditioned_control(obs, .375),
                                   obs.controls[0].lerp(obs.controls[1], .375))
        assert torch.equal(agent.act(obs, explore=False), obs.controls[0])
    with pytest.raises(ValueError, match="weight"):
        agent.conditioned_control(stop, -0.01)


def test_conditioning_is_monotone_and_feasible_across_gears():
    obs = frame("passage", ((0., -.8), (.65, .7)))
    agent = Objective("cpu", 2, prior=[obs])
    commands = torch.stack([agent.conditioned_control(obs, w / 32) for w in range(33)])
    assert torch.equal(commands, project(commands))
    assert bool((commands.diff(dim=0) >= 0).all())
    assert torch.equal(commands[0], obs.controls[0])
    assert torch.equal(commands[-1], obs.controls[1])
    assert agent.stats()["tasks"]["dock"]["informative_prior_frames"] == 0


def test_likelihood_uses_executed_takeovers_not_reward_latent_or_next_frame():
    obs = frame()
    first, other = learner(), learner()
    untouched = learner()
    executed = obs.controls[1]
    first.observe(event(obs, executed, coached=False))
    same_state(first, untouched)

    takeover = event(obs, executed)
    for _ in range(5):
        first.observe(takeover)
        other.observe(replace(takeover, reward=100., discount=.95,
                              next_obs=frame("dock"), latent=torch.full((7,), -100.)))
    same_state(first, other)
    assert first.stats()["tasks"]["stop"]["weight"] > .9
    assert torch.linalg.vector_norm(first.act(obs, explore=False) - executed) < .05
    assert torch.equal(first.act(obs, explore=True), first.act(obs, explore=False))
    assert first.stats()["tasks"]["passage"]["weight"] == 0.


def test_opposing_and_intermediate_teaching_preserve_unrelated_objectives():
    agent = learner()
    stop, dock = frame(), frame("dock")
    for _ in range(24):
        agent.observe(event(stop, stop.controls[1]))
        agent.observe(event(dock, dock.controls[0].lerp(dock.controls[1], .625)))
    assert agent.stats()["tasks"]["stop"]["weight"] > .9
    before = agent.act(dock, explore=False)
    torch.testing.assert_close(before, dock.controls[0].lerp(dock.controls[1], .625), atol=.04, rtol=0.)
    for _ in range(48):
        agent.observe(event(stop, stop.controls[0]))
    assert agent.stats()["tasks"]["stop"]["weight"] < .1
    agent.reset_episode()
    assert torch.equal(before, agent.act(dock, explore=False))


def test_out_of_family_and_coincident_actions_do_not_change_preference():
    agent = learner()
    obs = frame()
    agent.observe(event(obs, obs.controls[1]))
    before = agent.act(obs, explore=False)
    agent.observe(event(obs, (0., -1.)))
    agent.observe(event(frame(controls=((0., .2), (0., .2))), (0., .2)))
    assert torch.equal(before, agent.act(obs, explore=False))
    stats = agent.stats()["tasks"]["stop"]
    assert (stats["coached"], stats["evidence_updates"], stats["weak_contrast"],
            stats["out_of_family"]) == (3, 1, 1, 1)
    with pytest.raises(ValueError, match="executed normalized control"):
        agent.observe(event(obs, (.8, -.4)))


def test_checkpoint_preserves_memory_and_does_not_alias():
    source, restored = learner(), learner()
    obs = frame("passage")
    source.observe(event(obs, obs.controls[1]))
    packed = io.BytesIO()
    torch.save(source.state_dict(), packed)
    packed.seek(0)
    state = torch.load(packed, map_location="cpu", weights_only=True)
    restored.load_state_dict(state)
    state["evidence"].zero_()
    state["policy"]["blend"].zero_()
    restored.reset_episode()
    same_state(source, restored)
    assert torch.equal(source.act(obs, explore=False), restored.act(obs, explore=False))
    json.dumps(restored.stats(), allow_nan=False)
    with pytest.raises(ValueError, match="strength mismatch"):
        learner(strength=.4).load_state_dict(source.state_dict())
    different = Objective("cpu", 1, policy=build_policy([]))
    with pytest.raises(ValueError, match="different frozen policy"):
        different.load_state_dict(source.state_dict())


def test_artifact_is_copied_and_zero_strength_disables_updates():
    obs = frame("dock")
    policy = build_policy([obs])
    agent = Objective("cpu", 17, policy=policy, strength=0.)
    policy["blend"].zero_()
    assert torch.equal(agent.conditioned_control(obs, 1.), obs.controls[1])
    agent.observe(event(obs, obs.controls[1]))
    assert torch.equal(agent.act(obs, explore=False), obs.controls[0])
    stats = agent.stats()["tasks"]["dock"]
    assert stats["coached"] == 1 and stats["evidence_updates"] == 0
