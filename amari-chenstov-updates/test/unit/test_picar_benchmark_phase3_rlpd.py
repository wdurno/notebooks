import io
import json
from dataclasses import replace

import pytest
import torch
from torch import nn

from numerical_experiment.picar_benchmark import foundation
from numerical_experiment.picar_benchmark.phase3_rlpd import FRAME_WIDTH, RLPD
from numerical_experiment.picar_benchmark.phase3_types import Frame, Transition, project


@pytest.fixture(autouse=True)
def single_cpu_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


def frame(t=0., task="stop", *, first=(.10, .55)):
    features = torch.arange(192, dtype=torch.float32).reshape(2, 96) / 192. + t / 10.
    return Frame(task, features, torch.tensor([first, (-.24, .5)]), .21, None, t)


def transition(t=0, task="stop", *, reward=.5, discount=.91, coached=False):
    return Transition(frame(t, task), torch.tensor([-.1, .4]), frame(t + 1, task),
                      reward, discount, coached, latent=torch.tensor([50., -50.]))


def learner(prior=None, **config):
    defaults = dict(batch_size=4, capacity=3, learning_starts=2, critics=4, hidden=8, critic_steps=2)
    if prior is None:
        prior = [transition(task="stop"), transition(task="passage"), transition(task="dock")]
    return RLPD("cpu", 123, prior, **{**defaults, **config})


def test_frozen_initial_control_and_every_sample_is_physical():
    model = learner()
    for task, first in zip(("stop", "passage", "dock"), ((0., 0.), (-.8, .8), (0., -.4)), strict=True):
        observation = frame(task=task, first=first)
        torch.testing.assert_close(model.act(observation, explore=False), observation.controls[0], rtol=0, atol=0)
        for _ in range(10):
            action = model.act(observation, explore=True)
            assert action.shape == (2,) and action.device.type == "cpu" and action.dtype == torch.float32
            executed = foundation.encode(foundation.decode(action.numpy()))
            torch.testing.assert_close(torch.from_numpy(executed), action, atol=1e-7, rtol=0)
    with torch.no_grad():
        model.actor.head.bias[:2].copy_(torch.tensor([100., -100.]))
    torch.testing.assert_close(model.act(frame(), explore=False), torch.tensor([0., -1.]))


def test_symmetric_replay_uses_receipted_actions_and_not_latents():
    prior = [transition(reward=-3.)]
    model = learner(prior)
    old_prior = model.prior.clone()
    prior[0].action.zero_()
    first = transition(reward=7., coached=True)
    model.observe(first)
    assert model.stats()["critic_updates"] == 0
    sample = model._batch()
    torch.testing.assert_close(sample[:2, -2], torch.full((2,), -3.))
    torch.testing.assert_close(sample[2:, -2], torch.full((2,), 7.))
    torch.testing.assert_close(sample[:, -4:-2], first.action.expand(4, -1))
    first.action.zero_()
    assert torch.equal(model.prior, old_prior)
    assert torch.equal(model.online[0, -4:-2], torch.tensor([-.1, .4]))
    learned_actions = []
    handle = model.critic.register_forward_pre_hook(lambda _, args: learned_actions.append(args[1].detach().clone()))
    model.observe(transition(1, discount=0., reward=9.))
    handle.remove()
    supervised_control = torch.tensor([-.1, .4]).expand(4, -1)
    for action in learned_actions[:2]:
        assert torch.equal(action, supervised_control)
    stats = model.stats()
    assert stats["fresh"] == 2 and stats["coached"] == 1 and stats["actor_updates"] == 1
    assert stats["prior_draws"] == stats["online_draws"] == 4
    assert len(set(stats["named_seeds"].values())) == 7
    json.dumps(stats, allow_nan=False)


def test_invalid_transition_never_reaches_replay_or_advances_schedule():
    model = learner()
    good = transition()
    for bad in (replace(good, action=torch.tensor([.4, -.4])), replace(good, obs=good.next_obs),
                replace(good, next_obs=frame(1, "dock")), replace(good, discount=float("nan"))):
        with pytest.raises(ValueError):
            model.observe(bad)
    assert model.stats()["fresh"] == 0
    model.observe(replace(good, next_obs=good.obs, discount=0.))
    assert model.stats()["fresh"] == 1


def test_bellman_uses_subset_min_current_actor_and_exact_terminal_reward(monkeypatch):
    model = learner()
    sampled_sets = {frozenset(model._target_indices().tolist()) for _ in range(20)}
    assert all(len(indices) == 2 for indices in sampled_sets)
    assert len(sampled_sets) > 1

    class Target(nn.Module):
        def forward(self, state, action, picks):
            assert picks.tolist() == [2, 0]
            assert action.shape == (3, 2) and torch.equal(action, project(action))
            # Critic 1 would give a different answer if the subset were ignored.
            return torch.tensor([[5., 8., float("nan")], [0., -50., 0.], [2., 4., 5.]])[picks]

    monkeypatch.setattr(model, "_target_indices", lambda: torch.tensor([2, 0]))
    model.target = Target()
    state = torch.zeros(3, FRAME_WIDTH)
    result = model._bellman(state, torch.tensor([1., -1., 7.]), torch.tensor([.5, .75, 0.]))
    torch.testing.assert_close(result, torch.tensor([2., 2., 7.]))


def test_independent_layer_normalization_target_ema_and_actor_detach():
    model = learner()
    rng = torch.Generator().manual_seed(19)
    x = torch.randn(4, FRAME_WIDTH, generator=rng)
    a = torch.zeros(4, 2, requires_grad=True)
    full = model.critic(x, a)
    subset = torch.tensor([3, 1])
    torch.testing.assert_close(model.critic(x, a, subset), full[subset])
    # LayerNorm acts within a row, independent of its batch neighbors.
    torch.testing.assert_close(model.critic(x[:1], a[:1]), full[:, :1])
    assert len(model.critic.norm_weight) == 3
    model.critic(x, a, detach_parameters=True).mean().backward()
    assert a.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.critic.parameters())

    initial = list(model.target.parameters())[0].detach().clone()
    torch.testing.assert_close(initial, list(model.critic.parameters())[0])
    model.observe(transition())
    model.observe(transition(1))
    target, online = list(model.target.parameters())[0], list(model.critic.parameters())[0]
    assert not torch.equal(target, initial) and not torch.equal(target, online)
    assert not target.requires_grad


def _same_state(left, right):
    if isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _same_state(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        for a, b in zip(left, right, strict=True):
            _same_state(a, b)
    elif isinstance(left, torch.Tensor):
        assert left.device.type == right.device.type == "cpu"
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    else:
        assert left == right


def test_portable_checkpoint_resumes_wrapped_fifo_rng_and_optimizer_exactly():
    global_rng = torch.random.get_rng_state()
    original = learner(update_every=2)
    assert torch.equal(global_rng, torch.random.get_rng_state())
    for i in range(5):
        original.act(frame(i), explore=True)
        original.observe(transition(i, reward=i / 10., coached=i % 2 == 0))
    assert original.stats()["replay_evictions"] == 2
    snapshot = original.state_dict()
    path = io.BytesIO()
    torch.save(snapshot, path)
    path.seek(0)
    restored = learner(update_every=2)
    restored.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    _same_state(snapshot, restored.state_dict())
    for i in range(5, 9):
        # Deterministic evaluation must not consume exploration randomness.
        restored.act(frame(i), explore=False)
        torch.testing.assert_close(original.act(frame(i), explore=True), restored.act(frame(i), explore=True),
                                   rtol=0, atol=0)
        observed = transition(i, reward=i / 10.)
        original.observe(observed)
        restored.observe(observed)
    _same_state(original.state_dict(), restored.state_dict())
    assert snapshot["fresh"] == 5 and sorted(snapshot["online"][:, -2].tolist()) == pytest.approx([.2, .3, .4])
    assert original.stats()["critic_updates"] == 8 and original.stats()["fresh"] == 9
    with pytest.raises(ValueError, match="prior mismatch"):
        learner([transition(reward=-1.)], update_every=2).load_state_dict(snapshot)
