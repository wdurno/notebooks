import numpy as np
import pytest
import torch

from mathematical_art.crosswind import (
    Actor, AdapterActor, GameConfig, TrainConfig, Trainer, prediction_embedding, rollout,
)
from mathematical_art.crosswind.training import rewards_to_go


@pytest.fixture(autouse=True)
def single_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def test_adapter_matches_the_effective_base_logits_and_two_chart_directions():
    states = torch.zeros(3, 8, dtype=torch.float64)
    states[:, 3] = torch.tensor([0.9, 0.5, 0.1])
    base = Actor(9, temperature=1.5).double()
    assert sum(p.numel() for p in base.parameters()) == 9091
    adapter = AdapterActor(base, x=(0.2, -0.5), kappa=0.9)
    assert sum(p.numel() for p in adapter.parameters() if p.requires_grad) == 2
    offset = states.new_tensor([0.2, -0.5, -0.09])[:, None] * states.new_tensor([-1., 0., 1.])
    torch.testing.assert_close(adapter(states), base(states) + offset)
    weights = states.new_tensor([0.3, 0.4, 0.3])
    z = prediction_embedding(adapter, states, weights)
    torch.testing.assert_close(z.square().sum(), states.new_tensor(4))
    z[0].backward()
    assert adapter.x.grad[0].abs() > 0
    assert adapter.x.grad[1] == 0
    assert all(p.grad is None for p in adapter.base.parameters())


def test_returns_are_observed_and_discounted():
    np.testing.assert_array_equal(rewards_to_go(np.array([[0, 1, 0, -1]]), 0.5),
                                  [[0.375, 0.75, -0.5, -1.]])


def test_complete_batch_callback_resume_and_rng_independence(tmp_path):
    config = TrainConfig(episodes_per_batch=3)
    game = GameConfig(crossings=3)
    ref = Trainer(config, game=game, seed=37)
    other = Trainer(config, game=game, seed=37)
    events = []

    def callback(event):
        events.append((event, event.rng.standard_normal(), torch.randn(1)))
        next(iter(event.state.values())).zero_()
        event.metrics["action_mix"][0] = -1.0
        event.rng.random(4096)

    assert ref.update() == other.update(callback)
    path = tmp_path / "resume.pt"
    other.save(path)
    with pytest.raises(FileExistsError):
        other.save(path)
    resumed = Trainer.load(path)
    assert ref.update() == resumed.update(callback)
    assert [event.step for event, *_ in events] == [1, 2]
    assert events[0][0].seed != events[1][0].seed
    assert events[-1][0].metrics["cumulative_observations"] == 2 * 3 * game.horizon
    assert events[-1][0].score == ref.last_metrics["mean_return"]
    for first, second in zip(ref.actor.parameters(), resumed.actor.parameters()):
        torch.testing.assert_close(first, second, rtol=0, atol=0)
    for first, second in zip(ref.critic.parameters(), resumed.critic.parameters()):
        torch.testing.assert_close(first, second, rtol=0, atol=0)


def test_adapter_only_changes_chart_and_round_trips(tmp_path):
    base = Actor(seed=55, temperature=1.2)
    adapter = AdapterActor(base, x=(0.25, -0.35), kappa=0.7, contrast=0.8)
    trainer = Trainer(TrainConfig(episodes_per_batch=5), actor=adapter, seed=76)
    before = adapter.x.detach().clone()
    trainer.update()
    assert not torch.equal(before, adapter.x)
    for original, frozen in zip(base.parameters(), adapter.base.parameters()):
        assert torch.equal(original, frozen)
    path = tmp_path / "adapter.pt"
    trainer.save(path)
    resumed = Trainer.load(path)
    assert isinstance(resumed.actor, AdapterActor)
    assert (resumed.actor.kappa, resumed.actor.contrast) == (0.7, 0.8)
    replay = rollout(trainer.actor, [82, 12, 17])
    reordered = rollout(resumed.actor, [17, 12, 82])
    np.testing.assert_array_equal(replay.actions, reordered.actions[::-1])
    np.testing.assert_allclose(replay.probabilities, reordered.probabilities[::-1], rtol=0, atol=0)
