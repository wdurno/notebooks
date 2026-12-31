from copy import deepcopy
import json

import numpy as np
import pytest
import torch

from mathematical_art import living_flow as flow
from mathematical_art.crosswind import GameConfig, TrainConfig, Trainer, seed_for
from mathematical_art.crosswind.game import OBSERVATION_SIZE


@pytest.fixture
def one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(old)


def _trainer():
    return Trainer(TrainConfig(episodes_per_batch=4, max_grad_norm=.015), seed=539,
                   game=GameConfig(crossings=3, ticks_per_ring=4))


def _blocks(trainer):
    return [flow._AdamBlock(opt) for opt in (trainer.actor_optimizer, trainer.critic_optimizer)]


def _profile():
    return dict.fromkeys(flow._STAGES, 0.)


def _flat(xs):
    return torch.cat([x.detach().flatten() for x in xs]).double()


def test_unchanged_batch_matches_trainer_losses_clipping_and_adam(one_thread):
    trainer = _trainer()
    joint = deepcopy(trainer)
    blocks = _blocks(joint)
    optimizers = (trainer.actor_optimizer, trainer.critic_optimizer)
    n = trainer.config.episodes_per_batch
    for step in range(5):
        seeds = [seed_for(trainer.seed, "train-episode", i) for i in range(step * n, (step + 1) * n)]
        empirical = flow._gradient_moments(joint, [seeds], _profile(), lambda _: None)
        actual = trainer.update()
        for block, optimizer, grad_stats, name in zip(blocks, optimizers, empirical, ("actor", "critic")):
            first, second = grad_stats
            params = optimizer.param_groups[0]["params"]
            assert actual[f"{name}_grad_norm"] > trainer.config.max_grad_norm
            torch.testing.assert_close(first, _flat([p.grad for p in params]), atol=5e-9, rtol=2e-5)
            torch.testing.assert_close(second, first.square(), atol=1e-18, rtol=0.)
            block.advance(first, second, h=1., time_after=step + 1)
            torch.testing.assert_close(_flat(block.params), _flat(params), atol=6e-8, rtol=1e-5)
            for slot, value in (("exp_avg", block.m), ("exp_avg_sq", block.v)):
                expected = _flat([optimizer.state[p][slot] for p in params])
                torch.testing.assert_close(value, expected, atol=2e-9, rtol=2e-5)


@pytest.mark.parametrize("subdivisions", [1, 2, 8])
def test_constant_gradient_has_same_physical_clock_and_bias_correction(subdivisions):
    parameter = torch.nn.Parameter(torch.tensor([0.7, 0.1], dtype=torch.double))
    initial = parameter.detach().clone()
    g = torch.tensor([0.4, -0.2], dtype=torch.double)
    block = flow._AdamBlock(torch.optim.Adam([parameter], lr=.25, betas=(.8, .9999), eps=.02))
    for k in range(2 * subdivisions):
        t = (k + 1) / subdivisions
        block.advance(g, g.square(), h=1 / subdivisions, time_after=t)
        torch.testing.assert_close(parameter, initial - t * .25 * g / (g.abs() + .02))
        torch.testing.assert_close(block.m, (1 - .8 ** t) * g)
        torch.testing.assert_close(block.v, (1 - .9999 ** t) * g.square())


def test_zero_mean_noise_survives_batch_pooling(monkeypatch, one_thread):
    trainer = _trainer()
    blocks = _blocks(trainer)
    directions = [torch.full_like(block.m, .05) for block in blocks]
    outcomes = iter([directions, [-d for d in directions]])
    monkeypatch.setattr(flow, "_clipped_gradient", lambda *args: next(outcomes))
    seeds = flow._batch_seeds(237, 0, 1, 2, trainer.config.episodes_per_batch)
    gradients = flow._gradient_moments(trainer, seeds, _profile(), lambda _: None)
    for block, (g, h), d in zip(blocks, gradients, directions):
        before = _flat(block.params)
        torch.testing.assert_close(g, torch.zeros_like(d), atol=0., rtol=0.)
        torch.testing.assert_close(h, d.square(), atol=0., rtol=0.)
        block.advance(g, h, h=.5, time_after=.5)
        assert torch.all(block.v > 0)
        torch.testing.assert_close(before, _flat(block.params), atol=0., rtol=0.)


def test_batch_draws_are_nested_and_coupled_at_shared_times():
    draw = flow._batch_seeds
    base = draw(583, 3, 1, 4, 32)
    assert base == draw(583, 6, 2, 4, 32) == draw(583, 9, 3, 8, 32)[:4]
    elsewhere = draw(583, 7, 2, 8, 32) + draw(583, 2, 1, 8, 32) + draw(584, 3, 1, 4, 32)
    all_draws = base + elsewhere
    assert len(set().union(*all_draws)) == len(all_draws) * 32


@pytest.fixture
def inputs(tmp_path):
    initial = tmp_path / "initial.pt"
    _trainer().save(initial)
    banks = tuple(tmp_path / f"bank-{k}.npz" for k in range(2))
    for k, bank in enumerate(banks):
        n = k + 3
        states = np.random.default_rng(k).normal(size=(n, OBSERVATION_SIZE)).astype(np.float32)
        np.savez(bank, states=states, weights=np.full(n, 1 / n))
    return initial, banks


def _run(path, inputs, *, updates=3, J=3, h=.5, seed=391, beat=lambda _: None, prefix=None):
    return flow.run_flow(path, *inputs, updates=updates, J=J, h=h, seed=seed, beat=beat, prefix=prefix)


def _same_flow(a, b):
    with np.load(a / "flow.npz") as left, np.load(b / "flow.npz") as right:
        assert left.files == right.files
        for key in left.files:
            np.testing.assert_array_equal(left[key], right[key])
    left, right = flow._load_state(a), flow._load_state(b)
    assert left["step"] == right["step"] and left["trace_sha256"] == right["trace_sha256"]
    for key in ("actor", "critic", "moments"):
        torch.testing.assert_close(left[key], right[key], atol=0., rtol=0.)


def test_resume_after_lost_batch_accumulation(tmp_path, inputs, monkeypatch, one_thread):
    clean, killed = tmp_path / "clean", tmp_path / "killed"
    result = _run(clean, inputs)
    assert result["numerical_steps"] == 6 and result["episodes"] == 72
    assert result["new_episodes"] == result["episodes"]
    assert all(value > 0 for value in result["profile"].values())
    with np.load(clean / "flow.npz") as output:
        np.testing.assert_array_equal(output["ticks"], np.arange(4))
        for key, bank in zip(("predictions", "diagnostic_predictions"), inputs[1]):
            with np.load(bank) as arrays:
                p = output[key].reshape(4, -1, 3)
                np.testing.assert_allclose((p ** 2).sum(axis=-1),
                                           np.broadcast_to(4 * arrays["weights"], p.shape[:2]), rtol=2e-6)
    decide = flow._clipped_gradient
    call = 0

    def kill(*args):
        nonlocal call
        call += 1
        if call == 5:
            raise InterruptedError("lost worker before second step accepted")
        return decide(*args)

    with monkeypatch.context() as patch:
        patch.setattr(flow, "_clipped_gradient", kill)
        with pytest.raises(InterruptedError):
            _run(killed, inputs)
    assert flow._load_state(killed)["step"] == 1
    with pytest.raises(ValueError, match="Incompatible settings"):
        _run(killed, inputs, seed=390)
    _run(killed, inputs)
    _same_flow(clean, killed)
    assert _run(killed, inputs) == json.loads((killed / "flow.json").read_text())


def test_resume_when_a_row_was_written_before_checkpoint_commit(tmp_path, inputs, monkeypatch, one_thread):
    clean, killed = tmp_path / "clean", tmp_path / "killed"
    _run(clean, inputs)
    save = flow._save_state

    def kill(*args):
        if args[4] == 2:
            raise InterruptedError("lost worker after second step wrote its integer row")
        save(*args)

    with monkeypatch.context() as patch:
        patch.setattr(flow, "_save_state", kill)
        with pytest.raises(InterruptedError):
            _run(killed, inputs)
    assert flow._load_state(killed)["step"] == 1
    assert (killed / "flow-trace.bin").stat().st_size == 2 * (3 + 4) * 3 * 4
    _run(killed, inputs)
    _same_flow(clean, killed)


def test_sealed_prefix_matches_uninterrupted_path(tmp_path, inputs, one_thread):
    clean, prefix, continuation = (tmp_path / s for s in ("clean", "prefix", "continuation"))
    _run(clean, inputs)
    result = _run(prefix, inputs, updates=2)
    with pytest.raises(ValueError, match="sealed unit"):
        _run(continuation, inputs, prefix=prefix)
    (prefix / "COMPLETED").touch()
    with pytest.raises(ValueError, match="same joint dynamics"):
        _run(continuation, inputs, prefix=prefix, J=2)
    extended = _run(continuation, inputs, prefix=prefix)
    assert extended["new_numerical_steps"] == 2 and extended["new_episodes"] == 24
    assert extended["episodes"] == result["episodes"] + extended["new_episodes"]
    flow._load_output(prefix, result)
    _same_flow(clean, continuation)
