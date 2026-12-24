"""CPU acceptance for Plan 21 pairing, fitted identity, and asset transactions."""

from dataclasses import replace

import pytest
import torch

from mnist_experiment.elfving_representations import initialize
from mnist_experiment.elfving_representations.config import configuration
from mnist_experiment.elfving_representations.data import auxiliary_schedule, matched_bank
from mnist_experiment.fisher_memory.artifacts import Store
from mnist_experiment.fisher_memory.control import StopRequested
from mnist_experiment.fisher_memory_grid_registration import data, model, runner as grid
from mnist_experiment.fisher_memory_regression.runtime import read_json
from mnist_experiment.fisher_memory_stm_capacity.model import memory_indices, use_chart
from mnist_experiment.fisher_memory_stm_capacity.run import bindings


class Source:
    def __init__(self):
        generator = torch.Generator().manual_seed(2157)
        self.train = torch.randint(256, (1400, 1, 28, 28), generator=generator, dtype=torch.uint8)
        self.test = torch.randint(256, (250, 1, 28, 28), generator=generator, dtype=torch.uint8)
        self.train_labels = torch.arange(len(self.train)) % 10
        self.test_labels = torch.arange(len(self.test)) % 10

    def images(self, ids, *, test=False):
        return (self.test if test else self.train)[ids].float() / 255


class Runner(initialize.InitializationMixin, grid.Runner):
    arm, strength, epsilon, cadence = "A", 0., 1e-6, 2


@pytest.fixture
def inputs():
    old_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        cfg = replace(configuration(smoke=True, device="cpu"), reference_size=2,
                      reference_max_size=2, fisher_chunk=1, archive_rank=2)
        yield cfg, Source()
    finally:
        torch.set_num_threads(old_threads)


@pytest.fixture
def compact_archive(monkeypatch):
    # Keep the real head_r1 model, likelihood and Fisher computation; retain a
    # small principal block to make multiple fsynced checkpoints unit-test sized.
    def indices(layout):
        ltm, stm = memory_indices(layout)
        return (ltm[:8] if len(stm) == 108 else ltm), stm

    with use_chart("head_r1"), bindings():
        monkeypatch.setattr(initialize, "memory_indices", indices)
        monkeypatch.setattr(model, "memory_indices", indices)
        yield


def asset(runner, family="test--grid"):
    return runner.assets(family, 0, "development")


def test_crosses_preserve_motion_and_ordered_handwriting(inputs):
    cfg, source = inputs
    plan = data.plan_data(source, cfg, "test", 0, "development")
    nominal = data.materialize(source, cfg, plan)
    bank = matched_bank(source, plan["initialization_ids"], plan["initialization_transforms"], 211)
    q = torch.tensor([0, 1])
    i, j = bank.rows[q].unbind(1)
    x, y = nominal["pretrain_x"], nominal["pretrain_y"]
    ii, ij, ji, jj = bank.corners(x, q).unbind(1)
    assert torch.equal(ii, x[i]) and torch.equal(jj, x[j])
    assert torch.equal(ii[:, 0], ji[:, 0]) and torch.equal(ij[:, 0], jj[:, 0])
    source_ids = torch.tensor(plan["initialization_ids"])
    transforms = torch.tensor(plan["initialization_transforms"], dtype=torch.double)
    for crossed, motion, writing in ((ij, i, j), (ji, j, i)):
        raw = source.images(source_ids[writing].flatten().tolist()).reshape(-1, 9, 1, 28, 28)
        assert torch.equal(crossed, data.render_pairs(raw, *data.affine_from_parameters(transforms[motion])))
        assert torch.equal(y[motion], data.target_tensor(transforms[motion]))
    assert torch.equal(bank.gaps(y, q), (y[i].double() - y[j].double()).repeat_interleave(2, dim=0))
    train = set(source_ids.flatten().tolist())
    assert all(train.isdisjoint(torch.tensor(plan[f"{role}_ids"]).flatten().tolist())
               for role in data.TRAIN_ROLES if role != "initialization")


def test_balanced_schedule_excludes_query_rows_and_rejects_rank_failure(inputs):
    cfg, source = inputs
    plan = data.plan_data(source, cfg, "test", 0, "development")
    targets = data.target_tensor(plan["initialization_transforms"])
    rows = torch.arange(len(targets)).reshape(-1, 2)
    seeds = dict(query_seed=1, support_seed=2, reserve_seed=3)
    schedule = auxiliary_schedule(rows, targets, 64, 2, 43, **seeds)
    again = auxiliary_schedule(rows, targets, 64, 2, 43, **seeds)
    assert torch.equal(schedule.queries, again.queries)
    assert torch.equal(schedule.supports, again.supports)
    counts = schedule.queries.flatten().bincount(minlength=len(rows))
    assert int(counts.max() - counts.min()) == 1
    for support, query in zip(schedule.supports, schedule.queries, strict=True):
        assert len(support.unique()) == 64 and len(query.unique()) == 2
        assert not torch.isin(support, rows[query]).any()
    with pytest.raises(ValueError, match="remains rank deficient"):
        auxiliary_schedule(rows, targets * 0, 64, 2, 1, **seeds)


def test_a_and_zero_strength_match_incumbent_head_r1(inputs, compact_archive, tmp_path):
    cfg, source = inputs
    with Store(tmp_path / "parity", {"test": 1}, free_reserve_bytes=0) as store:
        old = grid.Runner(cfg, store, source, store)
        _, incumbent, incumbent_data, _, _ = asset(old)
        runner = Runner(cfg, store, source, store)
        baseline_id, baseline, shared, _, layout = asset(runner)
        runner.arm = "F"
        zero_id, zero, same_data, _, _ = asset(runner)
        assert baseline_id != zero_id and shared is same_data
        assert torch.equal(shared["pretrain_x"], incumbent_data["pretrain_x"])
        initial_model, _ = runner._model("test--grid", 0)
        initial_theta = layout.flatten_module(initial_model, detach=True)
        _, stm = memory_indices(layout)
        for state in (baseline, zero):
            for key in ("theta", "reference_fisher"):
                assert torch.equal(incumbent[key], state[key])
            assert torch.equal(incumbent["learner"]["anchor_L"], state["learner"]["anchor_L"])
            assert state["learner"]["replay"] == [] and state["learner"]["archive_updates"] == 0
            assert state["auxiliary_steps"] == 0
            assert torch.equal(state["theta"][stm], initial_theta[stm])
        health = read_json(store.unit_path(baseline_id) / "health.json")
        assert health["init_seconds"] >= health["pretrain_seconds"] + health["reference_seconds"]
        assert health["diagnostics"]["epochs"][-1]["validation_nll"] == health["initialization_validation"]["nll"]
        assert store.is_complete(baseline_id, full=True)
        assert asset(runner)[0] == zero_id


def test_f_resumes_through_adam_and_reference(inputs, compact_archive, tmp_path):
    cfg, source = inputs
    cfg = replace(cfg, init_epochs=2, max_init_epochs=2, init_epoch_stages=(2,))
    identity = dict(test=1)
    direct = tmp_path / "direct"
    interrupted = tmp_path / "resume"

    def run(root, *, resume=False, stop_at=None):
        with Store(root, identity, free_reserve_bytes=0, resume=resume) as store:
            runner = Runner(cfg, store, source, store, stop_at=stop_at)
            runner.arm, runner.strength = "F", 0.02
            return asset(runner)[:2]

    unit, expected = run(direct)
    with pytest.raises(StopRequested, match="pretraining"):
        run(interrupted, stop_at="pretrain")
    with Store(interrupted, identity, free_reserve_bytes=0, resume=True) as store:
        state = store.load_checkpoint(unit)
        assert (state["epoch"], state["offset"], state["aux_cursor"]) == (1, 0, 3)
    with pytest.raises(StopRequested, match="Fisher"):
        run(interrupted, resume=True, stop_at="reference")
    assert run(interrupted, resume=True)[0] == unit
    _, actual = run(interrupted, resume=True)
    assert actual["aux_cursor"] == actual["auxiliary_steps"] == 5
    for key in ("theta", "reference_fisher"):
        assert torch.equal(actual[key], expected[key])
    assert actual["epoch_history"] == expected["epoch_history"]
    slots = actual["training_optimizer"]["state"][0]
    for key, expected_slot in expected["training_optimizer"]["state"][0].items():
        assert torch.equal(slots[key], expected_slot)


def test_pilot_keeps_a_state_and_reports_damping(inputs, compact_archive, tmp_path):
    cfg, source = inputs
    with Store(tmp_path / "pilot", {"test": 1}, free_reserve_bytes=0) as store:
        runner = Runner(cfg, store, source, store)
        _, baseline, _, _, _ = asset(runner)
        runner.measure_ratios = True
        unit, pilot, *_ = asset(runner)
        assert torch.equal(baseline["theta"], pilot["theta"])
        assert torch.equal(baseline["reference_fisher"], pilot["reference_fisher"])
        health = read_json(store.unit_path(unit) / "health.json")
        results = health["pilot"]
        assert results["recommended_epsilon"] in (1e-8, 1e-6, 1e-4)
        assert set(health["gradient_ratios"]) == set("BCDEFG")
        assert set(results["by_epsilon"]) == {"1e-08", "1e-06", "0.0001"}
        assert len(results["checkpoints"]) == 3
        assert results["by_epsilon"]["1e-06"]["gradient_ratios"] == health["gradient_ratios"]
        assert read_json(store.unit_path(unit) / "pairing.json")["schedule_hash"]
