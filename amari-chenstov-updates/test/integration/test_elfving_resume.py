"""Resume a real weight-matching fit without changing its acquired evidence."""

from dataclasses import replace

import pytest
import torch

from mnist_experiment.elfving_representations.config import DATA, configuration
from mnist_experiment.elfving_representations.runner import Runner
from mnist_experiment.fisher_memory.artifacts import Store
from mnist_experiment.fisher_memory.control import StopRequested
from mnist_experiment.fisher_memory_grid_registration.data import MNISTSource
from mnist_experiment.fisher_memory_grid_registration.runner import Runner as GridRunner
from mnist_experiment.fisher_memory_regression.runtime import RuntimeBudget, setup_torch
from mnist_experiment.fisher_memory_stm_capacity.model import use_chart
from mnist_experiment.fisher_memory_stm_capacity.run import bindings


def outcomes(row):
    return [(x["n"], x["observations"], x["novel_mse"], x["base_mse"]) for x in row["metrics"]]


@pytest.mark.parametrize("stop", ["pretrain", "reference", "mid_solve", "eviction", "accepted"])
def test_resume_and_prefix_are_exact(tmp_path, stop):
    cfg = configuration(device="cpu", smoke=True)
    setup_torch(cfg)
    source = MNISTSource(DATA)
    recipe = ("F", .001, 1e-6, 1, "development", 0)

    def run(root, *, resume=False, interrupt=None, prefix=False):
        with Store(root, {"test": "plan21-resume"}, resume=resume) as store:
            budget = RuntimeBudget(store)
            try:
                runner = Runner(cfg, store, source, budget, stop_at=interrupt)
                short = cfg.screen_novel_count if prefix else None
                if short:
                    runner.run_arm(*recipe, short)
                row = runner.run_arm(*recipe, cfg.novel_count, parent_target=short)
                return row, store.load_checkpoint(row["unit_id"])
            finally:
                budget.close()

    # Both interrupted and reference executions produce the same prefix identity.
    with pytest.raises(StopRequested):
        run(tmp_path/"recovery", interrupt=stop, prefix=True)
    recovered, a = run(tmp_path/"recovery", resume=True, prefix=True)
    direct, b = run(tmp_path/"direct")
    assert outcomes(recovered) == outcomes(direct)
    assert a["retirements"] == b["retirements"]
    assert torch.equal(a["learner"]["theta"], b["learner"]["theta"])
    assert a["next_segment"] == b["next_segment"]
    assert [f["selected_replay_ids"] for f in a["fit_records"]] == [
        f["selected_replay_ids"] for f in b["fit_records"]]


def test_unregularized_initialization_matches_incumbent(tmp_path):
    cfg = replace(configuration(device="cpu", smoke=True), reference_size=4, reference_max_size=8)
    setup_torch(cfg)
    source = MNISTSource(DATA)
    family = "development--grid"

    with Store(tmp_path/"old", {"test": "inherited-grid"}) as store:
        budget = RuntimeBudget(store)
        try:
            runner = GridRunner(cfg, store, source, budget)
            runner.compression_backend = "subspace_cpu"
            with bindings(), use_chart("head_r1"):
                _, old, _, _, _ = runner.assets(family, 0, "development")
        finally:
            budget.close()

    with Store(tmp_path/"new", {"test": "plan21-plain"}) as store:
        budget = RuntimeBudget(store)
        try:
            runner = Runner(cfg, store, source, budget)
            with runner.treatment("A", 0., 1e-6, 1):
                _, new, _, _, _ = runner.assets(family, 0, "development")
        finally:
            budget.close()

    assert old["plan_hash"] == new["plan_hash"]
    assert torch.equal(old["theta"], new["theta"])
    assert torch.equal(old["reference_fisher"], new["reference_fisher"])
