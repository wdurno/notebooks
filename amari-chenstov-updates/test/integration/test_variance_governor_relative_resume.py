"""Exercise real arrival checkpoints, including the cumulative STM projector."""

import pytest
import torch

from mnist_experiment.fisher_memory.artifacts import Store
from mnist_experiment.fisher_memory.control import StopRequested
from mnist_experiment.fisher_memory_grid_registration.data import MNISTSource
from mnist_experiment.fisher_memory_regression.runtime import setup_torch, RuntimeBudget
from mnist_experiment.variance_governor_relative.config import configuration, recipe, DATA
from mnist_experiment.variance_governor_relative.runner import Runner


@pytest.mark.parametrize("stop", ["pretrain", "mid_solve", "accepted", "eviction"])
def test_resume_matches_uninterrupted(tmp_path, stop):
    cfg = configuration(smoke=True, device="cpu")
    setup_torch(cfg)

    def run(root, resume=False, stop_at=None):
        with Store(root, dict(purpose="fix2-resume-test"), resume=resume) as store:
            budget = RuntimeBudget(store)
            try:
                runner = Runner(cfg, store, MNISTSource(DATA), budget, policy="Relative G",
                                key="relative-rho0.2", rho=.2, stop_at=stop_at)
                result = runner.run_policy("development--grid", 0, "development", recipe(cfg, "Relative G"))
                checkpoint = store.load_checkpoint(result["unit_id"])
                return result, checkpoint
            finally:
                budget.close()

    with pytest.raises(StopRequested):
        run(tmp_path / "resume", stop_at=stop)
    recovered, a = run(tmp_path / "resume", resume=True)
    uninterrupted, b = run(tmp_path / "reference")
    compare = lambda r: [(m["n"], m["observations"], m["novel_mse"], m["base_mse"]) for m in r["metrics"]]
    assert compare(recovered) == compare(uninterrupted)
    assert recovered["stm_effective_dimension"] == uninterrupted["stm_effective_dimension"]
    assert a["stm_projector_steps"] == b["stm_projector_steps"] == len(recovered["fits"])
    assert torch.equal(a["stm_projector_sum"], b["stm_projector_sum"])
    assert torch.equal(a["learner"]["theta"], b["learner"]["theta"])
    assert a["retirements"] == b["retirements"]
