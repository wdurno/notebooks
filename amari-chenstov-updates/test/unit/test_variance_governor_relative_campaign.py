import copy

import pytest
import torch

from mnist_experiment.variance_governor_relative.analysis import analyze
from mnist_experiment.variance_governor_relative.config import POLICIES, RHO_GRID, SEED, configuration
from mnist_experiment.variance_governor_relative.run import candidate, choose
from mnist_experiment.variance_governor_relative.runner import ExposureStore, TreatmentStore, occupation


def row(policy="F", replica=0, n=3, budget_risk=4., k=108):
    return dict(policy=policy, replica=replica, N=n, partition="confirmation", valid=True,
        plan_hash=f"p{replica}", asset_id=f"a{replica}", layout_hash="same",
        fits=[dict(seed=j, selected_replay_ids=[j], governor_stm_selected=k) for j in range(n)],
        metrics=[dict(n=j, novel_mse=5 - .2*j, base_mse=2., observations=10*j,
            learning_seconds=float(j)) for j in range(n + 1)],
        novel_auc=budget_risk, learning_seconds=float(n))


def test_fixed_rotating_frozen_effective_dimension():
    first = torch.diag(torch.tensor([1.] * 8 + [0.] * 100, dtype=torch.float64))
    shifted = first.roll(8, dims=0).roll(8, dims=1)
    assert occupation(first * 12)[0] == 8.
    assert occupation(first + shifted)[0] == 16.
    assert occupation(torch.zeros_like(first)) == (0., [0.] * 9)
    assert occupation(torch.eye(108, dtype=torch.float64)) == (108., [6.] * 9)


def test_checkpoint_exposure_is_updated_on_live_candidate_before_shallow_copy():
    class Memory:
        def save_checkpoint(self, unit, state, **_):
            self.saved = copy.deepcopy(state)
    backend = Memory()
    treated = TreatmentStore(backend, "K8", "K8", None)
    store = ExposureStore(treated)
    p = torch.diag(torch.tensor([1.] * 8 + [0.] * 100, dtype=torch.float64))
    live = dict(next_segment=1, fit_records=[dict(step=0, stm_b_motion=.5)])
    treated.pending = (0, p)
    store.save_checkpoint("trajectory-x", live)
    assert live["first_stm_b_update"] == 0
    assert live["stm_projector_steps"] == backend.saved["stm_projector_steps"] == 1
    assert treated.pending is None
    live = dict(live, next_segment=2, fit_records=[*live["fit_records"], dict(step=1)])
    treated.pending = (1, p)
    store.save_checkpoint("trajectory-x", live)
    assert live["fit_records"][-1]["stm_effective_dimension"] == 8.
    assert torch.equal(live["stm_projector_sum"], 2 * p)
    treated.pending = (1, p)
    with pytest.raises(ValueError, match="skipped or repeated"):
        store.save_checkpoint("trajectory-x", live)


def test_calibration_compares_matched_prefix_and_prefers_occupancy_within_se():
    base = row(n=3)
    base["metrics"][3]["base_mse"] = 100.
    a = row("Relative G", n=2, k=8)
    assert candidate([a], {0: base}, .20)["violation"] == 0.
    values = [dict(rho=.2, risk=4., replica_risks=[4., 4.], seconds=1., violation=0., partial_2_16=0.),
              dict(rho=.1, risk=4.05, replica_risks=[3.9, 4.2], seconds=2., violation=0., partial_2_16=1.)]
    assert choose(values)["rho"] == .1
    values[1]["violation"] = .001
    assert choose(values)["rho"] == .2


def test_fresh_analysis_checks_pairing_and_keeps_historical_rows_out():
    rows = [row(p) for p in POLICIES]
    rows.append(dict(row("Absolute G"), partition="historical"))
    a = analyze(rows, draws=4, partial=False)
    assert a["n_fresh_paths"] == 5 and len(a["comparisons"]) == 10
    c = a["comparisons"]["F->Relative G"]
    assert c["n_pairs"] == 1 and c["auc_gain"]["ci"] is None
    assert c["efficiency"]["point"]["incremental_grids_saved"] == 0.
    rows[2]["fits"][0]["selected_replay_ids"] = [1, 2]
    with pytest.raises(ValueError, match="share data"):
        analyze(rows, partial=False)


def test_new_seed_families():
    cfg = configuration(smoke=True, device="cpu")
    assert cfg.seed == SEED
    assert cfg.seed_for("development--grid", 0, "stream") != cfg.seed_for("confirmation--grid", 0, "stream")
    assert RHO_GRID == (.05, .10, .20, .30, .50)
