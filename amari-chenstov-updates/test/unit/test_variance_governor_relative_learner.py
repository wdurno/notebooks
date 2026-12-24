"""Real head-rank-one CPU chart checks with generated inputs, no datasets."""

from dataclasses import replace
import json
import math

import pytest
import torch

from mnist_experiment.fisher_memory.learner import FitSettings
from mnist_experiment.fisher_memory_grid_registration import learner as parent
from mnist_experiment.fisher_memory_stm_capacity import model as capacity
from mnist_experiment.fisher_memory_stm_capacity.core import bindings
from mnist_experiment.variance_governor_relative import learner, numerics
from src.representations import DiagonalFisher


@pytest.fixture(scope="module")
def case():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with bindings():
            model, layout = capacity.build_model(12, stm_config="head_r1", dtype=torch.float64)
            theta = layout.flatten_module(model, detach=True)
            ltm, stm = capacity.memory_indices(layout)
            gen = torch.Generator().manual_seed(19)
            images = torch.rand((2, 2, 84, 84), generator=gen, dtype=theta.dtype)
            targets = torch.randn((2, model.output_dim), generator=gen, dtype=theta.dtype)
            archive = DiagonalFisher(theta.new_full((len(ltm),), .1))
            anchor = theta[ltm] + .005
            settings = FitSettings(pi=.025, ridge_ratio=1., lambda_f=3.34056320604949,
                                   num_probes=2, max_iter=3, max_eval=8, chunk_size=1)
            call = (model, layout, theta, images[:1], targets[:1], images[1:], targets[1:],
                    theta.new_tensor([.25]), archive, anchor, "fd_replay_ewc", settings, 31)
            yield call, ltm, stm
    finally:
        torch.set_num_threads(threads)


def test_controls_skip_forecast_and_frozen_keeps_stm_with_full_fd(case, monkeypatch):
    call, ltm, stm = case
    def forbidden(*args, **kwargs):
        pytest.fail("this policy must not compute a forecast or basis")
    monkeypatch.setattr(learner, "forecast_exact", forbidden)
    monkeypatch.setattr(learner, "input_basis", forbidden)
    original, _ = parent.prepare_objective(*call)
    seen = []
    def observer(accepted, objective, metadata, diagnostics):
        candidate = accepted.requires_grad_()
        actual, parts = objective(candidate)
        expected, parent_parts = original(candidate)
        assert torch.equal(actual, expected)
        for key in parts:
            assert torch.equal(parts[key], parent_parts[key])
        a, = torch.autograd.grad(actual, candidate)
        b, = torch.autograd.grad(expected, candidate)
        assert torch.equal(a, b)
        assert metadata["fd_active"] and metadata["stm_dimension"] == 108
        assert metadata["fd_perturbation_norm"] == pytest.approx(call[11].fd_step * math.sqrt(108))
        assert parts["weighted_auxiliary"] > 0 and parts["ewc"] > 0
        seen.append(True)

    frozen, diagnostics = learner.fit(*call, policy="Frozen", inspect=True, objective_observer=observer)
    assert seen == [True]
    assert torch.equal(frozen[stm], call[2][stm])
    assert not torch.equal(frozen[ltm], call[2][ltm])
    assert diagnostics["governor_stm_selected"] == 0
    assert diagnostics["governor_factor_a_motion"] == diagnostics["governor_factor_b_motion"] == 0.
    assert diagnostics["fd_branch_presentations"] > 0

    reference_call = (*call[:10], "replay_ewc", replace(call[11], ridge_ratio=math.sqrt(10)), call[12])
    for policy, args, c_s in (("R", reference_call, math.sqrt(10)), ("F", call, 1.)):
        expected, expected_diagnostics = parent.fit_step(*args)
        actual, diagnostics = learner.fit(*args, policy=policy, c_s=c_s, inspect=True)
        assert torch.equal(actual, expected)
        assert diagnostics["final_objective"] == expected_diagnostics["final_objective"]
        assert diagnostics["governor_stm_selected"] == 108
        assert diagnostics["governor_forecast_seconds"] == diagnostics["governor_basis_seconds"] == 0.
        assert diagnostics["fd_active"] == (policy == "F")
        assert "_stm_projector" not in diagnostics


def test_relative_full_endpoint_has_exact_incumbent_parity(case):
    call, _, _ = case
    incumbent, incumbent_info = learner.fit(*call, policy="F")
    full, info = learner.fit(*call, policy="Relative G", rho=1.)
    assert info["governor_stm_selected"] == 108
    assert torch.equal(incumbent, full)
    assert info["final_objective"] == incumbent_info["final_objective"]
    assert info["governor_ceiling"] == max(info["governor_frozen_variance"], info["governor_all_open_variance"])
    assert info["governor_forecast_seconds"] >= info["governor_basis_seconds"] > 0.
    assert "_stm_projector" not in info


def test_cold_start_k8_matches_real_relative_chart_and_is_label_independent(case, monkeypatch):
    call, _, stm = case
    forecast = numerics.forecast_exact(*call[:4], call[5], call[8], call[11], 1.)
    caps, variances = forecast["caps"], forecast["variances"]
    v0, v8, full = variances[0], variances[caps.index(8)], variances[-1]
    next_variance = min(v for k, v in zip(caps, variances) if k > 8)
    assert v0 <= v8 < next_variance <= full
    rho = ((v8 + next_variance) / 2 - v0) / (full - v0)

    with monkeypatch.context() as patch:
        def forbidden(*args, **kwargs):
            pytest.fail("K8 must not compute a variance forecast")
        patch.setattr(learner, "forecast_exact", forbidden)
        fixed, fixed_info = learner.fit(*call, policy="K8", inspect=True)
    relative, rel_info = learner.fit(*call, policy="Relative G", rho=rho)
    assert rel_info["governor_stm_selected"] == fixed_info["governor_stm_selected"] == 8
    assert rel_info["governor_tie_at_cutoff"] and fixed_info["governor_tie_at_cutoff"]
    assert fixed_info["governor_forecast_seconds"] == 0.
    assert "governor_cap_variances" not in fixed_info
    assert torch.equal(fixed, relative)
    projector = rel_info.pop("_stm_projector")
    assert torch.equal(projector, fixed_info.pop("_stm_projector"))
    assert projector.dtype == torch.float64 and projector.device.type == "cpu"
    expected = torch.zeros_like(projector)
    expected[54:62, 54:62] = torch.eye(8, dtype=projector.dtype)
    assert torch.equal(projector, expected)
    delta = (relative - call[2])[stm]
    assert torch.equal(projector @ delta, delta) and delta.norm() > 0
    assert rel_info["governor_factor_a_motion"] == 0 and rel_info["governor_factor_b_motion"] > 0
    json.dumps(rel_info, allow_nan=False)

    changed_call = (*call[:4], call[4] + 2., *call[5:])
    changed, changed_info = learner.fit(*changed_call, policy="Relative G", rho=rho)
    assert torch.equal(projector, changed_info.pop("_stm_projector"))
    for key in ("governor_cap_variances", "governor_stm_selected", "governor_ceiling"):
        assert changed_info[key] == rel_info[key]
    assert not torch.equal(changed, relative)

    # B movement makes A visible to the refreshed Fisher; it wasn't deleted.
    refreshed = numerics.input_basis(*call[:2], relative, call[3])
    top = refreshed["basis"][:, :8]
    assert float(top[:54].norm()) > 0


def test_real_cold_start_prefix_is_invariant_to_tied_solver_gauge(case, monkeypatch):
    call, _, _ = case
    original = numerics.input_basis(*call[:4])["basis"][:, :8]
    gen = torch.Generator().manual_seed(13)
    gauges = [torch.linalg.qr(torch.randn((54, 54), generator=gen, dtype=torch.float64))[0]
              for _ in range(2)]
    eigh = torch.linalg.eigh
    def rotated(matrix):
        values, vectors = eigh(matrix)
        vectors[:, :54] = -(vectors[:, :54] @ gauges[0])
        vectors[:, 54:] = vectors[:, 54:] @ gauges[1]
        return values, vectors
    monkeypatch.setattr(torch.linalg, "eigh", rotated)
    prefix = numerics.input_basis(*call[:4])["basis"][:, :8]
    torch.testing.assert_close(prefix @ prefix.mT, original @ original.mT, rtol=0, atol=1e-13)
