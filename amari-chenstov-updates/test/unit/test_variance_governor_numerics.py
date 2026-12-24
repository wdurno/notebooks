"""Small CPU oracles for Plan 20's conditional response and restricted fits."""

import copy
from dataclasses import asdict
import json
import math
import random

import numpy as np
import pytest
import torch
from torch import nn

from mnist_experiment.fisher_memory.learner import FitSettings, StopRequested, _bounded_solve
from mnist_experiment.fisher_memory_grid_registration.curvature import gaussian_nll
from mnist_experiment.fisher_memory_grid_registration.learner import prepare_objective
from mnist_experiment.fisher_memory_stm_capacity import core, model as capacitymodel
from mnist_experiment.fisher_memory_stm_capacity.run import bindings
from mnist_experiment.variance_governor import audit, numerics
from mnist_experiment.variance_governor.config import component_seed
from mnist_experiment.variance_governor.learner import reduced_solve
from src.parameters import ParameterLayout, ParameterLayoutError


@pytest.fixture(scope="module", autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def generator(seed=23):
    return torch.Generator(device="cpu").manual_seed(seed)


def fisher(jacobian):
    return torch.einsum("noi,noj->ij", jacobian, jacobian) / (4 * len(jacobian))


def metric(jac_new, jac_replay):
    return fisher(jac_new) if not len(jac_replay) else .5 * (fisher(jac_new) + fisher(jac_replay))


def linear_case(*, replay=True):
    rng = generator()
    jn = torch.randn((3, 54, 3), generator=rng, dtype=torch.float64)
    jr = torch.randn((2 if replay else 0, 54, 3), generator=rng, dtype=torch.float64)
    weight = .5 if replay else 1.
    h = weight * fisher(jn).diagonal() + 2.
    if replay:
        h += .5 * fisher(jr).diagonal()
    return jn, jr, torch.tensor([.3, -1., .7], dtype=torch.float64), h


def objective_quadratic(matrix, target):
    def objective(theta):
        delta = theta - target
        loss = .5 * delta @ matrix @ delta
        return loss, {"quadratic": loss}
    return objective


def test_stable_mask_is_int64_and_ties_use_global_index():
    scores = torch.tensor([2., 3., 3., 3., 1.], dtype=torch.float64)
    assert numerics.stable_mask(scores, 2).tolist() == [1, 2]
    assert numerics.stable_mask(scores, 5).tolist() == [1, 2, 3, 0, 4]
    empty = numerics.stable_mask(scores, 0)
    assert empty.shape == (0,) and empty.dtype == torch.int64


@pytest.mark.parametrize("scores,k", [([1., float("nan")], 1),
    ([float("inf")], 0), ([1., 2.], -1), ([1., 2.], 3)])
def test_stable_mask_rejects_nonfinite_scores_and_invalid_caps(scores, k):
    with pytest.raises(ValueError):
        numerics.stable_mask(torch.tensor(scores), k)


def test_gaussian_negative_score_fisher_and_output_sum_normalization():
    jacobian = torch.arange(1., 109., dtype=torch.float64).reshape(54, 2) / 100
    theta = torch.tensor([.2, -.4], dtype=torch.float64, requires_grad=True)
    target = torch.linspace(-.7, .9, 54, dtype=torch.float64)
    prediction = jacobian @ theta
    value = gaussian_nll(prediction[None], target[None])[0]
    gradient, = torch.autograd.grad(value, theta)
    score = jacobian.mT @ (target - prediction.detach()) / 4
    torch.testing.assert_close(gradient, -score, rtol=1e-13, atol=1e-13)
    expected = (prediction.detach() - target).square().sum() / 8 + 27 * math.log(8 * math.pi)
    torch.testing.assert_close(value.detach(), expected)
    # Deterministic Gaussian second-moment quadrature: E[epsilon epsilon.T]=I.
    noise = torch.cat((torch.eye(54), -torch.eye(54))).double() * math.sqrt(54)
    scores = noise @ jacobian / 2
    integrated = scores.mT @ scores / len(scores)
    torch.testing.assert_close(integrated, jacobian.mT @ jacobian / 4, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("replay", [False, True])
def test_fixed_mask_gaussian_mc_matches_analytic_covariance_and_mean(replay):
    jn, jr, history, h = linear_case(replay=replay)
    result = numerics.response_draws(jn, jr, history, h, [0, 2, 3], 6000, 71,
        fixed_indices=torch.arange(3), keep_responses=True)
    weight = .5 if replay else 1.
    covariance_g = weight**2 * fisher(jn) / len(jn)
    M = metric(jn, jr)
    for index, cap in enumerate(result["caps"]):
        Q = torch.diag(torch.cat((1 / h[:cap], torch.zeros(3-cap, dtype=h.dtype))))
        covariance_d = Q @ covariance_g @ Q
        exact = float(torch.trace(M @ covariance_d))
        assert result["fixed_variance"][index] == pytest.approx(exact, rel=.06, abs=1e-14)
    assert result["variances"][0] == result["mean_motion"][0] == 0.
    full = result["responses"][-1]
    centered = full - full.mean(0)
    empirical = centered.mT @ centered / (len(full)-1)
    Q = torch.diag(1 / h)
    torch.testing.assert_close(empirical, Q @ covariance_g @ Q, rtol=.2, atol=.0005)
    expected_mean = -history / h
    torch.testing.assert_close(full.mean(0), expected_mean, rtol=0, atol=.008)
    assert result["variances"][-1] == pytest.approx(result["fixed_variance"][-1], rel=1e-14)
    mean_metric = float(expected_mean @ M @ expected_mean)
    actual_mean_metric = float(full.mean(0) @ M @ full.mean(0))
    assert result["mean_motion"][-1] == pytest.approx(actual_mean_metric, rel=1e-14)
    radius = 6 * math.sqrt(float(torch.trace(M @ Q @ covariance_g @ Q)) / len(full))
    assert abs(actual_mean_metric - mean_metric) <= 2 * math.sqrt(mean_metric) * radius + radius**2


def test_metric_matches_dense_oracle_without_output_averaging():
    jn, jr, _, _ = linear_case()
    motions = torch.randn((7, 3), generator=generator(77), dtype=torch.float64)
    actual = numerics.metric_values(motions, jn, jr)
    expected = torch.einsum("qi,ij,qj->q", motions, metric(jn, jr), motions)
    torch.testing.assert_close(actual, expected, rtol=1e-13, atol=1e-13)
    incoming = numerics.metric_values(motions, jn, jr[:0])
    torch.testing.assert_close(incoming, torch.einsum("qi,ij,qj->q", motions, fisher(jn), motions))


def test_correlated_restricted_response_is_not_masked_full_inverse():
    H = torch.tensor([[2., 1.5], [1.5, 3.]], dtype=torch.float64)
    gradient = torch.tensor([1., -2.], dtype=torch.float64)
    active = torch.tensor([0])
    result = numerics.restricted_response(H, gradient, active)
    torch.testing.assert_close(result, torch.tensor([-.5, 0.], dtype=torch.float64))
    full_then_masked = -torch.linalg.solve(H, gradient) * torch.tensor([1., 0.])
    assert not torch.allclose(result, full_then_masked)
    torch.testing.assert_close(result[active], -gradient[active] / H.diagonal()[active])
    both = numerics.restricted_response(H, gradient, torch.arange(2))
    assert not torch.allclose(both, -gradient / H.diagonal())
    torch.testing.assert_close(H @ both, -gradient)
    assert numerics.restricted_response(H, gradient, active[:0]).count_nonzero() == 0


def test_search_charges_orthogonal_columns_but_parallel_columns_share_noise():
    orthogonal = torch.zeros((1, 54, 4), dtype=torch.float64)
    orthogonal[0, :4] = 2 * torch.eye(4, dtype=torch.float64)
    parallel = torch.zeros_like(orthogonal)
    parallel[0, 0] = 2.
    empty = orthogonal[:0]
    history, h = torch.zeros(4, dtype=torch.float64), torch.ones(4, dtype=torch.float64)
    search = numerics.response_draws(orthogonal, empty, history, h, [1], 10000, 112,
                                   fixed_indices=torch.arange(4))
    shared = numerics.response_draws(parallel, empty, history, h, [1], 10000, 112,
                                   fixed_indices=torch.arange(4))
    assert search["variances"][0] > 2 * search["fixed_variance"][0]
    assert shared["variances"][0] == pytest.approx(shared["fixed_variance"][0], rel=1e-14)
    assert shared["variances"][0] == pytest.approx(1., rel=.05)


def test_history_gradient_changes_search_variance_but_not_fixed_mask_variance():
    jn = torch.zeros((1, 54, 3), dtype=torch.float64)
    jn[0, :3] = 2 * torch.eye(3, dtype=torch.float64)
    h = torch.ones(3, dtype=torch.float64)
    zero = numerics.response_draws(jn, jn[:0], torch.zeros_like(h), h, [1], 4000, 54,
                                fixed_indices=torch.arange(3))
    history = numerics.response_draws(jn, jn[:0], torch.tensor([9., 0., 0.]), h, [1], 4000, 54,
                                   fixed_indices=torch.arange(3))
    assert history["fixed_variance"][0] == pytest.approx(zero["fixed_variance"][0], rel=1e-13)
    assert history["variances"][0] > zero["variances"][0] + 10
    assert history["mean_motion"][0] > 1


def test_cap_selection_checks_every_nonmonotone_candidate():
    forecast = dict(caps=[0, 8, 32, 128, 512], variances=[0., .2, 3., .05, 2.])
    assert numerics.choose_cap(forecast, .1) == 3
    assert numerics.choose_cap(forecast, .1, safety=4) == 0
    assert numerics.choose_cap(forecast, 0.) == 0


@pytest.mark.parametrize("ceiling,safety", [(-1., 1.), (float("nan"), 1.),
    (float("inf"), 1.), (1., .5), (1., float("nan"))])
def test_cap_selection_rejects_invalid_budget(ceiling, safety):
    with pytest.raises(ValueError):
        numerics.choose_cap(dict(caps=[0], variances=[0.]), ceiling, safety)


def test_response_draws_rejects_bad_curvature_and_too_few_draws():
    jn, jr, history, h = linear_case()
    for bad in (h * 0, h * float("nan"), -h):
        with pytest.raises(ValueError):
            numerics.response_draws(jn, jr, history, bad, [0, 3], 8, 3)
    with pytest.raises(ValueError):
        numerics.response_draws(jn, jr, history, h, [0, 3], 1, 3)
    with pytest.raises(ValueError):
        numerics.response_draws(jn, jr, history, h, [-1, 3], 8, 3)


@pytest.mark.parametrize("bad_input", ["incoming_jacobian", "replay_jacobian", "history_gradient"])
def test_response_draws_rejects_nonfinite_jacobians_and_history(bad_input):
    jn, jr, history, h = linear_case()
    contaminated = {"incoming_jacobian": jn, "replay_jacobian": jr,
                    "history_gradient": history}[bad_input]
    contaminated.reshape(-1)[0] = float("nan")
    with pytest.raises(ValueError):
        numerics.response_draws(jn, jr, history, h, [0, 1, 3], 8, 3)


def test_pseudotarget_rng_is_named_deterministic_and_does_not_touch_inputs():
    jn, jr, history, h = linear_case()
    originals = [value.clone() for value in (jn, jr, history, h)]
    before = torch.random.get_rng_state().clone()
    seeds = [component_seed(17, name) for name in ("governor_draws", "audit_forecast", "audit_complete_fits")]
    assert len(set(seeds)) == 3
    result = numerics.response_draws(jn, jr, history, h, [0, 1, 3], 32, seeds[0], keep_responses=True)
    numerics.response_draws(jn, jr, history, h, [0, 1, 3], 128, seeds[1])
    again = numerics.response_draws(jn, jr, history, h, [0, 1, 3], 32, seeds[0], keep_responses=True)
    other = numerics.response_draws(jn, jr, history, h, [0, 1, 3], 32, seeds[2], keep_responses=True)
    assert torch.equal(before, torch.random.get_rng_state())
    for saved, value in zip(originals, (jn, jr, history, h)):
        torch.testing.assert_close(saved, value, rtol=0, atol=0)
    assert result["variances"] == again["variances"]
    for first, second in zip(result["responses"], again["responses"]):
        torch.testing.assert_close(first, second, rtol=0, atol=0)
    assert not torch.equal(result["responses"][-1], other["responses"][-1])


def test_exact_ten_label_categorical_enumeration_includes_reranking():
    angle = torch.arange(10, dtype=torch.float64) * (2 * math.pi / 10)
    J = torch.stack((angle.cos(), angle.sin()), dim=1)
    theta = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    probabilities = (J @ theta).softmax(0).detach()
    gradients = torch.stack([torch.autograd.grad(
        torch.nn.functional.cross_entropy((J @ theta)[None], torch.tensor([label])), theta)[0]
        for label in range(10)])
    scores = J - probabilities @ J
    torch.testing.assert_close(gradients, -scores, rtol=1e-14, atol=1e-14)
    F = J.mT @ (torch.diag(probabilities) - probabilities[:, None] * probabilities[None]) @ J
    torch.testing.assert_close(scores.mT @ (probabilities[:, None] * scores), F)
    torch.testing.assert_close(probabilities @ gradients, torch.zeros(2, dtype=theta.dtype), atol=1e-14, rtol=0)
    h = F.diagonal() + .1
    selected_responses = torch.zeros_like(gradients)
    fixed_responses = torch.zeros_like(gradients)
    for label, gradient in enumerate(gradients):
        selected = numerics.stable_mask(gradient.square() / h, 1)
        selected_responses[label, selected] = -gradient[selected] / h[selected]
        fixed_responses[label, 0] = -gradient[0] / h[0]
    def exact_variance(responses):
        centered = responses - probabilities @ responses
        return float(torch.einsum("q,qi,ij,qj->", probabilities, centered, F, centered))
    selected_variance = exact_variance(selected_responses)
    fixed_variance = exact_variance(fixed_responses)
    assert fixed_variance == pytest.approx(float(F[0, 0]**2 / h[0]**2))
    assert selected_variance > 1.5 * fixed_variance
    torch.testing.assert_close(probabilities @ selected_responses, torch.zeros(2, dtype=theta.dtype), atol=1e-14, rtol=0)


@pytest.mark.parametrize("solver", ["lbfgs", "adam"])
def test_all_open_is_exact_parent_accepted_step_parity(solver):
    start = torch.tensor([.4, -1., .7], dtype=torch.float64)
    H = torch.tensor([[2., .2, .1], [.2, 3., .5], [.1, .5, 1.]], dtype=start.dtype)
    objective = objective_quadratic(H, start.new_tensor([-1., 2., .5]))
    cfg = FitSettings(solver=solver, max_iter=6, max_eval=15, tolerance_grad=1e-10)
    parent, parent_diagnostics = _bounded_solve(start, objective, cfg, None)
    accepted, diagnostics = reduced_solve(start, objective, cfg, torch.arange(3))
    torch.testing.assert_close(accepted, parent, rtol=0, atol=0)
    assert {k: v for k, v in diagnostics.items() if k != "solver_seconds"} == {
        k: v for k, v in parent_diagnostics.items() if k != "solver_seconds"}


def test_empty_mask_commits_no_historical_only_motion_and_subset_is_stationary():
    start = torch.tensor([1., -2., .3], dtype=torch.float64)
    H = torch.tensor([[3., .7, .2], [.7, 2., .4], [.2, .4, 2.]], dtype=start.dtype)
    objective = objective_quadratic(H, start.new_tensor([-.5, 1., -1.]))
    cfg = FitSettings(max_iter=20, max_eval=40, tolerance_grad=1e-10, tolerance_change=1e-15)
    empty, diagnostics = reduced_solve(start, objective, cfg, torch.empty(0, dtype=torch.long))
    torch.testing.assert_close(empty, start, rtol=0, atol=0)
    assert diagnostics["objective_decrease"] == 0 and diagnostics["accepted_steps"] == 0
    selected = torch.tensor([2, 0])
    accepted, diagnostics = reduced_solve(start, objective, cfg, selected)
    assert accepted[1] == start[1]
    parameter = accepted.clone().requires_grad_()
    gradient, = torch.autograd.grad(objective(parameter)[0], parameter)
    assert gradient[selected].abs().max() < 1e-7
    assert gradient[1].abs() > .1
    assert diagnostics["objective_decrease"] > 0
    assert torch.equal(start, torch.tensor([1., -2., .3], dtype=start.dtype))


class TinyModel(nn.Module):
    output_dim = 54

    def __init__(self):
        super().__init__()
        self.ltm = nn.Parameter(torch.tensor([.3, -.2], dtype=torch.float64))
        self.stm = nn.Parameter(torch.tensor([.4, -.1], dtype=torch.float64))


def tiny_prediction(model, layout, theta, x):
    signal = x[:, 0, 0, 0]
    first = theta[0] * (1 + theta[2]**2) * signal + theta[1] * theta[3]
    second = theta[1] * signal + theta[0] * theta[3]**2 + theta[2]
    return torch.cat((torch.stack((first, second), dim=1),
        first[:, None].expand(-1, 52) * 0), dim=1)


@pytest.fixture
def tiny_snapshot(monkeypatch):
    def build(*args, **kwargs):
        model = TinyModel().to(device=kwargs.get("device", "cpu"), dtype=kwargs.get("dtype", torch.float64))
        return model, ParameterLayout.from_module(model)
    def indices(layout):
        return torch.tensor([0, 1]), torch.tensor([2, 3])
    monkeypatch.setattr(capacitymodel, "build_model", build)
    monkeypatch.setattr(capacitymodel, "memory_indices", indices)
    monkeypatch.setattr(capacitymodel, "flat_prediction", tiny_prediction)
    monkeypatch.setattr(numerics, "flat_prediction", tiny_prediction)
    model, layout = build()
    x = torch.zeros((2, 2, 84, 84), dtype=torch.float64)
    x[:, 0, 0, 0] = torch.tensor([1., -.7])
    cfg = FitSettings(pi=.5, ridge_ratio=.3, lambda_f=1.5, num_probes=2,
                      fd_step=.01, max_iter=8, max_eval=20, chunk_size=1)
    return dict(theta=layout.flatten_module(model, detach=True), new_x=x[:1],
        new_y=torch.ones((1, 54), dtype=torch.float64), replay_x=x[1:],
        replay_y=torch.full((1, 54), -.2, dtype=torch.float64), ages=torch.tensor([.25]),
        fisher=torch.diag(torch.tensor([.7, 1.2], dtype=torch.float64)),
        anchor=torch.tensor([.2, -.4], dtype=torch.float64), seed=25,
        settings=asdict(cfg), layout=layout.metadata(), selection_draws=8)


def frozen_objective(snapshot):
    model, layout = capacitymodel.build_model(0, dtype=snapshot["theta"].dtype)
    with bindings():
        objective, metadata = core.prepare_objective(model, layout, snapshot["theta"],
            snapshot["new_x"], snapshot["new_y"], snapshot["replay_x"], snapshot["replay_y"],
            snapshot["ages"], snapshot["fisher"], snapshot["anchor"], "fd_replay_ewc",
            snapshot["settings"], snapshot["seed"])
    return model, layout, objective, metadata


def test_reduced_complete_objective_fd_gradient_reaches_both_blocks(tiny_snapshot):
    snapshot = tiny_snapshot
    _, _, objective, metadata = frozen_objective(snapshot)
    parameter = snapshot["theta"].clone().requires_grad_()
    value, parts = objective(parameter)
    full_gradient, = torch.autograd.grad(value, parameter, retain_graph=True)
    fd_gradient, = torch.autograd.grad(parts["weighted_auxiliary"], parameter)
    assert metadata["fd_active"]
    assert fd_gradient[:2].norm() > 1e-5 and fd_gradient[2:].norm() > 1e-5
    active = torch.tensor([0, 2])
    z = parameter.detach()[active].clone().requires_grad_()
    reduced = lambda coordinates: objective(parameter.detach().index_copy(0, active, coordinates))[0]
    gradient, = torch.autograd.grad(reduced(z), z)
    torch.testing.assert_close(gradient, full_gradient[active], rtol=1e-13, atol=1e-13)
    for index in range(len(z)):
        perturbation = torch.zeros_like(z)
        perturbation[index] = 1e-5
        finite_difference = (reduced(z + perturbation) - reduced(z - perturbation)) / 2e-5
        assert float(gradient[index]) == pytest.approx(float(finite_difference.detach()), rel=1e-6, abs=1e-7)
    for index in (0, 2):
        perturbation = torch.zeros_like(parameter)
        perturbation[index] = 1e-5
        plus = objective(parameter.detach() + perturbation)[1]["weighted_auxiliary"]
        minus = objective(parameter.detach() - perturbation)[1]["weighted_auxiliary"]
        assert float(fd_gradient[index]) == pytest.approx(float((plus-minus)/2e-5), rel=1e-6, abs=1e-7)
    expected_auxiliary = parts["auxiliary"].detach().clone()
    trial_auxiliary = objective(parameter.detach().index_copy(0, active, z.detach()))[1]["auxiliary"]
    torch.testing.assert_close(expected_auxiliary, trial_auxiliary, rtol=0, atol=0)


def test_forecast_uses_complete_history_but_independent_cap_not_observed_labels(tiny_snapshot):
    snapshot = tiny_snapshot
    model, layout, objective, _ = frozen_objective(snapshot)
    def measured(target, obj):
        return numerics.forecast(model, layout, snapshot["theta"], snapshot["new_x"], target,
            snapshot["replay_x"], snapshot["replay_y"], snapshot["fisher"],
            FitSettings(**snapshot["settings"]), obj, 777, [0, 1, 4], draws=32)
    with bindings():
        first = measured(snapshot["new_y"], objective)
        altered = copy.deepcopy(snapshot)
        altered["new_y"] += 3
        _, _, other_objective, _ = frozen_objective(altered)
        second = measured(altered["new_y"], other_objective)
    assert first["variances"] == pytest.approx(second["variances"], rel=1e-12, abs=1e-12)
    torch.testing.assert_close(first["history_gradient"], second["history_gradient"], rtol=1e-12, atol=1e-12)
    assert not torch.allclose(first["incoming_gradient"], second["incoming_gradient"])


def test_audit_independent_read_only_branches_and_json_safe_result(tiny_snapshot):
    saved = copy.deepcopy(tiny_snapshot)
    torch_before = torch.random.get_rng_state().clone()
    python_before = random.getstate()
    numpy_before = np.random.get_state()
    first = audit.run_snapshot(tiny_snapshot, draws=4, forecast_draws=32)
    again = audit.run_snapshot(tiny_snapshot, draws=4, forecast_draws=32)
    assert first["selected_cap"] == 4 and first["objective_metadata"]["fd_active"]
    assert first["actual_variance"] > 0 and first["direct_predictive_variance"] > 0
    assert first["cheap_variance"] > 0 and first["ratio"] > 0
    assert first["cheap_variance"] == again["cheap_variance"]
    assert first["actual_variance"] == again["actual_variance"]
    assert len(set(first["seeds"].values())) == len(first["seeds"])
    assert all(fit["objective_decrease"] >= 0 for fit in first["fits"])
    assert first["correlated_small_mask"]["max_solve_relative_residual"] < 1e-10
    assert torch.equal(torch_before, torch.random.get_rng_state())
    assert python_before == random.getstate()
    numpy_after = np.random.get_state()
    assert numpy_before[0] == numpy_after[0] and np.array_equal(numpy_before[1], numpy_after[1])
    assert numpy_before[2:] == numpy_after[2:]
    for key, value in saved.items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(value, tiny_snapshot[key], rtol=0, atol=0)
        else:
            assert value == tiny_snapshot[key]
    json.dumps(first, allow_nan=False)


def test_empty_audit_has_no_motion_or_implicit_historical_fit(tiny_snapshot):
    result = audit.run_snapshot(tiny_snapshot, draws=3, forecast_draws=8, ceiling=0.)
    assert result["selected_cap"] == 0
    assert result["cheap_variance"] == result["actual_variance"] == result["direct_predictive_variance"] == 0.
    assert all(fit["selected_indices"] == [] and fit["accepted_steps"] == 0 for fit in result["fits"])


def test_dense_audit_zero_budget_and_open_limit(tiny_snapshot):
    snapshot=copy.deepcopy(tiny_snapshot)
    snapshot["policy"]="Dense"
    frozen=audit.run_snapshot(snapshot,draws=3,forecast_draws=8,ceiling=0.)
    assert frozen["cheap_variance"]==frozen["actual_variance"]==frozen["direct_predictive_variance"]==0.
    dense=audit.run_snapshot(snapshot,draws=3,forecast_draws=8,ceiling=1e20)
    snapshot["policy"]="B"
    parent=audit.run_snapshot(snapshot,draws=3,forecast_draws=8)
    assert dense["actual_variance"]==pytest.approx(parent["actual_variance"],rel=1e-12,abs=1e-14)


def test_complete_audit_restarts_every_branch_with_frozen_history_and_probes(tiny_snapshot, monkeypatch):
    original = audit.prepare_objective
    calls = []
    def observed(*args, **kwargs):
        calls.append(dict(theta=args[2].clone(), target=args[4].clone(),
            replay_target=args[6].clone(), ages=args[7].clone(), anchor=args[9].clone(),
            objective_seed=args[12]))
        return original(*args, **kwargs)
    monkeypatch.setattr(audit, "prepare_objective", observed)
    result = audit.run_snapshot(tiny_snapshot, draws=4, forecast_draws=8)
    assert len(calls) == 5
    theta = tiny_snapshot["theta"]
    model, layout = capacitymodel.build_model(0)
    baseline = tiny_prediction(model, layout, theta, tiny_snapshot["new_x"])
    rng = generator(result["seeds"]["complete_fits"])
    for call in calls:
        torch.testing.assert_close(call["theta"], theta, rtol=0, atol=0)
        torch.testing.assert_close(call["replay_target"], tiny_snapshot["replay_y"], rtol=0, atol=0)
        torch.testing.assert_close(call["ages"], tiny_snapshot["ages"].to(theta), rtol=0, atol=0)
        torch.testing.assert_close(call["anchor"], tiny_snapshot["anchor"], rtol=0, atol=0)
        assert call["objective_seed"] == tiny_snapshot["seed"]
    for call in calls[1:]:
        expected_target = baseline + 2 * torch.randn(baseline.shape, generator=rng, dtype=theta.dtype)
        torch.testing.assert_close(call["target"], expected_target, rtol=0, atol=0)
    assert not torch.equal(calls[1]["target"], calls[2]["target"])


def test_audit_frequency_does_not_change_real_fit_or_selection(tiny_snapshot):
    snapshot = tiny_snapshot
    _, _, objective, _ = frozen_objective(snapshot)
    cfg = FitSettings(**snapshot["settings"])
    active = torch.tensor([0, 2])
    before, _ = reduced_solve(snapshot["theta"], objective, cfg, active)
    first = audit.run_snapshot(snapshot, draws=3, forecast_draws=16, ceiling=.1)
    audit.run_snapshot(snapshot, draws=2, forecast_draws=8, ceiling=.1)
    last = audit.run_snapshot(snapshot, draws=3, forecast_draws=16, ceiling=.1)
    after, _ = reduced_solve(snapshot["theta"], objective, cfg, active)
    torch.testing.assert_close(before, after, rtol=0, atol=0)
    assert first["selected_cap"] == last["selected_cap"]
    assert first["selection"]["variances"] == last["selection"]["variances"]
    assert first["actual_variance"] == last["actual_variance"]


def test_audit_cancellation_and_layout_failure_leave_bindings_and_snapshot_intact(tiny_snapshot):
    saved = tiny_snapshot["theta"].clone()
    aliases = (prepare_objective.__globals__["flat_prediction"],
               prepare_objective.__globals__["memory_indices"])
    calls = 0
    def stop():
        nonlocal calls
        calls += 1
        return calls == 12
    with pytest.raises(StopRequested):
        audit.run_snapshot(tiny_snapshot, draws=3, forecast_draws=8, check=stop)
    assert aliases == (prepare_objective.__globals__["flat_prediction"],
                       prepare_objective.__globals__["memory_indices"])
    torch.testing.assert_close(saved, tiny_snapshot["theta"], rtol=0, atol=0)
    broken = dict(tiny_snapshot, layout={"total_numel": 4, "parameters": []})
    with pytest.raises(ParameterLayoutError):
        audit.run_snapshot(broken, draws=2, forecast_draws=8)


def test_small_correlated_audit_fixed_covariance_matches_gaussian_mc():
    jn, jr, history, h = linear_case()
    measurement = dict(jac_new=jn, jac_replay=jr, history_gradient=history, h=h,
        order=torch.arange(3), kappa=.5, numerical_floor=1e-12)
    result = audit._small_mask_audit(measurement, torch.eye(2, dtype=torch.float64),
        torch.tensor([0, 1]), FitSettings(pi=.4), 2, 3000, 345, lambda: None)
    assert result["mc_fixed_variance"] == pytest.approx(result["analytic_fixed_variance"], rel=.08)
    assert result["max_solve_relative_residual"] < 1e-12
    assert result["correlated_variance"] > 0 and result["diagonal_variance"] > 0
