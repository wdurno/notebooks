"""CPU dense and nonlinear oracles for Plan 20 Fix 1 joint STM governance."""

from dataclasses import replace
import math

import pytest
import torch
from torch import nn

from mnist_experiment.fisher_memory.learner import FitSettings, StopRequested, _bounded_solve
from mnist_experiment.fisher_memory_grid_registration import curvature, learner as parent
from mnist_experiment.variance_governor import numerics as inherited_numerics
from mnist_experiment.variance_governor_stm import learner, numerics
from mnist_experiment.variance_governor_stm.config import component_seed
from src.parameters import ParameterLayout
from src.representations import LowRankDiagonalFisher


@pytest.fixture(scope="module", autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def generator(seed=23):
    return torch.Generator(device="cpu").manual_seed(seed)


def chart(dimension, ltm, stm, basis, k):
    result = basis.new_zeros((dimension, len(ltm) + k))
    result[ltm, torch.arange(len(ltm))] = 1
    result[stm, len(ltm):] = basis[:, :k]
    return result


def dense_response(matrix, projection, rhs):
    block = projection.mT @ matrix @ projection
    return torch.linalg.solve(block, projection.mT @ rhs.mT).mT @ projection.mT


def fisher(jacobian):
    rows = jacobian.reshape(-1, jacobian.shape[-1])
    return rows.mT @ rows / (4 * len(jacobian))


def random_system(seed=23, rank=3, draws=5):
    rng = generator(seed)
    diagonal = .4 + torch.rand(9, generator=rng, dtype=torch.float64)
    factor = .4 * torch.randn((9, rank), generator=rng, dtype=torch.float64)
    ltm = torch.tensor([6, 0, 8, 2])
    stm = torch.tensor([7, 1, 4, 3, 5])
    basis, _ = torch.linalg.qr(torch.randn((5, 5), generator=rng, dtype=torch.float64))
    rhs = torch.randn((draws, 9), generator=rng, dtype=torch.float64)
    return diagonal, factor, ltm, stm, basis, rhs


@pytest.mark.parametrize("seed", [3, 42])
@pytest.mark.parametrize("rank", [0, 2, 11])
@pytest.mark.parametrize("draws", [1, 7])
def test_joint_responses_match_dense_restricted_blocks_for_every_rhs(seed, rank, draws):
    arguments = random_system(seed, rank, draws)
    diagonal, factor, ltm, stm, basis, rhs = arguments
    originals = [value.clone() for value in arguments]
    matrix = torch.diag(diagonal) + factor @ factor.mT
    caps = [5, 0, 2, 1, 4]
    calls = []
    responses, residuals = numerics.joint_responses(*arguments, caps, lambda: calls.append(1))
    assert len(responses) == len(residuals) == len(calls) == len(caps)
    for k, response, residual in zip(caps, responses, residuals):
        projection = chart(len(diagonal), ltm, stm, basis, k)
        expected = dense_response(matrix, projection, rhs)
        torch.testing.assert_close(response, expected, rtol=2e-12, atol=2e-12)
        torch.testing.assert_close((response @ matrix - rhs) @ projection,
                                   torch.zeros((draws, len(ltm) + k), dtype=torch.float64),
                                   rtol=0, atol=2e-12)
        orthogonal = torch.eye(len(stm), dtype=basis.dtype) - basis[:, :k] @ basis[:, :k].mT
        torch.testing.assert_close(response[:, stm] @ orthogonal,
                                   torch.zeros((draws, len(stm)), dtype=torch.float64),
                                   rtol=0, atol=2e-12)
        assert math.isfinite(residual) and residual < 1e-10
        assert not response.requires_grad
    torch.testing.assert_close(responses[0], torch.linalg.solve(matrix, rhs.mT).mT,
                               rtol=2e-12, atol=2e-12)
    for before, after in zip(originals, arguments):
        assert torch.equal(before, after)


def test_joint_multiple_rhs_are_independent_linear_and_repeatable():
    diagonal, factor, ltm, stm, basis, rhs = random_system(draws=6)
    caps = [0, 2, 5]
    before = torch.random.get_rng_state().clone()
    first, residuals = numerics.joint_responses(diagonal, factor, ltm, stm, basis, rhs, caps)
    again, repeated_residuals = numerics.joint_responses(diagonal, factor, ltm, stm, basis, rhs, caps)
    permutation = torch.tensor([4, 0, 5, 1, 3, 2])
    permuted, _ = numerics.joint_responses(diagonal, factor, ltm, stm, basis, rhs[permutation], caps)
    combined, _ = numerics.joint_responses(diagonal, factor, ltm, stm, basis,
                                          (rhs[:1] + 2 * rhs[1:2]), caps)
    for i in range(len(caps)):
        assert torch.equal(first[i], again[i])
        torch.testing.assert_close(permuted[i], first[i][permutation], rtol=1e-13, atol=1e-13)
        torch.testing.assert_close(combined[i], first[i][:1] + 2 * first[i][1:2],
                                   rtol=1e-13, atol=1e-13)
    assert residuals == repeated_residuals
    assert torch.equal(before, torch.random.get_rng_state())


def test_within_selected_subspace_rotation_preserves_response():
    diagonal, factor, ltm, stm, basis, rhs = random_system()
    rotated = basis.clone()
    rotation, _ = torch.linalg.qr(torch.randn((2, 2), generator=generator(100), dtype=basis.dtype))
    rotated[:, :2] = rotated[:, :2] @ rotation
    first, _ = numerics.joint_responses(diagonal, factor, ltm, stm, basis, rhs, [2, 5])
    second, _ = numerics.joint_responses(diagonal, factor, ltm, stm, rotated, rhs, [2, 5])
    for expected, actual in zip(first, second):
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("replay", [False, True])
def test_joint_gaussian_covariance_and_metric_match_exact_dense_contraction(replay):
    rng = generator(81)
    jn = torch.randn((2, 3, 6), generator=rng, dtype=torch.float64)
    jr = torch.randn((2 if replay else 0, 3, 6), generator=rng, dtype=torch.float64)
    diagonal = .7 + torch.rand(6, generator=rng, dtype=torch.float64)
    factor = torch.randn((6, 4), generator=rng, dtype=torch.float64) / 3
    ltm, stm = torch.tensor([4, 0, 2]), torch.tensor([5, 1, 3])
    basis, _ = torch.linalg.qr(torch.randn((3, 3), generator=rng, dtype=torch.float64))
    weight = .5 if replay else 1.
    # Exact centered Gaussian second moments under the sample-covariance divisor.
    noise = torch.cat((torch.eye(6), -torch.eye(6))).double() * math.sqrt(11 / 2)
    rhs_factor = weight * jn.reshape(-1, 6).mT / (2 * len(jn))
    rhs = noise @ rhs_factor.mT
    responses, _ = numerics.joint_responses(diagonal, factor, ltm, stm, basis, rhs, [0, 1, 3])
    matrix = torch.diag(diagonal) + factor @ factor.mT
    metric = .5 * (fisher(jn) + fisher(jr)) if replay else fisher(jn)
    for k, response in zip([0, 1, 3], responses):
        projection = chart(6, ltm, stm, basis, k)
        operator = dense_response(matrix, projection, torch.eye(6, dtype=torch.float64)).mT
        expected_covariance = operator @ rhs_factor @ rhs_factor.mT @ operator.mT
        centered = response - response.mean(0)
        covariance = centered.mT @ centered / (len(noise) - 1)
        torch.testing.assert_close(covariance, expected_covariance, rtol=1e-12, atol=1e-13)
        variance = numerics.metric_values(centered, jn, jr).sum() / (len(noise) - 1)
        assert float(variance) == pytest.approx(float(torch.trace(metric @ expected_covariance)), rel=1e-12)
        if k == 0:
            assert response[:, stm].count_nonzero() == 0
            assert response[:, ltm].norm() > .1
            assert float(variance) > 0


def test_coupled_predictive_variance_includes_ltm_and_cross_terms():
    diagonal = torch.ones(2, dtype=torch.float64)
    factor = torch.ones((2, 1), dtype=torch.float64)
    ltm, stm, basis = torch.tensor([0]), torch.tensor([1]), torch.ones((1, 1), dtype=torch.float64)
    noise = torch.tensor([[-1.], [1.]], dtype=torch.float64) / math.sqrt(2)
    rhs = torch.cat((torch.zeros_like(noise), noise), dim=1)
    responses, _ = numerics.joint_responses(diagonal, factor, ltm, stm, basis, rhs, [1])
    response = responses[0]
    jacobian = torch.tensor([[[2., 2.]]], dtype=torch.float64)
    total = float(numerics.metric_values(response, jacobian, jacobian[:0]).sum())
    stm_only = response.clone()
    stm_only[:, ltm] = 0
    incomplete = float(numerics.metric_values(stm_only, jacobian, jacobian[:0]).sum())
    assert total == pytest.approx(1 / 9, rel=1e-13)
    assert incomplete == pytest.approx(4 / 9, rel=1e-13)
    covariance = response.mT @ response
    assert float(2 * covariance[0, 1]) == pytest.approx(-4 / 9, rel=1e-13)
    assert float(covariance.diagonal().sum()) == pytest.approx(5 / 9, rel=1e-13)


def test_joint_zero_rhs_and_stop_callback():
    diagonal, factor, ltm, stm, basis, rhs = random_system()
    responses, residuals = numerics.joint_responses(diagonal, factor, ltm, stm, basis,
                                                   torch.zeros_like(rhs), [0, 2, 5])
    assert all(value.count_nonzero() == 0 for value in responses)
    assert all(value < 1e-10 for value in residuals)

    def stop():
        raise StopRequested("test cancellation")

    with pytest.raises(StopRequested):
        numerics.joint_responses(diagonal, factor, ltm, stm, basis, rhs, [0, 2], stop)


def quadratic(matrix, target, nonlinear=False):
    def objective(parameter):
        delta = parameter - target
        loss = .5 * delta @ matrix @ delta
        if nonlinear:
            loss = loss + .1 * delta.pow(4).sum()
        return loss, {"loss": loss}
    return objective


@pytest.mark.parametrize("nonlinear", [False, True])
@pytest.mark.parametrize("k", [0, 1, 2])
def test_reduced_solve_optimizes_selected_gradient_and_preserves_orthogonal_stm(k, nonlinear):
    diagonal, factor, ltm, stm, basis, _ = random_system(rank=2)
    matrix = torch.diag(diagonal) + factor @ factor.mT
    start = torch.linspace(-.3, .7, 9, dtype=torch.float64)
    saved = start.clone()
    target = torch.linspace(1., -.5, 9, dtype=torch.float64)
    objective = quadratic(matrix, target, nonlinear)
    cfg = FitSettings(max_iter=60, max_eval=120, tolerance_grad=1e-10, tolerance_change=1e-15)
    accepted, diagnostics = learner.reduced_solve(start, objective, cfg, ltm, stm, basis, k)
    parameter = accepted.clone().requires_grad_()
    gradient, = torch.autograd.grad(objective(parameter)[0], parameter)
    projection = chart(len(start), ltm, stm, basis, k)
    assert float((projection.mT @ gradient).abs().max()) < 2e-6
    assert float((accepted - start)[ltm].norm()) > .1
    orthogonal = torch.eye(len(stm), dtype=basis.dtype) - basis[:, :k] @ basis[:, :k].mT
    torch.testing.assert_close(orthogonal @ (accepted - start)[stm], torch.zeros(len(stm), dtype=basis.dtype),
                               rtol=0, atol=2e-13)
    assert float((orthogonal @ gradient[stm]).norm()) > .01
    if k == 0:
        assert torch.equal(accepted[stm], start[stm])
    if not nonlinear:
        expected = start + dense_response(matrix, projection, (matrix @ (target - start))[None])[0]
        torch.testing.assert_close(accepted, expected, rtol=0, atol=2e-6)
    assert diagnostics["objective_decrease"] > 0
    assert diagnostics["parameter_change_norm"] == pytest.approx(float((accepted - start).norm()))
    assert torch.equal(start, saved) and not accepted.requires_grad


@pytest.mark.parametrize("solver", ["lbfgs", "adam"])
@pytest.mark.parametrize("use_basis", [False, True])
def test_full_dimension_is_exact_parent_solver_parity(solver, use_basis):
    diagonal, factor, ltm, stm, basis, _ = random_system(rank=2)
    start = torch.linspace(-.5, .6, 9, dtype=torch.float64)
    objective = quadratic(torch.diag(diagonal) + factor @ factor.mT, -start, nonlinear=True)
    cfg = FitSettings(solver=solver, max_iter=6, max_eval=18, tolerance_grad=1e-10)
    expected, expected_diagnostics = _bounded_solve(start, objective, cfg, None)
    actual, diagnostics = learner.reduced_solve(start, objective, cfg, ltm, stm,
                                               basis if use_basis else None, len(stm))
    assert torch.equal(actual, expected)
    assert {key: value for key, value in diagnostics.items() if key != "solver_seconds"} == {
        key: value for key, value in expected_diagnostics.items() if key != "solver_seconds"}


class TinyModel(nn.Module):
    output_dim = 3

    def __init__(self):
        super().__init__()
        self.ltm = nn.Parameter(torch.tensor([.3, -.2], dtype=torch.float64))
        self.stm = nn.Parameter(torch.tensor([.4, -.1], dtype=torch.float64))


def tiny_prediction(model, layout, theta, images):
    signal = images[:, 0, 0, 0]
    first = theta[0] * (1 + theta[2].square()) * signal + theta[1] * theta[3]
    second = theta[1] * signal + theta[0] * theta[3].square() + theta[2]
    third = theta[0] * theta[2] + .5 * theta[1] * theta[3] * signal
    return torch.stack((first, second, third), dim=1)


@pytest.fixture
def tiny_case(monkeypatch):
    def indices(layout):
        return torch.tensor([0, 1]), torch.tensor([2, 3])

    for module in (parent, curvature, learner, numerics):
        monkeypatch.setattr(module, "memory_indices", indices)
    for module in (parent, curvature, numerics, inherited_numerics):
        monkeypatch.setattr(module, "flat_prediction", tiny_prediction)
    model = TinyModel()
    layout = ParameterLayout.from_module(model)
    images = torch.zeros((3, 2, 84, 84), dtype=torch.float64)
    images[:, 0, 0, 0] = torch.tensor([1., -.7, .4], dtype=torch.float64)
    return dict(model=model, layout=layout, theta=layout.flatten_module(model, detach=True),
        new_x=images[:2], replay_x=images[2:], new_y=torch.ones((2, 3), dtype=torch.float64),
        replay_y=torch.full((1, 3), -.2, dtype=torch.float64), ages=torch.tensor([.25]),
        fisher=LowRankDiagonalFisher(torch.tensor([[.2], [-.3]], dtype=torch.float64),
                                    torch.tensor([.7, 1.2], dtype=torch.float64)),
        anchor=torch.tensor([.2, -.4], dtype=torch.float64), condition="fd_replay_ewc",
        settings=FitSettings(pi=.4, ridge_ratio=.6, lambda_f=1.5, num_probes=2,
                             fd_step=.01, max_iter=8, max_eval=20, chunk_size=1), seed=25)


def objective_arguments(case):
    return tuple(case[key] for key in ("model", "layout", "theta", "new_x", "new_y",
        "replay_x", "replay_y", "ages", "fisher", "anchor", "condition", "settings", "seed"))


@pytest.mark.parametrize("c_s", [.15, .6, 2.4])
def test_split_ridge_matches_analytic_value_gradient_hessian_and_parent_terms(tiny_case, c_s):
    case = tiny_case
    objective, metadata = learner.prepare_objective(*objective_arguments(case), c_s=c_s)
    original, original_metadata = parent.prepare_objective(*objective_arguments(case))
    candidate = (case["theta"] + torch.tensor([.2, -.3, .4, -.5])).requires_grad_()
    value, parts = objective(candidate)
    original_value, original_parts = original(candidate)
    cfg = case["settings"]
    omega = (1 - cfg.pi) / cfg.pi
    scale = float(case["fisher"].to_dense().trace() / 2)
    dl, ds = candidate[:2] - case["anchor"], candidate[2:] - case["theta"][2:]
    expected_ridge = omega * scale / 2 * (cfg.ridge_ratio * dl.square().sum() + c_s * ds.square().sum())
    torch.testing.assert_close(parts["ridge"], expected_ridge, rtol=1e-13, atol=1e-13)
    ridge_gradient, = torch.autograd.grad(parts["ridge"], candidate, retain_graph=True)
    torch.testing.assert_close(ridge_gradient, omega * scale * torch.cat((cfg.ridge_ratio * dl, c_s * ds)),
                               rtol=1e-13, atol=1e-13)
    hessian = torch.autograd.functional.hessian(lambda parameter: objective(parameter)[1]["ridge"], candidate)
    expected_hessian = omega * scale * torch.diag(candidate.new_tensor([cfg.ridge_ratio] * 2 + [c_s] * 2))
    torch.testing.assert_close(hessian, expected_hessian, rtol=1e-13, atol=1e-13)
    torch.testing.assert_close(value - original_value, parts["ridge"] - original_parts["ridge"],
                               rtol=1e-12, atol=1e-13)
    for key in ("new_nll", "replay_nll", "data_loss", "ewc", "auxiliary", "weighted_auxiliary"):
        assert torch.equal(parts[key], original_parts[key])
    assert metadata["c_l"] == cfg.ridge_ratio and metadata["c_s"] == c_s
    assert {key: metadata[key] for key in original_metadata} == original_metadata
    if c_s == cfg.ridge_ratio:
        assert torch.equal(value, original_value)
        first, = torch.autograd.grad(value, candidate, retain_graph=True)
        second, = torch.autograd.grad(original_value, candidate)
        assert torch.equal(first, second)


def test_ltm_ridge_can_change_without_changing_stm_ridge(tiny_case):
    case = tiny_case
    candidate = (case["theta"] + .3).requires_grad_()
    gradients = []
    for c_l in (.3, 1.2):
        changed = dict(case, settings=replace(case["settings"], ridge_ratio=c_l))
        objective, _ = learner.prepare_objective(*objective_arguments(changed), c_s=.8)
        gradient, = torch.autograd.grad(objective(candidate)[1]["ridge"], candidate)
        gradients.append(gradient)
    torch.testing.assert_close(gradients[1][:2], 4 * gradients[0][:2], rtol=1e-13, atol=1e-13)
    torch.testing.assert_close(gradients[1][2:], gradients[0][2:], rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("k", [0, 1])
def test_reduced_chart_projects_every_objective_gradient_without_projecting_fd_probes(tiny_case, monkeypatch, k):
    case = tiny_case
    objective, metadata = learner.prepare_objective(*objective_arguments(case), c_s=.25)
    ltm, stm = torch.tensor([0, 1]), torch.tensor([2, 3])
    basis = torch.tensor([[.8, -.6], [.6, .8]], dtype=torch.float64)
    projection = chart(4, ltm, stm, basis, k)
    fixed = case["theta"].clone()
    trial = torch.linspace(-.15, .25, 2 + k, dtype=torch.float64)

    def inspect_solve(start, reduced, settings, check):
        assert torch.equal(start, torch.zeros_like(trial))
        assert settings is case["settings"]
        z = trial.clone().requires_grad_()
        full = (fixed + projection @ z.detach()).requires_grad_()
        reduced_value, reduced_parts = reduced(z)
        full_value, full_parts = objective(full)
        torch.testing.assert_close(reduced_value, full_value, rtol=0, atol=0)
        for key in ("data_loss", "ewc", "ridge", "weighted_auxiliary"):
            actual, = torch.autograd.grad(reduced_parts[key], z, retain_graph=True)
            gradient, = torch.autograd.grad(full_parts[key], full, retain_graph=True)
            torch.testing.assert_close(actual, projection.mT @ gradient, rtol=1e-12, atol=1e-12)
            for index in range(len(z)):
                perturbation = torch.zeros_like(z)
                perturbation[index] = 1e-5
                finite_difference = (reduced(z.detach() + perturbation)[1][key]
                    - reduced(z.detach() - perturbation)[1][key]) / 2e-5
                assert float(actual[index]) == pytest.approx(float(finite_difference), rel=2e-6, abs=2e-8)
        fd_gradient, = torch.autograd.grad(full_parts["weighted_auxiliary"], full)
        assert float(fd_gradient[ltm].norm()) > 1e-5 and float(fd_gradient[stm].norm()) > 1e-5
        assert metadata["stm_dimension"] == 2
        assert metadata["fd_perturbation_norm"] == pytest.approx(case["settings"].fd_step * math.sqrt(2))
        return trial.clone(), {}

    monkeypatch.setattr(learner, "_bounded_solve", inspect_solve)
    actual, diagnostics = learner.reduced_solve(case["theta"], objective, case["settings"],
                                               ltm, stm, basis, k)
    torch.testing.assert_close(actual, fixed + projection @ trial, rtol=0, atol=0)
    assert diagnostics["parameter_change_norm"] == pytest.approx(float(trial.norm()))
    assert torch.equal(fixed, case["theta"])


def run_forecast(case, *, c_s=.25, seed=301, draws=32, keep_responses=True):
    objective, _ = learner.prepare_objective(*objective_arguments(case), c_s=c_s)
    return numerics.forecast(case["model"], case["layout"], case["theta"], case["new_x"],
        case["new_y"], case["replay_x"], case["fisher"], case["settings"], objective,
        c_s, seed, draws=draws, caps=[0, 1, 2], keep_responses=keep_responses)


@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize("c_s", [.15, 1.8])
def test_forecast_joint_curvature_and_draws_match_dense_oracle_with_split_ridge(tiny_case, monkeypatch, replay, c_s):
    case = tiny_case
    if not replay:
        case = dict(case, replay_x=case["replay_x"][:0], replay_y=case["replay_y"][:0], ages=case["ages"][:0])
    captured = {}
    joint = numerics.joint_responses

    def record(diagonal, factor, ltm, stm, basis, rhs, caps, check):
        captured.update(diagonal=diagonal.clone(), factor=factor.clone(), ltm=ltm, stm=stm,
                        basis=basis.clone(), rhs=rhs.clone(), caps=list(caps))
        return joint(diagonal, factor, ltm, stm, basis, rhs, caps, check)

    monkeypatch.setattr(numerics, "joint_responses", record)
    forecast = run_forecast(case, c_s=c_s)
    jn, jr = forecast["jac_new"], forecast["jac_replay"]
    weight = .5 if replay else 1.
    expected = weight * fisher(jn) + (.5 * fisher(jr) if replay else 0)
    omega = (1 - case["settings"].pi) / case["settings"].pi
    archive = case["fisher"].to_dense()
    expected[:2, :2] += omega * archive
    ridge = omega * float(archive.trace() / 2) * expected.new_tensor([case["settings"].ridge_ratio] * 2 + [c_s] * 2)
    expected += torch.diag(ridge)
    actual = torch.diag(captured["diagonal"]) + captured["factor"] @ captured["factor"].mT
    torch.testing.assert_close(actual, expected, rtol=1e-13, atol=1e-13)
    for i, k in enumerate(forecast["caps"]):
        projection = chart(4, captured["ltm"], captured["stm"], forecast["basis"], k)
        dense = dense_response(expected, projection, captured["rhs"])
        torch.testing.assert_close(forecast["responses"][i], dense[:32] + dense[32:], rtol=1e-12, atol=1e-12)
        centered = dense[:32] - dense[:32].mean(0)
        variance = numerics.metric_values(centered, jn, jr).sum() / 31
        mean_motion = numerics.metric_values(dense[32:] + dense[:32].mean(0), jn, jr)[0]
        assert forecast["variances"][i] == pytest.approx(float(variance), rel=1e-12)
        assert forecast["mean_motion"][i] == pytest.approx(float(mean_motion), rel=1e-12)
    assert forecast["variances"][0] > 0
    assert max(forecast["solve_residuals"]) < 1e-10


def test_forecast_basis_and_shared_draws_are_label_independent_rng_isolated_and_repeatable(tiny_case, monkeypatch):
    case = tiny_case
    before = torch.random.get_rng_state().clone()
    saved = {key: value.clone() for key, value in case.items() if isinstance(value, torch.Tensor)}
    seeds = [component_seed(77, name) for name in ("governor_draws", "audit_forecast")]
    basis_calls = []
    spectral = numerics.spectral_basis

    def record(matrix):
        basis_calls.append(matrix.clone())
        return spectral(matrix)

    monkeypatch.setattr(numerics, "spectral_basis", record)
    first = run_forecast(case, seed=seeds[0])
    audit = run_forecast(case, seed=seeds[1], draws=64)
    again = run_forecast(case, seed=seeds[0])
    changed = run_forecast(dict(case, new_y=case["new_y"] + 3), seed=seeds[0])
    assert len(basis_calls) == 4
    for matrix in basis_calls[1:]:
        assert torch.equal(matrix, basis_calls[0])
    expected_stm_fisher = fisher(first["jac_new"][:, :, 2:])
    torch.testing.assert_close(basis_calls[0], expected_stm_fisher, rtol=1e-13, atol=1e-13)
    assert seeds[0] != seeds[1]
    assert torch.equal(before, torch.random.get_rng_state())
    for key, value in saved.items():
        assert torch.equal(case[key], value)
    assert first["variances"] == again["variances"] == changed["variances"]
    assert first["mean_motion"] == again["mean_motion"]
    for comparison in (audit, again, changed):
        assert torch.equal(first["basis"], comparison["basis"])
        assert torch.equal(first["eigenvalues"], comparison["eigenvalues"])
    for actual, repeated in zip(first["responses"], again["responses"]):
        assert torch.equal(actual, repeated)
    assert not torch.equal(first["responses"][-1], audit["responses"][-1][:32])


@pytest.mark.parametrize("draws", [0, 1])
def test_forecast_rejects_too_few_draws_instead_of_returning_nonfinite_moments(tiny_case, draws):
    with pytest.raises(ValueError):
        run_forecast(tiny_case, draws=draws)


@pytest.mark.parametrize("c_s",[.15,1.8])
def test_exact_gaussian_forecast_matches_dense_covariance_without_seed_noise(tiny_case,c_s):
    case=tiny_case
    objective,_=learner.prepare_objective(*objective_arguments(case),c_s=c_s)
    def measure(seed,draws):
        return numerics.forecast_exact(case["model"],case["layout"],case["theta"],case["new_x"],
            case["new_y"],case["replay_x"],case["fisher"],case["settings"],objective,c_s,seed,
            draws=draws,caps=[0,1,2],keep_responses=True)
    first,second=measure(123,8),measure(456,64)
    jn,jr=first["jac_new"],first["jac_replay"]
    new_fisher=fisher(jn)
    metric=.5*(new_fisher+fisher(jr))
    cfg=case["settings"]
    omega=(1-cfg.pi)/cfg.pi
    archive=case["fisher"].to_dense()
    H=metric.clone()
    H[:2,:2]+=omega*archive
    H+=torch.diag(omega*float(archive.trace()/2)*H.new_tensor([cfg.ridge_ratio]*2+[c_s]*2))
    noise_covariance=.5**2/len(jn)*new_fisher
    for i,k in enumerate(first["caps"]):
        projection=chart(4,torch.tensor([0,1]),torch.tensor([2,3]),first["basis"],k)
        Q=projection@torch.linalg.solve(projection.mT@H@projection,projection.mT)
        expected=float(torch.trace(metric@Q@noise_covariance@Q))
        assert first["variances"][i]==pytest.approx(expected,rel=2e-12,abs=1e-13)
        assert second["variances"][i]==pytest.approx(expected,rel=2e-12,abs=1e-13)
    assert first["covariance_method"]=="exact_gaussian"
    assert first["noise_basis_rows"]==len(jn)*jn.shape[1]
    assert first["monte_carlo_variances"]!=second["monte_carlo_variances"]
