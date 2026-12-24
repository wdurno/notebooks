"""CPU oracles for relative selection and exact joint covariance."""

import math

import pytest
import torch

from mnist_experiment.fisher_memory.learner import FitSettings
from mnist_experiment.variance_governor_relative import numerics
from src.representations import LowRankDiagonalFisher


@pytest.mark.parametrize("rho, expected", [(0., 4), (.25, 8), (.6, 8), (1., 108)])
def test_largest_feasible_cap_for_nonmonotone_variance_and_guard_cancellation(rho, expected):
    caps = [8, 0, 108, 2, 4, 16]
    variances = [2.5, 2., 4., 5., 1., 4.5]
    result = numerics.select_relative(caps, variances, rho)
    assert result["index"] == caps.index(expected)
    assert result["dimension"] == expected
    assert result["ceiling"] == 2 + rho * 2
    # The guard cancels algebraically, including when products would overflow.
    for safety in (1e-308, 3., 1e308):
        assert numerics.select_relative(caps, variances, rho, safety) == result


@pytest.mark.parametrize("full", [1., 2.])
def test_decreasing_or_flat_endpoint_admits_full_even_at_zero_allowance(full):
    result = numerics.select_relative([0, 8, 108], [2., 3., full], 0.)
    assert result["dimension"] == 108
    assert result["nonpositive_spread"] and result["spread"] == 0
    assert result["ceiling"] == 2.


def test_zero_allowance_allows_exactly_neutral_nonzero_prefix():
    result = numerics.select_relative([0, 8, 16, 108], [1., 1., math.nextafter(1., 2.), 2.], 0.)
    assert result["dimension"] == 8
    assert result["roundoff_tolerance"] == 0
    assert result["boundary_tie_count"] == 3


@pytest.mark.parametrize("baseline", [1e-100, 1., 1e100])
def test_near_flat_positive_spread_is_not_erased_by_tolerance_or_ceiling_rounding(baseline):
    midpoint = math.nextafter(baseline, math.inf)
    full = math.nextafter(midpoint, math.inf)
    choose = lambda rho: numerics.select_relative([0, 8, 108], [baseline, midpoint, full], rho)
    assert choose(0.)["dimension"] == choose(.49)["dimension"] == 0
    assert choose(.51)["dimension"] == choose(math.nextafter(1., 0.))["dimension"] == 8
    assert choose(1.)["dimension"] == 108
    assert choose(1.)["ceiling"] == full
    assert choose(.49)["boundary_tie_count"] == 3
    assert not choose(.49)["nonpositive_spread"]


def test_roundoff_slack_and_its_selection_sensitivity_are_reported():
    result = numerics.select_relative([0, 8, 108], [1., math.nextafter(1.5, 2.), 2.], .5)
    assert result["dimension"] == 8 and result["strict_dimension"] == 0
    assert result["boundary_tie_count"] == 1
    assert result["roundoff_tolerance"] > 0
    result = numerics.select_relative([0, 8, 108], [1., -1e-16, 2.], 0.)
    assert result["negative_variances_clipped"] == 1 and result["dimension"] == 8


@pytest.mark.parametrize("caps, variances, rho, safety", [
    ([8, 108], [1., 2.], .5, 1.), ([0, 0], [1., 2.], .5, 1.),
    ([0, 1], [1.], .5, 1.), ([0, 1.5], [1., 2.], .5, 1.),
    ([0, 1], [1., -1e-5], 1., 1.), ([0, 1], [1., math.nan], .5, 1.),
    ([0, 1], [1., math.inf], .5, 1.), ([0, 1], [1., 2.], True, 1.),
    ([0, 1], [1., 2.], -1., 1.), ([0, 1], [1., 2.], 1.01, 1.),
    ([0, 1], [1., 2.], math.nan, 1.), ([0, 1], [1., 2.], None, 1.),
    ([0, 1], [1., 2.], .5, 0.), ([0, 1], [1., 2.], .5, math.inf),
])
def test_invalid_input_is_a_defect_not_a_frozen_fallback(caps, variances, rho, safety):
    with pytest.raises(ValueError):
        numerics.select_relative(caps, variances, rho, safety)


@pytest.mark.parametrize("replay", [False, True])
def test_exact_forecast_matches_dense_covariance_using_one_joint_solve(monkeypatch, replay):
    ltm, stm = torch.tensor([2, 0]), torch.tensor([1, 3])
    theta = torch.zeros(4, dtype=torch.float64)
    rng = torch.Generator().manual_seed(6)
    new = torch.randn((3, 2, 4), generator=rng, dtype=theta.dtype)
    old = torch.randn((2 if replay else 0, 2, 4), generator=rng, dtype=theta.dtype)
    archive = LowRankDiagonalFisher(theta.new_tensor([[.5], [-.2]]), theta.new_tensor([.3, .7]))
    settings = FitSettings(pi=.4, ridge_ratio=.7)
    c_s = 1.5
    monkeypatch.setattr(numerics, "memory_indices", lambda _: (ltm, stm))
    jacobian_calls, solve_calls = [], []
    def known_jacobians(model, layout, parameter, inputs, check):
        jacobian_calls.append(inputs)
        return inputs
    monkeypatch.setattr(numerics, "jacobians", known_jacobians)
    solve = numerics.joint_responses
    def recorded_solve(diagonal, factor, ltm, stm, basis, rhs, caps, check):
        solve_calls.append(rhs.clone())
        return solve(diagonal, factor, ltm, stm, basis, rhs, caps, check)
    monkeypatch.setattr(numerics, "joint_responses", recorded_solve)

    state = torch.random.get_rng_state().clone()
    measured = numerics.forecast_exact(None, None, theta, new, old, archive, settings, c_s)
    assert torch.equal(state, torch.random.get_rng_state())
    assert len(jacobian_calls) == 2 and jacobian_calls[0] is new and jacobian_calls[1] is old
    assert len(solve_calls) == 1 and solve_calls[0].shape == (6, 4)
    assert measured["covariance_method"] == "exact_gaussian"

    weight = .5 if replay else 1.
    jn, jr = new.flatten(0, 1), old.flatten(0, 1)
    new_fisher = jn.mT @ jn / (4 * len(new))
    metric = weight * new_fisher + (.5 * jr.mT @ jr / (4 * len(old)) if replay else 0.)
    covariance = new_fisher * weight**2 / len(new)
    omega = (1-settings.pi) / settings.pi
    prior = archive.to_dense()
    ridge = theta.new_full(theta.shape, settings.ridge_ratio)
    ridge[stm] = c_s
    hessian = metric + torch.diag(omega * prior.diag().mean() * ridge)
    hessian[ltm[:, None], ltm] += omega * prior
    for k, variance in zip(measured["caps"], measured["variances"]):
        chart = theta.new_zeros((4, len(ltm)+k))
        chart[ltm, torch.arange(len(ltm))] = 1.
        chart[stm, len(ltm):] = measured["basis"][:, :k]
        response = chart @ torch.linalg.solve(chart.mT @ hessian @ chart, chart.mT)
        expected = (metric @ response @ covariance @ response.mT).trace()
        assert variance == pytest.approx(float(expected), rel=2e-12)
    assert measured["variances"][0] > 0
    assert max(measured["solve_residuals"]) < 1e-10
