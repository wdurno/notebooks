"""CPU dense oracles for the isolated correlated-H0 response probe."""

import copy
from dataclasses import replace

import pytest
import torch

from mnist_experiment.fisher_memory.learner import FitSettings, StopRequested
from mnist_experiment.variance_governor.numerics import metric_values, response_draws
from mnist_experiment.variance_governor_correlated_probe import correlated_response_draws
from src.representations import LowRankDiagonalFisher


@pytest.fixture(scope="module", autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def case(*, replay=True, p=5):
    generator = torch.Generator().manual_seed(23)
    jn = torch.randn((2, 54, p), generator=generator, dtype=torch.float64)
    jr = torch.randn((2 if replay else 0, 54, p), generator=generator, dtype=torch.float64)
    ltm = torch.tensor([p-1, 0, 2])
    archive = LowRankDiagonalFisher(
        torch.randn((3, 2), generator=generator, dtype=torch.float64) / 2,
        torch.tensor([.5, 1., .7], dtype=torch.float64))
    cfg = FitSettings(pi=.3, ridge_ratio=.8)
    G = archive.to_dense()
    kappa = cfg.ridge_ratio * float(G.trace() / len(G))
    omega = (1-cfg.pi) / cfg.pi
    weight = .5 if replay else 1.
    H = weight * torch.einsum("noi,noj->ij", jn, jn) / (4 * len(jn))
    if replay:
        H += .5 * torch.einsum("noi,noj->ij", jr, jr) / (4 * len(jr))
    H[ltm[:, None], ltm[None, :]] += omega * G
    H.diagonal().add_(omega * kappa)
    measurement = dict(jac_new=jn, jac_replay=jr, h=H.diagonal().clone(),
        history_gradient=torch.linspace(-1., 1., p, dtype=torch.float64),
        order=torch.arange(p-1, -1, -1), kappa=kappa)
    return measurement, archive, ltm, cfg, H


def pseudo_gradients(measurement, Q, seed):
    jn, jr = measurement["jac_new"], measurement["jac_replay"]
    noise = torch.randn((Q, len(jn), jn.shape[1]),
        generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    return -(.5 if len(jr) else 1.) * torch.einsum("qno,nop->qp", noise, jn) / (2*len(jn))


@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize("archive_kind", ["structured", "artifact", "dense"])
def test_drawwise_principal_solves_match_dense_H_and_identical_ranking(replay, archive_kind):
    measurement, archive, ltm, cfg, H = case(replay=replay)
    supplied = {"structured": archive, "artifact": archive.artifact_mapping(),
                "dense": archive.to_dense()}[archive_kind]
    Q, seed, caps = 32, 73, [0, 1, 3, 5]
    result = correlated_response_draws(measurement, supplied, ltm, cfg, caps, Q, seed, True)
    gradients = pseudo_gradients(measurement, Q, seed)
    order = torch.argsort(gradients.square() / measurement["h"], descending=True, stable=True)
    for cap, update, selected in zip(caps, result["responses"], result["selected_indices"]):
        torch.testing.assert_close(selected, order[:, :cap], rtol=0, atol=0)
        expected = torch.zeros_like(update)
        fixed = torch.zeros_like(update)
        if cap:
            for q in range(Q):
                indices = order[q, :cap]
                expected[q, indices] = -torch.linalg.solve(H[indices][:, indices],
                    (gradients[q] + measurement["history_gradient"])[indices])
            indices = measurement["order"][:cap]
            fixed[:, indices] = -torch.linalg.solve(H[indices][:, indices],
                (gradients + measurement["history_gradient"])[:, indices].mT).mT
        torch.testing.assert_close(update, expected, rtol=1e-11, atol=1e-12)
        index = caps.index(cap)
        expected_variance = float(metric_values(expected-expected.mean(0),
            measurement["jac_new"], measurement["jac_replay"]).sum() / (Q-1))
        expected_fixed = float(metric_values(fixed-fixed.mean(0),
            measurement["jac_new"], measurement["jac_replay"]).sum() / (Q-1))
        expected_mean = float(metric_values(expected.mean(0, keepdim=True),
            measurement["jac_new"], measurement["jac_replay"])[0])
        assert result["variances"][index] == pytest.approx(expected_variance, rel=1e-11, abs=1e-14)
        assert result["fixed_variance"][index] == pytest.approx(expected_fixed, rel=1e-11, abs=1e-14)
        assert result["mean_motion"][index] == pytest.approx(expected_mean, rel=1e-11, abs=1e-14)
    assert max(result["max_relative_residuals"]) < 1e-11
    assert result["added_damping"] == 0.
    assert result["methods"][-1] == ("batched_principal_cholesky" if archive_kind == "dense" else "woodbury")


@pytest.mark.parametrize("replay", [False, True])
def test_fixed_mask_covariance_matches_analytic_linear_gaussian_example(replay):
    measurement, archive, ltm, cfg, H = case(replay=replay)
    Q = 6000
    result = correlated_response_draws(measurement, archive, ltm, cfg, [2, 5], Q, 19)
    jn, jr = measurement["jac_new"], measurement["jac_replay"]
    Fn = torch.einsum("noi,noj->ij", jn, jn) / (4*len(jn))
    M = Fn.clone()
    weight = .5 if replay else 1.
    if replay:
        M = .5 * (M + torch.einsum("noi,noj->ij", jr, jr) / (4*len(jr)))
    Cg = weight**2 * Fn / len(jn)
    for cap, empirical in zip(result["caps"], result["fixed_variance"]):
        indices = measurement["order"][:cap]
        block = H[indices][:, indices]
        left = torch.linalg.solve(block, Cg[indices][:, indices])
        covariance = torch.linalg.solve(block, left.mT).mT
        expected = float(torch.trace(M[indices][:, indices] @ covariance))
        assert empirical == pytest.approx(expected, rel=.06)


def test_diagonal_H_reproduces_existing_forecast_with_same_pseudodraws():
    p = 4
    jn = torch.zeros((1, 54, p), dtype=torch.float64)
    jn[0, :p] = 2 * torch.eye(p, dtype=torch.float64)
    history = torch.tensor([.5, -1., 1.7, -.2], dtype=torch.float64)
    archive = LowRankDiagonalFisher(torch.empty((2, 0), dtype=torch.float64),
                                   torch.ones(2, dtype=torch.float64))
    cfg = FitSettings(pi=.5, ridge_ratio=.5)
    h = torch.tensor([2.5, 1.5, 1.5, 2.5], dtype=torch.float64)
    measurement = dict(jac_new=jn, jac_replay=jn[:0], h=h, history_gradient=history,
                       order=torch.tensor([3, 2, 1, 0]), kappa=.5)
    result = correlated_response_draws(measurement, archive, torch.tensor([3, 0]), cfg,
                                       [0, 1, 2, 4], 64, 73, True)
    diagonal = response_draws(jn, jn[:0], history, h, [0, 1, 2, 4], 64, 73,
                             fixed_indices=measurement["order"], keep_responses=True)
    for first, second in zip(result["responses"], diagonal["responses"]):
        torch.testing.assert_close(first, second, rtol=1e-13, atol=1e-13)
    assert result["variances"] == pytest.approx(diagonal["variances"], rel=1e-13, abs=1e-14)


def test_restricted_principal_solve_does_not_mask_a_full_inverse():
    measurement, archive, ltm, cfg, H = case()
    result = correlated_response_draws(measurement, archive, ltm, cfg, [1], 8, 23, True)
    gradients = pseudo_gradients(measurement, 8, 23)
    unrestricted = -torch.linalg.solve(H, (gradients + measurement["history_gradient"]).mT).mT
    indices = result["selected_indices"][0]
    incorrectly_masked = torch.zeros_like(unrestricted).scatter(1, indices, unrestricted.gather(1, indices))
    assert not torch.allclose(result["responses"][0], incorrectly_masked)


def test_probe_does_not_mutate_inputs_or_global_rng():
    measurement, archive, ltm, cfg, _ = case()
    saved = copy.deepcopy(measurement)
    archive_saved = archive.artifact_mapping()
    before = torch.random.get_rng_state().clone()
    first = correlated_response_draws(measurement, archive, ltm, cfg, [0, 2, 5], 16, 91)
    again = correlated_response_draws(measurement, archive, ltm, cfg, [0, 2, 5], 16, 91)
    assert torch.equal(before, torch.random.get_rng_state())
    assert first["variances"] == again["variances"]
    for key in measurement:
        if isinstance(measurement[key], torch.Tensor):
            torch.testing.assert_close(measurement[key], saved[key], rtol=0, atol=0)
    torch.testing.assert_close(archive.factor, archive_saved["factor"], rtol=0, atol=0)
    torch.testing.assert_close(archive.residual_diagonal, archive_saved["residual_diagonal"], rtol=0, atol=0)


def test_woodbury_zero_base_rejected_without_hidden_damping():
    measurement, archive, ltm, cfg, _ = case()
    cfg = replace(cfg, ridge_ratio=0.)
    measurement["kappa"] = 0.
    with pytest.raises(ValueError, match="positive D"):
        correlated_response_draws(measurement, archive, ltm, cfg, [5], 8, 1)


@pytest.mark.parametrize("bad", ["history", "cap", "kappa", "ltm"])
def test_invalid_inputs_fail_clearly(bad):
    measurement, archive, ltm, cfg, _ = case()
    caps = [0, 2, 5]
    if bad == "history":
        measurement["history_gradient"][0] = float("nan")
    elif bad == "cap":
        caps = [1.5]
    elif bad == "kappa":
        measurement["kappa"] += 1
    else:
        ltm = torch.tensor([0, 0, 2])
    with pytest.raises(ValueError):
        correlated_response_draws(measurement, archive, ltm, cfg, caps, 8, 1)


def test_residual_failure_and_cancellation_are_not_silently_accepted():
    measurement, archive, ltm, cfg, _ = case()
    with pytest.raises(ValueError, match="residual"):
        correlated_response_draws(measurement, archive, ltm, cfg, [2], 8, 1,
                                  residual_tolerance=1e-30)
    with pytest.raises(StopRequested):
        correlated_response_draws(measurement, archive, ltm, cfg, [0, 2], 8, 1,
                                  check=lambda: True)


def test_partial_masks_above_512_are_explicitly_out_of_scope():
    measurement, archive, ltm, cfg, _ = case(p=514)
    with pytest.raises(ValueError, match="above 512"):
        correlated_response_draws(measurement, archive, ltm, cfg, [513], 2, 1)
