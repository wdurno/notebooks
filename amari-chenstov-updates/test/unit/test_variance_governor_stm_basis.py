"""Small CPU Fisher and selection oracles for Plan 20 Fix 1."""

import json
import math
import random

import numpy as np
import pytest
import torch

from mnist_experiment.variance_governor_stm.basis import spectral_basis, select_dimension


@pytest.fixture(scope="module", autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def generator(seed=23):
    return torch.Generator(device="cpu").manual_seed(seed)


def assert_spectrum(matrix, basis, eigenvalues, tolerance=2e-12):
    matrix = .5 * matrix.double() + .5 * matrix.double().mT
    n = len(matrix)
    assert basis.dtype == eigenvalues.dtype == torch.float64
    assert basis.device == eigenvalues.device == matrix.device
    assert basis.shape == (n, n) and eigenvalues.shape == (n,)
    assert bool((eigenvalues >= 0).all())
    assert bool((eigenvalues[:-1] >= eigenvalues[1:]).all())
    torch.testing.assert_close(basis.mT @ basis, torch.eye(n, dtype=torch.float64),
                               rtol=0, atol=tolerance)
    scale = float(matrix.abs().max()) or 1.
    torch.testing.assert_close((basis * (eigenvalues / scale)) @ basis.mT, matrix / scale,
                               rtol=0, atol=tolerance)
    torch.testing.assert_close((matrix / scale) @ basis, basis * (eigenvalues / scale),
                               rtol=0, atol=tolerance)
    magnitudes = basis.abs()
    sign_tolerance = 64 * n * torch.finfo(torch.float64).eps
    pivots = (magnitudes >= magnitudes.max(0).values - sign_tolerance).to(torch.int64).argmax(0)
    assert bool((basis[pivots, torch.arange(n)] > 0).all())


def test_analytic_gaussian_fisher_against_exact_score_integration():
    jacobian = torch.tensor([[1., 2., -1.], [2., 0., 1.], [-1., 3., 2.],
                             [0., 1., 4.]], dtype=torch.float64)
    # Y=f+2*epsilon and s=J.T*epsilon/2; g=-s has the same outer product.
    noise = torch.cat((torch.eye(4), -torch.eye(4))).double() * 2
    scores = noise @ jacobian / 2
    integrated = scores.mT @ scores / len(scores)
    fisher = jacobian.mT @ jacobian / 4
    torch.testing.assert_close(integrated, fisher, rtol=0, atol=0)
    basis, values, diagnostics = spectral_basis(fisher)
    assert_spectrum(integrated, basis, values)
    expected = torch.linalg.eigvalsh(fisher).flip(0)
    torch.testing.assert_close(values, expected, rtol=1e-13, atol=1e-13)
    assert diagnostics["eigen_trace"] == pytest.approx(float(fisher.trace()))
    assert diagnostics["leading_fraction"] == pytest.approx(float(expected[0] / expected.sum()))
    assert diagnostics["numerical_rank"] == 3
    assert diagnostics["leading_eigengap"] == pytest.approx(float(expected[0] - expected[1]))
    assert diagnostics["min_eigengap"] == pytest.approx(float((expected[:-1] - expected[1:]).min()))
    assert diagnostics["tie_clusters"] == 0
    assert diagnostics["reconstruction_relative_error"] < 1e-13
    assert diagnostics["eigenpair_relative_error"] < 1e-13
    assert diagnostics["orthogonality_error"] < 1e-13
    assert all(type(value) in (int, float, bool) for value in diagnostics.values())
    json.dumps(diagnostics, allow_nan=False)


def test_108_coordinate_cohort_fisher_is_averaged_and_rank_deficient():
    jacobians = torch.randn((2, 17, 108), generator=generator(), dtype=torch.float64)
    fisher = torch.einsum("noi,noj->ij", jacobians, jacobians) / (4 * len(jacobians))
    basis, values, diagnostics = spectral_basis(fisher)
    assert_spectrum(fisher, basis, values)
    assert diagnostics["numerical_rank"] == 34
    projector = basis[:, :34] @ basis[:, :34].mT
    torch.testing.assert_close(projector @ fisher, fisher, rtol=1e-12, atol=1e-12)
    assert diagnostics["largest_tie_cluster"] == 74
    assert diagnostics["negative_spectral_mass"] >= 0
    assert values[34:].max() <= diagnostics["tie_tolerance"]


def test_symmetrizes_in_float64_without_mutating_input_or_retaining_graph():
    fisher = torch.tensor([[3., 2.], [-1., 1.]], requires_grad=True)
    before = fisher.detach().clone()
    basis, values, _ = spectral_basis(fisher)
    assert_spectrum(fisher.detach(), basis, values)
    assert not basis.requires_grad and not values.requires_grad
    assert torch.equal(fisher, before)
    assert fisher.grad is None


def test_exact_degeneracy_is_repeatable_and_independent_of_eigensolver_rotation(monkeypatch):
    rotation, _ = torch.linalg.qr(torch.randn((7, 7), generator=generator(), dtype=torch.float64))
    values = torch.tensor([8., 8., 3., 3., 3., 0., 0.], dtype=torch.float64)
    fisher = (rotation * values) @ rotation.mT
    expected, spectrum, diagnostics = spectral_basis(fisher)
    repeated, repeated_values, repeated_diagnostics = spectral_basis(fisher)
    assert torch.equal(expected, repeated) and torch.equal(spectrum, repeated_values)
    assert repeated_diagnostics == diagnostics
    assert diagnostics["tie_clusters"] == 3 and diagnostics["tied_modes"] == 7
    assert diagnostics["largest_tie_cluster"] == 3
    eigh = torch.linalg.eigh

    def rotated_eigh(matrix):
        eigenvalues, eigenvectors = eigh(matrix)
        for start, stop in ((0, 2), (2, 5), (5, 7)):
            gauge, _ = torch.linalg.qr(torch.randn((stop - start, stop - start),
                generator=generator(101 + start), dtype=torch.float64))
            eigenvectors[:, start:stop] = eigenvectors[:, start:stop] @ gauge
        return eigenvalues, eigenvectors

    monkeypatch.setattr(torch.linalg, "eigh", rotated_eigh)
    actual, actual_values, _ = spectral_basis(fisher)
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-13)
    torch.testing.assert_close(actual_values, spectrum, rtol=0, atol=0)
    assert_spectrum(fisher, actual, actual_values)
    for k in (2, 5):
        torch.testing.assert_close(actual[:, :k] @ actual[:, :k].mT,
            rotation[:, :k] @ rotation[:, :k].mT, rtol=0, atol=1e-13)


def test_near_degenerate_cluster_uses_canonical_coordinates_and_bounds_error():
    rotation, _ = torch.linalg.qr(torch.randn((4, 4), generator=generator(92), dtype=torch.float64))
    values = torch.tensor([5., 2. + 2e-14, 2., .5], dtype=torch.float64)
    fisher = (rotation * values) @ rotation.mT
    basis, spectrum, diagnostics = spectral_basis(fisher)
    assert_spectrum(fisher, basis, spectrum)
    assert diagnostics["tie_clusters"] == 1 and diagnostics["tied_modes"] == 2
    assert 0 < diagnostics["max_tie_span"] <= diagnostics["tie_tolerance"]
    projector = rotation[:, 1:3] @ rotation[:, 1:3].mT
    torch.testing.assert_close(basis[:, 1:3] @ basis[:, 1:3].mT, projector,
                               rtol=0, atol=1e-13)
    # An internal cut is fixed by projected coordinates, not the original gauge.
    norms = projector.square().sum(0)
    projected = projector[:, int(norms.argmax())]
    projected = projected / projected.norm()
    projected *= projected[projected.abs().argmax()].sign()
    torch.testing.assert_close(basis[:, 1], projected, rtol=0, atol=1e-13)


def test_symmetric_projected_coordinates_have_gauge_independent_signs(monkeypatch):
    fisher = torch.tensor([[1.5, -.5, 0.], [-.5, 1.5, 0.], [0., 0., 2.]],
                          dtype=torch.float64)
    expected, _, _ = spectral_basis(fisher)
    eigh = torch.linalg.eigh
    for seed in range(20):
        def rotated_eigh(matrix):
            values, vectors = eigh(matrix)
            rotation, _ = torch.linalg.qr(torch.randn((2, 2), generator=generator(seed),
                                                     dtype=torch.float64))
            vectors[:, 1:] = vectors[:, 1:] @ rotation
            # Equivalent eigenspaces can differ by last-bit solver roundoff.
            vectors[0, 1:] *= 1 + (-1)**seed * 2 * torch.finfo(torch.float64).eps
            return values, vectors

        monkeypatch.setattr(torch.linalg, "eigh", rotated_eigh)
        actual, values, _ = spectral_basis(fisher)
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-13)
        assert_spectrum(fisher, actual, values)


def test_tie_clusters_do_not_chain_across_more_than_the_tolerance():
    tolerance = 64 * 4 * torch.finfo(torch.float64).eps * 5
    matrix = torch.diag(torch.tensor([5., 2. + 1.5 * tolerance,
                                     2. + .75 * tolerance, 2.], dtype=torch.float64))
    _, _, diagnostics = spectral_basis(matrix)
    assert diagnostics["tie_clusters"] == 1
    assert diagnostics["largest_tie_cluster"] == 2
    assert diagnostics["max_tie_span"] <= diagnostics["tie_tolerance"]


@pytest.mark.parametrize("scale", [1e-100, 1., 1e100])
def test_scale_invariant_rank_signs_and_small_negative_clipping(scale):
    matrix = torch.diag(torch.tensor([3., 1., -1e-14], dtype=torch.float64)) * scale
    basis, values, diagnostics = spectral_basis(matrix)
    assert_spectrum(matrix, basis, values)
    torch.testing.assert_close(values / scale, torch.tensor([3., 1., 0.], dtype=torch.float64))
    assert diagnostics["numerical_rank"] == 2
    assert diagnostics["negative_eigenvalues_clipped"] == 1
    assert diagnostics["min_eigenvalue_before_clipping"] / scale == pytest.approx(-1e-14)
    assert diagnostics["negative_spectral_mass"] / scale == pytest.approx(1e-14)
    assert diagnostics["negative_tolerance"] < scale * 1e-11
    json.dumps(diagnostics, allow_nan=False)


@pytest.mark.parametrize("n", [1, 5, 108])
def test_rank_zero_keeps_full_canonical_basis(n):
    matrix = torch.zeros((n, n), dtype=torch.float64)
    basis, values, diagnostics = spectral_basis(matrix)
    assert torch.equal(basis, torch.eye(n, dtype=torch.float64))
    assert torch.count_nonzero(values) == 0
    assert diagnostics["eigen_trace"] == diagnostics["leading_fraction"] == 0
    assert diagnostics["numerical_rank"] == diagnostics["negative_eigenvalues_clipped"] == 0
    assert diagnostics["min_eigengap"] == diagnostics["max_tie_span"] == 0
    assert diagnostics["largest_tie_cluster"] == n
    assert diagnostics["tie_clusters"] == int(n > 1)
    assert diagnostics["reconstruction_relative_error"] == 0
    json.dumps(diagnostics, allow_nan=False)


def test_previously_cold_coordinate_is_reconsidered_at_next_call():
    initial = torch.diag(torch.tensor([0., 4., 1.], dtype=torch.float64))
    first, _, _ = spectral_basis(initial)
    assert first[:, 0].tolist() == [0., 1., 0.]
    refreshed = initial.clone()
    refreshed[0, 0] = 8.
    second, _, _ = spectral_basis(refreshed)
    assert second[:, 0].tolist() == [1., 0., 0.]


def test_lora_zero_b_cold_start_keeps_a_available_for_next_refresh():
    inputs = torch.tensor([[1., 2.], [-2., 1.], [.5, -.2]], dtype=torch.float64)
    theta = torch.tensor([.4, -.2, 0., 0., 0.], dtype=torch.float64)

    def prediction(parameter):
        return (inputs @ parameter[:2]).unsqueeze(1) * parameter[2:]

    def cohort_fisher(parameter):
        jacobian = torch.func.jacrev(prediction)(parameter)
        return torch.einsum("noi,noj->ij", jacobian, jacobian) / (4 * len(inputs))

    initial = cohort_fisher(theta)
    basis, values, diagnostics = spectral_basis(initial)
    assert_spectrum(initial, basis, values)
    assert torch.count_nonzero(initial[:2]) == 0
    assert diagnostics["numerical_rank"] == 3
    theta[2:] = torch.tensor([.3, -.4, .2], dtype=torch.float64)
    refreshed = cohort_fisher(theta)
    basis, values, diagnostics = spectral_basis(refreshed)
    assert_spectrum(refreshed, basis, values)
    assert float(refreshed[:2, :2].trace()) > 0
    assert diagnostics["numerical_rank"] == 4


def test_global_random_states_are_not_changed():
    matrix = torch.eye(5, dtype=torch.float64)
    torch_state = torch.random.get_rng_state().clone()
    numpy_state = np.random.get_state()
    python_state = random.getstate()
    spectral_basis(matrix)
    select_dimension([0, 1, 5], [.3, .1, .2], .25, 1.)
    assert torch.equal(torch_state, torch.random.get_rng_state())
    after = np.random.get_state()
    assert numpy_state[0] == after[0] and np.array_equal(numpy_state[1], after[1])
    assert numpy_state[2:] == after[2:]
    assert python_state == random.getstate()


@pytest.mark.parametrize("matrix", [
    [[1.]], torch.ones(3), torch.ones((2, 3)), torch.empty((0, 0)),
    torch.ones((1, 1, 1)), torch.eye(2, dtype=torch.bool),
    torch.eye(2, dtype=torch.complex128), torch.eye(2).to_sparse(),
    torch.tensor([[math.nan]]), torch.tensor([[math.inf]]),
    torch.tensor([[-math.inf]]), torch.tensor([[-1e-15]], dtype=torch.float64),
    torch.diag(torch.tensor([1., -.001], dtype=torch.float64)),
    torch.tensor([[1., 2.], [2., 1.]], dtype=torch.float64),
])
def test_invalid_fishers_are_rejected(matrix):
    with pytest.raises(ValueError):
        spectral_basis(matrix)


def test_selection_scans_all_nonmonotone_candidates_and_keeps_original_index():
    caps = [64, 0, 108, 8, 32, 16]
    variances = [.8, .3, .1, .1, .9, .2]
    assert select_dimension(caps, variances, .25, 2.) == {
        "index": 2, "dimension": 108, "feasible": True}
    assert caps == [64, 0, 108, 8, 32, 16] and variances == [.8, .3, .1, .1, .9, .2]
    assert select_dimension([0, 1, 2, 4], [.9, .1, .8, .2], .4, 2.) == {
        "index": 3, "dimension": 4, "feasible": True}


def test_infeasible_ceiling_uses_argmin_not_empty_stm_and_ties_prefer_larger_dimension():
    assert select_dimension([0, 8, 108, 32], [.9, .2, .7, .2], .1, 1.) == {
        "index": 3, "dimension": 32, "feasible": False}
    assert select_dimension([108, 0, 8], [.2, .2, .2], .1, 2.) == {
        "index": 0, "dimension": 108, "feasible": False}


def test_zero_ceiling_and_tensor_sequences():
    result = select_dimension(torch.tensor([0, 1, 8]), torch.tensor([.1, 0., 0.]), 0., 4.)
    assert result == {"index": 2, "dimension": 8, "feasible": True}
    json.dumps(result, allow_nan=False)
    assert select_dimension([0], [.5], 0., 1.) == {
        "index": 0, "dimension": 0, "feasible": False}


@pytest.mark.parametrize("caps,variances,ceiling,safety", [
    ([], [], 1., 1.), ([0], [], 1., 1.), ([0, 1], [.1], 1., 1.),
    (None, [.1], 1., 1.), ([0], None, 1., 1.),
    ([0, 0], [.1, .2], 1., 1.), ([-1], [.1], 1., 1.),
    ([1.5], [.1], 1., 1.), ([1.], [.1], 1., 1.), ([True], [.1], 1., 1.),
    ([[0]], [.1], 1., 1.), (torch.ones((1, 1)), [.1], 1., 1.),
    ([0], [[.1]], 1., 1.), ([0], torch.ones((1, 1)), 1., 1.),
    ([0], [math.nan], 1., 1.), ([0], [math.inf], 1., 1.),
    ([0], [-.1], 1., 1.), ([0], [True], 1., 1.),
    ([0], [".1"], 1., 1.), ([0], [.1], -1., 1.),
    ([0], [.1], math.inf, 1.), ([0], [.1], math.nan, 1.),
    ([0], [.1], True, 1.), ([0], [.1], 1., .9),
    ([0], [.1], 1., math.inf), ([0], [.1], 1., math.nan),
    ([0], [.1], 1., True), ([0], [10**1000], 1., 1.),
    ([0], [.1], 10**1000, 1.), ([0], [.1], 1., 10**1000),
])
def test_invalid_dimension_selection_inputs_are_rejected(caps, variances, ceiling, safety):
    with pytest.raises(ValueError):
        select_dimension(caps, variances, ceiling, safety)
