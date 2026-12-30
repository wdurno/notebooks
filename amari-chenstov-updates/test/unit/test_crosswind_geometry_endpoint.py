import numpy as np
import pytest
import torch
from numpy.testing import assert_allclose

from mathematical_art.fisher_geometry import (
    PredictionJacobian,
    build_endpoint_chart,
    categorical_feature,
    prediction_svd,
    projection_diagnostics,
)


def _fixture():
    rng = torch.Generator().manual_seed(0)
    coeff = torch.randn(7, 3, 5, generator=rng, dtype=torch.float64)
    weights = torch.arange(1, 8, dtype=torch.float64)
    weights /= weights.sum()
    theta = torch.linspace(-0.5, 0.2, 5, dtype=torch.float64)

    def feature(x):
        return categorical_feature(torch.einsum("sap,p->sa", coeff, x).tanh(), weights)

    return feature, theta


def test_matrix_free_products_and_svd_against_dense_autodiff():
    feature, theta = _fixture()
    operator = PredictionJacobian(feature, theta, block_size=2)
    dense = torch.autograd.functional.jacobian(feature, theta)
    v = torch.linspace(-0.2, 0.3, len(theta), dtype=theta.dtype)
    w = torch.linspace(-0.1, 0.6, len(operator.origin), dtype=theta.dtype)
    assert_allclose(operator.jvp(v), dense @ v, atol=2e-15)
    assert_allclose(operator.vjp(w), dense.T @ w, atol=2e-15)
    assert_allclose(w @ operator.jvp(v), operator.vjp(w) @ v, atol=2e-15)
    s = prediction_svd(operator, 4, oversample=1, power_iterations=0)
    assert_allclose(s.singular, torch.linalg.svdvals(dense)[:4], atol=1e-14)
    assert np.max(s.forward_residual.numpy()) < 1e-14
    assert np.max(s.transpose_residual.numpy()) < 1e-14
    # Each fixed probe contributes exactly 4 rho_s to the squared feature norm.
    assert_allclose(torch.linalg.vector_norm(feature(theta)), 2.0, atol=1e-15)


def test_endpoint_reference_is_fixed_and_grid_distance_is_full_space():
    feature, theta = _fixture()
    t = torch.linspace(1, 0, 31, dtype=theta.dtype)
    theta_history = theta + torch.stack((t, t**2, t**3, torch.sin(t * 9), t**6), dim=-1) * 0.25
    history = torch.vmap(feature)(theta_history)
    view = build_endpoint_chart(feature, theta, history, rank=4, grid_size=7)
    assert_allclose(view.basis.T @ view.basis, np.eye(3), atol=1e-13)
    assert_allclose(view.project(history[-1]), 0.0, atol=0)
    assert view.third_axis == "grid-residual"
    assert view.lift_residual < 1e-13
    assert_allclose(view.project(view.grid_features), view.sheet, atol=0)
    assert np.linalg.norm(view.project(history[0])) > 0.03
    diag = projection_diagnostics(view, history)
    dist = np.linalg.norm(history[:, None, :].numpy() - view.grid_features.reshape(1, 49, -1), axis=-1)
    assert_allclose(diag["distance_to_grid"], dist.min(axis=-1), atol=1e-15)
    assert diag["distance_to_grid"][0] > 0.01
    offset = history.numpy() - view.origin
    assert_allclose(diag["offset_fraction_full"],
                    (view.project(history)**2).sum() / (offset**2).sum())
    start = view.late_start
    assert_allclose(diag["step_fraction_late"],
                    (np.diff(view.project(history)[start:], axis=0)**2).sum()
                    / (np.diff(history.numpy()[start:], axis=0)**2).sum())
    assert (diag["local_length_ratio"] <= 1.0 + 1e-14).all()


def test_truncated_matrix_free_svd_with_small_sketch():
    theta = torch.zeros(40, dtype=torch.float64)
    sigma = torch.exp(-torch.arange(40, dtype=theta.dtype) / 2)

    def feature(x):
        return torch.cat((sigma * x, torch.zeros_like(x)))

    svd = prediction_svd(PredictionJacobian(feature, theta), rank=4,
                         oversample=6, power_iterations=2)
    assert_allclose(svd.singular, sigma[:4], rtol=1e-8)
    assert np.max(svd.transpose_residual.numpy()) < 1e-6


def test_endpoint_reports_rank_loss_and_flat_sheet():
    theta = torch.zeros(3, dtype=torch.float64)
    x = torch.tensor([[0., 0.2, 0.3], [-0.2, -0.1, 0.], [0.2, 0., 0.], [0., 0., 0.]],
                     dtype=theta.dtype)

    def rank_one(x):
        return x[:1] * torch.arange(1, 4, dtype=x.dtype)

    with pytest.raises(ValueError, match="supported endpoint"):
        build_endpoint_chart(rank_one, theta, torch.vmap(rank_one)(x), late_fraction=1)

    def feature(x):
        return torch.stack((x[0], x[1], 0 * x[2]))

    path = torch.vmap(feature)(x)
    with pytest.raises(ValueError, match="late movement"):
        build_endpoint_chart(feature, theta, path, late_fraction=0.2)
    view = build_endpoint_chart(feature, theta, path, grid_size=5, late_fraction=1)
    assert view.third_axis == "view-only (flat reference sheet)"
    assert_allclose(view.sheet[..., -1], 0.0, atol=1e-14)
    with pytest.raises(ValueError, match="endpoint does not match"):
        build_endpoint_chart(feature, theta + 1, path)
    repeated = torch.zeros_like(path)
    diag = projection_diagnostics(view, repeated)
    assert np.isnan(diag["step_fraction_full"])
    assert np.isnan(diag["offset_fraction_late"])
    assert np.isnan(diag["local_length_ratio"]).all()
