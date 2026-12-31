"""Fast checks on chart coordinates, actor mapping and display route geometry."""

import numpy as np
import pytest

from mathematical_art.fisher_geometry.landscape import metric
from mathematical_art.fisher_geometry.terrain import (Terrain, fit_weights, geometry_mask,
                                                       hull_support, prediction_basis, sample_grid)
from mathematical_art.terrain_exhibit import _metric_route


def test_quadratic_fit_recovers_weight_plane_and_saddle_derivatives():
    x = np.array([[-2., -3.], [-2., 1.], [0., 0.], [0., 4.], [3., -3.], [3., 3.], [2., -1.]])
    y = np.c_[x, x[:, 0]*x[:, 1]]
    chart = fit_weights(x, y, quadratic=True)
    terrain = Terrain(chart, lambda p: p)
    points = np.array([[0., 0.], [1.2, -.3]])
    np.testing.assert_allclose(terrain.evaluate(points), [[0., 0., 0.], [1.2, -.3, -.36]], atol=1e-12)
    np.testing.assert_allclose(terrain.evaluate(points, derivatives=True)[1],
                               [[1., 0., -.3], [0., 1., 1.2]], atol=1e-12)
    np.testing.assert_allclose(metric(terrain.evaluate(points, derivatives=True))[0], np.eye(2),
                               atol=1e-12)
    assert terrain.edge_length(np.array([[0., 0.]]), np.array([[1., 0.]])).item() == pytest.approx(1.)


def test_basis_and_fit_independent_of_order_and_reject_exact_rank_loss():
    z = np.random.default_rng(2).normal(size=(18, 7))*np.arange(1., 8.)
    m, u, _ = prediction_basis(z)
    m2, u2, _ = prediction_basis(z[::-1].copy())
    np.testing.assert_allclose(m, m2, atol=1e-12)
    np.testing.assert_allclose(u, u2, atol=1e-12)
    with pytest.raises(ValueError, match="two coordinates"):
        prediction_basis(np.arange(18.)[:, None] * np.ones((1, 7)))
    x = z[:, :2]
    np.testing.assert_allclose(fit_weights(x, z, True).coeff,
        fit_weights(x[::-1], z[::-1], True).coeff, atol=1e-12)
    degenerate = np.broadcast_to([[1., 1.], [1., 1.]], (3, 2, 2))
    assert not geometry_mask(degenerate).any()


def test_no_metric_route_through_invalid_cells():
    corners = np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
    grid = sample_grid(corners, 0., 3)
    mask = np.ones((2, 2), dtype=bool)
    mask[0, 1] = False
    v = np.dstack([grid, grid[..., 0]*0])
    coords = np.array([[.1, .1], [.2, .8], [1., 1.]])
    ids, positions = _metric_route(v, grid, mask, coords)
    np.testing.assert_array_equal(ids, [0, 2])
    np.testing.assert_allclose(positions[:, :2], coords[ids])
    inside, dist = hull_support(np.array([[-.01, .5], [.25, .25]]), corners)
    np.testing.assert_array_equal(inside, [False, True])
    assert dist.min() > 0
