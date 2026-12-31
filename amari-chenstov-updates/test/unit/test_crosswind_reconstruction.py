import json

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from mathematical_art.fisher_geometry.exact import FixedBankGeometry
from mathematical_art.fisher_geometry.reconstruction import reconstruct


def _directions(x):
    return ((x[:, :-1], x[:, 1:]), (x[:-1], x[1:]),
            (x[:-1, :-1], x[1:, 1:]), (x[:-1, 1:], x[1:, :-1]))


def _lengths(x):
    return tuple(np.linalg.norm(b - a, axis=-1) for a, b in _directions(x))


def _flat(rows=13, cols=5):
    x, y = np.meshgrid(np.linspace(0.1, 1.1, cols)**1.4,
                       np.linspace(0.2, 2.0, rows)**1.2)
    return np.stack((x, y, np.zeros_like(x)), axis=-1)


def test_nonuniform_flat_reconstruction_and_unfitted_diagonal():
    h, v, diag, opposite = _lengths(_flat())
    result = reconstruct(h, v, diag, starts=1)
    assert result.positions.shape == (13, 5, 3)
    assert result.metrics["status"] == "converged"
    assert result.metrics["rms_relative"] < 1e-12
    assert result.metrics["coarsened"]
    assert result.metrics["component_count"] == 1
    assert_array_equal(result.component_labels, 0)
    for actual, target in zip(_lengths(result.positions), (h, v, diag, opposite)):
        assert_allclose(actual, target, rtol=1e-12)
    assert set(result.relative_errors) == {"h", "v", "diag"}
    json.dumps(result.metrics, allow_nan=False)


@pytest.fixture
def saddle():
    geom = FixedBankGeometry(np.zeros((3, 3)), np.arange(3), kappa=1.5)
    assert geom.origin_curvature() < 0
    a, b = np.meshgrid(np.linspace(-0.65, 0.65, 7), np.linspace(-0.9, 0.9, 15))
    chart = np.stack((a, b), axis=-1)
    nodes, weights = np.polynomial.legendre.leggauss(12)

    def arc_length(a, b):
        delta = b - a
        samples = a[..., None, :] + delta[..., None, :] * (1. + nodes[:, None]) / 2.
        g = geom.score_fisher(samples)
        speed = np.sqrt(np.einsum("...i,...nij,...j->...n", delta, g, delta))
        return speed @ (weights / 2.)

    return tuple(arc_length(*edge) for edge in _directions(chart)), geom.lift_direct(chart)


@pytest.mark.parametrize("use_initial", [False, True])
def test_phase2_saddle_reconstruction_and_independent_arcs(saddle, use_initial):
    (h, v, diag, opposite), lift = saddle
    initial = lift * [0.77, 0.86, 0.32] if use_initial else None
    kwargs = dict(initial=initial, coarse_stride=4)
    beats = []
    result = reconstruct(h, v, diag, heartbeat=beats.append, **kwargs)
    metrics = result.metrics
    assert metrics["objective"] < 0.1 * metrics["initial_objective"]
    assert metrics["rms_relative"] < 0.02
    assert metrics["fine"]["iterations"] <= 30
    assert len(metrics["starts"]) == 3
    assert all(s["iterations"] <= 15 and s["linear_solves"] <= 6 * s["iterations"]
               for s in metrics["starts"])
    assert len(beats) == metrics["fine"]["iterations"] + sum(s["iterations"] for s in metrics["starts"])
    assert any("coarse" in detail for detail in beats)
    assert any("fine" in detail for detail in beats)

    actual = _lengths(result.positions)
    for name, chord, arc in zip(("h", "v", "diag"), actual, (h, v, diag)):
        assert_allclose(result.relative_errors[name], chord / arc - 1., atol=5e-15)
    independent_error = abs(actual[3] / opposite - 1.)
    assert np.median(independent_error) < 0.05
    assert np.percentile(independent_error, 95) < 0.15
    x = result.positions.reshape(-1, 3)
    assert np.linalg.svd(x - x.mean(axis=0), compute_uv=False)[-1] > 0.05
    if not use_initial:
        repeat = reconstruct(h, v, diag, **kwargs)
        assert_array_equal(repeat.positions, result.positions)
        assert repeat.metrics == metrics


def test_bending_preference_is_explicit_and_separate_from_fit_error(saddle):
    (h, v, diag, _), lift = saddle
    kwargs = dict(initial=lift * [0.77, 0.86, 0.32], starts=1, coarse_stride=4)
    plain = reconstruct(h, v, diag, **kwargs)
    weight = 0.005
    smooth = reconstruct(h, v, diag, bending_weight=weight, **kwargs)
    assert smooth.metrics["bend_rms"] < plain.metrics["bend_rms"]
    assert smooth.metrics["rms_relative"] < 0.02
    x = smooth.positions
    bend_h = np.diff(np.diff(x, axis=1) / h[..., None], axis=1)
    bend_v = np.diff(np.diff(x, axis=0) / v[..., None], axis=0)
    weight_cost = weight * ((bend_h**2).sum() + (bend_v**2).sum()) / smooth.metrics["count"]
    assert_allclose(smooth.metrics["objective"], smooth.metrics["rms_relative"]**2 + weight_cost)


def test_gaps_preserve_components_and_exclude_invalid_edges():
    positions = _flat(10, 5)
    h, v, diag, _ = _lengths(positions)
    v[1] = np.inf
    diag[1] = np.nan  # A break between two rows with every vertex supported.
    h[5] = np.nan
    v[4:6] = -np.inf
    diag[4:6] = np.nan  # An entirely unsupported row.
    h[3, 2], diag[7, 1] = 0., np.inf
    positions[5] = np.nan
    positions[7, 2] = np.nan  # Only the initial guess is missing here.

    out = reconstruct(h, v, diag, initial=positions, starts=2, coarse_stride=3)
    labels = out.component_labels
    assert out.metrics["component_count"] == 3
    assert out.metrics["supported_vertices"] == 45
    assert_array_equal(labels[:2], 0)
    assert_array_equal(labels[2:5], 1)
    assert_array_equal(labels[5], -1)
    assert_array_equal(labels[6:], 2)
    assert_array_equal(np.isfinite(out.positions).all(axis=-1), labels >= 0)
    for name, target in zip(("h", "v", "diag"), (h, v, diag)):
        use = np.isfinite(target) & (target > 0)
        assert out.metrics["edges"][name]["count"] == use.sum()
        assert_array_equal(np.isfinite(out.relative_errors[name]), use)
        assert_allclose(out.relative_errors[name][use], 0., atol=1e-12)


def test_empty_fit_and_invalid_inputs():
    h, v, diag = np.zeros((2, 1)), np.full((1, 2), np.nan), np.full((1, 1), np.inf)
    result = reconstruct(h, v, diag)
    assert result.metrics["status"] == "no_edges"
    assert result.metrics["rms_relative"] is None
    assert np.isnan(result.positions).all()
    assert_array_equal(result.component_labels, -1)
    json.dumps(result.metrics, allow_nan=False)
    with pytest.raises(ValueError, match="nonnegative"):
        reconstruct(h - 1, v, diag)
    with pytest.raises(ValueError, match="shapes"):
        reconstruct(h, v.T, diag)
    with pytest.raises(ValueError, match="initial"):
        reconstruct(h, v, diag, initial=np.zeros((2, 2, 2)))
    with pytest.raises(ValueError, match="positive"):
        reconstruct(h, v, diag, max_iterations=0)


def test_wide_sparse_fallback_honors_budget_and_heartbeat():
    p = _flat(5, 70)
    p[..., 0] += 0.25 * p[..., 1]
    h, v, diag, _ = _lengths(p)
    options = dict(starts=1, coarse_stride=1, max_iterations=1)
    beats = []
    out = reconstruct(h, v, diag, heartbeat=beats.append, **options)
    assert out.metrics["status"] == "iteration_limit"
    assert out.metrics["objective"] < out.metrics["initial_objective"]
    assert out.metrics["starts"][0]["iterations"] == 1
    assert len(beats) == 1 and "iteration 1/1" in beats[0]

    def stop(_detail):
        raise RuntimeError("budget expired")

    with pytest.raises(RuntimeError, match="budget expired"):
        reconstruct(h, v, diag, heartbeat=stop, **options)
