import json

import numpy as np
import pytest
import torch

from mathematical_art import living_surface as living
from mathematical_art.fisher_geometry.terrain import fit_weights, prediction_basis, sample_grid
from mathematical_art.fisher_geometry.terrain_render import TerrainMesh


@pytest.fixture
def spline_cloud():
    rng = np.random.default_rng(389)
    bounds = np.array([[-.7, .3], [1.7, 1.]])
    points = rng.uniform(*bounds, (137, 2))
    a, b = points.T
    weights = np.column_stack((a**2+a*b, a**2*b, a*b**2, np.cos(6*a-b)))
    return bounds, points, weights


def test_third_tensor_integrates_mixed_terms_and_only_six_null_modes(spline_cloud):
    bounds, points, _ = spline_cloud
    space = living.SplineSpace.uniform(bounds, 6)
    a, b = points.T
    monomials = np.column_stack((np.ones(len(a)), a, b, a*a, a*b, b*b, a**3, a*a*b, a*b*b, b**3))
    coeff = np.linalg.lstsq(space.design(points), monomials, rcond=None)[0]
    penalty = space.penalty()
    d3 = penalty @ coeff
    assert np.linalg.matrix_rank(penalty, tol=np.linalg.norm(penalty, ord=2)*1e-11) == 30
    np.testing.assert_allclose(np.sum(d3**2, axis=0), [0, 0, 0, 0, 0, 0, 36, 12, 12, 36], atol=1e-8)


def test_factorized_solution_matches_augmented_fit_and_effective_df(spline_cloud):
    bounds, points, weights = spline_cloud
    space = living.SplineSpace.uniform(bounds, 6)
    sweep = living.SplineSweep(space, points, weights)
    a = space.design(points)/np.sqrt(len(points))
    p = space.penalty()
    for edf in (6.015, 9, 15):
        lam = sweep.penalty_at(edf)
        stacked = np.vstack((a, np.sqrt(lam)*p))
        ref = np.linalg.lstsq(stacked, np.vstack((weights/np.sqrt(len(points)),
                                                 np.zeros((len(p), weights.shape[1])))), rcond=None)[0]
        chart = sweep.chart(lam)
        np.testing.assert_allclose(chart.coeff, ref, atol=1e-10)
        df = (a*np.linalg.pinv(stacked)[:, :len(points)].T).sum()
        assert df == pytest.approx(edf, abs=1e-10)
    assert sweep.penalty_at(9) > sweep.penalty_at(15)
    np.testing.assert_allclose(space.design(points) @ sweep.quadratic,
                               fit_weights(points, weights, True).decode(points), atol=1e-10)


def test_anisotropic_derivatives_and_boundary_continuation(spline_cloud):
    bounds, points, weights = spline_cloud
    space = living.SplineSpace.uniform(bounds, 6)
    chart = living.SplineChart(space, np.linalg.lstsq(space.design(points), weights[:, :3], rcond=None)[0])
    test = np.array([bounds[0]-.01, bounds[0]+(bounds[1]-bounds[0])/3, bounds[1]+.01])
    a, b = test.T
    dx, dy = chart.jacobian(test)
    dxx, dxy, dyy = chart.hessian(test)
    np.testing.assert_allclose(dx, np.column_stack((2*a+b, 2*a*b, b*b)), atol=1e-10)
    np.testing.assert_allclose(dy, np.column_stack((a, a*a, 2*a*b)), atol=1e-10)
    np.testing.assert_allclose(dxx, np.column_stack((2+0*a, 2*b, 0*a)), atol=1e-10)
    np.testing.assert_allclose(dxy, np.column_stack((1+0*a, 2*a, 2*b)), atol=1e-10)
    np.testing.assert_allclose(dyy, np.column_stack((0*a, 0*a, 2*a)), atol=1e-10)


def _path(tmp_path, name):
    p = tmp_path/name
    p.mkdir()
    return p


def test_heldout_refits_use_only_kept_gold_and_both_banks(tmp_path, monkeypatch):
    rng = np.random.default_rng(90)
    weights = rng.normal(size=(70, 3))

    def feature(w):
        return torch.stack((w[0], w[1], .25*w[2], .15*w[0]*w[1], .1*w[0]**2, .1*w[1]**2))

    gold = living._points(feature, weights)
    diagnostic = 2*gold
    mean, axes, _ = prediction_basis(gold)
    coords = (gold-mean) @ axes
    quadratic = fit_weights(coords, weights, True)
    grid = sample_grid(coords, .1, 9)
    fit, patch, output = (_path(tmp_path, p) for p in ("fit", "patch", "output"))
    np.savez(fit/"predictions.npz", gold=gold, coords=coords)
    np.savez(fit/"quadratic.npz", **vars(quadratic))
    np.savez(patch/"patch.npz", grid=grid)
    original = {"period": "acquisition", "rows": [{"degree": "quadratic", "block_start": 10}],
                "summary": {"quadratic": {"film": {"relative_to_training_mean": .915}}}}
    (fit/"blocked.json").write_text(json.dumps(original))
    monkeypatch.setattr(living, "_trace", lambda *_: (weights, np.column_stack((gold, diagnostic))))
    monkeypatch.setattr(living, "_saved", lambda *_: (None, [(np.zeros(2), None)], (feature, lambda w: 2*feature(w))))
    actual = living.prediction_basis
    seen = []

    def inspect(data):
        seen.append(data.copy())
        return actual(data)

    monkeypatch.setattr(living, "prediction_basis", inspect)
    living.fit_period(output, None, None, fit, patch, lambda _: None, stops=3, basis_size=5)
    assert len(seen) == 1
    np.testing.assert_array_equal(seen[0], gold[np.r_[0:10, 30:70]])
    sweep = living.read(output/"sweep.json")
    assert [s["key"] for s in sweep["levels"]] == ["quadratic", "spline01", "spline02"]
    assert sweep["levels"][2]["edf"] > sweep["levels"][1]["edf"] > 6
    validation = living.read(output/"blocked.json")
    for key in ("spline01", "spline02"):
        record = validation["summary"][key]
        assert record["film"]["relative_to_training_mean"] == pytest.approx(
            record["diagnostic"]["relative_to_training_mean"])
        assert record["film"]["rms_error"]*2 == pytest.approx(record["diagnostic"]["rms_error"])
    assert validation["summary"]["quadratic"] == original["summary"]["quadratic"]


def test_mesh_display_roundtrip_and_supported_counts(tmp_path, monkeypatch, spline_cloud):
    _, points, _ = spline_cloud
    grid = sample_grid(points, .1, 9)
    space = living.SplineSpace.uniform(living._bounds(grid), 5)
    sweep = living.SplineSweep(space, points, points)
    chart = sweep.chart(sweep.penalty_at(9))
    fit, original, patch, fine, display, old_display = (_path(tmp_path, p) for p in
                                                        ("fit", "original", "patch", "fine", "new", "old"))
    np.savez(fit/"spline01.npz", coeff=chart.coeff, bounds=space.bounds, knots=space.knots)
    np.savez(fit/"coordinates.npz", coords=points)
    inside, distance = living.hull_support(grid, points)
    np.savez(original/"patch.npz", grid=grid, support=inside, distance=distance)

    def logits(w):
        x, y = w.unbind()
        return torch.stack((x, y, x*0)).reshape(1, 3)

    def feature(w):
        return (2*logits(w).softmax(-1).sqrt()).flatten()

    monkeypatch.setattr(living, "_saved", lambda *_: (None, [(np.zeros((1, 2)), np.ones(1))], (feature, feature)))
    monkeypatch.setattr(living, "_logit_function", lambda *_: (logits, None))
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        living.measure_patch(patch, None, None, fit, original, "spline01", lambda _: None)
        living.measure_patch(fine, None, None, fit, original, "spline01", lambda _: None,
                             refinement=True, refined_stations=13)
    finally:
        torch.set_num_threads(previous)
    measured = TerrainMesh.from_npz(patch/"patch.npz")
    np.testing.assert_array_equal(measured.grid, grid)
    assert np.allclose(measured.curvature[6:8, 4:6], .25, atol=.001)
    np.savez(old_display/"quadratic.npz", origin=np.zeros(3), basis=np.eye(3))
    living.display_stop(display, old_display, patch, "spline01", lambda _: None,
                        bending_weights=(.05,), refined_patch=fine, max_iterations=4)
    with np.load(display/"spline01.npz") as f:
        np.testing.assert_allclose(f["projection"], measured.features)
        np.testing.assert_array_equal(f["basis"], np.eye(3))
        assert f["metric_cells"].sum() > 0
    meta = living.read(display/"spline01.json")
    supported = meta["fidelity"]["projection"]["supported"]
    assert 0 < supported["count"] == supported["eligible"] == living._corners_all(inside).sum() < 64
    assert living.sealed_display_quality(patch, display, "spline01") == meta["fidelity"]
    audit = meta["geometry_refinement"]
    assert audit["coincident_vertices"] == audit["curvature_agree"] == 25
    assert audit["prediction_difference_max"] < 1e-13


def test_rigid_pose_cannot_change_lengths_and_invalid_cells_are_counted():
    rng = np.random.default_rng(219)
    x = rng.normal(size=(4, 5, 3))
    phi = .3
    target = x @ np.array([[np.cos(phi), np.sin(phi), 0], [-np.sin(phi), np.cos(phi), 0], [0, 0, 1]]) + 7
    aligned, audit = living._rigid_align(x, target, np.ones(x.shape[:2], dtype=bool))
    np.testing.assert_allclose(aligned, target, atol=1e-13)
    assert audit["rms"] < 1e-13
    audit = living._distortion(np.array([.3, np.nan, .1, 0.]), np.array([1, 1, 1, 0], bool), possible=4)
    assert audit["count"] == 2 and audit["eligible"] == 3 and audit["possible"] == 4
    assert audit["median"] == pytest.approx(.2)
