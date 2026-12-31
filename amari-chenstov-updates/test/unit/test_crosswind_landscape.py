"""Phase 7 geometry and trajectory invariants independent of the art seed."""

import numpy as np
import pytest
import torch

from mathematical_art.crosswind import TrainConfig, Trainer, prediction_embedding
from mathematical_art.fisher_geometry.endpoint import categorical_feature
from mathematical_art.fisher_geometry.landscape import Strip, gaussian_curvature, metric, transverse
from mathematical_art.landscape_exhibit import _audit, _crosses_edge, _intersection_audit
from mathematical_art.learn import train


def test_strip_retains_rotating_frame_derivative():
    q = np.array([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]])
    b = np.array([[0., 1., 0.], [0., 1., 1.], [0., 0., 1.]])
    s = Strip(lambda x: x, q, b, False)
    d = s.evaluate([[.35, .2], [1.35, 0.]], derivatives=True)
    np.testing.assert_allclose(d[0], [[1., 0., .2], [0., 1., .35]])
    np.testing.assert_allclose(metric(d)[0], [[1.04, .07], [.07, 1.1225]])
    assert s.edge_length(np.array([[0., .2]]), np.array([[1., .2]]))[0] == pytest.approx(
        np.sqrt(1.04))


def test_gaussian_curvature_of_flat_and_exact_saddle_at_origin():
    kappa = .9
    w = np.array([.2, .5, .6])
    tangent = np.array([[np.sqrt(w[0]), 0., 0.], [0., np.sqrt(w[1]), 0.]])
    seconds = np.zeros((3, 3))
    assert gaussian_curvature(tangent, seconds) == pytest.approx(0.)
    seconds[1, 2] = kappa*np.sqrt(w[2])
    assert gaussian_curvature(tangent, seconds) == pytest.approx(-kappa*kappa*w[2]/(w[0]*w[1]))


def test_transverse_fold_screen_distinguishes_crossing_from_planar_neighbors():
    a = np.array([[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]])
    b = np.array([[[.2, .2, -1.], [.2, .2, 1.], [.8, .2, 0.]]])
    assert _crosses_edge(b, a).item()
    assert not _crosses_edge(b+2, a).item()
    x, y = np.meshgrid(np.linspace(0, 1, 9), np.linspace(0, 1, 12))
    sheet = np.dstack([x, y, np.zeros_like(x)])
    report = _intersection_audit(sheet, np.ones((11, 8), dtype=bool))
    assert report["faces"] == 176
    assert report["transverse_intersections"] == 0


def test_score_gram_audit_and_unit_transverse_at_observed_knots():
    weights = np.array([.4, .6])
    def logits(x):
        return torch.stack((x, x.roll(1)*.7))

    def z(x):
        return categorical_feature(logits(x), weights)

    q = np.array([[0., 0., 0.], [.2, 0., 0.], [.4, 0., 0.], [.45, .12, 0.]])
    history = torch.vmap(z)(torch.from_numpy(q)).numpy()
    b, valid, checks = transverse(z, q, history, smooth=False, stride=1, rank=2,
                                   seed=2026, heartbeat=lambda _: None)
    # The last bend can exhaust the two-dimensional policy support.
    assert valid[:2].all()
    assert checks["orthogonality_max"] < 1e-7
    assert checks["unit_residual_max"] < 1e-10
    strip = Strip(z, q, b, False)
    grid = np.stack(np.meshgrid(np.arange(len(q)), [-.05, 0., .05], indexing="ij"), axis=-1)
    audit = _audit(strip, logits, weights, grid, np.broadcast_to(valid[:, None], grid.shape[:2]))
    assert audit["score_sum_error_max"] < 1e-10
    assert audit["prediction_difference_error_max"] < 1e-7


def test_all_snapshot_capture_resume_does_not_perturb_training(tmp_path, monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)
    layout = torch.zeros((5, 8))
    probability = torch.full((5,), .2)
    config = TrainConfig(episodes_per_batch=2)

    def init():
        return Trainer(config, seed=891)

    def obs(actor):
        with torch.no_grad():
            return prediction_embedding(actor, layout, probability).numpy()

    def interrupt(message):
        if "10/" in message:
            raise InterruptedError

    with pytest.raises(InterruptedError):
        train(tmp_path, "paused", init, 12, obs, interrupt, preserve_weights=True)
    a, pa, _ = train(tmp_path, "paused", init, 12, obs, lambda _: None, preserve_weights=True)
    b, pb, _ = train(tmp_path, "continuous", init, 12, obs, lambda _: None)
    np.testing.assert_array_equal(pa, pb)
    for va, vb in zip(a.actor.parameters(), b.actor.parameters()):
        assert torch.equal(va, vb)
    with np.load(tmp_path/"paused-00012.npz") as data:
        assert data["weights"].shape[0] == 13
