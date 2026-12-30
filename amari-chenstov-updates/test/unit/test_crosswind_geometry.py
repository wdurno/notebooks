import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.optimize import minimize
from scipy.special import log_softmax

from mathematical_art.fisher_geometry import (
    FixedBankGeometry,
    TeacherBatch,
    coarsen_brownian,
    fit_teacher_batch,
    lagged_fisher,
    simulate_sde,
    spiral,
    track_teacher,
)


@pytest.fixture
def bank():
    rng = np.random.default_rng(110)
    n = 27
    groups = np.array([0] * 7 + [1] * 12 + [2] * 8)
    rho = rng.uniform(0.1, 3, n)
    # Different phases have substantially different total mass.
    rho *= np.array([1, 3, 8])[groups]
    return FixedBankGeometry(rng.normal(size=(n, 3)), groups, rho / rho.sum(),
                             rng.normal(size=(n, 3)))


def _central(fn, x, step=2e-5):
    return np.stack([(fn(x + step * e) - fn(x - step * e)) / (2 * step)
                     for e in np.eye(2)], axis=-1)


def test_lift_matches_two_independent_metric_calculations(bank):
    points = np.vstack([np.zeros(2), [[-1.2, 1.2], [1.2, -1.2]],
                        np.random.default_rng(7).uniform(-1.2, 1.2, (24, 2))])
    table = bank.tabulate(np.array([[-1.3, 1.5], [-1.4, 2.0], [-1.8, 1.6]]))
    dx = _central(table.lift, points)
    dz = _central(bank.feature, points)
    fisher = bank.score_fisher(points)
    assert_allclose(dx, table.jacobian(points), atol=5e-10)
    assert_allclose(table.lift(points), bank.lift_direct(points), atol=2e-11)
    assert_allclose(fisher, bank.fisher(points), atol=3e-16)
    for j in (dx, dz):
        metric = j.swapaxes(-1, -2) @ j
        rel = np.linalg.norm(metric - fisher, axis=(-2, -1)) / np.linalg.norm(fisher, axis=(-2, -1))
        assert max(rel) < 1e-7
    assert np.linalg.eigvalsh(fisher).min() > 0
    assert_allclose(table.lift([0, 0]), 0.0, atol=0)
    assert np.all(table.lift([-0.2, -0.3]) * [-1, -1, 1] > 0)
    with pytest.raises(ValueError, match="extend"):
        table.lift([2, 0])


def test_tangent_circle_and_negative_saddle_curvature(bank):
    table = bank.tabulate()
    x = np.array([[0.2, -0.4], [-0.5, 0.1]])
    contour = table.contour(x, 0.02)
    lengths = np.linalg.norm(contour - table.lift(x)[:, None], axis=-1)
    assert_allclose(lengths, 0.02, atol=2e-9)
    assert table.contour(x, 0.02, on_surface=True).shape == (2, 64, 3)
    step = 1e-4
    mix = (table.lift([step, step])[2] - table.lift([-step, step])[2]
           - table.lift([step, -step])[2] + table.lift([-step, -step])[2]) / (4 * step**2)
    d = table.jacobian([0, 0])
    k_numeric = -(mix / (d[0, 0] * d[1, 1]))**2
    assert bank.origin_curvature() < 0
    assert_allclose(k_numeric, bank.origin_curvature(), rtol=1e-6)


def test_quadrature_refinement_retains_metric_near_saturation():
    f = np.broadcast_to([0., -1., 0.2], (9, 3))
    bank = FixedBankGeometry(f, np.arange(9) % 3)
    x = np.array([[8.4, 0.9], [-8.7, 0.1], [0.08, -9.2], [-0.2, 0.15]])
    target = bank.score_fisher(x)

    def error(intervals):
        j = bank.tabulate((-10, 10), intervals=intervals).jacobian(x)
        difference = j.swapaxes(-1, -2) @ j - target
        return np.max(np.linalg.norm(difference, axis=(-2, -1)) /
                      np.linalg.norm(target, axis=(-2, -1)))

    coarse, fine = error(12), error(512)
    assert bank.probabilities(x).min() < 1e-7
    assert np.linalg.eigvalsh(target).min() > 0
    assert fine < 1e-6 < coarse


def test_full_metric_derivative_and_raw_lfu_projection(bank):
    x = np.array([[0.53, -0.66], [-0.2, 0.44]])
    prev = np.array([[-0.34, 0.4], [0.88, 0.7]])
    dx = x - prev
    eps = 1e-5
    diff = (bank.score_fisher(x + eps * dx) - bank.score_fisher(x - eps * dx)) / (2 * eps)
    exact, actual = bank.fisher_directional(x, dx)
    assert_allclose(actual, diff, rtol=1e-7, atol=1e-10)
    assert_allclose(exact, bank.score_fisher(x), atol=1e-15)
    old = bank.fisher(prev) * 0.01
    pi = 0.08
    out = lagged_fisher(bank, x, prev, old, pi, floor=0.1)
    raw = (1 - pi) * (old + diff) + pi * exact
    assert_allclose(out.raw_eigenvalues, np.linalg.eigvalsh(raw), atol=1e-9)
    assert (out.clipped > 0).any()
    assert np.linalg.eigvalsh(out.matrix).min() >= 0.1 - 1e-15


def test_teacher_step_matches_independent_likelihood_minimization(bank):
    x = np.array([0.17, -0.31])
    archive = bank.fisher(x)
    pi = 0.19
    s, a = np.array([0, 1, 17, 17, 25, 24, 26]), np.array([1, 2, 0, 2, 1, 2, 2])
    f = fit_teacher_batch(bank, x, archive, pi, batch=TeacherBatch(s[None], a[None]))

    def objective(y):
        offsets = np.array([*y, bank.kappa * y[0] * y[1]])
        logits = bank.logits[s] + offsets[bank.groups[s], None] * bank.contrast[s]
        delta = y - x
        return -log_softmax(logits, axis=-1)[np.arange(len(s)), a].mean() + (
            (1 - pi) * (delta @ archive @ delta) / (2 * pi)
        )

    ref = minimize(objective, x, method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-14})
    assert ref.success
    assert f.status[0] == "converged"
    assert_allclose(f.point[0], ref.x, atol=5e-8)
    assert_allclose(f.objective_end[0], ref.fun, atol=1e-14)
    fail = fit_teacher_batch(bank, x, archive, pi, batch=TeacherBatch(s[None], a[None]),
                             max_iterations=1, gradient_tolerance=1e-13)
    assert fail.status[0] == "iteration"
    assert_allclose(fail.point[0], x, atol=0)


def test_teacher_pairing_population_and_lag_order(bank):
    teacher = spiral(np.linspace(0, 0.18, 12))
    pi = np.full(len(teacher) - 1, 0.05)
    pi[3] = 0.0
    args = dict(teacher=teacher, pi=pi, seed=3, draws=32, replicas=5)
    a = track_teacher(bank, method="exact", **args)
    b = track_teacher(bank, method="lfu", **args)
    p = track_teacher(bank, method="population", **args)
    assert p.paths.shape == (len(teacher), 1, 2)
    assert_allclose(a.paths, track_teacher(bank, method="exact", **args).paths, atol=0)
    assert_allclose(a.paths[:2], b.paths[:2], atol=0)
    assert np.linalg.norm(a.paths[-1] - b.paths[-1]) > 0
    for result in (a, b, p):
        assert_allclose(result.paths[4], result.paths[3], atol=0)
        assert (result.fits.status[3] == "pi-zero").all()
        assert np.all(result.fits.objective_end <= result.fits.objective_start + 1e-14)
        assert np.min(result.teacher_kl) >= -1e-15
    f0 = bank.fisher(b.paths[0])
    f1 = bank.fisher(b.paths[1])
    move = b.paths[1] - b.paths[0]
    eps = 1e-5
    directional = (bank.fisher(b.paths[1] + eps * move) - bank.fisher(b.paths[1] - eps * move)) / (2 * eps)
    assert_allclose(b.archives.matrix[1], (1 - pi[1]) * (f0 + directional) + pi[1] * f1,
                    atol=1e-10)
    assert_allclose(b.archives.directional[4], 0.0, atol=0)


def test_sde_local_covariance_and_common_brownian_draws():
    fisher = np.array([[3, 0.8], [0.8, 0.6]])

    class ConstantMetric:
        def fisher(self, x):
            return np.broadcast_to(fisher, (*x.shape[:-1], 2, 2))

    m = 64
    h = m**-0.5
    pi = 0.8
    trial = simulate_sde(ConstantMetric(), sizes=(m, m * 16), time=[0, h], pi=pi,
                         seed=9, replicas=24000, decay=0, frequency=0)
    noise = trial.paths[1] - trial.paths[0]
    assert_allclose(noise[0], 2 * noise[1], atol=3e-16)
    expected = pi**2 * np.linalg.inv(fisher) / m
    assert_allclose(np.cov(noise[0].T), expected, rtol=0.035)
    assert_allclose(noise[0].mean(axis=0), 0, atol=0.002)
    eig, vec = np.linalg.eigh(fisher)
    symmetric_root = (vec * eig**-0.5) @ vec.T
    assert_allclose(noise[0, :4], m**-0.25 * pi * trial.increments[0, :4] @ symmetric_root,
                    atol=4e-16)


def test_sde_coupled_refinement_and_stop(bank):
    t = np.linspace(0, 0.1, 129)
    fine = simulate_sde(bank, time=t, replicas=4, sizes=[16384], seed=103)
    coupled = simulate_sde(bank, time=t[::2], sizes=[16384],
                           increments=coarsen_brownian(fine.increments))
    assert_allclose(fine.fluid[::2], coupled.fluid, atol=2e-15)
    assert np.linalg.norm(fine.paths[-1] - coupled.paths[-1]) < 0.02
    assert (fine.stop_step == -1).all()
    stopped = simulate_sde(bank, time=t, sizes=[64], min_eigenvalue=1e6)
    assert (stopped.stop_step == 1).all()
    assert (stopped.stop_reason == "weak-information").all()
    assert np.isnan(stopped.paths[1:]).all()
