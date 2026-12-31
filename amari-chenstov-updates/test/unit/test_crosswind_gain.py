import multiprocessing as mp
import os
import signal

import numpy as np
import pytest

from mathematical_art import gain_trial as gt
from mathematical_art.fisher_geometry.exact import FixedBankGeometry
from mathematical_art.fisher_geometry.gain import (Instrument, exact_risk, innovation_actions,
                                                   kalman_update, matched_alignment, oracle)


def instrument():
    rng = np.random.default_rng(42)
    return Instrument(FixedBankGeometry(rng.normal(size=(9, 3)), np.arange(9) % 3))


def test_matched_alignment_and_rank_one_conditional_oracle():
    assert matched_alignment(2, 1/16, 1/8) == .8125
    assert matched_alignment(16, 1/16, 1/8) == .375
    x = np.array([1., -2.])
    mu = np.array([-.7, 1.7])
    F = np.array([[2., .8], [.8, 3.]])
    V = np.array([[.6, .2], [.2, .3]])
    pi, gain, T, rhs, _, valid = oracle(x, F, mu, V)
    assert valid and np.linalg.matrix_rank(gain) == 1
    assert not np.allclose(gain, gain.T)
    np.testing.assert_allclose(gain@T, rhs)
    R = exact_risk(F, gain, x, mu, V)
    assert R < exact_risk(F, pi*np.eye(2), x, mu, V)
    Q = np.array([[.4, .2], [1.1, -1.5]])
    Qi = np.linalg.inv(Q)
    transformed = oracle(Q@x, Qi.T@F@Qi, Q@mu, Q@V@Q.T)
    np.testing.assert_allclose(transformed[1], Q@gain@Qi, atol=1e-14)
    np.testing.assert_allclose(transformed[0], pi)
    _, k, _, _, _, valid = oracle(x, F, np.array([0., .6]), np.diag([0., .3]))
    assert valid
    np.testing.assert_equal(k[:, 0], 0.)


def test_exact_proposal_moments_and_negative_gradient():
    g = instrument()
    a = np.array([[.5, -.9]])
    truth = np.array([[.8, -.6]])
    score = g.score(a)
    lp = g.g.log_prob(truth)
    mu, V = g.moments(score, lp, 1)
    states, actions = np.indices((9, 3))
    p = (np.exp(lp)*g.rho[:, None]).ravel()
    exhaustive = g.proposal(tuple(np.repeat(x, len(p), axis=0) for x in score),
                            states.reshape(-1, 1), actions.reshape(-1, 1))
    np.testing.assert_allclose(p@exhaustive, mu[0])
    residual = exhaustive-mu
    np.testing.assert_allclose(residual.T @ (p[:, None]*residual), V[0])
    gradients = []
    for v in np.eye(2)*1e-5:
        gradients.append((-np.sum(p*g.g.log_prob(a+v).ravel())
                          +np.sum(p*g.g.log_prob(a-v).ravel()))/2e-5)
    np.testing.assert_allclose(-score[4][0]@gradients, mu[0], atol=5e-10)


def test_b_and_d_coincide_on_isotropic_error_and_e_preserves_spectrum():
    W = np.array([[2., 1.], [1., 1.]])
    Wi = np.linalg.inv(W)
    X = Wi@Wi
    p, d, e, _, _ = innovation_actions(X, W, Wi, .1, np.array(.5))
    np.testing.assert_allclose(d, p*np.eye(2), atol=1e-12)
    np.testing.assert_allclose(e, d, atol=1e-12)
    _, d, e, raw, _ = innovation_actions(Wi@np.diag([1., -.5])@Wi, W, Wi, .1, np.array(.9))
    np.testing.assert_allclose(raw, [-.5, 1.])
    np.testing.assert_allclose(np.sort(np.linalg.eigvals(d)), np.sort(np.linalg.eigvals(e)))
    assert not np.allclose(d, e)


def test_joseph_update_symmetric_positive_and_cross_blocks_matter():
    P = np.eye(4)
    P[0, 2] = P[2, 0] = .4
    m, next_p = kalman_update(np.array([0., 0., 1., 0.]), P, np.eye(4)*.1,
                              np.array([2., 0.]), np.eye(2)*.1)
    assert m[0] > 1 and m[2] > 1
    np.testing.assert_allclose(next_p, next_p.T)
    assert np.linalg.eigvalsh(next_p).min() > 0


def run(checkpoint=None, **kwargs):
    g = instrument()
    return gt.trial(g, g, [gt.Rule(k, .05) for k in gt.ARMS], seed=15, panel="fresh",
                    regime="line", replica=[0, 1], ticks=16, m=8, width=64, radius=1.35,
                    warm=3, checkpoint=checkpoint, identity="parity", checkpoint_seconds=0, **kwargs)


def test_no_current_label_leak(monkeypatch):
    plain = run()
    original = gt.stream

    def changed(*args):
        teacher, lp, states, actions, init, angle = original(*args)
        actions[:, 8:, :] = (actions[:, 8:, :]+1) % 3
        return teacher, lp, states, actions, init, angle

    monkeypatch.setattr(gt, "stream", changed)
    altered = run()
    np.testing.assert_array_equal(plain["gains"][:, :, :9], altered["gains"][:, :, :9])
    assert not np.array_equal(plain["paths"][:, :, 9:], altered["paths"][:, :, 9:])


def test_hard_kill_and_repeated_resume(tmp_path):
    ck = tmp_path/"checkpoint.npz"

    def worker():
        def beat():
            if int(gt.load_arrays(ck)["tick"]) == 5:
                os.kill(os.getpid(), signal.SIGKILL)
        run(ck, beat=beat)

    p = mp.get_context("fork").Process(target=worker)
    p.start()
    p.join(15)
    assert p.exitcode == -signal.SIGKILL
    assert int(gt.load_arrays(ck)["tick"]) == 5
    # A partial next-generation write must not hide the committed checkpoint.
    ck.with_suffix(".writing").write_bytes(b"interrupted")
    plain = run()
    for _ in range(2):
        resumed = run(ck)
        for key in plain.keys()-{"seconds"}:
            np.testing.assert_array_equal(plain[key], resumed[key])
    state = gt.load_arrays(ck)
    state["identity"] = "wrong"
    gt.save_arrays(ck, state)
    with pytest.raises(ValueError, match="identity"):
        run(ck)
