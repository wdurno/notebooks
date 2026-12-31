"""Exact and causal gain calculations for Plan 25 Phase 6."""

import numpy as np

from .exact import FixedBankGeometry


def tr(a, b):
    return np.einsum("...ij,...ji->...", a, b)


def outer(a, b):
    return a[..., :, None] * b[..., None, :]


def mv(a, b):
    return (a @ b[..., None])[..., 0]


def sym(a):
    return (a + a.swapaxes(-1, -2)) * .5


def spectral(vectors, values):
    return (vectors * values[..., None, :]) @ vectors.swapaxes(-1, -2)


def geometry_from(path):
    with np.load(path, allow_pickle=False) as d:
        return FixedBankGeometry(d["logits"], d["groups"], d["weights"],
                                 d["contrast"], kappa=float(d["kappa"]))


class Instrument:
    def __init__(self, geometry):
        self.g = geometry
        self.rho = geometry.weights
        self.group_weight = self.rho[:, None] * np.eye(3)[geometry.groups]

    def score(self, x):
        g = self.g
        lp = g.log_prob(x)
        p = np.exp(lp)
        contrast = g.contrast - np.sum(p * g.contrast, axis=-1, keepdims=True)
        d = g.offset_jacobian(x)
        variances = np.sum(p * contrast**2, axis=-1) @ self.group_weight
        F = d.swapaxes(-1, -2) @ (variances[..., None] * d)
        v, U = np.linalg.eigh(F)
        good = v[..., 0] > np.maximum(1e-12, v[..., 1] * 1e-10)
        safe = np.where(good[..., None], v, 1.)
        return lp, contrast, d, F, spectral(U, 1/safe), spectral(U, np.sqrt(safe)), (
            spectral(U, 1/np.sqrt(safe))), v, good

    def proposal(self, score, states, actions):
        _, contrast, d, _, inverse, *_ = score
        n = np.arange(len(inverse))[:, None]
        values = contrast[n, states, actions]
        gradients = values[..., None] * d[n, self.g.groups[states]]
        return mv(inverse, gradients.mean(axis=-2))

    def moments(self, score, teacher_lp, m):
        _, contrast, d, _, inverse, *_ = score
        p = np.exp(teacher_lp)
        # Each score uses only the Jacobian row for its observed group.
        mean_by_group = np.sum(p*contrast, axis=-1) @ self.group_weight
        second_by_group = np.sum(p*contrast**2, axis=-1) @ self.group_weight
        j = d @ inverse
        jt = j.swapaxes(-1, -2)
        mean = mv(jt, mean_by_group)
        covariance = sym(jt @ (second_by_group[..., None]*j) - outer(mean, mean))/m
        return mean, covariance

    def kl(self, learner, teacher_lp):
        lp = self.g.log_prob(learner)
        return np.maximum(0., np.sum(np.exp(teacher_lp)*(teacher_lp-lp), axis=-1) @ self.rho)


def oracle(x, F, mean, variance):
    T = sym(variance + outer(mean, mean))
    rhs = -outer(x, mean)
    values, U = np.linalg.eigh(T)
    supported = values > np.maximum(1e-15, values[..., -1, None]*1e-12)
    inverse = spectral(U, np.divide(1., values, out=np.zeros_like(values), where=supported))
    gain = rhs @ inverse
    valid = ((values[..., 0] >= -1e-14)
             & (np.linalg.norm(gain @ T-rhs, axis=(-1, -2))
                <= 1e-10 + 1e-8*np.linalg.norm(rhs, axis=(-1, -2))))
    denom = tr(F, T)
    scalar = np.divide(tr(F, rhs), denom, out=np.zeros_like(denom), where=denom > 1e-15)
    return scalar, gain, T, rhs, values, valid


def exact_risk(F, K, x, mu, V):
    error = x + mv(K, mu)
    return np.sum(mv(F, error)*error, axis=-1) + tr(K.swapaxes(-1, -2) @ F @ K, V)


def innovation_actions(ema, W, WI, beta, angle):
    raw = sym(W @ ema @ W)
    values, U = np.linalg.eigh(raw)
    h = np.maximum(values, 0.)
    gains = h / (h + beta)
    pi = h.sum(axis=-1) / (h.sum(axis=-1) + 2*beta)
    c, s = np.cos(angle), np.sin(angle)
    Q = np.stack((c, -s, s, c), axis=-1).reshape(*angle.shape, 2, 2)
    return pi, WI @ spectral(U, gains) @ W, WI @ spectral(Q @ U, gains) @ W, values, U


def cosine_axis(axis, v, valid):
    norm2 = np.sum(v*v, axis=-1)
    return np.divide(np.sum(axis*v, axis=-1)**2, norm2,
                     out=np.full_like(norm2, np.nan), where=valid & (norm2 > 1e-24))


STATE = np.kron(np.array([[1., 1.], [0., 1.]]), np.eye(2))
I4 = np.eye(4)
I2 = np.eye(2)


def kalman_update(level_velocity, P, Q, z, B):
    predicted = level_velocity @ STATE.T
    prior = STATE @ P @ STATE.T + Q
    K = np.linalg.solve(prior[..., :2, :2] + B, prior[..., :2, :]).swapaxes(-1, -2)
    correction = I4 - np.concatenate((K, np.zeros_like(K)), axis=-1)
    new = predicted + mv(K, z-predicted[..., :2])
    return new, sym(correction @ prior @ correction.swapaxes(-1, -2) + K @ B @ K.swapaxes(-1, -2))


def matched_alignment(dimension, c, s):
    return 1-(dimension-1)*c*(c+s)/((dimension*c+s)*(2*c+s))
