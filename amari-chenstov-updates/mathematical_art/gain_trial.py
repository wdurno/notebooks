"""Matched streams and resumable fixed-law tracking trials."""

from dataclasses import dataclass
import os
from pathlib import Path
import time

import numpy as np

from src.seeding import derive_component_seed
from .fisher_geometry.gain import (I2, Instrument, cosine_axis, exact_risk, innovation_actions,
                                   kalman_update, mv, oracle, outer, tr)
from .fisher_geometry.tracking import spiral


REGIMES = ("stationary", "line", "spiral")
ARMS = "ABCDEFG"


def save_arrays(path, arrays, *, compressed=False):
    path = Path(path)
    temp = path.with_suffix(".writing")
    with temp.open("wb") as stream:
        (np.savez_compressed if compressed else np.savez)(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def load_arrays(path):
    with np.load(path, allow_pickle=False) as arrays:
        return dict(arrays)


@dataclass(frozen=True)
class Rule:
    arm: str
    fixed: float
    half: int = 16
    eta: float = .0001


def stream(instrument, seed, panel, regime, replica, ticks, width, radius):
    """Fixed-width independent streams per replica and source; m only takes a prefix."""
    def gen(rep, name):
        return np.random.default_rng(derive_component_seed(seed, f"gain/{panel}/{regime}/{rep}/{name}"))

    t = np.linspace(0., 1., ticks+1)
    g = instrument.g
    angles = np.array([gen(i, "axis").uniform(0., 2*np.pi) for i in replica])
    axis = np.stack((np.cos(angles), np.sin(angles)), axis=-1)
    teacher = np.zeros((len(replica), ticks+1, 2))
    if regime == "line":
        teacher[:] = radius*np.sin(4*np.pi*t)[None, :, None]*axis[:, None, :]
    elif regime == "spiral":
        teacher[:] = spiral(t)
    elif regime != "stationary":
        raise ValueError(f"unknown schedule {regime}")
    teacher_lp = g.log_prob(teacher)
    states = np.stack([gen(i, "states").choice(len(g.weights), (ticks, width), p=g.weights)
                       for i in replica])
    uniforms = np.stack([gen(i, "actions").random((ticks, width)) for i in replica])
    cdf = np.cumsum(np.exp(teacher_lp[:, 1:]), axis=-1)[
        np.arange(len(replica))[:, None, None], np.arange(ticks)[None, :, None], states]
    actions = np.sum(uniforms[..., None] > cdf[..., :-1], axis=-1)
    initial_states = np.stack([gen(i, "initial-states").choice(len(g.weights), 512, p=g.weights)
                               for i in replica])
    initial_uniforms = np.stack([gen(i, "initial-actions").random(512) for i in replica])
    initial_cdf = np.cumsum(np.exp(teacher_lp[:, 0]), axis=-1)[
        np.arange(len(replica))[:, None], initial_states]
    initial_actions = np.sum(initial_uniforms[..., None] > initial_cdf[..., :-1], axis=-1)
    initial = teacher[:, 0] + instrument.proposal(instrument.score(teacher[:, 0]),
                                                  initial_states, initial_actions)
    shuffle = np.stack([gen(i, "shuffled-axis").uniform(0., np.pi, ticks) for i in replica])
    return teacher, teacher_lp, states, actions, initial, shuffle


def trial(instrument, diagnostic, rules, *, seed, panel, regime, replica, ticks, m, width,
          radius, warm, checkpoint=None, identity="", beat=lambda: None,
          shadow=False, collect_marginal=False, marginal=None, detailed=True, checkpoint_seconds=25):
    n = len(replica)
    a = len(rules)
    arm = np.tile(np.array([r.arm for r in rules]), n)
    fixed = np.tile([r.fixed for r in rules], n)
    alpha = np.tile(np.exp2(-1/np.array([r.half for r in rules], float)), n)
    eta = np.tile([r.eta for r in rules], n)
    targets, lp, s, action, init, rot = stream(instrument, seed, panel, regime, replica,
                                               ticks, width, radius)
    x = np.repeat(init, a, axis=0)
    F0inv = instrument.score(x)[4]
    B0 = F0inv/m
    b = n*a
    Q = np.zeros((b, 4, 4))
    Q[:, :2, :2], Q[:, :2, 2:] = B0/3., B0/2.
    Q[:, 2:, :2], Q[:, 2:, 2:] = B0/2., B0
    Q *= eta[:, None, None]
    P = np.zeros_like(Q)
    P[:, :2, :2], P[:, 2:, 2:] = F0inv/512., B0
    mean = np.concatenate((x, np.zeros_like(x)), axis=-1)
    q = np.full(b, 1./512)
    ema, mass = np.zeros((b, 2, 2)), np.zeros(b)
    path = np.zeros((n, a, ticks+1, 2))
    path[:, :, 0] = x.reshape(n, a, 2)
    shape = (n, a, ticks)
    out = {"kl": np.zeros(shape), "holds": np.zeros(shape, bool)}
    if detailed:
        out.update(fisher_error=np.zeros(shape), bank_kl=np.zeros(shape),
                   gains=np.zeros((*shape, 2, 2)), gain_eigs=np.zeros((*shape, 2)),
                   innovation=np.zeros((*shape, 2)), moves=np.zeros((*shape, 2)),
                   raw_ema=np.zeros((*shape, 2)), condition=np.zeros((*shape, 2)),
                   kalman_energy=np.zeros((*shape, 2)), oracle_condition=np.zeros((*shape, 2)))
    if shadow:
        out.update(pilot_tick=np.full((*shape, 4), np.nan), power=np.zeros((*shape, 5)),
                   clipped_scalar_risk=np.zeros((n, ticks)), marginal_risk=np.zeros((n, ticks, 2)),
                   window_bias=np.zeros((n, ticks, 2)))
    if collect_marginal:
        out.update(moment=np.zeros((n, ticks, 2, 2)), cross=np.zeros((n, ticks, 2, 2)))
    begin = 0
    active_seconds = 0.
    checkpoint = Path(checkpoint) if checkpoint else None
    if checkpoint and checkpoint.exists():
        ck = load_arrays(checkpoint)
        if str(ck["identity"]) != identity or not 0 <= int(ck["tick"]) <= ticks:
            raise ValueError("Trial checkpoint identity mismatch")
        begin = int(ck["tick"])
        active_seconds = float(ck["trial_seconds"])
        x, ema, mass, mean, P, q, path = (ck[k] for k in ("x", "ema", "mass", "mean", "P", "q", "path"))
        out = {key: ck[key] for key in out}
    idx = np.repeat(np.arange(n), a)
    deterministic_K = np.zeros((b, 2, 2))
    oracle_arm = np.flatnonzero(np.isin(arm, ["F", "G"]))
    need_ema = np.isin(arm, ["B", "D", "E"]).any()
    need_kf = (arm == "C").any()
    fi = instrument.g.fisher(targets[:, 1:]) if detailed else None
    diag_lp = diagnostic.g.log_prob(targets[:, 1:]) if detailed else None
    M0 = instrument.g.fisher(np.zeros(2)) if shadow else None
    start = last_ck = time.monotonic()
    for tick in range(begin, ticks):
        score = instrument.score(x)
        _, _, _, F, inverse, W, WI, eig, good = score
        B = inverse/m
        v_energy = np.zeros((b, 2))
        raw = np.zeros((b, 2))
        Teig = np.zeros((b, 2))
        K = deterministic_K + fixed[:, None, None]*I2
        if need_ema and tick >= warm:
            H = ema / np.maximum(mass, 1e-100)[:, None, None]
            pi, kd, ke, raw, U = innovation_actions(H, W, WI, 1./m, rot[idx, tick])
            K[arm == "B"] = pi[arm == "B", None, None]*I2
            K[arm == "D"] = kd[arm == "D"]
            K[arm == "E"] = ke[arm == "E"]
        if need_kf and tick >= warm:
            v = mean[:, 2:]
            v_energy = np.column_stack((np.sum(v*mv(F, v), axis=-1),
                                        tr(F, P[:, 2:, 2:] + Q[:, :2, :2])))
            power = np.maximum(0., v_energy.sum(axis=-1)) + 2*q
            pi_c = power/(power+2./m)
            K[arm == "C"] = pi_c[arm == "C", None, None]*I2

        # Oracle inputs are evaluated separately from causal recommendations.
        target = targets[idx, tick+1]
        target_lp = lp[idx, tick+1]
        discrepancy = x-target
        if shadow or collect_marginal or len(oracle_arm):
            select = slice(None) if shadow or collect_marginal else oracle_arm
            mu, V = instrument.moments(tuple(e[select] for e in score), target_lp[select], m)
            pi_o, k_o, T, rhs, te, valid = oracle(discrepancy[select], F[select], mu, V)
            Teig[select] = te
            if shadow:
                K[arm == "F"] = pi_o[arm == "F", None, None]*I2
                K[arm == "G"] = k_o[arm == "G"]
                good[oracle_arm] &= valid[oracle_arm]
            elif len(oracle_arm):
                is_f = arm[oracle_arm] == "F"
                K[oracle_arm] = np.where(is_f[:, None, None], pi_o[:, None, None]*I2, k_o)
                good[oracle_arm] &= valid
        # The sampled current batch cannot enter a causal arm before this line.
        nu = instrument.proposal(score, s[idx, tick, :m], action[idx, tick, :m])
        step = mv(K, nu)
        good &= np.isfinite(step).all(axis=-1)
        step[~good] = 0.
        used = np.where(good[:, None, None], K, 0.)
        post = x + step
        if shadow:
            axes = U[..., :, 1] if tick >= warm else np.zeros_like(x)
            direction_ok = (raw[..., 1] > 0.) & (raw[..., 1] > raw[..., 0]+1e-10)
            err = post - target
            empirical = np.sum(err*mv(F, err), axis=-1)
            true_risk = exact_risk(F, used, discrepancy, mu, V)
            theta_move = target-targets[idx, tick]
            out["pilot_tick"][:, :, tick] = np.stack((
                true_risk, empirical, cosine_axis(axes, mv(W, -discrepancy), direction_ok),
                cosine_axis(axes, mv(W, theta_move), direction_ok)), axis=-1).reshape(n, a, 4)
            good_axis = np.where(direction_ok[:, None], axes, np.eye(2)[1])
            cross_axis = good_axis[..., ::-1] * np.array([-1., 1.])
            empirical_whitened = mv(W, nu)
            predicted = np.maximum(raw, 0.) + 1./m
            out["power"][:, :, tick] = np.stack((
                predicted[..., 1], predicted[..., 0], (good_axis*empirical_whitened).sum(-1)**2,
                (cross_axis*empirical_whitened).sum(-1)**2, tr(F, V)), axis=-1).reshape(n, a, 5)
            out["window_bias"][:, tick] = (mu + discrepancy)[::a]
            out["clipped_scalar_risk"][:, tick] = exact_risk(
                F[::a], np.clip(pi_o[::a], 0, 1)[:, None, None]*I2, discrepancy[::a], mu[::a], V[::a])
            if marginal is not None:
                for j, alt in enumerate(marginal[tick]):
                    out["marginal_risk"][:, tick, j] = exact_risk(M0, alt, discrepancy[::a], mu[::a], V[::a])
        if collect_marginal:
            out["moment"][:, tick], out["cross"][:, tick] = T[::a], rhs[::a]
        out["kl"][:, :, tick] = instrument.kl(post, target_lp).reshape(n, a)
        out["holds"][:, :, tick] = (~good).reshape(n, a)
        if detailed:
            err = post-target
            eig_gain = np.linalg.eigvals(used)
            if np.max(np.abs(eig_gain.imag)) > 1e-8:
                raise ValueError("Unexpected complex gain spectrum")
            for name, value in (
                ("fisher_error", np.sum(err*mv(fi[idx, tick], err), axis=-1)),
                ("bank_kl", diagnostic.kl(post, diag_lp[idx, tick])),
                ("gains", used), ("gain_eigs", np.sort(eig_gain.real, axis=-1)),
                ("innovation", nu), ("moves", step), ("raw_ema", raw),
                ("condition", eig), ("kalman_energy", v_energy), ("oracle_condition", Teig),
            ):
                out[name][:, :, tick] = value.reshape(n, a, *value.shape[1:])
        path[:, :, tick+1] = post.reshape(n, a, 2)
        if need_ema:
            ema = alpha[:, None, None]*ema + np.where(good[:, None, None], outer(nu, nu)-B, 0.)
            mass = alpha*mass + good
        if need_kf:
            valid_c = (arm == "C") & good
            mean[valid_c], P[valid_c] = kalman_update(mean[valid_c], P[valid_c], Q[valid_c],
                                                     (x+nu)[valid_c], B[valid_c])
            pi_used = (np.trace(used, axis1=-2, axis2=-1)/2.)
            if shadow:
                pi_used = np.repeat(pi_used[::a], a)
            q = np.where(arm == "C", (1.-pi_used)**2*q + pi_used**2/m, q)
        x = np.repeat(post[::a], a, axis=0) if shadow else post
        now = time.monotonic()
        if tick+1 == ticks or now-last_ck >= checkpoint_seconds:
            if checkpoint:
                save_arrays(checkpoint, {**out, "identity": identity, "tick": tick+1, "path": path,
                                         "x": x, "ema": ema, "mass": mass, "mean": mean,
                                         "P": P, "q": q, "trial_seconds": active_seconds+now-start})
            last_ck = now
            beat()
    return {**out, "paths": path, "teacher": targets, "replica": np.asarray(replica),
            "regime": np.array(regime), "m": np.array(m), "arms": np.array([r.arm for r in rules]),
            "seconds": np.array(active_seconds+time.monotonic()-start)}
