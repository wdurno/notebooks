"""Detached Gaussian response forecasts; loss gradients are negative scores."""

import math
import time

import torch
from torch.func import jacrev

from mnist_experiment.fisher_memory_stm_capacity.model import flat_prediction
from mnist_experiment.fisher_memory_regression.runtime import synchronize


def stable_mask(scores, k):
    if scores.ndim != 1 or not torch.isfinite(scores).all() or not 0 <= k <= len(scores):
        raise ValueError("finite coordinate scores and a valid cap required")
    return torch.argsort(scores, descending=True, stable=True)[:k]


def restricted_response(H, gradient, indices):
    result = torch.zeros_like(gradient)
    if len(indices):
        block = H[indices][:, indices]
        result[indices] = -torch.linalg.solve(block, gradient[indices])
    return result


def jacobians(model, layout, theta, x, check=lambda: None):
    rows = []
    for image in x:
        check()
        def function(parameter):
            return flat_prediction(model, layout, parameter, image.unsqueeze(0))[0]
        rows.append(jacrev(function, chunk_size=18)(theta.detach()).detach().double())
    return torch.stack(rows) if rows else torch.empty(
        (0, model.output_dim, len(theta)), device=theta.device, dtype=torch.float64)


def metric_values(displacements, jac_new, jac_replay):
    """Return d.T M d without a dense predictive metric or covariance."""
    new = torch.einsum("nop,qp->qno", jac_new, displacements).square().sum(-1).mean(-1) / 4
    if not len(jac_replay):
        return new
    old = torch.einsum("nop,qp->qno", jac_replay, displacements).square().sum(-1).mean(-1) / 4
    return .5 * (new + old)


def response_draws(jac_new, jac_replay, history_gradient, h, caps, Q, seed,
                   *, fixed_indices=None, keep_responses=False):
    if Q < 2 or not len(jac_new) or h.shape != history_gradient.shape:
        raise ValueError("response forecast requires inputs, matching dimensions and Q >= 2")
    if not torch.isfinite(h).all() or (h <= 0).any():
        raise ValueError("forecast curvature must be positive finite")
    if any(not torch.isfinite(value).all() for value in
           (jac_new,jac_replay,history_gradient)):
        raise ValueError("forecast Jacobians and history gradient must be finite")
    if (jac_new.ndim != 3 or jac_replay.ndim != 3 or h.ndim != 1
            or jac_new.shape[-1] != len(h) or jac_replay.shape[1:] != jac_new.shape[1:]):
        raise ValueError("forecast Jacobians and coordinates must have matching shapes")
    p = len(h)
    caps = sorted(set(int(k) for k in caps))
    if not caps or caps[0] < 0 or caps[-1] > p:
        raise ValueError("invalid caps")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    # Y=f+2 epsilon; g=J.T(f-Y)/4=-J.T epsilon/2.
    noise = torch.randn((Q, len(jac_new), jac_new.shape[1]), generator=generator,
                        dtype=torch.float64).to(h.device)
    weight = .5 if len(jac_replay) else 1.
    gradients = -weight * torch.einsum("qno,nop->qp", noise, jac_new) / (2 * len(jac_new))
    scores = gradients.square() / h
    order = torch.argsort(scores, dim=-1, descending=True, stable=True)
    unmasked = -(gradients + history_gradient) / h
    variances, means, fixed_variance, responses = [], [], [], []
    for k in caps:
        active = order[:, :k]
        update = torch.zeros_like(unmasked).scatter(1, active, unmasked.gather(1, active))
        mean = update.mean(0, keepdim=True)
        variances.append(float(metric_values(update - mean, jac_new, jac_replay).sum() / (Q - 1)))
        means.append(float(metric_values(mean, jac_new, jac_replay)[0]))
        indices = fixed_indices[:k] if fixed_indices is not None else order[0, :k]
        fixed = torch.zeros_like(unmasked)
        fixed[:, indices] = unmasked[:, indices]
        fixed_variance.append(float(metric_values(fixed - fixed.mean(0), jac_new, jac_replay).sum() / (Q - 1)))
        if keep_responses:
            responses.append(update)
    result = dict(caps=caps, variances=variances, mean_motion=means,
                  fixed_variance=fixed_variance, draws=Q, seed=seed)
    if keep_responses:
        result["responses"] = responses
    return result


def choose_cap(forecast, ceiling, safety=1.):
    if not math.isfinite(ceiling) or ceiling < 0 or not math.isfinite(safety) or safety < 1:
        raise ValueError("finite nonnegative ceiling and safety >= 1 required")
    values = forecast["variances"]
    if any(not math.isfinite(v) or v < 0 for v in values):
        raise ValueError("invalid variance forecast")
    feasible = [i for i, v in enumerate(values) if safety * v <= ceiling]
    return max(feasible, key=lambda i: forecast["caps"][i]) if feasible else 0


def forecast(model, layout, theta, new_x, new_y, replay_x, replay_y, fisher,
             settings, objective, seed, caps, *, draws=32, check=lambda: None,
             backend="diagonal"):
    from mnist_experiment.fisher_memory.learner import _fisher_matrix
    from mnist_experiment.fisher_memory_stm_capacity.model import memory_indices
    started = time.perf_counter()
    check()
    parameter = theta.detach().clone().requires_grad_()
    value, parts = objective(parameter)
    total_gradient, = torch.autograd.grad(value, parameter)
    jn = jacobians(model, layout, theta, new_x, check)
    jr = jacobians(model, layout, theta, replay_x, check)
    with torch.no_grad():
        prediction = flat_prediction(model, layout, theta, new_x).double()
        residual = prediction - new_y.double()
        weight = .5 if len(replay_x) else 1.
        incoming = weight * torch.einsum("nop,no->p", jn, residual) / (4 * len(new_x))
        history = total_gradient.double() - incoming
        new_diag = jn.square().sum((0, 1)) / (4 * len(jn))
        replay_diag = jr.square().sum((0, 1)) / (4 * len(jr)) if len(jr) else torch.zeros_like(new_diag)
        G = _fisher_matrix(fisher, device=theta.device)
        ltm, stm = memory_indices(layout)
        omega = (1 - settings.pi) / settings.pi
        kappa = settings.ridge_ratio * float(G.trace() / len(ltm))
        h = weight * new_diag + (.5 * replay_diag if len(jr) else 0) + omega * kappa
        h[ltm.to(theta.device)] += omega * G.diagonal()
        positive = h[h > 0]
        floor = max(1e-12, float(positive.median()) * 1e-8 if len(positive) else 1e-12)
        floor_count = int((h < floor).sum())
        h = h.clamp_min(floor)
        order = stable_mask(incoming.square() / h, len(h))
        measurement=dict(h=h,jac_new=jn,jac_replay=jr,history_gradient=history,
            incoming_gradient=incoming,order=order,numerical_floor=floor,
            floor_count=floor_count,kappa=kappa,forecast_backend=backend)
        result = response_from_measurement(measurement,fisher,ltm,settings,caps,draws,seed,
                                          check=check)
    synchronize(theta.device)
    result.update(measurement,forecast_seconds=time.perf_counter()-started)
    return result


def response_from_measurement(measurement,fisher,ltm,settings,caps,draws,seed,
                              *,check=lambda:None,keep_responses=False):
    backend=measurement.get("forecast_backend","diagonal")
    if backend=="correlated":
        from mnist_experiment.variance_governor_correlated_probe import correlated_response_draws
        return correlated_response_draws(measurement,fisher,ltm,settings,caps,draws,seed,
            keep_responses=keep_responses,check=check)
    if backend!="diagonal":
        raise ValueError(f"unsupported response backend {backend}")
    return response_draws(measurement["jac_new"],measurement["jac_replay"],
        measurement["history_gradient"],measurement["h"],caps,draws,seed,
        fixed_indices=measurement["order"],keep_responses=keep_responses)

