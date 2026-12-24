"""Standalone Plan 20 H0-response probe; never installs a training override.

Selection remains g_new**2/h from the diagonal forecaster. Only the restricted
quadratic response changes. H0 is used exactly: no added damping, eigenvalue
clipping, inverse, or pseudoinverse. Loss gradients g are negative scores.
"""

from collections.abc import Mapping
import math
import statistics
import time

import torch

from mnist_experiment.fisher_memory.learner import _settings, _stop
from mnist_experiment.variance_governor.numerics import metric_values
from src.representations import (
    DenseFisher, DiagonalFisher, LowRankDiagonalFisher, representation_from_artifact,
)


VERSION = "correlated_H0_fixed_selector_v1"
DIRECT_LIMIT = 512


def _archive(value, device):
    if isinstance(value, Mapping):
        value = representation_from_artifact(dict(value), device=device)
    elif isinstance(value, torch.Tensor):
        value = DenseFisher(value)
    if not isinstance(value, (DenseFisher, DiagonalFisher, LowRankDiagonalFisher)):
        raise ValueError("unsupported Fisher archive representation")
    return value.to(device=device, dtype=torch.float64)


def _operator(measurement, fisher, ltm, cfg):
    jn, jr = measurement["jac_new"], measurement["jac_replay"]
    p, device = jn.shape[-1], jn.device
    archive = _archive(fisher, device)
    if archive.shape != (len(ltm), len(ltm)):
        raise ValueError("archive must use the supplied ordered LTM coordinates")
    omega = (1 - cfg.pi) / cfg.pi
    kappa = cfg.ridge_ratio * float(archive.diagonal_vector().mean())
    if "kappa" in measurement and not math.isclose(
            float(measurement["kappa"]), kappa, rel_tol=1e-7, abs_tol=1e-12):
        raise ValueError("measurement kappa differs from the supplied archive/settings")
    weight = .5 if len(jr) else 1.
    rows = [jn.reshape(-1, p) * math.sqrt(weight / (4 * len(jn)))]
    if len(jr):
        rows.append(jr.reshape(-1, p) * math.sqrt(.5 / (4 * len(jr))))
    diagonal = jn.new_full((p,), omega * kappa)
    dense = None
    if isinstance(archive, LowRankDiagonalFisher):
        diagonal[ltm] += omega * archive.residual_diagonal
        embedded = jn.new_zeros((p, archive.rank))
        embedded[ltm] = math.sqrt(omega) * archive.factor
        rows.append(embedded.mT)
    elif isinstance(archive, DiagonalFisher):
        diagonal[ltm] += omega * archive.values
    else:
        dense = archive.matrix
        if not torch.allclose(dense, dense.mT, rtol=1e-10, atol=1e-12):
            raise ValueError("dense archive must be symmetric")
        dense = omega * (dense + dense.mT) / 2
    factor = torch.cat(rows).mT.contiguous()
    positions = torch.full((p,), -1, dtype=torch.long, device=device)
    positions[ltm] = torch.arange(len(ltm), device=device)
    return diagonal, factor, dense, positions, kappa


def _blocks(diagonal, factor, dense, positions, indices):
    selected = factor[indices]
    blocks = selected @ selected.mT + torch.diag_embed(diagonal[indices])
    if dense is not None:
        local = positions[indices]
        valid = local >= 0
        local = local.clamp_min(0)
        blocks += dense[local[:, :, None], local[:, None, :]] * (
            valid[:, :, None] & valid[:, None, :])
    return (blocks + blocks.mT) / 2


def _relative_residual(error, rhs):
    return (error.norm(dim=-1) / rhs.norm(dim=-1).clamp_min(1e-30)).amax()


def _woodbury(diagonal, factor, rhs, tolerance):
    if (diagonal <= 0).any():
        raise ValueError("all-open Woodbury requires positive D; no hidden damping is added")
    scaled = factor / diagonal[:, None]
    middle = torch.eye(factor.shape[1], device=factor.device, dtype=factor.dtype) + factor.mT @ scaled
    chol = torch.linalg.cholesky((middle + middle.mT) / 2)

    def solve(values):
        base = values / diagonal
        correction = torch.cholesky_solve(factor.mT @ base.mT, chol)
        return base - (scaled @ correction).mT

    solution = solve(rhs)
    # Guard against Woodbury subtraction error with at most two refinements.
    for refinement in range(3):
        error = rhs - (diagonal * solution + (solution @ factor) @ factor.mT)
        residual = _relative_residual(error, rhs)
        if torch.isfinite(residual) and float(residual) <= tolerance:
            return solution, residual, refinement
        if refinement < 2:
            solution += solve(error)
    raise ValueError(f"Woodbury residual exceeds tolerance: {float(residual):.3g}")


def _moments(update, fixed, jn, jr):
    shifted = update - update[:1]
    offset = shifted.mean(0, keepdim=True)
    mean = update[:1] + offset
    fixed_shifted = fixed - fixed[:1]
    centered_fixed = fixed_shifted - fixed_shifted.mean(0, keepdim=True)
    values = metric_values(torch.cat((shifted - offset, mean, centered_fixed)), jn, jr)
    Q = len(update)
    return torch.stack((values[:Q].sum() / (Q - 1), values[Q], values[Q+1:].sum() / (Q - 1)))


@torch.no_grad()
def correlated_response_draws(measurement, fisher, ltm, settings, caps, Q, seed,
                              keep_responses=False, *, fixed_indices=None,
                              residual_tolerance=1e-8, check=lambda: None):
    """Replace responses only, using the existing forecast's exact pseudo-stream.

    ``measurement`` supplies jac_new/replay, history_gradient, h, and optional
    observed ``order``. The returned caps/variances/mean_motion/fixed_variance
    mirror numerics.response_draws. Optional responses are full-coordinate
    tensors, one (Q,p) tensor per cap; selected_indices records the unchanged
    draw-wise ranking. All-open uses Woodbury for structured archives; a dense
    archive is supported only for principal direct solves of at most 512.
    Every nonempty solve has an explicit relative residual check against H0.
    """
    started = time.perf_counter()
    _stop(check)
    cfg = _settings(settings)
    if cfg.replay_weight != .5:
        raise ValueError("paired Plan 20 pseudo-stream requires replay_weight=.5")
    if type(Q) is not int or Q < 2 or type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("Q >= 2 and an integer seed in [0,2**63) are required")
    if not math.isfinite(residual_tolerance) or residual_tolerance <= 0:
        raise ValueError("residual_tolerance must be positive finite")
    jn, jr, history, h = [measurement[key].detach().double() for key in
                          ("jac_new", "jac_replay", "history_gradient", "h")]
    if (jn.ndim != 3 or not len(jn) or jr.ndim != 3 or jr.shape[1:] != jn.shape[1:]
            or h.ndim != 1 or history.shape != h.shape or len(h) != jn.shape[-1]
            or not len(h) or (h <= 0).any()
            or any(not torch.isfinite(v).all() for v in (jn, jr, history, h))
            or any(v.device != h.device for v in (jn, jr, history))):
        raise ValueError("finite matching Jacobians/history and positive h are required")
    p = len(h)
    caps = list(caps)
    if not caps or any(type(k) is not int or not 0 <= k <= p for k in caps):
        raise ValueError("caps must be integer coordinate counts in range")
    caps = sorted(set(caps))
    if any(DIRECT_LIMIT < k < p for k in caps):
        raise ValueError("partial masks above 512 are outside this bounded probe")
    ltm = torch.as_tensor(ltm, device=h.device)
    if (ltm.ndim != 1 or ltm.dtype != torch.int64 or not len(ltm)
            or len(ltm.unique()) != len(ltm) or (ltm < 0).any() or (ltm >= p).any()):
        raise ValueError("ltm must contain unique int64 global coordinates in archive order")
    local_measurement = dict(measurement, jac_new=jn, jac_replay=jr)
    diagonal, factor, dense, positions, kappa = _operator(local_measurement, fisher, ltm, cfg)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn((Q, len(jn), jn.shape[1]), generator=rng, dtype=torch.float64).to(h.device)
    weight = .5 if len(jr) else 1.
    gradients = -weight * torch.einsum("qno,nop->qp", noise, jn) / (2 * len(jn))
    order = torch.argsort(gradients.square() / h, dim=-1, descending=True, stable=True)
    fixed_order = (measurement.get("order", order[0]) if fixed_indices is None else fixed_indices)
    fixed_order = torch.as_tensor(fixed_order, device=h.device)
    if (fixed_order.shape != (p,) or fixed_order.dtype != torch.int64
            or not torch.equal(fixed_order.sort().values, torch.arange(p, device=h.device))):
        raise ValueError("fixed_indices/order must be a full int64 coordinate permutation")
    rhs = -(gradients + history)
    moments, residuals, methods, refinements, responses = [], [], [], [], []
    for k in caps:
        _stop(check)
        update, fixed = torch.zeros_like(rhs), torch.zeros_like(rhs)
        refinement = 0
        if k == 0:
            residual = h.new_zeros(())
            method = "empty"
        elif k == p and dense is None:
            update, residual, refinement = _woodbury(diagonal, factor, rhs, residual_tolerance)
            fixed = update
            method = "woodbury"
        else:
            if k > DIRECT_LIMIT:
                raise ValueError("all-open above 512 requires a structured archive")
            selected = torch.cat((order[:, :k], fixed_order[None, :k]))
            blocks = _blocks(diagonal, factor, dense, positions, selected)
            chol = torch.linalg.cholesky(blocks)
            selected_rhs = rhs.gather(1, selected[:Q])
            solution = torch.cholesky_solve(selected_rhs[:, :, None], chol[:Q])[:, :, 0]
            fixed_rhs = rhs[:, fixed_order[:k]]
            fixed_solution = torch.cholesky_solve(fixed_rhs.mT, chol[-1]).mT
            residual = torch.maximum(
                _relative_residual((blocks[:Q] @ solution[:, :, None])[:, :, 0] - selected_rhs, selected_rhs),
                _relative_residual(fixed_solution @ blocks[-1].mT - fixed_rhs, fixed_rhs))
            if not torch.isfinite(residual) or float(residual) > residual_tolerance:
                raise ValueError(f"principal Cholesky residual exceeds tolerance: {float(residual):.3g}")
            update.scatter_(1, selected[:Q], solution)
            fixed[:, fixed_order[:k]] = fixed_solution
            method = "batched_principal_cholesky"
        moments.append(_moments(update, fixed, jn, jr))
        residuals.append(residual)
        methods.append(method)
        refinements.append(refinement)
        if keep_responses:
            responses.append(update)
    stats = torch.stack(moments).cpu()
    if not torch.isfinite(stats).all() or (stats < 0).any():
        raise ValueError("nonfinite or negative correlated predictive moments")
    result = dict(version=VERSION, caps=caps, variances=stats[:, 0].tolist(),
        mean_motion=stats[:, 1].tolist(), fixed_variance=stats[:, 2].tolist(),
        draws=Q, seed=seed, kappa=kappa, added_damping=0.,
        methods=methods, max_relative_residuals=torch.stack(residuals).cpu().tolist(),
        refinements=refinements, residual_tolerance=residual_tolerance,
        factor_columns=factor.shape[1], forecast_seconds=time.perf_counter() - started)
    if keep_responses:
        result.update(responses=responses, selected_indices=[order[:, :k] for k in caps])
    return result


def benchmark_snapshot(snapshot, *, device="cuda", caps=None, Q=32, seed=None,
                       repeats=3, warmup=1, check=lambda: None):
    """Parent-invoked only: benchmark a supplied saved B snapshot, without I/O.

    Requires snapshot settings, theta, new_x/y, replay_x/y, ages, fisher, anchor,
    seed and optional layout metadata, matching the ordinary audit snapshot.
    Example: benchmark_snapshot(saved_B_snapshot, device='cuda'). It measures
    the ordinary Jacobian+diagonal forecast once, then this correlated-only
    overhead on cached Jacobians. No training, fits, commits, or artifact writes
    occur. ``projected_total_seconds`` conservatively adds the two timings.
    """
    from mnist_experiment.fisher_memory_stm_capacity import core, model
    from mnist_experiment.fisher_memory_stm_capacity.run import bindings
    from mnist_experiment.variance_governor.config import CAPS, component_seed
    from mnist_experiment.variance_governor.numerics import forecast
    from mnist_experiment.fisher_memory_regression.runtime import synchronize

    if type(repeats) is not int or repeats < 1 or type(warmup) is not int or warmup < 0:
        raise ValueError("positive repeats and nonnegative warmup required")
    cfg = _settings(snapshot["settings"])
    theta = snapshot["theta"].detach().to(device)
    data = [snapshot[key].detach().to(theta) for key in
            ("new_x", "new_y", "replay_x", "replay_y", "ages")]
    fisher = snapshot.get("fisher", snapshot.get("fisher_L"))
    anchor = snapshot.get("anchor", snapshot.get("anchor_L"))
    caps = sorted(set(k for k in (CAPS if caps is None else caps) if k <= len(theta)))
    if len(theta) not in caps:
        caps.append(len(theta))
    seed = component_seed(snapshot["seed"], "governor_draws") if seed is None else seed
    callback = lambda: _stop(check)
    with model.use_chart("head_r1"), bindings():
        net, layout = model.build_model(0, device=device, dtype=theta.dtype, stm_config="head_r1")
        if "layout" in snapshot:
            layout.assert_metadata(snapshot["layout"])
        ltm, _ = model.memory_indices(layout)
        objective, _ = core.prepare_objective(net, layout, theta, *data, fisher, anchor,
            snapshot.get("condition", "fd_replay_ewc" if cfg.lambda_f else "replay_ewc"),
            cfg, snapshot.get("objective_seed", snapshot["seed"]), callback)
        measurement = forecast(net, layout, theta, *data[:4], fisher, cfg, objective,
                               seed, caps, draws=Q, check=callback)
        elapsed = []
        for iteration in range(warmup + repeats):
            callback()
            synchronize(theta.device)
            started = time.perf_counter()
            result = correlated_response_draws(measurement, fisher, ltm, cfg, caps, Q, seed, check=callback)
            synchronize(theta.device)
            if iteration >= warmup:
                elapsed.append(time.perf_counter() - started)
    return dict(version=VERSION, n=snapshot.get("n"), step=snapshot.get("step"),
        device=str(theta.device), dtype=str(theta.dtype), caps=caps, draws=Q,
        diagonal_forecast_seconds=measurement["forecast_seconds"], proxy_seconds=elapsed,
        proxy_median_seconds=statistics.median(elapsed),
        projected_total_seconds=measurement["forecast_seconds"] + statistics.median(elapsed),
        correlated=result, diagonal_variances=measurement["variances"])
