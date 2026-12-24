"""Joint LTM/STM Gaussian responses with a small STM Schur complement.

All gradients are loss gradients g=-s. No full parameter covariance is formed.
"""

import math
import time

import torch

from mnist_experiment.variance_governor.numerics import jacobians, metric_values
from mnist_experiment.variance_governor_correlated_probe import _operator
from mnist_experiment.fisher_memory_stm_capacity.model import flat_prediction, memory_indices
from mnist_experiment.fisher_memory_regression.runtime import synchronize
from .basis import spectral_basis
from .config import CAPS


class DiagonalFactorSolve:
    """Factor once, solve multiple right-hand sides, check the original system."""

    def __init__(self, diagonal, factor):
        if (diagonal <= 0).any() or not torch.isfinite(diagonal).all():
            raise ValueError("positive diagonal required; no hidden forecast ridge")
        self.diagonal, self.factor = diagonal, factor
        self.scaled = factor / diagonal[:, None]
        middle = torch.eye(factor.shape[1], device=factor.device, dtype=factor.dtype)
        middle = middle + factor.mT @ self.scaled
        self.chol = torch.linalg.cholesky((middle + middle.mT) / 2)

    def apply(self, values):
        return values * self.diagonal + (values @ self.factor) @ self.factor.mT

    def _solve(self, values):
        base = values / self.diagonal
        return base - (self.scaled @ torch.cholesky_solve(self.factor.mT @ base.mT, self.chol)).mT

    def solve(self, values):
        answer = self._solve(values)
        for attempt in range(3):
            error = values - self.apply(answer)
            residual = float((error.norm(dim=-1) / values.norm(dim=-1).clamp_min(1e-30)).max())
            if math.isfinite(residual) and residual <= 1e-8:
                return answer, residual
            if attempt < 2:
                answer += self._solve(error)
        raise ValueError(f"LTM solve residual {residual:.3g} exceeds tolerance")


@torch.no_grad()
def joint_responses(diagonal, factor, ltm, stm, basis, rhs, caps, check=lambda: None):
    """Solve P.T H P exactly for every leading STM prefix; rhs rows are -g."""
    ltm, stm = ltm.to(rhs.device), stm.to(rhs.device)
    solver = DiagonalFactorSolve(diagonal[ltm], factor[ltm])
    base, residual_a = solver.solve(rhs[:, ltm])
    cross = factor[ltm] @ (factor[stm].mT @ basis)
    inverse_cross, residual_b = solver.solve(cross.mT)
    ss = basis.mT @ (diagonal[stm, None] * basis + factor[stm] @ (factor[stm].mT @ basis))
    schur = ss - cross.mT @ inverse_cross.mT
    schur = (schur + schur.mT) / 2
    projected = rhs[:, stm] @ basis - base @ cross
    responses, residuals = [], []
    for k in caps:
        check()
        value = torch.zeros_like(rhs)
        value[:, ltm] = base
        if k:
            block = schur[:k, :k]
            chol = torch.linalg.cholesky(block)
            z = torch.cholesky_solve(projected[:, :k].mT, chol).mT
            value[:, stm] = z @ basis[:, :k].mT
            value[:, ltm] -= z @ inverse_cross[:k]
        full_error = diagonal * value + (value @ factor) @ factor.mT - rhs
        error = torch.cat((full_error[:, ltm], full_error[:, stm] @ basis[:, :k]), dim=1)
        target = torch.cat((rhs[:, ltm], rhs[:, stm] @ basis[:, :k]), dim=1)
        residual = float((error.norm(dim=-1) / target.norm(dim=-1).clamp_min(1e-30)).max())
        if not math.isfinite(residual) or residual > 1e-8:
            raise ValueError(f"joint restricted solve residual {residual:.3g}")
        responses.append(value)
        residuals.append(max(residual, residual_a, residual_b))
    return responses, residuals


def forecast(model, layout, theta, new_x, new_y, replay_x, fisher, settings,
             objective, c_s, seed, *, draws=32, caps=CAPS, check=lambda: None,
             basis_override=None, keep_responses=False):
    if type(draws) is not int or draws < 2:
        raise ValueError("conditional covariance requires at least two joint draws")
    started = time.perf_counter()
    check()
    parameter = theta.detach().clone().requires_grad_()
    value, _ = objective(parameter)
    gradient, = torch.autograd.grad(value, parameter)
    jn = jacobians(model, layout, theta, new_x, check)
    jr = jacobians(model, layout, theta, replay_x, check)
    ltm, stm = (v.to(theta.device) for v in memory_indices(layout))
    weight = .5 if len(jr) else 1.
    with torch.no_grad():
        incoming = weight * torch.einsum("nop,no->p", jn,
            flat_prediction(model, layout, theta, new_x).double() - new_y.double()) / (4 * len(jn))
        history = gradient.double() - incoming
        measurement = dict(jac_new=jn, jac_replay=jr)
        diagonal, factor, dense, _, kappa_l = _operator(measurement, fisher, ltm, settings)
        if dense is not None:
            # Dense support is for tiny analytical tests, not production matrices.
            raise ValueError("production forecast requires structured Fisher archive")
        s_g = kappa_l / settings.ridge_ratio
        diagonal[stm] += ((1 - settings.pi) / settings.pi) * s_g * (c_s - settings.ridge_ratio)
        basis_start = time.perf_counter()
        j_s = jn[:, :, stm].reshape(-1, len(stm))
        basis, eigenvalues, health = spectral_basis(j_s.mT @ j_s / (4 * len(jn)))
        if basis_override is not None:
            basis = basis_override.to(basis)
        synchronize(theta.device)
        basis_seconds = time.perf_counter() - basis_start
        caps = sorted(set(k for k in caps if k <= len(stm)) | {len(stm)})
        rng = torch.Generator(device="cpu").manual_seed(seed)
        noise = torch.randn((draws, len(jn), jn.shape[1]), generator=rng,
                            dtype=torch.float64).to(theta.device)
        gradients = -weight * torch.einsum("qno,nop->qp", noise, jn) / (2 * len(jn))
        # Noise and deterministic mean are solved separately to avoid subtracting
        # large history-driven responses when estimating centered variance.
        rhs = torch.cat((-gradients, -history[None]))
        responses, residuals = joint_responses(diagonal, factor, ltm, stm, basis, rhs, caps, check)
        variances, means = [], []
        for values in responses:
            centered = values[:draws] - values[:draws].mean(0)
            variances.append(float(metric_values(centered, jn, jr).sum() / (draws - 1)))
            means.append(float(metric_values(values[draws:] + values[:draws].mean(0), jn, jr)[0]))
    synchronize(theta.device)
    result = dict(caps=caps, variances=variances, mean_motion=means,
        basis=basis, eigenvalues=eigenvalues, spectral_health=health,
        basis_seconds=basis_seconds, forecast_seconds=time.perf_counter() - started,
        solve_residuals=residuals, jac_new=jn, jac_replay=jr, draws=draws)
    if keep_responses:
        result["responses"] = [v[:draws] + v[draws:] for v in responses]
    return result


def forecast_exact(model,layout,theta,new_x,new_y,replay_x,fisher,settings,
                   objective,c_s,seed,**kwargs):
    """Exact covariance contraction for the same fixed Gaussian response.

    Existing pseudo-draws still supply the mean-response diagnostic and optional
    audit branches. Variance and cap selection use deterministic Gaussian
    second moments; no finite-sample Monte Carlo error enters that decision.
    """
    started=time.perf_counter()
    measured=forecast(model,layout,theta,new_x,new_y,replay_x,fisher,settings,
                      objective,c_s,seed,**kwargs)
    with torch.no_grad():
        jn,jr=measured["jac_new"],measured["jac_replay"]
        ltm,stm=(v.to(theta.device) for v in memory_indices(layout))
        diagonal,factor,dense,_,kappa=_operator(measured,fisher,ltm,settings)
        if dense is not None:
            raise ValueError("exact production forecast requires a structured archive")
        diagonal[stm]+=(1-settings.pi)/settings.pi*(kappa/settings.ridge_ratio)*(c_s-settings.ridge_ratio)
        weight=.5 if len(jr) else 1.
        # Rows form a square root of Cov(g_new), not simulated observations.
        noise_factor=weight*jn.reshape(-1,len(theta))/(2*len(jn))
        responses,residuals=joint_responses(diagonal,factor,ltm,stm,measured["basis"],
            noise_factor,measured["caps"],kwargs.get("check",lambda:None))
        measured["monte_carlo_variances"]=measured["variances"]
        measured["variances"]=[float(metric_values(d,jn,jr).sum()) for d in responses]
        measured["solve_residuals"]=[max(a,b) for a,b in zip(measured["solve_residuals"],residuals)]
    synchronize(theta.device)
    measured.update(covariance_method="exact_gaussian",noise_basis_rows=len(noise_factor),
        forecast_seconds=time.perf_counter()-started)
    return measured
