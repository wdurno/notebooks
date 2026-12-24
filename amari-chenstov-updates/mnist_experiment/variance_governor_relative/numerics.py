"""Input-only STM charts and joint Gaussian variance for Plan 20 Fix 2."""

import math
import time
from numbers import Integral

import torch

from mnist_experiment.fisher_memory_regression.runtime import synchronize
from mnist_experiment.fisher_memory_stm_capacity.model import memory_indices
from mnist_experiment.variance_governor.numerics import jacobians, metric_values
from mnist_experiment.variance_governor_correlated_probe import _operator
from mnist_experiment.variance_governor_stm.basis import _finite_real, _sequence, spectral_basis
from mnist_experiment.variance_governor_stm.config import CAPS
from mnist_experiment.variance_governor_stm.numerics import joint_responses


_ROUNDOFF = 8 * math.ulp(1.)


def select_relative(caps, variances, rho, safety=1.):
    """Largest feasible prefix, comparing float64 increments without division.

    A common positive safety multiplier cancels, so it is never applied. Use
    eight float64 epsilons at the endpoint scale to flag boundary ties. For
    feasibility, limit slack to eight epsilons of the positive spread and at
    most half the remaining allowance to full STM. This keeps the interior
    rule meaningful even when the full spread is only a few ulps of V(0).
    Neither endpoint gets slack. Roundoff-sized negative inputs are clipped to
    zero for selection and counted; production contractions are sums of squares.
    """
    caps = _sequence(caps, "caps")
    variances = _sequence(variances, "variances")
    if (len(caps) != len(variances) or len(caps) < 2
            or any(not isinstance(k, Integral) or isinstance(k, bool) or k < 0 for k in caps)
            or len(set(caps)) != len(caps) or 0 not in caps):
        raise ValueError("distinct nonnegative caps including zero and full, with matching variances required")
    if not _finite_real(rho) or not 0 <= rho <= 1:
        raise ValueError("rho must be finite and in [0, 1]")
    if not _finite_real(safety) or safety <= 0:
        raise ValueError("safety must be finite and positive")
    if any(not _finite_real(v) for v in variances):
        raise ValueError("variances must be finite real numbers")

    frozen, full = caps.index(0), caps.index(max(caps))
    variances = list(map(float, variances))
    negative_tolerance = _ROUNDOFF * max(0., variances[frozen], variances[full])
    if any(v < -negative_tolerance for v in variances):
        raise ValueError("material negative variance forecast")
    values = [max(0., v) for v in variances]
    reference, all_open = values[frozen], values[full]
    spread = max(0., all_open - reference)
    rho = float(rho)
    allowance = rho * spread
    ceiling = reference if spread == 0 or rho == 0 else (
        all_open if rho == 1 else min(all_open, reference + allowance))
    slack = min(_ROUNDOFF * spread, .5 * (1 - rho) * spread) if 0 < rho < 1 else 0.

    # Subtract the common baseline before comparing, so a rounded ceiling
    # cannot silently erase a small but representable endpoint difference.
    gaps = [(v - reference) - allowance for v in values]
    strict = [i for i, gap in enumerate(gaps) if gap <= 0]
    feasible = [i for i, gap in enumerate(gaps) if gap <= slack]
    if spread > 0 and rho < 1 and full in feasible:
        # The rounded product rho*spread can equal spread at extreme scales.
        feasible.remove(full)
        if full in strict:
            strict.remove(full)
    if not feasible:
        raise ValueError("empty feasible set despite the frozen variance reference")
    index = max(feasible, key=caps.__getitem__)
    return dict(index=index, dimension=int(caps[index]), ceiling=ceiling, spread=spread,
        nonpositive_spread=all_open <= reference,
        strict_dimension=int(max(caps[i] for i in strict)), roundoff_tolerance=slack,
        boundary_tie_count=sum(abs(gap) <= negative_tolerance for gap in gaps),
        negative_variances_clipped=sum(v < 0 for v in variances))


@torch.no_grad()
def input_basis(model, layout, theta, new_x, *, check=lambda: None):
    """Return the shared Fix 1 basis and the Jacobian used to construct it."""
    started = time.perf_counter()
    if not len(new_x):
        raise ValueError("STM basis requires at least one new input")
    _, stm = memory_indices(layout)
    jn = jacobians(model, layout, theta, new_x, check)
    j_s = jn[:, :, stm.to(theta.device)].reshape(-1, len(stm))
    basis, eigenvalues, health = spectral_basis(j_s.mT @ j_s / (4 * len(jn)))
    synchronize(theta.device)
    return dict(basis=basis, eigenvalues=eigenvalues, spectral_health=health,
                jac_new=jn, basis_seconds=time.perf_counter() - started)


@torch.no_grad()
def forecast_exact(model, layout, theta, new_x, replay_x, fisher, settings, c_s,
                   *, caps=CAPS, check=lambda: None):
    """Contract the Fix 1 working-response covariance without sampling targets.

    For loss gradients g=-s and Y=f+2*epsilon, rows of weight*J/(2*m)
    factor Cov(-g_new). Replay and archive enter H and the prediction metric
    as in Fix 1, but their gradients are fixed, not additional noisy RHSs.
    """
    started = time.perf_counter()
    check()
    measured = input_basis(model, layout, theta, new_x, check=check)
    jn = measured["jac_new"]
    jr = jacobians(model, layout, theta, replay_x, check)
    ltm, stm = (v.to(theta.device) for v in memory_indices(layout))
    diagonal, factor, dense, _, kappa = _operator(dict(jac_new=jn, jac_replay=jr),
                                                 fisher, ltm, settings)
    if dense is not None:
        raise ValueError("exact production forecast requires a structured archive")
    diagonal[stm] += (1-settings.pi)/settings.pi * (kappa/settings.ridge_ratio) * (
        c_s-settings.ridge_ratio)
    caps = sorted({k for k in caps if k <= len(stm)} | {len(stm)})
    weight = .5 if len(jr) else 1.
    noise_factor = weight * jn.reshape(-1, len(theta)) / (2 * len(jn))
    responses, residuals = joint_responses(diagonal, factor, ltm, stm, measured["basis"],
                                           noise_factor, caps, check)
    variances = [float(metric_values(d, jn, jr).sum()) for d in responses]
    synchronize(theta.device)
    measured.update(caps=caps, variances=variances, jac_replay=jr, solve_residuals=residuals,
        covariance_method="exact_gaussian", noise_basis_rows=len(noise_factor),
        forecast_seconds=time.perf_counter() - started)
    return measured
