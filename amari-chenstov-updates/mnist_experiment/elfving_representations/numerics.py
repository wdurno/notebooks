"""Plan 21 encoder penalties, separate from the model likelihood."""

from dataclasses import dataclass
import math

import torch
from torch import Tensor


_RANK_RTOL = 1e-10


def _matrix(value: Tensor | None, name: str) -> Tensor:
    if value is None or value.ndim != 2 or min(value.shape) == 0:
        raise ValueError(f"{name} must be a nonempty matrix")
    if not value.is_floating_point():
        raise ValueError(f"{name} must be floating point")
    return value.to(dtype=torch.float64)


def _center(matrix: Tensor) -> Tensor:
    # Subtract a row first so exactly constant columns center to exact zeros.
    shifted = matrix - matrix[0]
    return shifted - shifted.mean(dim=0)


def _contrast(support: Tensor, left: Tensor | None, right: Tensor | None) -> Tensor:
    left = _matrix(left, "left")
    right = _matrix(right, "right")
    if left.shape != right.shape or left.shape[1] != support.shape[1]:
        raise ValueError("left and right must have matching (pairs, features) shapes")
    if left.device != support.device or right.device != support.device:
        raise ValueError("support, left and right must be on the same device")
    return (left - right).T


def _collapsed(scale_sq: Tensor) -> bool:
    return not bool((scale_sq >= torch.finfo(scale_sq.dtype).tiny) & scale_sq.isfinite())


def _factor(z: Tensor, epsilon: float) -> tuple[Tensor, Tensor]:
    if epsilon == 0 and torch.linalg.matrix_rank(z.detach()) < z.shape[1]:
        raise ValueError("undamped feature moment requires full column rank")
    moment = z.T @ z / z.shape[0]
    moment = (moment + moment.T) * 0.5
    damped = moment + epsilon * torch.eye(z.shape[1], dtype=z.dtype, device=z.device)
    return damped, torch.linalg.cholesky(damped)


def _pair_energy(weights: Tensor) -> Tensor:
    return weights.shape[0] * weights.square().sum(dim=0)


def _validate_rtol(rank_rtol: float) -> None:
    if not 0 < rank_rtol < 1:
        raise ValueError("rank_rtol must be between zero and one")


def _validate_settings(epsilon: float, variance_floor: float) -> None:
    if not math.isfinite(epsilon) or epsilon < 0:
        raise ValueError("epsilon must be finite and nonnegative")
    if not math.isfinite(variance_floor) or variance_floor <= 0:
        raise ValueError("variance_floor must be finite and positive")


@dataclass(frozen=True)
class TargetOracle:
    """Cached thin QR for fixed raw targets in the exact support row order."""

    q: Tensor
    r: Tensor


@torch.no_grad()
def prepare_target_oracle(target: Tensor, *, rank_rtol: float = _RANK_RTOL) -> TargetOracle:
    """Center raw support targets and reject a rank-deficient training oracle."""
    _validate_rtol(rank_rtol)
    y = _center(_matrix(target, "target"))
    if not torch.isfinite(y).all():
        raise ValueError("target must have finite centered values")
    if y.shape[0] <= y.shape[1]:
        raise ValueError("centered target must have full column rank")
    q, r = torch.linalg.qr(y, mode="reduced")
    singular = torch.linalg.svdvals(r)
    if singular[-1] <= rank_rtol * singular[0]:
        raise ValueError("centered target must have full column rank")
    return TargetOracle(q, r)


def _target_gaps(support: Tensor, gaps: Tensor | None, q: int, pairs: int) -> Tensor:
    gaps = _matrix(gaps, "gaps").detach()
    if gaps.shape != (pairs, q):
        raise ValueError("gaps must have shape (pairs, target coordinates)")
    if gaps.device != support.device or not torch.isfinite(gaps).all():
        raise ValueError("gaps must be finite and on the support device")
    return gaps.T


def penalty(
    arm: str,
    support: Tensor,
    left: Tensor | None = None,
    right: Tensor | None = None,
    gaps: Tensor | None = None,
    *,
    epsilon: float = 1e-6,
    variance_floor: float = 1e-8,
    target: Tensor | TargetOracle | None = None,
) -> Tensor:
    """Return the scalar penalty for arm A--G on uncentered features.

    A is a constant zero; B/C need only support (m, d). D--G also need
    query features (J, d). F/G additionally need fixed raw gaps (J, q) and
    raw targets (m, q) or their cached oracle. Only features receive gradients.
    Active penalties are computed and returned in float64 on the input device.
    """
    if arm == "A":
        return support.new_zeros(())
    if arm not in ("B", "C", "D", "E", "F", "G"):
        raise ValueError(f"unknown Plan 21 arm: {arm!r}")
    _validate_settings(epsilon, variance_floor)
    z = _center(_matrix(support, "support"))
    m, d = z.shape

    if arm == "B":
        inv_std = z.square().mean(dim=0).clamp_min(variance_floor).rsqrt()
        standardized = z * inv_std
        correlation = standardized.T @ standardized / m
        off_diagonal = correlation - correlation.diagonal().diag()
        return off_diagonal.square().sum() / max(d * (d - 1), 1)

    scale_sq = z.square().mean()
    if _collapsed(scale_sq):
        raise ValueError("feature scale is vanishing or nonfinite before normalization")
    scale = scale_sq.sqrt()
    z = z / scale

    if arm == "D":
        return (_contrast(z, left, right) / scale).square().mean()
    _, chol = _factor(z, epsilon)
    if arm == "C":
        return -2 * chol.diagonal().log().mean()

    c = _contrast(z, left, right) / scale
    weights = z @ torch.cholesky_solve(c, chol) / m
    if arm == "E":
        return _pair_energy(weights).mean()

    if target is None:
        raise ValueError("F and G require raw support targets or a target oracle")
    oracle = target if isinstance(target, TargetOracle) else prepare_target_oracle(target)
    if oracle.q.shape[0] != m or oracle.q.device != z.device:
        raise ValueError("target and support must have the same rows and device")
    g = _target_gaps(z, gaps, oracle.r.shape[0], c.shape[1])
    coordinates = torch.linalg.solve_triangular(oracle.r.T, g, upper=False)
    if arm == "F":
        return _pair_energy(weights - oracle.q @ coordinates).mean()
    return m * (oracle.q.T @ weights - coordinates).square().sum(dim=0).mean()


def _relative_norm(residual: Tensor, reference: Tensor) -> Tensor:
    norm = torch.linalg.vector_norm(reference, dim=0)
    return torch.where(norm > 0, torch.linalg.vector_norm(residual, dim=0) / norm, 0.0)


def _rank_summary(singular: Tensor, width: int, rank_rtol: float) -> dict[str, Tensor]:
    ranks = (singular > rank_rtol * singular[0]).sum()
    spectrum = (singular / singular[0]).square()
    return {
        "rank": ranks,
        "rank_tighter": (singular > rank_rtol / 10 * singular[0]).sum(),
        "rank_looser": (singular > rank_rtol * 10 * singular[0]).sum(),
        "condition": torch.where(ranks == width, singular[0] / singular[-1], torch.inf),
        "effective_rank": torch.where(
            ranks > 0, spectrum.sum().square() / spectrum.square().sum(), 0.0
        ),
    }


@torch.no_grad()
def diagnostics(
    support: Tensor,
    left: Tensor | None = None,
    right: Tensor | None = None,
    gaps: Tensor | None = None,
    *,
    epsilon: float = 1e-6,
    variance_floor: float = 1e-8,
    target: Tensor | None = None,
    rank_rtol: float = _RANK_RTOL,
) -> dict:
    """Report detached feature/solve health and per-pair energies for one damping.

    Conditions are for the design matrices, not their Gram matrices. Fractional
    residuals are norm ratios. For singular raw targets, SVD reports supported
    gaps explicitly; F/G are NaN for gaps outside the target span.
    """
    _validate_rtol(rank_rtol)
    _validate_settings(epsilon, variance_floor)
    z = _center(_matrix(support, "support"))
    m, d = z.shape
    variances = z.square().mean(dim=0)
    scale_sq = variances.mean()
    collapsed = _collapsed(scale_sq)
    result = {
        "epsilon": epsilon,
        "rank_rtol": rank_rtol,
        "variance_floor": variance_floor,
        "feature_scale": scale_sq.sqrt(),
        "feature_variances": variances,
        "variance_floor_hits": (variances < variance_floor).sum(),
        "near_zero_scale": bool(scale_sq < variance_floor),
        "collapsed": collapsed,
    }
    if not z.isfinite().all():
        return result
    if not collapsed:
        z = z / scale_sq.sqrt()
    _, singular, vh = torch.linalg.svd(z, full_matrices=False)
    result.update({f"feature_{key}": val for key, val in _rank_summary(singular, d, rank_rtol).items()})
    if collapsed or (left is None and right is None and target is None and gaps is None):
        return result

    c = _contrast(z, left, right) / scale_sq.sqrt()
    span = vh[singular > rank_rtol * singular[0]]
    damped, chol = _factor(z, epsilon)
    solved = torch.cholesky_solve(c, chol)
    weights = z @ solved / m
    result.update(
        out_of_span_fraction=_relative_norm(c - span.T @ (span @ c), c),
        solve_relative_residual=_relative_norm(damped @ solved - c, c),
        weight_energy=_pair_energy(weights),
    )
    if target is None and gaps is None:
        return result

    y = _center(_matrix(target, "target"))
    if y.shape[0] != m or y.device != z.device or not y.isfinite().all():
        raise ValueError("target must be finite and match the support rows and device")
    g = _target_gaps(z, gaps, y.shape[1], c.shape[1])
    u, singular, vh = torch.linalg.svd(y, full_matrices=False)
    result.update({f"target_{key}": val for key, val in _rank_summary(singular, y.shape[1], rank_rtol).items()})
    keep = singular > rank_rtol * singular[0]
    basis, target_span = u[:, keep], vh[keep]
    gap_in_span = target_span @ g
    gap_residual = _relative_norm(g - target_span.T @ gap_in_span, g)
    supported = gap_residual <= rank_rtol
    coordinates = gap_in_span / singular[keep, None]
    projected = basis.T @ weights
    reconstruction = m * (projected - coordinates).square().sum(dim=0)
    residual = _pair_energy(weights - basis @ projected)
    result.update(
        target_gap_supported=supported,
        target_gap_relative_residual=gap_residual,
        predicted_gaps=(y.T @ weights).T,
        oracle_energy=torch.where(supported, m * coordinates.square().sum(dim=0), torch.nan),
        f=torch.where(supported, reconstruction + residual, torch.nan),
        g=torch.where(supported, reconstruction, torch.nan),
        orthogonal_energy=residual,
    )
    return result
