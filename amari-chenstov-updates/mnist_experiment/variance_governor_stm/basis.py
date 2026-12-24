"""Deterministic, input-only STM Fisher charts for Plan 20 Fix 1.

For Gaussian output noise with variance four, the input-cohort likelihood
Fisher is mean(J_S.T @ J_S) / 4. Scores and loss gradients g=-s give the
same Fisher. This module neither adds curvature from penalties nor uses labels.
"""

import math
from numbers import Integral, Real

import torch


def _canonical_subspace(vectors):
    """Pivoted, reorthogonalized projected coordinates, independent of gauge."""
    n, rank = vectors.shape
    if rank == n:
        return torch.eye(n, dtype=vectors.dtype, device=vectors.device)
    projector = vectors @ vectors.mT
    basis = vectors.new_empty((n, 0))
    tolerance = 64 * n * torch.finfo(vectors.dtype).eps
    for _ in range(rank):
        residual = projector - basis @ basis.mT
        norms = residual.square().sum(0)
        # Roundoff-level norm ties use the first coordinate, not solver gauge.
        pivot = int(torch.nonzero(norms >= norms.max() - tolerance)[0, 0])
        column = projector[:, pivot].clone()
        for _ in range(2):
            column -= basis @ (basis.mT @ column)
        norm = torch.linalg.vector_norm(column)
        if float(norm) <= tolerance:
            raise ValueError("numerically singular projected-coordinate basis")
        basis = torch.cat((basis, (column / norm).unsqueeze(1)), dim=1)
    return basis


@torch.no_grad()
def spectral_basis(fisher: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Return descending float64 modes and finite, JSON-scalar diagnostics.

    The input is symmetrized without mutation; output stays on its device and
    is detached. Negative eigenvalues within 64*n*eps64 times the spectral
    radius are clipped and recorded; more negative values are invalid. No
    unit-scale floor is used, so small but informative Fishers retain rank.

    Clusters whose total eigenvalue span is within that same tolerance use a
    canonical projected-coordinate basis. Such modes preserve the cluster's
    eigenspace, but individual eigenpair residuals can be as large as the tie
    tolerance. Clustering never chains together a larger spectral span. All
    Signs use the first coordinate within 64*n*eps64 of maximum magnitude,
    made positive, so equal-magnitude sign pivots are also roundoff-stable.
    Zero modes remain available and do not imply permanently inactive STM.
    """
    if (not isinstance(fisher, torch.Tensor) or fisher.layout != torch.strided
            or fisher.ndim != 2 or fisher.shape[0] != fisher.shape[1]
            or not fisher.shape[0] or fisher.is_complex() or fisher.dtype == torch.bool):
        raise ValueError("Fisher must be a nonempty, square, real dense tensor")
    matrix = fisher.detach().to(dtype=torch.float64)
    if not bool(torch.isfinite(matrix).all()):
        raise ValueError("Fisher entries must be finite")
    matrix = .5 * matrix + .5 * matrix.mT
    n = matrix.shape[0]
    scale = float(matrix.abs().max())
    normalized = matrix / scale if scale else matrix
    ascending, vectors = torch.linalg.eigh(normalized)
    raw = ascending.flip(0)
    vectors = vectors.flip(1)
    if not bool(torch.isfinite(raw).all() and torch.isfinite(vectors).all()):
        raise ValueError("nonfinite Fisher eigendecomposition")
    tolerance = 64 * n * torch.finfo(torch.float64).eps * float(raw.abs().max())
    if float(raw[-1]) < -tolerance:
        raise ValueError("Fisher has negative eigenvalues beyond numerical tolerance")
    values = raw.clamp_min(0)

    tie_clusters = tied_modes = 0
    largest_tie_cluster = 1
    max_tie_span = 0.
    start = 0
    while start < n:
        stop = start + 1
        while stop < n and float(values[start] - values[stop]) <= tolerance:
            stop += 1
        if stop - start > 1:
            vectors[:, start:stop] = _canonical_subspace(vectors[:, start:stop])
            tie_clusters += 1
            tied_modes += stop - start
            largest_tie_cluster = max(largest_tie_cluster, stop - start)
            max_tie_span = max(max_tie_span, float(values[start] - values[stop - 1]))
        start = stop

    magnitudes = vectors.abs()
    sign_tolerance = 64 * n * torch.finfo(torch.float64).eps
    pivots = (magnitudes >= magnitudes.max(0).values - sign_tolerance).to(torch.int64).argmax(0)
    signs = vectors[pivots, torch.arange(n, device=vectors.device)].sign()
    vectors = vectors * signs.unsqueeze(0)
    eigenvalues = values * scale
    trace = float(eigenvalues.sum())
    matrix_norm = float(torch.linalg.matrix_norm(normalized))
    denominator = matrix_norm if matrix_norm else 1.
    reconstruction = (vectors * values.unsqueeze(0)) @ vectors.mT
    gaps = raw[:-1] - raw[1:]
    diagnostics = {
        "eigen_trace": trace,
        "leading_fraction": float(eigenvalues[0]) / trace if trace else 0.,
        "numerical_rank": int((values > tolerance).sum()),
        "min_eigenvalue_before_clipping": float(raw[-1]) * scale,
        "negative_eigenvalues_clipped": int((raw < 0).sum()),
        "negative_spectral_mass": float(-raw.clamp_max(0).sum()) * scale,
        "negative_tolerance": tolerance * scale,
        "leading_eigengap": float(gaps[0]) * scale if n > 1 else 0.,
        "min_eigengap": float(gaps.min()) * scale if n > 1 else 0.,
        "tie_tolerance": tolerance * scale,
        "tie_clusters": tie_clusters,
        "tied_modes": tied_modes,
        "largest_tie_cluster": largest_tie_cluster,
        "max_tie_span": max_tie_span * scale,
        "reconstruction_relative_error": float(torch.linalg.matrix_norm(
            normalized - reconstruction)) / denominator,
        "eigenpair_relative_error": float(torch.linalg.matrix_norm(
            normalized @ vectors - vectors * values.unsqueeze(0))) / denominator,
        "orthogonality_error": float(torch.linalg.matrix_norm(
            vectors.mT @ vectors - torch.eye(n, dtype=vectors.dtype, device=vectors.device))),
    }
    if not bool(torch.isfinite(eigenvalues).all()) or any(
            not math.isfinite(value) for value in diagnostics.values()):
        raise ValueError("nonfinite Fisher spectrum or diagnostics")
    return vectors, eigenvalues, diagnostics


def _sequence(values, name):
    if isinstance(values, torch.Tensor):
        if values.ndim != 1:
            raise ValueError(f"{name} must be a one-dimensional sequence")
        return values.detach().cpu().tolist()
    try:
        return list(values)
    except TypeError as error:
        raise ValueError(f"{name} must be a one-dimensional sequence") from error


def _finite_real(value):
    if not isinstance(value, Real) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def select_dimension(caps, variances, ceiling, safety) -> dict:
    """Choose the largest feasible dimension, retaining its original index.

    Test every candidate against safety*variance <= ceiling without assuming
    monotonicity or treating k=0 as zero variance. If none is feasible, return
    the minimum-variance candidate, breaking exact ties toward larger k, with
    feasible=False. Dimensions must be unique nonnegative integers; variances
    are finite and nonnegative; ceiling >= 0 and safety >= 1 must be finite.
    """
    caps = _sequence(caps, "caps")
    variances = _sequence(variances, "variances")
    if not caps or len(caps) != len(variances):
        raise ValueError("nonempty caps and matching variance counts required")
    if (any(not isinstance(k, Integral) or isinstance(k, bool) or k < 0 for k in caps)
            or len(set(caps)) != len(caps)):
        raise ValueError("caps must be distinct nonnegative integer dimensions")
    if any(not _finite_real(v) or v < 0 for v in variances):
        raise ValueError("variances must be finite nonnegative numbers")
    if (not _finite_real(ceiling) or ceiling < 0
            or not _finite_real(safety) or safety < 1):
        raise ValueError("finite ceiling >= 0 and safety >= 1 required")
    feasible = [i for i, value in enumerate(variances) if safety * value <= ceiling]
    index = (max(feasible, key=lambda i: caps[i]) if feasible else
             min(range(len(caps)), key=lambda i: (variances[i], -caps[i])))
    return {"index": index, "dimension": int(caps[index]), "feasible": bool(feasible)}
