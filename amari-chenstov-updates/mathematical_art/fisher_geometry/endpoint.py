"""Phase 4: a fixed prediction-space view, not an isometric embedding."""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.linalg import eigh
from scipy.sparse.linalg import svds


def categorical_feature(logits, weights):
    """Differentiable flattened 2 sqrt(rho_s p_theta(a|s)) in probe-bank order."""
    if logits.ndim != 2:
        raise ValueError("expected state-by-action logits")
    rho = torch.as_tensor(weights, dtype=logits.dtype, device=logits.device)
    if rho.shape != (len(logits),):
        raise ValueError("one weight is required per probe")
    return (2 * torch.exp(0.5 * (logits.log_softmax(-1) + rho.log()[:, None]))).flatten()


class PredictionJacobian:
    """JVP/VJP operators for a deterministic torch function flat theta -> flat Z.

    Use a frozen probe order, evaluation mode and no parameter mutation.
    Blocks are supplied as rows (one parameter or feature vector per row).
    """

    def __init__(self, feature, theta, *, block_size=16):
        self.feature = feature
        self.theta = theta.detach().clone()
        if (self.theta.ndim != 1 or not theta.is_floating_point()
                or not torch.isfinite(theta).all() or block_size < 1):
            raise ValueError("need a finite flat floating-point anchor and positive block size")
        self.block_size = block_size
        z, self._pullback = torch.func.vjp(feature, self.theta)
        if (z.ndim != 1 or not z.numel() or not torch.isfinite(z).all()
                or z.dtype != theta.dtype or z.device != theta.device):
            raise ValueError("feature must return a finite flat vector matching theta's dtype/device")
        self.origin = z.detach()

    def _blocks(self, vectors, width, fn, like):
        rows = torch.as_tensor(vectors, dtype=like.dtype, device=like.device)
        if rows.ndim not in (1, 2) or rows.shape[-1] != width:
            raise ValueError("vectors have incompatible shape for the Jacobian operator")
        if rows.ndim == 1:
            return fn(rows).detach()
        return torch.cat([torch.vmap(fn)(r).detach() for r in rows.split(self.block_size)])

    def jvp(self, vectors):
        def push(v):
            return torch.func.jvp(self.feature, (self.theta,), (v,))[1]

        return self._blocks(vectors, self.theta.numel(), push, self.theta)

    def vjp(self, vectors):
        return self._blocks(vectors, self.origin.numel(), lambda v: self._pullback(v)[0], self.origin)


@dataclass(frozen=True)
class PredictionSVD:
    left: torch.Tensor
    singular: torch.Tensor
    right: torch.Tensor
    forward_residual: torch.Tensor
    transpose_residual: torch.Tensor
    requested_rank: int
    support_cutoff: float


def prediction_svd(jac, rank=32, *, oversample=12, power_iterations=2, rtol=None, seed=0):
    """Randomized right range finder using batched J and J^T, never a full J."""
    if rank < 1 or oversample < 0 or power_iterations < 0 or (
        rtol is not None and (not np.isfinite(rtol) or rtol < 0)
    ):
        raise ValueError("invalid SVD rank, iteration count or tolerance")
    width = min(rank + oversample, jac.theta.numel(), jac.origin.numel())
    generator = torch.Generator(device=jac.origin.device).manual_seed(seed)
    probe = torch.randn((width, jac.origin.numel()), dtype=jac.origin.dtype,
                        device=jac.origin.device, generator=generator)
    q = torch.linalg.qr(jac.vjp(probe).T, mode="reduced").Q
    for _ in range(power_iterations):
        q_left = torch.linalg.qr(jac.jvp(q.T).T, mode="reduced").Q
        q = torch.linalg.qr(jac.vjp(q_left.T).T, mode="reduced").Q
    jq = jac.jvp(q.T).T
    u, s, vh = torch.linalg.svd(jq, full_matrices=False)
    rtol = max(jq.shape) * torch.finfo(s.dtype).eps if rtol is None else rtol
    cutoff = float(s[0]) * rtol
    keep = min(int((s > cutoff).sum()), rank)
    u, s, v = u[:, :keep], s[:keep], q @ vh[:keep].T
    if keep:
        forward = torch.linalg.vector_norm(jac.jvp(v.T).T - u * s, dim=0) / s
        transpose = torch.linalg.vector_norm(jac.vjp(u.T).T - v * s, dim=0) / s
    else:
        forward = transpose = s.clone()
    return PredictionSVD(u, s, v, forward, transpose, rank, cutoff)


def _np(x):
    if torch.is_tensor(x):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float64)


def _orient(a):
    if a.ndim == 1:
        return 1.0 if a[np.argmax(np.abs(a))] >= 0 else -1.0
    return np.where(a[np.argmax(np.abs(a), axis=0), np.arange(a.shape[1])] >= 0, 1.0, -1.0)


def _grid_features(feature, theta, directions, parameters, batch_size):
    offsets = torch.as_tensor(parameters, dtype=theta.dtype, device=theta.device)
    with torch.no_grad():
        return _np(torch.cat([
            torch.vmap(feature)(theta + batch @ directions.T) for batch in offsets.split(batch_size)
        ]))


@dataclass(frozen=True)
class EndpointChart:
    origin: np.ndarray
    basis: np.ndarray              # C, column 3 is zero only if no viewing axis exists
    parameter_basis: np.ndarray    # B in the endpoint parameter chart
    grid_parameters: np.ndarray    # (rows, columns, 2)
    grid_features: np.ndarray      # (rows, columns, feature)
    sheet: np.ndarray              # (rows, columns, 3)
    singular: np.ndarray
    forward_residual: np.ndarray
    transpose_residual: np.ndarray
    lift_residual: float
    movement_singular: np.ndarray
    zero_blocks: tuple
    third_axis: str
    late_start: int

    def project(self, features):
        """Use this same basis for the whole path and independent replicas."""
        return (_np(features) - self.origin) @ self.basis


def _trajectory(path, origin):
    z = _np(path)
    if z.ndim != 2 or z.shape[1:] != origin.shape or len(z) < 2 or not np.isfinite(z).all():
        raise ValueError("trajectory must contain at least two finite fixed-bank features")
    return z


def _tail_start(z, late_fraction):
    if not 0 < late_fraction <= 1:
        raise ValueError("late fraction must lie in (0,1]")
    return len(z) - 1 - int(np.ceil((len(z) - 1) * late_fraction))


def build_endpoint_chart(feature, theta, trajectory, *, rank=32, oversample=12,
                         power_iterations=2, seed=0, late_fraction=0.2,
                         half_width=0.35, grid_size=19, block_size=16,
                         rtol=None, movement_rtol=1e-6, residual_rtol=1e-5):
    """Choose a fixed view from late offsets and steps; grid width is in tangent units."""
    if (grid_size < 3 or grid_size % 2 != 1 or not np.isfinite(half_width)
            or half_width <= 0 or not np.isfinite([movement_rtol, residual_rtol]).all()
            or min(movement_rtol, residual_rtol) < 0):
        raise ValueError("require a positive half width, odd grid size and nonnegative tolerances")
    jac = PredictionJacobian(feature, theta, block_size=block_size)
    origin = _np(jac.origin)
    z = _trajectory(trajectory, origin)
    if not np.allclose(z[-1], origin, rtol=3e-6, atol=1e-8):
        raise ValueError("the trajectory endpoint does not match the fixed-bank model feature")
    svd = prediction_svd(jac, rank, oversample=oversample, power_iterations=power_iterations,
                         seed=seed, rtol=rtol)
    if len(svd.singular) < 2:
        raise ValueError("fewer than two supported endpoint tangent directions")
    start = _tail_start(z, late_fraction)
    late = z[start:]
    blocks, zero = [], []
    for name, block in (("offsets", late - origin), ("steps", np.diff(late, axis=0))):
        norm = np.linalg.norm(block)
        if norm > 0:
            blocks.append((block @ _np(svd.left)) / norm)
        else:
            zero.append(name)
    if not blocks:
        raise ValueError("no observed late movement supports an endpoint sheet")
    _, motion, vh = np.linalg.svd(np.vstack(blocks), full_matrices=False)
    numerical_motion = 10 * torch.finfo(theta.dtype).eps
    if len(motion) < 2 or motion[1] <= max(movement_rtol * motion[0], numerical_motion):
        raise ValueError("fewer than two supported directions of late movement")
    r = vh[:2].T
    a = _np(svd.left) @ r
    r *= _orient(a)
    a = _np(svd.left) @ r
    r_torch = torch.as_tensor(r, dtype=svd.singular.dtype, device=theta.device)
    b = svd.right @ (r_torch / svd.singular[:, None])
    lift_error = np.linalg.norm(_np(jac.jvp(b.T)).T - a) / np.linalg.norm(a)

    axis = np.linspace(-half_width, half_width, grid_size)
    grid = np.stack(np.meshgrid(axis, axis, indexing="xy"), axis=-1)
    features = _grid_features(feature, jac.theta, b, grid.reshape(-1, 2), block_size)
    delta = features - origin

    def residual(d):
        normal = d - (d @ a) @ a.T
        return normal - normal.mean(axis=0, keepdims=True)

    def leading(d):
        # Thin SVD can still be expensive at 512 probes; only the top right
        # direction matters. Use a small Gram when there are fewer rows.
        if not np.any(d):
            return 0.0, np.zeros(d.shape[1])
        if d.shape[0] < d.shape[1]:
            last = d.shape[0] - 1
            values, vectors = eigh(d @ d.T, subset_by_index=(last, last))
            power = np.sqrt(max(0, values[-1]))
            v = d.T @ vectors[:, -1] / power if power > 0 else np.zeros(d.shape[1])
        elif d.shape[1] > 64:
            v0 = np.random.default_rng(seed).standard_normal(min(d.shape))
            _, values, vh = svds(d, k=1, v0=v0)
            power, v = values[0], vh[0]
        else:
            _, values, vh = np.linalg.svd(d, full_matrices=False)
            power, v = values[0], vh[0]
        return power, v

    height, c = leading(residual(delta))
    threshold = max(residual_rtol, 10 * torch.finfo(theta.dtype).eps)
    third = "grid-residual"
    if height <= threshold * np.linalg.norm(delta):
        whole = z - origin
        height, c = leading(residual(whole))
        third = "path-only (flat reference sheet)"
        if height <= threshold * np.linalg.norm(whole):
            pos = np.argmin(np.sum(a**2, axis=1))
            c = np.eye(1, len(origin), pos)[0] - a @ a[pos]
            third = "view-only (flat reference sheet)"
    c -= a @ (a.T @ c)
    norm = np.linalg.norm(c)
    c = c * (_orient(c) / norm) if norm > 10 * np.finfo(float).eps and len(origin) > 2 else np.zeros_like(c)
    basis = np.column_stack((a, c))
    sheet = (delta @ basis).reshape(grid_size, grid_size, 3)
    return EndpointChart(
        origin, basis, _np(b), grid, features.reshape(grid_size, grid_size, -1), sheet,
        _np(svd.singular), _np(svd.forward_residual), _np(svd.transpose_residual),
        lift_error, motion, tuple(zero), third, start,
    )


def projection_diagnostics(chart, trajectory, *, late_fraction=0.2, batch_size=128):
    """Projection loss and full-space distance to the discretized sheet are distinct.

    Repeat with a finer grid to assess discretization, and inspect boundary hits.
    """
    if batch_size < 1:
        raise ValueError("positive batch size required")
    path = _trajectory(trajectory, chart.origin)
    start = _tail_start(path, late_fraction)
    delta = path - chart.origin
    grid = chart.grid_features.reshape(-1, len(chart.origin)) - chart.origin
    grid_norm = (grid**2).sum(axis=-1)
    rows, cols = chart.grid_features.shape[:2]
    indexes = np.empty(len(path), dtype=int)
    distance = np.empty(len(path))
    for i in range(0, len(path), batch_size):
        sl = slice(i, i + batch_size)
        # The path norm is constant across candidates, so need not be added.
        indexes[sl] = np.argmin(grid_norm - 2 * delta[sl] @ grid.T, axis=-1)
        distance[sl] = np.linalg.norm(delta[sl] - grid[indexes[sl]], axis=-1)
    r, c = np.unravel_index(indexes, (rows, cols))
    edges = (r == 0) | (r == rows - 1) | (c == 0) | (c == cols - 1)

    def ratio(d):
        denom = (d**2).sum()
        return float(((d @ chart.basis)**2).sum() / denom) if denom > 0 else np.nan

    step = np.diff(delta, axis=0)
    length = np.linalg.norm(step, axis=-1)
    projected = np.linalg.norm(step @ chart.basis, axis=-1)
    return {
        "offset_fraction_full": ratio(delta), "offset_fraction_late": ratio(delta[start:]),
        "step_fraction_full": ratio(step), "step_fraction_late": ratio(step[start:]),
        "local_length_ratio": np.divide(projected, length, out=np.full_like(length, np.nan), where=length > 0),
        "distance_to_grid": distance, "nearest_grid_index": np.stack((r, c), axis=-1),
        "grid_edge_hit": edges,
    }
