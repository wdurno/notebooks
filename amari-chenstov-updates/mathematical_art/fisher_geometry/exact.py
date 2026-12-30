"""Phase 2: exact intrinsic geometry of a fixed categorical probe bank."""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.special import logsumexp


def _array(x):
    return np.asarray(x, dtype=np.float64)


def _logp(logits):
    shifted = logits - logits.max(axis=-1, keepdims=True)
    return shifted - logsumexp(shifted, axis=-1, keepdims=True)


class FixedBankGeometry:
    """Use effective logits after temperature scaling; group IDs are 0, 1, 2.

    Methods accept leading batch dimensions. The bank is copied and read-only.
    Contrasts may be one action vector or one vector per probe state.
    """

    def __init__(self, logits, groups, weights=None, contrast=(-1, 0, 1), *, kappa=0.9):
        self.logits = _array(logits).copy()
        if self.logits.ndim != 2 or min(self.logits.shape) < 2:
            raise ValueError("logits must be a state-by-action matrix")
        n = len(self.logits)
        g = np.asarray(groups)
        if g.shape != (n,) or not np.isin(g, [0, 1, 2]).all() or len(np.unique(g)) != 3:
            raise ValueError("each state must belong to one of three nonempty groups")
        self.groups = g.astype(np.intp)
        self.weights = np.full(n, 1 / n) if weights is None else _array(weights).copy()
        if (self.weights.shape != (n,) or not np.isfinite(self.weights).all()
                or not (self.weights > 0).all() or not np.isclose(self.weights.sum(), 1)):
            raise ValueError("weights must be positive and sum to one")
        self.weights /= self.weights.sum()
        self.contrast = np.broadcast_to(_array(contrast), self.logits.shape).copy()
        self.kappa = float(kappa)
        if not all(np.isfinite(a).all() for a in (self.logits, self.contrast, self.kappa)):
            raise ValueError("logits, contrasts and kappa must be finite")
        self._group_data = []
        for j in range(3):
            mask = self.groups == j
            self._group_data.append((self.logits[mask], self.contrast[mask], self.weights[mask]))
        for a in (self.logits, self.groups, self.weights, self.contrast):
            a.flags.writeable = False

    def offsets(self, x):
        """(a, b, kappa*a*b), with the last dimension interpreted as a chart point."""
        x = _array(x)
        if x.ndim == 0 or x.shape[-1] != 2:
            raise ValueError("chart inputs must end in a pair (a, b)")
        a, b = np.moveaxis(x, -1, 0)
        return np.stack((a, b, self.kappa * a * b), axis=-1)

    def offset_jacobian(self, x):
        x = _array(x)
        d = np.zeros((*x.shape[:-1], 3, 2))
        d[..., 0, 0] = d[..., 1, 1] = 1
        d[..., 2, :] = self.kappa * x[..., ::-1]
        return d

    def log_prob(self, x):
        return _logp(self.logits + self.offsets(x)[..., self.groups, None] * self.contrast)

    def probabilities(self, x):
        return np.exp(self.log_prob(x))

    def feature(self, x):
        """Flattened Z, in state-major/action-minor bank order."""
        lp = self.log_prob(x)
        z = 2 * np.exp(0.5 * (lp + np.log(self.weights)[:, None]))
        return z.reshape(*z.shape[:-2], self.logits.size)

    def score_fisher(self, x):
        """Direct conditional score sum in the (a,b) chart."""
        p = self.probabilities(x)
        centered = self.contrast - (p * self.contrast).sum(axis=-1, keepdims=True)
        score = centered[..., None] * self.offset_jacobian(x)[..., self.groups, None, :]
        return np.einsum("...sa,...sai,...saj,s->...ij", p, score, score, self.weights)

    def _group_moment(self, j, v, derivative=False, *, batch_size=512):
        """Bound workspace regardless of the number of quadrature nodes or points."""
        v = _array(v)
        f, h, rho = self._group_data[j]
        var = np.empty(v.size)
        third = np.empty_like(var) if derivative else None
        flat = v.ravel()
        for i in range(0, len(flat), batch_size):
            sl = slice(i, i + batch_size)
            logits = f + flat[sl, None, None] * h
            p = np.exp(logits - logits.max(axis=-1, keepdims=True))
            p /= p.sum(axis=-1, keepdims=True)
            d = h - (h * p).sum(axis=-1, keepdims=True)
            second = p * d**2
            var[sl] = (second.sum(axis=-1) * rho).sum(axis=-1)
            if derivative:
                third[sl] = ((second * d).sum(axis=-1) * rho).sum(axis=-1)
        return (var.reshape(v.shape), third.reshape(v.shape)) if derivative else var.reshape(v.shape)

    def offset_information(self, u):
        u = _array(u)
        if u.ndim == 0 or u.shape[-1] != 3:
            raise ValueError("unrestricted offsets must end in a length-three vector")
        return np.stack([self._group_moment(j, u[..., j]) for j in range(3)], axis=-1)

    def fisher(self, x):
        d = self.offset_jacobian(x)
        return np.swapaxes(d, -1, -2) @ (self.offset_information(self.offsets(x))[..., None] * d)

    def fisher_directional(self, x, direction):
        """Full DF(x)[v], not just Amari-Chentsov. Also return F(x)."""
        u = self.offsets(x)
        d = self.offset_jacobian(x)
        dd = np.zeros_like(d)
        dd[..., 2, :] = self.kappa * _array(direction)[..., ::-1]
        du = (d @ _array(direction)[..., None])[..., 0]
        w, dw = (
            np.stack(parts, axis=-1)
            for parts in zip(*(self._group_moment(j, u[..., j], True) for j in range(3)))
        )
        dt = np.swapaxes(d, -1, -2)
        cross = dt @ (w[..., None] * dd)
        return (
            dt @ (w[..., None] * d),
            cross + np.swapaxes(cross, -1, -2) + dt @ ((dw * du)[..., None] * d),
        )

    def lift_direct(self, x, *, order=36):
        """Independent signed Gauss-Legendre integration, from zero to each offset."""
        u = self.offsets(x)
        nodes, weights = np.polynomial.legendre.leggauss(order)
        t = (1 + nodes) / 2
        return np.stack([
            0.5 * u[..., j] * (
                np.sqrt(self._group_moment(j, u[..., j, None] * t)) * weights
            ).sum(axis=-1)
            for j in range(3)
        ], axis=-1)

    def tabulate(self, bounds=(-2.0, 2.0), *, intervals=512, order=8):
        """Tabulate signed arc lengths with Hermite interpolation and no extrapolation.

        bounds are offset bounds, either shared (lo,hi) or one pair per group.
        Composite quadrature uses at most one cell's width per integration.
        """
        bounds = np.broadcast_to(_array(bounds), (3, 2)).copy()
        if (not np.isfinite(bounds).all() or not (bounds[:, 0] < 0).all()
                or not (bounds[:, 1] > 0).all() or intervals < 2 or order < 1):
            raise ValueError("bounds must straddle zero; need at least two intervals")
        nodes, weights = np.polynomial.legendre.leggauss(order)
        splines = []
        for j, (lo, hi) in enumerate(bounds):
            n_negative = np.clip(round(intervals * (-lo) / (hi - lo)), 1, intervals - 1)
            grid = np.r_[np.linspace(lo, 0, n_negative + 1), np.linspace(0, hi, intervals - n_negative + 1)[1:]]
            widths = np.diff(grid)
            points = grid[:-1, None] + widths[:, None] * (1 + nodes) / 2
            increments = 0.5 * widths * (np.sqrt(self._group_moment(j, points)) * weights).sum(axis=-1)
            negative = -np.cumsum(increments[:n_negative][::-1])[::-1]
            positive = np.cumsum(increments[n_negative:])
            splines.append(CubicHermiteSpline(
                grid, np.r_[negative, 0.0, positive],
                np.sqrt(self._group_moment(j, grid)), extrapolate=False,
            ))
        bounds.flags.writeable = False
        return LiftTable(self, bounds, tuple(splines))

    def origin_curvature(self):
        w = self.offset_information(np.zeros(3))
        if min(w[:2]) <= 0:
            raise ValueError("origin does not have two supported tangent directions")
        return -self.kappa**2 * w[2] / (w[0] * w[1])


@dataclass(frozen=True)
class LiftTable:
    geometry: FixedBankGeometry
    bounds: np.ndarray
    splines: tuple

    def _evaluate(self, x, derivative):
        u = self.geometry.offsets(x)
        if not (np.isfinite(u).all() and (u >= self.bounds[:, 0]).all()
                and (u <= self.bounds[:, 1]).all()):
            raise ValueError("offset outside the lift table; extend its domain")
        return np.stack([s(u[..., j], derivative) for j, s in enumerate(self.splines)], axis=-1)

    def lift(self, x):
        return self._evaluate(x, 0)

    def jacobian(self, x):
        return self._evaluate(x, 1)[..., None] * self.geometry.offset_jacobian(x)

    def contour(self, x, radius, *, points=64, on_surface=False):
        """Equal local predictive change, not automatically a confidence region."""
        angle = np.linspace(0, 2 * np.pi, points, endpoint=True)
        p = radius * np.stack([np.cos(angle), np.sin(angle)], axis=0)
        chol = np.linalg.cholesky(self.geometry.fisher(x))
        move = np.linalg.solve(np.swapaxes(chol, -1, -2), p).swapaxes(-1, -2)
        if on_surface:
            return self.lift(_array(x)[..., None, :] + move)
        return self.lift(x)[..., None, :] + move @ np.swapaxes(self.jacobian(x), -1, -2)
