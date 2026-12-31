"""Order-independent, two-coordinate charts of recorded Crosswind policies."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse.linalg import svds
from scipy.spatial import ConvexHull, cKDTree

from .landscape import _points, gaussian_curvature, metric


def prediction_basis(z):
    """Choose a repeatable basis; reject a structurally one-dimensional cloud."""
    mean = z.mean(axis=0)
    centered = z-mean
    _, singular, v = svds(centered, k=2, rng=np.random.default_rng(0))
    if singular[0] < max(1e-10, 1e-5*singular[1]):
        raise ValueError("The prediction cloud does not support two coordinates")
    basis = v[::-1].T
    indices = np.argmax(abs(basis), axis=0)
    basis *= np.sign(basis[indices, (0, 1)])
    return mean, basis, singular[::-1]


def _design(p, quadratic):
    x, y = np.moveaxis(p, -1, 0)
    columns = [np.ones_like(x), x, y]
    if quadratic:
        columns += [x*x, x*y, y*y]
    return np.stack(columns, axis=-1)


@dataclass(frozen=True)
class WeightChart:
    center: np.ndarray
    scale: np.ndarray
    coeff: np.ndarray
    singular: np.ndarray

    @property
    def quadratic(self):
        return len(self.coeff) == 6

    def decode(self, p):
        return _design((p-self.center)/self.scale, self.quadratic) @ self.coeff

    def jacobian(self, p):
        x, y = np.moveaxis((p-self.center)/self.scale, -1, 0)
        dx = np.broadcast_to(self.coeff[1], (*x.shape, self.coeff.shape[-1])).copy()
        dy = np.broadcast_to(self.coeff[2], dx.shape).copy()
        if self.quadratic:
            a, b, c = self.coeff[3:]
            dx += 2*x[..., None]*a+y[..., None]*b
            dy += x[..., None]*b+2*y[..., None]*c
        return dx/self.scale[0], dy/self.scale[1]


def fit_weights(coords, weights, quadratic):
    coords, weights = np.asarray(coords, dtype=float), np.asarray(weights, dtype=float)
    if coords.ndim != 2 or coords.shape != (len(weights), 2) or weights.ndim != 2:
        raise ValueError("Expected two coordinates per recorded weight vector")
    center, scale = coords.mean(0), coords.std(0)
    if min(scale) <= 1e-10:
        raise ValueError("Missing coordinate support")
    h = _design((coords-center)/scale, quadratic)
    coeff, _, rank, singular = np.linalg.lstsq(h, weights, rcond=1e-9)
    if rank != h.shape[1]:
        raise ValueError("The recorded policies do not support this polynomial")
    return WeightChart(center, scale, coeff, singular)


def geometry_mask(g):
    x, y = g[..., 0, 0], g[..., 1, 1]
    return (x > 1e-10) & (y > 1e-10) & (np.linalg.det(g) > 1e-5*x*y)


@dataclass(frozen=True)
class Terrain:
    chart: WeightChart
    feature: object

    def evaluate(self, points, *, derivatives=False):
        points = np.asarray(points, dtype=float)
        flat = points.reshape(-1, 2)
        outputs = []
        for chunk in np.array_split(flat, max(1, (len(flat)+191)//192)):
            weights = self.chart.decode(chunk)
            if derivatives:
                outputs.append(np.stack(_points(self.feature, weights,
                                               directions=self.chart.jacobian(chunk)), 1))
            else:
                outputs.append(_points(self.feature, weights))
        joined = np.concatenate(outputs)
        return joined.reshape(*points.shape[:-1], *joined.shape[1:])

    def edge_length(self, start, finish, order=2):
        shape = start.shape[:-1]
        a, b = start.reshape(-1, 2), finish.reshape(-1, 2)
        nodes, weights = np.polynomial.legendre.leggauss(order)
        result = np.zeros(len(a))
        for lo in range(0, len(a), 192):
            sl = slice(lo, lo+192)
            delta = b[sl]-a[sl]
            for node, scale in zip((nodes+1)/2, weights/2):
                p = a[sl]+node*delta
                dx, dy = self.chart.jacobian(p)
                d = delta[:, :1]*dx + delta[:, 1:]*dy
                jvp, = _points(self.feature, self.chart.decode(p), directions=(d,))
                result[sl] += scale*np.linalg.norm(jvp, axis=-1)
        return result.reshape(shape)


def sample_grid(coords, margin, stations):
    bounds = np.array([coords.min(axis=0), coords.max(axis=0)])
    extra = margin*np.diff(bounds, axis=0)[0]
    axes = [np.linspace(a-b, c+b, stations) for a, c, b in zip(*bounds, extra)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)


def hull_support(points, coords):
    hull = ConvexHull(coords)
    equations = hull.equations
    inside = np.max(points @ equations[:, :2].T+equations[:, 2], axis=-1) <= 1e-12
    distance, _ = cKDTree(coords).query(points)
    return inside, distance


def curvature_check(terrain, points, deriv, values, spacing, mask, beat):
    """Compare two direct S(c) stencils; both include curvature of Phi."""
    shape = points.shape[:-1]
    p = points.reshape(-1, 2)
    d = deriv.reshape(len(p), 2, -1)
    z = values.reshape(len(p), -1)
    result = np.full(len(p), np.nan)
    indexes = np.flatnonzero(mask.flat)
    for take in np.array_split(indexes, max(1, (len(indexes)+191)//192)):
        if not len(take):
            continue
        pts, zs = p[take], z[take]
        checks = []
        for frac in (.25, .125):
            hu, hv = frac*np.asarray(spacing)
            u, v = np.array([hu, 0]), np.array([0, hv])
            eu = (terrain.evaluate(pts+u)+terrain.evaluate(pts-u)-2*zs)/(hu*hu)
            ev = (terrain.evaluate(pts+v)+terrain.evaluate(pts-v)-2*zs)/(hv*hv)
            euv = (terrain.evaluate(pts+u+v)-terrain.evaluate(pts-u+v)
                   -terrain.evaluate(pts+u-v)+terrain.evaluate(pts-u-v))/(4*hu*hv)
            checks.append(gaussian_curvature(d[take], np.stack([eu, euv, ev], axis=1)))
        a, b = checks
        result[take] = np.where(abs(a-b) <= .05+.15*abs(b), b, np.nan)
        beat(f"Refining curvature: {take[-1]+1:,}/{len(p):,} grid vertices")
    return result.reshape(shape)


def validation_terms(terrain, held_coords, actual, gold_mean):
    decoded = terrain.evaluate(held_coords)
    return np.sum((actual-decoded)**2, axis=-1), np.sum((actual-gold_mean)**2, axis=-1)
