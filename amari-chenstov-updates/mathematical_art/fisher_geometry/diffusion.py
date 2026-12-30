"""Phase 3A: a controlled Ito SDE, independent of the teacher fits."""

from dataclasses import dataclass

import numpy as np

from .exact import _array
from .tracking import spiral


def brownian_increments(time, *, replicas, seed):
    t = _array(time)
    if (t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all()
            or not (np.diff(t) > 0).all() or replicas < 1):
        raise ValueError("need strictly increasing finite time and a positive replica count")
    rng = np.random.default_rng(seed)
    return rng.standard_normal((len(t) - 1, replicas, 2)) * np.sqrt(np.diff(t))[:, None, None]


def coarsen_brownian(increments, factor=2):
    """Couple a coarser uniform grid to the same Brownian path."""
    dw = _array(increments)
    if (dw.ndim != 3 or dw.shape[-1] != 2 or factor < 1
            or len(dw) % factor or not np.isfinite(dw).all()):
        raise ValueError("increments must have shape (step,replica,2) and factor must divide steps")
    return dw.reshape(-1, factor, *dw.shape[1:]).sum(axis=1)


@dataclass(frozen=True)
class SDEPaths:
    time: np.ndarray
    sizes: np.ndarray
    fluid: np.ndarray          # (time, 2)
    paths: np.ndarray          # (time, size, replica, 2); NaNs after the last valid sample
    stop_step: np.ndarray      # (size, replica); -1 for complete, otherwise first missing index
    stop_reason: np.ndarray
    min_fisher_eigenvalue: np.ndarray
    increments: np.ndarray


def simulate_sde(geometry, *, sizes=(64, 1024, 16384), time=None, pi=0.8, replicas=13,
                 seed=0, increments=None, offset_bounds=None, min_eigenvalue=1e-12,
                 radius=1.37, angle=3.68, decay=2.15, frequency=1.68):
    """Euler-Maruyama on a numerical grid; all sizes share Brownian increments.

    The symmetric inverse square root is evaluated in (a,b) coordinates.
    Unsafe paths stop without a metric floor or clipping their displacements.
    If provided, offset_bounds are in unrestricted offset coordinates (e.g.
    LiftTable.bounds), not a rectangle in chart coordinates.
    """
    t = np.linspace(0, 1.25, 1921) if time is None else _array(time)
    if (t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all() or not (np.diff(t) > 0).all()):
        raise ValueError("need an increasing finite time grid")
    dt = np.diff(t)
    m = _array(sizes)
    weights = np.broadcast_to(_array(pi), dt.shape)
    if (m.ndim != 1 or len(m) == 0 or not np.isfinite(m).all() or not (m > 0).all()
            or not ((weights >= 0) & (weights <= 1)).all()
            or not np.isfinite(min_eigenvalue) or min_eigenvalue <= 0
            or not np.isfinite([radius, angle, decay, frequency]).all()):
        raise ValueError("invalid SDE sample sizes, weight, drift or metric threshold")
    dw = brownian_increments(t, replicas=replicas, seed=seed) if increments is None else _array(increments)
    if (dw.ndim != 3 or dw.shape[0] != len(dt) or dw.shape[-1] != 2
            or dw.shape[1] < 1 or not np.isfinite(dw).all()):
        raise ValueError("Brownian increments must have shape (time steps, replicas, 2)")
    clock = np.r_[0.0, np.cumsum(weights * dt)]
    fluid = spiral(clock, radius=radius, angle=angle, decay=decay, frequency=frequency)
    shape = (len(m), dw.shape[1])
    paths = np.full((len(t), *shape, 2), np.nan)
    # Flatten size/replica axes so all live paths use one pair of grouped sums
    # and one batched 2x2 eigendecomposition per time step.
    flat = paths.reshape(len(t), -1, 2)
    stop = np.full(np.prod(shape), -1, dtype=int)
    reason = np.full(len(stop), "", dtype="U16")
    minimum = np.full(len(stop), np.inf)
    omega = 2 * np.pi * frequency
    scale = np.repeat(m**(-0.25), shape[1])
    replica_idx = np.tile(np.arange(shape[1]), shape[0])
    bounds = None if offset_bounds is None else np.broadcast_to(_array(offset_bounds), (3, 2))
    if bounds is not None and (not np.isfinite(bounds).all() or not (bounds[:, 0] < bounds[:, 1]).all()):
        raise ValueError("offset bounds must be finite, increasing pairs")

    def inside(x):
        if bounds is None:
            return np.isfinite(x).all(axis=-1)
        u = geometry.offsets(x)
        return np.isfinite(u).all(axis=-1) & ((u >= bounds[:, 0]) & (u <= bounds[:, 1])).all(axis=-1)

    if not inside(fluid[0]):
        stop[:] = 0
        reason[:] = "outside-patch"
    else:
        flat[0] = fluid[0]
    for k, (h, weight) in enumerate(zip(dt, weights)):
        ids = np.flatnonzero(stop == -1)
        if len(ids) == 0:
            break
        x = flat[k, ids]
        metric = geometry.fisher(x)
        finite = np.isfinite(metric).all(axis=(-2, -1))
        stop[ids[~finite]] = k + 1
        reason[ids[~finite]] = "nonfinite-metric"
        ids, x, metric = ids[finite], x[finite], metric[finite]
        eig, vec = np.linalg.eigh(metric)
        minimum[ids] = np.minimum(minimum[ids], eig[:, 0])
        good = eig[:, 0] >= min_eigenvalue
        stop[ids[~good]] = k + 1
        reason[ids[~good]] = "weak-information"
        ids, x, eig, vec = ids[good], x[good], eig[good], vec[good]
        whitened = (vec.swapaxes(-1, -2) @ dw[k, replica_idx[ids], :, None])[..., 0]
        noise = (vec @ (whitened / np.sqrt(eig))[..., None])[..., 0]
        drift = -decay * x + omega * x[:, ::-1] * [-1, 1]
        nxt = x + weight * (h * drift + scale[ids, None] * noise)
        valid = inside(nxt)
        flat[k + 1, ids[valid]] = nxt[valid]
        stop[ids[~valid]] = k + 1
        reason[ids[~valid]] = np.where(np.isfinite(nxt[~valid]).all(axis=-1),
                                       "outside-patch", "nonfinite-state")
    minimum[~np.isfinite(minimum)] = np.nan
    return SDEPaths(t, m, fluid, paths, stop.reshape(shape), reason.reshape(shape),
                    minimum.reshape(shape), dw)
