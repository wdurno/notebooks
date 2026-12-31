"""Bounded 3D reconstruction from a triangulated strip's measured lengths."""

from dataclasses import dataclass
from operator import index

import numpy as np
from scipy import sparse
from scipy.linalg import solveh_banded
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve


@dataclass(frozen=True)
class ReconstructionResult:
    positions: np.ndarray
    metrics: dict
    relative_errors: dict[str, np.ndarray]
    component_labels: np.ndarray


@dataclass(frozen=True)
class _Edges:
    a: np.ndarray
    b: np.ndarray
    length: np.ndarray


def _join_edges(vertices, masks, lengths):
    endpoints = ((vertices[:, :-1], vertices[:, 1:]),
                 (vertices[:-1], vertices[1:]),
                 (vertices[:-1, :-1], vertices[1:, 1:]))
    parts = [(a[m], b[m], d[m]) for (a, b), m, d in zip(endpoints, masks, lengths)]
    return _Edges(*(np.concatenate(parts) for parts in zip(*parts)))


def _metric_grid(h, v, mh, mv):
    rows, cols = h.shape[0], v.shape[1]
    across = np.zeros((rows, cols))
    if mh.any():
        across[:, 1:] = np.cumsum(np.where(mh, h, np.median(h[mh])), axis=1)
    else:
        across[:] = np.arange(cols)
    along = np.ones(rows - 1)
    if mv.any():
        along[:] = np.median(v[mv])
        measured = mv.any(axis=1)
        along[measured] = np.nanmedian(np.where(mv[measured], v[measured], np.nan), axis=1)
    return np.stack((across - across[:, cols // 2, None],
                     np.broadcast_to(np.r_[0., along.cumsum()][:, None], across.shape),
                     np.zeros_like(across)), axis=-1)


def _with_initial(flat, initial, groups):
    guess = flat.copy()
    usable = np.isfinite(initial).all(axis=1)
    for group in groups:
        given = group[usable[group]]
        if not given.size:
            continue
        if given.size < group.size:
            source, target = flat[given], initial[given]
            a, b = source.mean(axis=0), target.mean(axis=0)
            u, _, vh = np.linalg.svd((source - a).T @ (target - b))
            guess[group] = (flat[group] - a) @ (u @ vh) + b
        guess[given] = initial[given]
    return guess


def _gauge(guess, groups, locations):
    """Pin only rigid coordinates, in a local frame for each component."""
    x = guess.copy()
    free = np.ones_like(x, dtype=bool)
    poses = []
    for group in groups:
        root = group[0]
        origin = x[root].copy()
        delta = x[group] - origin
        nearby = np.flatnonzero(np.max(abs(locations[group] - locations[root]), axis=1) <= 2)
        squared = np.einsum("ij,ij->i", delta, delta)
        first = nearby[np.argmax(squared[nearby])]
        if squared[first] == 0:
            first = np.argmax(squared)
        if squared[first] == 0:
            free[root] = False
            poses.append((origin, np.eye(3)))
            x[group] = delta
            continue
        axis = delta[first] / np.sqrt(squared[first])
        perpendicular = np.cross(axis, delta)
        squared = np.einsum("ij,ij->i", perpendicular, perpendicular)
        threshold = 1e-24 * np.dot(delta[first], delta[first])
        second = nearby[np.argmax(squared[nearby])]
        if squared[second] <= threshold:
            second = np.argmax(squared)
        if squared[second] > threshold:
            side = np.cross(perpendicular[second] / np.sqrt(squared[second]), axis)
            free[group[second], 2] = False
        else:
            side = np.eye(3)[np.argmin(abs(axis))]
            side -= (side @ axis) * axis
            side /= np.linalg.norm(side)
        axes = np.column_stack((axis, side, np.cross(axis, side)))
        x[group] = delta @ axes
        free[root] = False
        free[group[first], 1:] = False
        poses.append((origin, axes))
    x[~free] = 0.
    return x, free.ravel(), poses


def _row_basis(vertices, vertical, stride, size):
    """Interpolate corrections only within runs of measured vertical edges."""
    rows, cols = vertices.shape
    source, target, value, knots = [], [], [], []
    offset = 0
    for col in range(cols):
        bounds = np.r_[0, np.flatnonzero(~vertical[:, col]) + 1, rows]
        for lo, hi in zip(bounds[:-1], bounds[1:]):
            nodes = vertices[lo:hi, col]
            if nodes[0] < 0:
                continue
            knot = np.r_[np.arange(0, len(nodes) - 1, stride), len(nodes) - 1]
            slot = np.searchsorted(knot, np.arange(len(nodes)))
            before = np.maximum(slot - 1, 0)
            gap = np.maximum(knot[slot] - knot[before], 1)
            fraction = (knot[slot] - np.arange(len(nodes))) / gap
            source.extend((nodes, nodes))
            target.extend((offset + before, offset + slot))
            value.extend((fraction, 1 - fraction))
            knots.extend(nodes[knot])
            offset += len(knot)
    if offset == size:
        return None
    basis = sparse.csr_matrix((np.concatenate(value), (np.concatenate(source),
                               np.concatenate(target))), shape=(size, offset))
    basis.eliminate_zeros()
    return sparse.kron(basis[:, np.argsort(knots)], sparse.eye(3), format="csr")


def _bend_matrix(vertices, h, v, mh, mv, size):
    """Differences of successive length-normalized axial chords; no gap stencils."""
    hh, vv = mh[:, :-1] & mh[:, 1:], mv[:-1] & mv[1:]
    triples = np.vstack((np.column_stack(tuple(p[hh] for p in (
        vertices[:, :-2], vertices[:, 1:-1], vertices[:, 2:]))),
        np.column_stack(tuple(p[vv] for p in (vertices[:-2], vertices[1:-1], vertices[2:])))))
    left = 1 / np.r_[h[:, :-1][hh], v[:-1][vv]]
    right = 1 / np.r_[h[:, 1:][hh], v[1:][vv]]
    coef = np.column_stack((left, -left - right, right))
    return sparse.csr_matrix((coef.ravel(), (np.repeat(np.arange(len(left)), 3),
                             triples.ravel())), shape=(len(left), size))


class _Objective:
    def __init__(self, edges, bend, weight):
        self.edges = edges
        self.bend = (sparse.kron(bend, sparse.eye(3), format="csr") * np.sqrt(weight)
                     if weight and bend.shape[0] else None)
        self.rows = np.repeat(np.arange(len(edges.a)), 6)
        endpoints = np.column_stack((edges.a, edges.b))
        self.cols = (3 * endpoints[..., None] + np.arange(3)).reshape(-1)

    def chord_lengths(self, x):
        return np.linalg.norm(x[self.edges.b] - x[self.edges.a], axis=1)

    def residual(self, x):
        edge_r = self.chord_lengths(x) / self.edges.length - 1.
        return np.r_[edge_r, self.bend @ x.ravel()] if self.bend is not None else edge_r

    def jacobian(self, x):
        delta = x[self.edges.b] - x[self.edges.a]
        norm = np.linalg.norm(delta, axis=1)
        direction = delta / np.where(norm > 0, norm, 1.)[:, None]
        direction[norm == 0, 0] = 1.  # A bounded subgradient at a coincident pair.
        derivative = direction / self.edges.length[:, None]
        jac = sparse.csr_matrix((np.column_stack((-derivative, derivative)).ravel(),
                                 (self.rows, self.cols)), shape=(len(norm), x.size))
        return sparse.vstack((jac, self.bend), format="csr") if self.bend is not None else jac


def _squared_norm(x):
    return float(np.einsum("i,i->", x, x))


def _compact_band(normal):
    lower = sparse.tril(normal, format="coo")
    offsets = lower.row - lower.col
    width = offsets.max(initial=0) + 1
    if width > 192 or width * normal.shape[0] > 8_000_000:
        return None
    band = np.zeros((width, normal.shape[0]), order="F")
    band[offsets, lower.col] = lower.data
    return band


def _solve(objective, x, free, basis, limit, heartbeat, stage):
    # The Levenberg damping bounds ill-conditioned steps without adding a fit penalty.
    if basis is not None:
        basis = basis.multiply(free[:, None]).tocsc()
        basis.eliminate_zeros()
        basis = basis[:, np.diff(basis.indptr) > 0].tocsr()
    residual = objective.residual(x)
    cost = start = _squared_norm(residual)
    damping = 1e-3
    accepted = 0
    status = "iteration_limit"
    attempted = 0
    linear_solves = 0
    for _ in range(limit):
        if cost <= 1e-24 * len(objective.edges.a):
            status = "converged"
            break
        jac = objective.jacobian(x)
        jac = jac @ basis if basis is not None else jac[:, free]
        grad = jac.T @ residual
        normal = (jac.T @ jac).tocsc()
        diag = normal.diagonal()
        scale = np.maximum(diag, max(np.median(diag) * 1e-4, 1e-12))
        if np.max(np.abs(grad) / np.sqrt(scale), initial=0.) <= 1e-9:
            status = "converged"
            break
        attempted += 1
        if heartbeat is not None:
            heartbeat(f"Reconstructing {stage}: iteration {attempted}/{limit}")
        band = _compact_band(normal)
        for _ in range(6):
            linear_solves += 1
            updated_diagonal = diag + damping * scale
            if band is not None:
                band[0] = updated_diagonal
                try:
                    step = solveh_banded(band, -grad, lower=True, check_finite=False)
                except np.linalg.LinAlgError:
                    damping *= 10.
                    continue
            else:
                normal.setdiag(updated_diagonal)
                step = spsolve(normal, -grad, permc_spec="MMD_AT_PLUS_A")
            if basis is not None:
                delta = basis @ step
            else:
                delta = np.zeros(x.size)
                delta[free] = step
            candidate = x + delta.reshape(x.shape)
            new_r = objective.residual(candidate)
            new_cost = _squared_norm(new_r)
            if np.isfinite(new_cost) and new_cost < cost:
                improvement = cost - new_cost
                x, residual, cost = candidate, new_r, new_cost
                damping = max(damping / 3., 1e-9)
                accepted += 1
                if improvement <= 1e-9 * max(cost, len(objective.edges.a) * 1e-16):
                    status = "converged"
                break
            damping *= 10.
        else:
            status = "stalled"
        if status != "iteration_limit":
            break
    if cost <= 1e-24 * len(objective.edges.a):
        status = "converged"
    count = len(objective.edges.a)
    return x, {"status": status, "initial_objective": start / count, "objective": cost / count,
               "iterations": attempted, "accepted_iterations": accepted,
               "linear_solves": linear_solves}


def _error_summary(errors):
    return {"count": int(errors.size),
            "rms_relative": np.sqrt(_squared_norm(errors) / errors.size).item() if errors.size else None,
            "median_abs_relative": float(np.median(abs(errors))) if errors.size else None,
            "p95_abs_relative": float(np.percentile(abs(errors), 95)) if errors.size else None}


def reconstruct(length_h, length_v, length_diag, *, initial=None, max_iterations=30,
                starts=3, coarse_stride=8, bending_weight=0.0, heartbeat=None) -> ReconstructionResult:
    """Fit 3D vertex chords to horizontal, longitudinal, and down/right lengths.

    Length shapes are ``(rows, cols-1)``, ``(rows-1, cols)``, and
    ``(rows-1, cols-1)``. Nonfinite and zero lengths are excluded; finite
    negative lengths are invalid. This function never sees the opposite
    diagonal. Unsupported vertices are NaN, with component label -1. Poses
    of disconnected components are unrelated; do not draw faces across gaps
    or use distances between components. Within each component, draw only
    triangles with all three measured edges, even if every vertex is supported.

    Optional ``initial`` is a (rows, cols, 3) projection in the length units.
    Nonfinite vertices of this guess fall back to a metric-spaced grid. Other
    deterministic starts include that grid and smoothly perturbed variants.
    At most ceil(max_iterations/2) sparse iterations per start fit coarse
    row corrections to the original edges, then the best start gets at most
    max_iterations full iterations. With no coarsening each start instead
    gets max_iterations full iterations. Each iteration has at most six solves.
    Optional ``heartbeat(detail: str)`` runs before the linear solves for
    each attempted iteration; exceptions from it propagate to the caller.

    ``bending_weight`` weakly penalizes changes of normalized axial chords
    (including in-plane turning). The objective is the sum of squared signed
    relative edge residuals plus this weighted sum, divided by the edge count.
    A small fit error does not imply a unique embedding or good held-out fit.
    """
    h, v, d = (np.asarray(a, dtype=float) for a in (length_h, length_v, length_diag))
    if h.ndim != 2 or not h.shape[0]:
        raise ValueError("length_h must have shape (rows, cols-1) with rows >= 1")
    rows, cols = h.shape[0], h.shape[1] + 1
    if v.shape != (rows - 1, cols) or d.shape != (rows - 1, cols - 1):
        raise ValueError("length_v and length_diag shapes must match length_h")
    if any(np.any(np.isfinite(a) & (a < 0)) for a in (h, v, d)):
        raise ValueError("finite lengths must be nonnegative")
    max_iterations, starts, coarse_stride = map(index, (max_iterations, starts, coarse_stride))
    if min(max_iterations, starts, coarse_stride) < 1:
        raise ValueError("max_iterations, starts, and coarse_stride must be positive")
    bending_weight = float(bending_weight)
    if not np.isfinite(bending_weight) or bending_weight < 0:
        raise ValueError("bending_weight must be finite and nonnegative")
    if initial is not None:
        initial = np.asarray(initial, dtype=float)
        if initial.shape != (rows, cols, 3):
            raise ValueError("initial must have shape (rows, cols, 3)")

    lengths = (h, v, d)
    masks = tuple(np.isfinite(a) & (a > 0) for a in lengths)
    mh, mv, _ = masks
    vertices = np.arange(rows * cols).reshape(rows, cols)
    observed = _join_edges(vertices, masks, lengths)
    active = np.union1d(observed.a, observed.b)
    vertices[:] = -1
    vertices.ravel()[active] = np.arange(active.size)
    labels = np.full((rows, cols), -1, dtype=int)
    result = np.full((rows, cols, 3), np.nan)
    maps = {name: np.full(a.shape, np.nan) for name, a in zip(("h", "v", "diag"), lengths)}
    metrics = {"status": "no_edges", "component_count": 0, "supported_vertices": int(active.size),
               "objective": None, "initial_objective": None, "bending_weight": bending_weight,
               "bend_rms": None, "selected_start": None, "starts": [], "fine": None,
               "coarse_stride": coarse_stride, "coarsened": False, "max_iterations": max_iterations}
    if not active.size:
        metrics.update(_error_summary(np.empty(0)))
        metrics["edges"] = {name: _error_summary(np.empty(0)) for name in maps}
        return ReconstructionResult(result, metrics, maps, labels)

    unit = np.median(observed.length)
    h, v = h / unit, v / unit
    edges = _Edges(vertices.ravel()[observed.a], vertices.ravel()[observed.b], observed.length / unit)
    graph = sparse.csr_matrix((np.ones(len(edges.a), dtype=bool), (edges.a, edges.b)),
                              shape=(len(active), len(active)))
    count, components = connected_components(graph, directed=False)
    labels.ravel()[active] = components
    order = np.argsort(components, kind="stable")
    groups = np.split(order, np.cumsum(np.bincount(components))[:-1])
    locations = np.column_stack(np.unravel_index(active, (rows, cols)))
    flat = _metric_grid(h, v, mh, mv).reshape(-1, 3)[active]
    given = None if initial is None else initial.reshape(-1, 3)[active] / unit
    has_initial = given is not None and np.isfinite(given).all(axis=1).any()
    bend = _bend_matrix(vertices, h, v, mh, mv, active.size)
    objective = _Objective(edges, bend, bending_weight)
    basis = _row_basis(vertices, mv, coarse_stride, active.size) if coarse_stride > 1 else None
    metrics.update(component_count=count, coarsened=basis is not None)
    start_limit = (max_iterations + 1) // 2 if basis is not None else max_iterations

    best = None
    for start_idx in range(starts):
        sweep = start_idx - int(has_initial)
        if sweep < 0:
            name, guess = "initial", _with_initial(flat, given, groups)
            if (objective.chord_lengths(guess) < 1e-10 * edges.length).any():
                guess += 1e-4 * flat
        elif sweep == 0:
            name, guess = "flat", flat
        else:
            name, guess = f"warped_{sweep}", flat.copy()
            cross, along = flat[:, :2].T
            width = max(float(np.ptp(cross)), 1.)
            phase = along / (width * (0.5 + 0.5 * sweep)) + 0.7 * sweep
            guess[:, 2] = 0.25 * (np.sin(phase) * cross + np.cos(phase / 2) * cross**2 / width)
        x, free, poses = _gauge(guess, groups, locations)
        level = "coarse" if basis is not None else "full"
        stage = f"{level} start {start_idx + 1}/{starts} ({name})"
        x, summary = _solve(objective, x, free, basis, start_limit, heartbeat, stage)
        summary["name"] = name
        metrics["starts"].append(summary)
        if best is None or summary["objective"] < best[0]["objective"]:
            best = summary, x, free, poses

    summary, x, free, poses = best
    metrics.update(selected_start=summary["name"], initial_objective=summary["initial_objective"])
    if basis is not None:
        x, summary = _solve(objective, x, free, None, max_iterations,
                            heartbeat, f"fine ({summary['name']})")
        metrics["fine"] = summary
    metrics.update(status=summary["status"], objective=summary["objective"])
    errors = objective.chord_lengths(x) / edges.length - 1.
    metrics.update(_error_summary(errors))
    if bend.shape[0]:
        metrics["bend_rms"] = float(np.sqrt(np.mean(np.sum((bend @ x)**2, axis=1))))
    metrics["edges"] = {}
    offset = 0
    for (name, error_map), mask in zip(maps.items(), masks):
        stop = offset + np.count_nonzero(mask)
        error_map[mask] = errors[offset:stop]
        metrics["edges"][name] = _error_summary(errors[offset:stop])
        offset = stop
    for group, (origin, axes) in zip(groups, poses):
        x[group] = x[group] @ axes.T + origin
    result.reshape(-1, 3)[active] = x * unit
    return ReconstructionResult(result, metrics, maps, labels)
