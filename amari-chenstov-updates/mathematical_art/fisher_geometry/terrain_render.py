"""Phase 8D: shared prediction projection and bounded metric mesh fits."""

from dataclasses import dataclass, replace
from operator import index
from os import PathLike

import numpy as np
from scipy.sparse.linalg import svds
from scipy.spatial import cKDTree

from .reconstruction import reconstruct


BENDING_WEIGHTS = (0., .005, .05, .5)
_EDGES = ("h", "v", "d", "other")
_INTERIOR = ("interior_rows", "interior_cols", "interior_weights", "interior_length")


def _corners(x):
    return x[:-1, :-1], x[:-1, 1:], x[1:, :-1], x[1:, 1:]


def _edge_ends(x):
    a, b, c, d = _corners(x)
    return ((x[:, :-1], x[:, 1:]), (x[:-1], x[1:]), (a, d), (b, c))


@dataclass(frozen=True)
class TerrainMesh:
    features: np.ndarray
    mask: np.ndarray
    cell_mask: np.ndarray
    grid: np.ndarray
    curvature: np.ndarray
    length_h: np.ndarray
    length_v: np.ndarray
    length_d: np.ndarray
    length_other: np.ndarray
    midpoint_g: np.ndarray
    interior_rows: np.ndarray | None = None
    interior_cols: np.ndarray | None = None
    interior_weights: np.ndarray | None = None
    interior_length: np.ndarray | None = None

    @classmethod
    def from_npz(cls, source):
        """Read a sealed patch path or loaded NPZ/mapping; never modify it."""
        if isinstance(source, (str, bytes, PathLike)):
            with np.load(source, allow_pickle=False) as saved:
                return cls.from_npz(saved)
        required = ("features", "mask", "cell_mask", "grid", "curvature", "midpoint_g",
                    *(f"length_{name}" for name in _EDGES))
        missing = [key for key in required if key not in source]
        if missing:
            raise ValueError(f"Terrain patch is missing {', '.join(missing)}")
        return cls(**{key: source[key] for key in (*required, *_INTERIOR) if key in source})

    def __post_init__(self):
        x = np.asarray(self.features, dtype=float)
        if x.ndim != 3 or min(x.shape[:2]) < 2 or x.shape[-1] < 3:
            raise ValueError("features must have shape (rows >= 2, cols >= 2, features >= 3)")
        object.__setattr__(self, "features", x)
        r, c = x.shape[:2]
        cells = (r - 1, c - 1)
        shapes = {"mask": (r, c), "cell_mask": cells, "grid": (r, c, 2),
                  "curvature": (r, c), "midpoint_g": (*cells, 2, 2),
                  "length_h": (r, c - 1), "length_v": (r - 1, c),
                  "length_d": cells, "length_other": cells}
        for key, shape in shapes.items():
            value = np.asarray(getattr(self, key))
            if value.shape != shape:
                raise ValueError(f"{key} must have shape {shape}")
            is_mask = key in ("mask", "cell_mask")
            if is_mask and not np.isin(value, (0, 1)).all():
                raise ValueError(f"{key} must be boolean")
            value = value.astype(bool if is_mask else float, copy=False)
            if key.startswith("length_") and np.any(np.isfinite(value) & (value < 0)):
                raise ValueError(f"{key} contains negative lengths")
            object.__setattr__(self, key, value)
        if not (np.isfinite(x[self.mask]).all() and np.isfinite(self.grid[self.mask]).all()):
            raise ValueError("Supported vertices require finite features and grid coordinates")
        if np.any(self.cell_mask & ~np.logical_and.reduce(_corners(self.mask))):
            raise ValueError("Supported cells require four supported vertices")
        g = self.midpoint_g[self.cell_mask]
        if not (np.isfinite(g).all() and np.allclose(g, g.swapaxes(-1, -2), atol=1e-14)
                and (g[:, 0, 0] > 0).all() and (np.linalg.det(g) > 0).all()):
            raise ValueError("Supported cells require a positive definite midpoint_g")

        if all(getattr(self, key) is None for key in _INTERIOR):
            return
        if any(getattr(self, key) is None for key in _INTERIOR):
            raise ValueError("Supply all four interior arrays or none")
        rows, cols = (np.asarray(getattr(self, key)) for key in _INTERIOR[:2])
        weights, length = (np.asarray(getattr(self, key), dtype=float) for key in _INTERIOR[2:])
        if (rows.ndim != 1 or rows.shape != cols.shape or rows.shape != length.shape
                or not all(np.issubdtype(a.dtype, np.integer) for a in (rows, cols))
                or np.any((rows < 0) | (rows >= r - 1) | (cols < 0) | (cols >= c - 1))):
            raise ValueError("Interior rows and columns must index cells and match interior_length")
        if (weights.shape not in ((2, 3), (rows.size, 2, 3)) or not np.isfinite(weights).all()
                or (weights < -1e-12).any() or not np.allclose(weights.sum(axis=-1), 1., atol=1e-12)):
            raise ValueError("interior_weights must give two barycentric positions per segment")
        if not np.isfinite(length).all() or (length <= 0).any():
            raise ValueError("interior_length must be finite and positive")
        for key, value in zip(_INTERIOR, (rows, cols, weights, length)):
            object.__setattr__(self, key, value)

    @property
    def lengths(self):
        masks = [a & b for a, b in _edge_ends(self.mask)]
        masks[2] &= self.cell_mask
        masks[3] &= self.cell_mask
        values = (getattr(self, f"length_{name}") for name in _EDGES)
        return {name: np.where(mask & np.isfinite(d) & (d > 0), d, np.nan)
                for name, mask, d in zip(_EDGES, masks, values)}


def _energy(x):
    return float(np.einsum("ij,ij->", x, x))


def _fraction(x, basis):
    energy = _energy(x)
    return float(np.clip(_energy(x @ basis) / energy, 0., 1.)) if energy else None


def _movement(recorded, basis):
    return {"step_fraction": _fraction(np.diff(recorded, axis=0), basis),
            "offset_fraction": _fraction(recorded - recorded[-1], basis)}


def _third_axis(residual, axes, reference_scale):
    if np.linalg.norm(residual.ravel()) <= 1e-12 * reference_scale:
        # Rank-two data have no determined PC3. Use a stable orthogonal completion.
        coordinate = np.argmin(np.sum(axes**2, axis=1))
        direction = -axes @ axes[coordinate]
        direction[coordinate] += 1.
        identified = False
    elif min(residual.shape) == 1:
        direction = residual[0].copy()
        identified = True
    else:
        v0 = np.random.default_rng(0).standard_normal(min(residual.shape))
        _, _, vt = svds(residual, k=1, v0=v0, maxiter=256, tol=1e-9)
        direction = vt[0]
        identified = True
    direction -= axes @ (axes.T @ direction)
    direction /= np.linalg.norm(direction)
    if direction[np.argmax(abs(direction))] < 0:
        direction *= -1
    return direction, identified


@dataclass(frozen=True)
class ProjectionFrame:
    origin: np.ndarray
    basis: np.ndarray
    third_axes: dict[str, np.ndarray]
    metrics: dict

    def project(self, features):
        """Project actual prediction coordinates without substitution or rescaling."""
        return (np.asarray(features, dtype=float) - self.origin) @ self.basis

    def arrays(self):
        return {"origin": self.origin, "basis": self.basis, **self.third_axes}


def fit_projection_frame(recorded, origin, axes, *, surfaces=(), method="pc3") -> ProjectionFrame:
    """Freeze the supplied PCs in their original order and signs for this period.

    PC3 uses recorded predictions about the supplied period mean. The optional
    residual uses valid vertices from the supplied base meshes, about that same
    mean, with equal weight per surface. Both third axes have their largest
    absolute loading positive, with the first feature breaking exact ties.
    """
    recorded, origin, axes = (np.asarray(x, dtype=float) for x in (recorded, origin, axes))
    if (recorded.ndim != 2 or not recorded.shape[0] or recorded.shape[1] < 3
            or origin.shape != recorded.shape[1:] or axes.shape != (recorded.shape[1], 2)
            or not all(np.isfinite(x).all() for x in (recorded, origin, axes))
            or not np.allclose(axes.T @ axes, np.eye(2), rtol=0., atol=1e-8)):
        raise ValueError("Expected finite recorded predictions, matching origin and two orthonormal PCs")
    if method not in ("pc3", "residual"):
        raise ValueError("Projection method must be 'pc3' or 'residual'")

    def residual(x):
        centered = x - origin
        return centered - (centered @ axes) @ axes.T

    centered = recorded - origin
    pc3, identified = _third_axis(residual(recorded), axes, np.linalg.norm(centered.ravel()))
    third_axes, identified_axes = {"pc3": pc3}, {"pc3": identified}
    surface_residuals, scale_squared = [], 0.
    for surface in surfaces:
        values = surface.features[surface.mask]
        if values.shape[-1] != origin.size:
            raise ValueError("Surface features do not match the projection frame")
        if len(values):
            surface_residuals.append(residual(values) / np.sqrt(len(values)))
            scale_squared += _energy(values - origin) / len(values)
    if surface_residuals:
        third_axes["residual"], identified_axes["residual"] = _third_axis(
            np.concatenate(surface_residuals), axes, np.sqrt(scale_squared))
    if method not in third_axes:
        raise ValueError("The residual projection needs at least one supported surface")
    alternatives = {}
    for name, direction in third_axes.items():
        basis = np.column_stack((axes, direction))
        alternatives[name] = {**_movement(recorded, basis), "third_axis_identified": identified_axes[name],
                              "surface_residual_fraction": [_fraction(x, direction[:, None])
                                                            for x in surface_residuals]}
    return ProjectionFrame(origin.copy(), np.column_stack((axes, third_axes[method])), third_axes,
                           {"method": method, **alternatives[method], "alternatives": alternatives})


def _stats(values):
    x = abs(values[np.isfinite(values)])
    return {"count": int(x.size), "median": float(np.median(x)) if x.size else None,
            "p95": float(np.quantile(x, .95)) if x.size else None,
            "rms": float(np.sqrt(np.mean(x**2))) if x.size else None}


def _relative(chord, length):
    return np.divide(chord, length, out=np.full_like(chord, np.nan),
                     where=np.isfinite(length) & (length > 0)) - 1.


def _angle(dot, norm_product):
    cosine = np.divide(dot, norm_product, out=np.full_like(dot, np.nan), where=norm_product > 0)
    return np.rad2deg(np.arccos(np.clip(cosine, -1., 1.)))


def _dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def _axis_angle(x, mesh, cells):
    def axes(p):
        a, b, c, d = _corners(p)
        return .5 * ((b - a) + (d - c)), .5 * ((c - a) + (d - b))

    h, v = axes(mesh.grid)
    g = mesh.midpoint_g[cells]
    h, v = h[cells], v[cells]
    gh = np.einsum("...ij,...j->...i", g, h)
    gv = np.einsum("...ij,...j->...i", g, v)
    target = _angle(_dot(h, gv), np.sqrt(_dot(h, gh) * _dot(v, gv)))
    h, v = (a[cells] for a in axes(x))
    result = np.full(cells.shape, np.nan)
    result[cells] = _angle(_dot(h, v), np.linalg.norm(h, axis=-1) * np.linalg.norm(v, axis=-1)) - target
    return result


def _triangle_normals(tri):
    u, v, w = tri[..., 1, :] - tri[..., 0, :], tri[..., 2, :] - tri[..., 0, :], tri[..., 2, :] - tri[..., 1, :]
    scale = np.maximum.reduce((_dot(u, u), _dot(v, v), _dot(w, w)))
    cross = np.cross(u, v)
    area = np.linalg.norm(cross, axis=-1)
    regular = np.isfinite(area) & (area > 1e-10 * scale)
    return np.divide(cross, area[..., None], out=np.full_like(cross, np.nan), where=regular[..., None])


def _crease_angles(normal):
    def angle(a, b):
        return np.rad2deg(np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), _dot(a, b)))

    r, c = normal.shape[:2]
    h, v = np.full((r + 1, c), np.nan), np.full((r, c + 1), np.nan)
    h[1:-1] = angle(normal[:-1, :, 1], normal[1:, :, 0])
    v[:, 1:-1] = angle(normal[:, :-1, 0], normal[:, 1:, 1])
    return {"h": h, "v": v, "d": angle(normal[..., 0, :], normal[..., 1, :])}


def _edge_hits(a, b):
    delta = np.roll(a, -1, axis=1) - a
    e, f = b[:, 1:2] - b[:, :1], b[:, 2:3] - b[:, :1]
    p = np.cross(delta, f)
    denominator = _dot(e, p)
    transverse = abs(denominator) > 1e-10 * np.linalg.norm(e, axis=-1) * np.linalg.norm(p, axis=-1)
    denominator = np.where(transverse, denominator, 1.)
    offset = a - b[:, :1]
    u = _dot(offset, p) / denominator
    q = np.cross(offset, e)
    v, t = _dot(delta, q) / denominator, _dot(f, q) / denominator
    eps = 1e-9
    return (transverse & (u >= -eps) & (v >= -eps) & (u + v <= 1 + eps)
            & (t >= -eps) & (t <= 1 + eps)).any(axis=1)


def _coplanar_overlap(a, b, normal, tolerance):
    # Separating axes in the common plane. Require positive area, not edge contact.
    edges = np.concatenate((np.roll(a, -1, axis=1) - a, np.roll(b, -1, axis=1) - b), axis=1)
    axes = np.cross(normal[:, None, :], edges)
    axes /= np.linalg.norm(axes, axis=-1, keepdims=True)
    origin = a[:, :1]
    pa = np.einsum("...ij,...kj->...ik", a - origin, axes)
    pb = np.einsum("...ij,...kj->...ik", b - origin, axes)
    return (np.minimum(pa.max(axis=1), pb.max(axis=1))
            - np.maximum(pa.min(axis=1), pb.min(axis=1)) > tolerance[:, None]).all(axis=1)


def _intersection_screen(tri, ids, normal, components, limit):
    lo, hi = tri.min(axis=1), tri.max(axis=1)
    centers = (hi + lo) / 2.
    radii = np.linalg.norm((hi - lo) / 2., axis=1)
    tree = cKDTree(centers)
    transverse = coplanar = pairs = 0
    complete = True
    reach = radii.max(initial=0.)
    for start in range(0, len(tri), 32):
        rows = np.arange(start, min(start + 32, len(tri)))
        adjacent = tree.query_ball_point(centers[rows], radii[rows] + reach, return_sorted=True)
        i = np.repeat(rows, [len(a) for a in adjacent])
        j = np.concatenate(adjacent).astype(int)
        eligible = (i < j) & (components[i] == components[j])
        i, j = i[eligible], j[eligible]
        remaining = limit - pairs
        complete = len(i) <= remaining
        i, j = i[:remaining], j[:remaining]
        pairs += len(i)
        eligible = ((hi[i] >= lo[j]).all(axis=1) & (hi[j] >= lo[i]).all(axis=1)
                    & ~(ids[i, :, None] == ids[j, None, :]).any(axis=(1, 2)))
        i, j = i[eligible], j[eligible]
        a, b = tri[i], tri[j]
        tolerance = 1e-9 * np.minimum(radii[i], radii[j])
        flat = ((np.linalg.norm(np.cross(normal[i], normal[j]), axis=-1) < 1e-9)
                & (abs(_dot(b - a[:, :1], normal[i, None, :])).max(axis=1) <= tolerance))
        coplanar += int(_coplanar_overlap(a[flat], b[flat], normal[i[flat]], tolerance[flat]).sum())
        a, b = a[~flat], b[~flat]
        transverse += int((_edge_hits(a, b) | _edge_hits(b, a)).sum())
        if not complete:
            break
    return {"transverse_intersections": transverse, "coplanar_overlaps": coplanar,
            "nonadjacent_intersections": transverse + coplanar,
            "broadphase_pairs": pairs, "pair_limit": limit, "complete": complete}


@dataclass(frozen=True)
class TerrainView:
    positions: np.ndarray
    component_labels: np.ndarray
    face_mask: np.ndarray
    distances: dict[str, np.ndarray]
    relative_errors: dict[str, np.ndarray]
    axis_angle_error_degrees: np.ndarray
    crease_angles_degrees: dict[str, np.ndarray]
    metrics: dict
    bending_weight: float | None = None
    interior_distances: np.ndarray | None = None
    interior_relative_errors: np.ndarray | None = None

    def arrays(self):
        arrays = {"vertices": self.positions, "components": self.component_labels,
                  "face_mask": self.face_mask, "axis_angle_error_degrees": self.axis_angle_error_degrees}
        for key, values in (("distance", self.distances), ("relative_error", self.relative_errors),
                            ("crease_degrees", self.crease_angles_degrees)):
            arrays.update({f"{key}_{name}": a for name, a in values.items()})
        if self.interior_distances is not None:
            arrays.update(interior_distance=self.interior_distances,
                          interior_relative_error=self.interior_relative_errors)
        return arrays


def _audit(mesh, positions, labels, lengths, limit, fit=None):
    x = np.asarray(positions, dtype=float).copy()
    labels = np.where(mesh.mask & np.isfinite(x).all(axis=-1), labels, -1)
    x[labels < 0] = np.nan
    valid = {name: np.isfinite(length) & (a >= 0) & (a == b)
             for (name, length), (a, b) in zip(lengths.items(), _edge_ends(labels))}
    h, v, d = (valid[name] for name in _EDGES[:3])
    faces = np.stack((d & h[:-1] & v[:, 1:], d & h[1:] & v[:, :-1]), axis=-1)
    cells = faces.all(axis=-1)
    valid["other"] &= cells
    distances = {name: np.where(valid[name], np.linalg.norm(b - a, axis=-1), np.nan)
                 for name, (a, b) in zip(_EDGES, _edge_ends(x))}
    errors = {name: _relative(distances[name], lengths[name]) for name in _EDGES}
    angle = _axis_angle(x, mesh, cells)
    ids = np.arange(mesh.mask.size).reshape(mesh.mask.shape)
    a, b, c, d = _corners(ids)
    triangles = np.stack((np.stack((a, b, d), axis=-1), np.stack((a, d, c), axis=-1)), axis=-2)
    tri = x.reshape(-1, 3)[triangles]
    normals = np.where(faces[..., None], _triangle_normals(tri), np.nan)
    regular = np.isfinite(normals).all(axis=-1)
    creases = _crease_angles(normals)
    folds = _intersection_screen(tri[regular], triangles[regular], normals[regular],
                                 labels.ravel()[triangles[regular, 0]], limit)
    count, usable = int(faces.sum()), int(regular.sum())
    folds.update(faces=count, usable_faces=usable, degenerate_faces=count - usable)
    edge_errors = {name: _stats(values) for name, values in errors.items()}
    held_out = edge_errors["other"]
    metrics = {"length_errors": edge_errors,
               "fitted_length": _stats(np.concatenate([errors[n].ravel() for n in _EDGES[:3]])),
               "held_out_length": held_out,
               "held_out_reference_met": bool(held_out["count"] and held_out["median"] < .05
                                               and held_out["p95"] < .15),
               "axis_angle_degrees": _stats(angle), "crease_angles_degrees": {
                   name: _stats(values) for name, values in creases.items()},
               "creases_over_90_degrees": sum(int((a > 90.).sum()) for a in creases.values()),
               "fold_screen": folds, "solver": fit}
    return TerrainView(x, labels, faces, distances, errors, angle, creases, metrics,
                       None if fit is None else fit["bending_weight"])


def _check_interior(mesh, view):
    if mesh.interior_length is None:
        return view
    r, c = mesh.interior_rows, mesh.interior_cols
    x = view.positions
    tri = np.stack((x[r, c], x[r, c + 1], x[r + 1, c + 1]), axis=-2)
    a, b = np.moveaxis(mesh.interior_weights, -2, 0)
    # The entire straight chart segment lies inside the first rendered triangle.
    chord = np.linalg.norm(np.einsum("...i,...ij->...j", b - a, tri), axis=-1)
    chord = np.where(view.face_mask[r, c, 0], chord, np.nan)
    error = _relative(chord, mesh.interior_length)
    return replace(view, interior_distances=chord, interior_relative_errors=error,
                   metrics={**view.metrics, "interior_length": _stats(error)})


def _local_rank(view):
    fit, angle = view.metrics["fitted_length"], view.metrics["axis_angle_degrees"]
    return (fit["p95"], fit["rms"], angle["p95"] if angle["count"] else np.inf)


def _render_rank(view):
    folds = view.metrics["fold_screen"]
    intersections = folds["nonadjacent_intersections"] if folds["complete"] else np.inf
    return (-folds["usable_faces"], not folds["complete"], intersections,
            view.metrics["creases_over_90_degrees"], *_local_rank(view))


@dataclass(frozen=True)
class TerrainRender:
    projection: TerrainView
    candidates: tuple[TerrainView, ...]
    selected_index: int | None
    best_local_index: int | None
    refined: "TerrainRender | None" = None

    @property
    def selected(self):
        return None if self.selected_index is None else self.candidates[self.selected_index]

    @property
    def best_local(self):
        return None if self.best_local_index is None else self.candidates[self.best_local_index]

    @property
    def metrics(self):
        selected, local = self.selected, self.best_local
        tradeoff = None if selected is None else {
            key: {stat: selected.metrics[key][stat] - local.metrics[key][stat]
                  if None not in (selected.metrics[key][stat], local.metrics[key][stat]) else None
                  for stat in ("median", "p95", "rms")}
            for key in ("fitted_length", "held_out_length", "axis_angle_degrees")}
        return {"shape": list(self.projection.positions.shape[:2]), "projection": self.projection.metrics,
                "bending_weights": [v.bending_weight for v in self.candidates],
                "candidates": [v.metrics for v in self.candidates], "selected_index": self.selected_index,
                "best_local_index": self.best_local_index, "selected_minus_best_local": tradeoff,
                "ranking": ["usable_faces_desc", "complete_fold_screen", "nonadjacent_intersections",
                            "creases_over_90_degrees", "fitted_length_p95", "fitted_length_rms", "axis_angle_p95"],
                "held_out_reference_marks": {"median": .05, "p95": .15},
                "refined": None if self.refined is None else self.refined.metrics}

    def arrays(self):
        """Flat NPZ payload, including every fit and its signed error maps."""
        arrays = {"bending_weights": np.array([v.bending_weight for v in self.candidates]),
                  "selected_index": np.array(-1 if self.selected_index is None else self.selected_index),
                  "best_local_index": np.array(-1 if self.best_local_index is None else self.best_local_index)}
        for key, view in (("projection", self.projection),
                          *((f"candidate_{i}", view) for i, view in enumerate(self.candidates))):
            arrays.update({f"{key}_{name}": a for name, a in view.arrays().items()})
        if self.refined is not None:
            arrays.update({f"refined_{name}": a for name, a in self.refined.arrays().items()})
        return arrays


def fit_terrain(mesh, frame, *, refined=None, bending_weights=BENDING_WEIGHTS,
                max_iterations=20, coarse_stride=4,
                max_fold_pairs=2_000_000, heartbeat=None) -> TerrainRender:
    """Fit all planned weights on one patch, starting from projection and unfolding.

    Only h/v/d enter the sparse solver. Rank usable metric candidates by coverage,
    fold screen, sharp creases and local fit; held-out diagonals never rank them.
    Check the measured interior segments only on projection and the selected fit.
    An optional refined mesh of the same patch repeats only the selected weight
    and projection; it never changes the base selection. Persist ``arrays()``
    and ``metrics`` in the caller's derived artifact, not in the sealed input.
    """
    max_iterations, coarse_stride, max_fold_pairs = map(index, (max_iterations, coarse_stride, max_fold_pairs))
    bending_weights = tuple(map(float, bending_weights))
    if not bending_weights or not all(np.isfinite(w) and w >= 0 for w in bending_weights):
        raise ValueError("Bending weights must be finite and nonnegative")
    if min(max_iterations, coarse_stride, max_fold_pairs) < 1:
        raise ValueError("Solver and fold limits must be positive")
    if refined is not None:
        corners = np.ix_([0, -1], [0, -1])
        if (not all(b > a for a, b in zip(mesh.mask.shape, refined.mask.shape))
                or not np.allclose(mesh.grid[corners], refined.grid[corners], rtol=1e-9, atol=1e-12)):
            raise ValueError("refined must be a finer grid of the same patch")

    def compare(data, weights, stage):
        def beat(detail):
            if heartbeat is not None:
                heartbeat(f"Terrain {stage}: {detail}")

        lengths = data.lengths
        positions = frame.project(data.features)
        positions[~data.mask] = np.nan
        beat("auditing projection")
        projection = _audit(data, positions, np.zeros(data.mask.shape, dtype=int), lengths, max_fold_pairs)
        candidates = []
        for weight in weights:
            beat(f"fitting bending weight {weight:g}")
            result = reconstruct(*(lengths[name] for name in _EDGES[:3]), initial=positions, starts=2,
                                 max_iterations=max_iterations, coarse_stride=coarse_stride,
                                 bending_weight=weight, heartbeat=lambda detail: beat(f"bend {weight:g}: {detail}"))
            beat(f"auditing bending weight {weight:g}")
            candidates.append(_audit(data, result.positions, result.component_labels, lengths,
                                     max_fold_pairs, result.metrics))
        eligible = [i for i, v in enumerate(candidates) if v.metrics["fold_screen"]["usable_faces"]]
        chosen = min(eligible, key=lambda i: _render_rank(candidates[i]), default=None)
        local = min(eligible, key=lambda i: _local_rank(candidates[i]), default=None)
        if chosen is not None:
            candidates[chosen] = _check_interior(data, candidates[chosen])
        return TerrainRender(_check_interior(data, projection), tuple(candidates), chosen, local)

    base = compare(mesh, bending_weights, "base")
    if refined is not None:
        weights = (base.selected.bending_weight,) if base.selected is not None else ()
        base = replace(base, refined=compare(refined, weights, "refined"))
    return base
