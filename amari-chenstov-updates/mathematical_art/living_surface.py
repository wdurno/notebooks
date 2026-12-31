"""Measured spline stops for Phase 9, in the sealed Phase 8 coordinates."""

from dataclasses import dataclass
from time import monotonic

import numpy as np
from scipy.interpolate import BSpline

from src.artifacts import _atomic_write_json
from .campaign_state import read
from .fisher_geometry.landscape import _points, metric
from .fisher_geometry.terrain import (Terrain, curvature_check, geometry_mask,
                                      hull_support, prediction_basis)
from .fisher_geometry.terrain_render import ProjectionFrame, TerrainMesh, fit_terrain
from .landscape_exhibit import _lengths, _trace
from .learn import _logit_function, _write_arrays
from .terrain_exhibit import PERIODS, _load_chart as _polynomial, _metric_audit, _saved


@dataclass(frozen=True)
class SplineSpace:
    bounds: np.ndarray
    knots: np.ndarray

    @classmethod
    def uniform(cls, bounds, size=7):
        bounds = np.asarray(bounds, dtype=float)
        if (bounds.shape != (2, 2) or not np.isfinite(bounds).all()
                or np.any(bounds[1] <= bounds[0]) or size < 4):
            raise ValueError("A cubic spline needs a nondegenerate rectangle and at least four bases per axis")
        return cls(bounds, np.r_[np.zeros(3), np.linspace(0, 1, size-2), np.ones(3)])

    @property
    def width(self):
        return self.bounds[1]-self.bounds[0]

    @property
    def size(self):
        return len(self.knots)-4

    def design(self, points, derivative=(0, 0)):
        unit = (np.asarray(points, dtype=float)-self.bounds[0])/self.width
        # Fold holdouts and boundary stencils can be outside the rectangle.
        # The boundary polynomial continues there; they are not clamped or dropped.
        basis = BSpline(self.knots, np.eye(self.size), 3)
        dx, dy = derivative
        u, v = basis(unit[..., 0], dx)/self.width[0]**dx, basis(unit[..., 1], dy)/self.width[1]**dy
        return (u[..., :, None]*v[..., None, :]).reshape(*unit.shape[:-1], self.size**2)

    def penalty(self):
        """Factor of mean squared D^3 on the chart rectangle, measured in chart units."""
        nodes, weights = np.polynomial.legendre.leggauss(4)
        ends = np.unique(self.knots)
        half = np.diff(ends)/2
        t = ((ends[:-1]+half)[:, None]+half[:, None]*nodes).ravel()
        w = (half[:, None]*weights).ravel()
        x, y = np.meshgrid(t, t, indexing="ij")
        pts = self.bounds[0]+np.stack((x, y), axis=-1)*self.width
        root_mass = np.sqrt(w[:, None]*w).reshape(-1, 1)
        # Four Gauss nodes per span integrate the products (degree <= 6) exactly.
        return np.concatenate([np.sqrt(m)*root_mass*self.design(pts, (i, j)).reshape(-1, self.size**2)
                               for i, j, m in ((3, 0, 1), (2, 1, 3), (1, 2, 3), (0, 3, 1))])


@dataclass(frozen=True)
class SplineChart:
    space: SplineSpace
    coeff: np.ndarray

    def decode(self, points):
        return self.space.design(points) @ self.coeff

    def jacobian(self, points):
        return tuple(self.space.design(points, ij) @ self.coeff for ij in ((1, 0), (0, 1)))

    def hessian(self, points):
        return tuple(self.space.design(points, ij) @ self.coeff for ij in ((2, 0), (1, 1), (0, 2)))


class SplineSweep:
    """Orthogonal split of the null space, then SVD in penalty-normalized coordinates."""

    def __init__(self, space, coords, weights):
        self.space = space
        self.coords = np.asarray(coords, dtype=float)
        self.n = len(self.coords)
        w = np.asarray(weights, dtype=float)/np.sqrt(self.n)
        a = space.design(self.coords)/np.sqrt(self.n)
        pen = space.penalty()
        _, s, vt = np.linalg.svd(pen, full_matrices=False)
        keep = s > s[0]*1e-11
        self.nullity = int((~keep).sum())
        if self.nullity != 6:
            raise ValueError(f"Expected exactly six unpenalized quadratic modes, found {self.nullity}")
        self.null = vt[~keep].T
        penalized = vt[keep].T/s[keep]
        a0 = a @ self.null
        q, r = np.linalg.qr(a0, mode="reduced")
        s0 = np.linalg.svd(r, compute_uv=False)
        if len(s0) != 6 or s0[-1] <= 1e-9*s0[0]:
            raise ValueError("The retained coordinates do not identify a quadratic chart")
        av = a @ penalized
        u, self.s, vh = np.linalg.svd(av-q @ (q.T @ av), full_matrices=False)
        self.s2 = self.s**2
        self.fit_rank = int(np.linalg.matrix_rank(a))
        self.supported_rank = int((self.s > self.s[0]*1e-8).sum())
        self.quadratic = self.null @ np.linalg.solve(r, q.T @ w)
        self.adjustment = (penalized-self.null @ np.linalg.solve(r, q.T @ av)) @ vh.T
        self.weight_scores = u.T @ w
        self.q_pinv = np.linalg.solve(r, q.T)
        self.r_design = np.linalg.qr(a, mode="r")
        self.s_penalty = s[keep, None]*vt[keep]

    def shrinkage(self, lam):
        return self.s/(self.s2+lam)

    def edf(self, lam):
        return float(6+np.sum(self.s2/(self.s2+lam)))

    def penalty_at(self, edf):
        if not 6 < edf < 6+self.supported_rank:
            raise ValueError("Requested effective degrees of freedom exceed supported directions")
        lo, hi = np.log(self.s2[0])+np.array([-35., 35.])
        for _ in range(52):
            mid = (lo+hi)/2
            if self.edf(np.exp(mid)) > edf:
                lo = mid
            else:
                hi = mid
        return float(np.exp((lo+hi)/2))

    def chart(self, lam):
        adjust = self.adjustment @ (self.shrinkage(lam)[:, None]*self.weight_scores)
        return SplineChart(self.space, self.quadratic+adjust)

    def stats(self, lam):
        augmented = np.vstack((self.r_design, np.sqrt(lam)*self.s_penalty))
        s_values = np.linalg.svd(augmented, compute_uv=False)
        return {"lambda": lam, "edf": self.edf(lam), "design_rank": self.fit_rank,
                "penalty_nullity": self.nullity, "augmented_condition": float(s_values[0]/s_values[-1])}

    def leverage(self, coords, lam):
        a = self.space.design(coords)
        a0 = a @ self.null @ self.q_pinv
        norm = np.sum(a0**2, axis=-1)
        # The two left spaces are orthogonal (up to numerical noise).
        if lam is not None:
            a1 = (a @ self.adjustment)*self.shrinkage(lam)
            norm += np.sum(a1**2, axis=-1)
        return norm/self.n


def _supported_end(sweep, cap):
    a, b = (np.linspace(lo, hi, 21) for lo, hi in sweep.space.bounds.T)
    probe = np.stack(np.meshgrid(a, b, indexing="ij"), axis=-1)
    support, _ = hull_support(probe, sweep.coords)
    if not np.any(support):
        raise ValueError("No training-supported points in the spline pilot")
    observed_scale = float(np.max(sweep.leverage(sweep.coords, None)))
    base = sweep.leverage(probe[support], None)
    upper = min(float(cap), 6+.8*sweep.supported_rank)
    for edf in np.linspace(upper, 6.05, 21):
        lam = sweep.penalty_at(edf)
        leverage = sweep.leverage(probe[support], lam)
        relative = leverage/np.maximum(base, observed_scale)
        p95, maximum = float(np.quantile(relative, .95)), float(relative.max())
        stats = sweep.stats(lam)
        if p95 <= 5 and maximum <= 10 and stats["augmented_condition"] <= 1e6:
            return float(edf), {"quadratic_max_hull_to_training_leverage": float(base.max()/observed_scale),
                                "leverage_inflation_p95": p95, "leverage_inflation_max": maximum,
                                "pilot_supported_points": int(support.sum()), **stats}
    raise ValueError("Spline exploration could not find a well-supported detail level")


def _bounds(grid):
    return grid[[0, -1], [0, -1]]


def _fold_bounds(coords, relative_margin):
    lo, hi = coords.min(0), coords.max(0)
    margin = (hi-lo)*relative_margin
    return np.array([lo-margin, hi+margin])


def fit_period(path, capture, foundation, fit, patch, beat, *, stops=16, basis_size=7, edf_cap=14.):
    """Fit one gold-only ladder; copy the sealed quadratic validation endpoint."""
    start = monotonic()
    if stops < 2 or edf_cap <= 6.05:
        raise ValueError("Need the quadratic endpoint and a nonzero spline detail range")
    _, banks, features = _saved(capture, foundation)
    primary_size = len(banks[0][0])*3
    weights, predictions = _trace(capture, {"updates": PERIODS["complete"]})
    with np.load(fit/"predictions.npz") as f:
        gold, coords = f["gold"], f["coords"]
    n = len(gold)
    weights, diagnostic = weights[:n], predictions[:n, primary_size:]
    if not np.array_equal(gold, predictions[:n, :primary_size]):
        raise ValueError("Spline input does not match the Phase 8 gold predictions")
    with np.load(patch/"patch.npz") as f:
        bounds = _bounds(f["grid"])
    margin = (coords.min(0)-bounds[0])/np.ptp(coords, axis=0)
    if not np.allclose(margin, (bounds[1]-coords.max(0))/np.ptp(coords, axis=0)):
        raise ValueError("Phase 8 rectangle must be a symmetric dilation of the gold extent")
    original = read(fit/"blocked.json")
    _write_arrays(path/"coordinates.npz", coords=coords)
    sweep = SplineSweep(SplineSpace.uniform(bounds, basis_size), coords, weights)
    sealed = _polynomial(fit, "quadratic")
    null_error = float(np.max(abs(sweep.space.design(coords) @ sweep.quadratic-sealed.decode(coords))))
    if not np.allclose(sweep.space.design(coords) @ sweep.quadratic, sealed.decode(coords),
                       rtol=1e-8, atol=1e-8):
        raise ValueError(f"Spline penalty null space disagrees with sealed quadratic: {null_error:g}")
    cap, pilot = _supported_end(sweep, edf_cap)
    fractions = np.linspace(0, 1, stops)[1:]
    keys = [f"spline{i:02d}" for i in range(1, stops)]
    levels = [{"key": "quadratic", "label": "Quadratic", "detail": 0., "lambda": None, "edf": 6.}]
    for key, frac in zip(keys, fractions):
        lam = sweep.penalty_at(6+frac*(cap-6))
        chart = sweep.chart(lam)
        _write_arrays(path/f"{key}.npz", bounds=chart.space.bounds,
                      knots=chart.space.knots, coeff=chart.coeff)
        levels.append({"key": key, "label": f"Detail {len(levels)}", "detail": float(frac), **sweep.stats(lam)})
    rows = [r for r in original["rows"] if r["degree"] == "quadratic"]
    summaries = {"quadratic": original["summary"]["quadratic"]}
    fold_diagnostics = []
    for lo in sorted({r["block_start"] for r in rows}):
        held, kept = np.arange(lo, lo+20), np.r_[0:lo, lo+20:n]
        mean, axes, _ = prediction_basis(gold[kept])
        train = (gold[kept]-mean) @ axes
        test = (gold[held]-mean) @ axes
        space = SplineSpace.uniform(_fold_bounds(train, margin), basis_size)
        fold = SplineSweep(space, train, weights[kept])
        fold_cap, audit = _supported_end(fold, edf_cap)
        fold_diagnostics.append({"block_start": lo, "detailed_edf": fold_cap,
                                 "outside_fit_rectangle": int(np.any((test < space.bounds[0]) |
                                                                      (test > space.bounds[1]), axis=1).sum()),
                                 **audit})
        # At each stop keep the same dial fraction of the training-only safe range.
        decoded = np.concatenate([fold.chart(fold.penalty_at(6+frac*(fold_cap-6))).decode(test)
                                  for frac in fractions])
        for j, (target, base, feature) in enumerate(zip((gold, diagnostic),
                (mean, diagnostic[kept].mean(0)), features)):
            reconstructed = _points(feature, decoded).reshape(len(keys), len(held), -1)
            errors = np.sum((target[held]-reconstructed)**2, axis=-1)
            center = ((target[held]-base)**2).sum(-1)
            rows.extend({"update": int(k), "block_start": lo, "degree": key, "bank": j,
                         "error_squared": float(e), "mean_error_squared": float(v)}
                        for key, err in zip(keys, errors) for k, e, v in zip(held, err, center))
        beat(f"{original['period'].title()} spline blocked fits through update {lo+19:,}")
    for key in keys:
        summaries[key] = {}
        for j, name in enumerate(("film", "diagnostic")):
            sub = [r for r in rows if r["degree"] == key and r["bank"] == j]
            e = np.array([r["error_squared"] for r in sub])
            v = sum(r["mean_error_squared"] for r in sub)
            summaries[key][name] = {"relative_to_training_mean": float(1-e.sum()/v),
                                    "rms_error": float(np.sqrt(e.mean()))}
    _atomic_write_json(path/"blocked.json", {"period": original["period"], "summary": summaries,
                                             "rows": rows, "folds": fold_diagnostics})
    _atomic_write_json(path/"sweep.json", {"period": original["period"], "levels": levels,
        "basis_size_per_axis": basis_size, "knot_rule": "uniform in the normalized Phase 8 rectangle",
        "penalty": "area-mean full third tensor (1,3,3,1), derivatives in original chart units",
        "quadrature_points_per_span_axis": 4, "detailed_pilot": pilot,
        "pilot_rule": "supported hull leverage divided by max(local quadratic, peak observed quadratic); "
                      "p95 <= 5, max <= 10, augmented condition <= 1e6",
        "fold_dial": "same fraction of the safe EDF range, recalibrated within each retained fit",
        "null_space_max_weight_error": null_error, "seconds": monotonic()-start})


def load_chart(sweep, key):
    with np.load(sweep/f"{key}.npz") as f:
        return SplineChart(SplineSpace(f["bounds"], f["knots"]), f["coeff"])


def _knot_audit(chart, terrain, spacing):
    knots = chart.space.knots[4:-4]
    if len(knots) == 0:
        return {"samples": 0}
    points = np.vstack([np.column_stack((knots, np.full_like(knots, .37))),
                        np.column_stack((np.full_like(knots, .41), knots))])
    points = chart.space.bounds[0]+points*chart.space.width
    steps = min(spacing)*1e-4
    ex, ey = np.eye(2)*steps
    analytic = chart.hessian(points)
    directions = ((0, ex), (1, ex), (1, ey))
    errors = []
    for expected, (index, step) in zip(analytic, directions):
        fd = (chart.jacobian(points+step)[index]-chart.jacobian(points-step)[index])/(2*steps)
        errors.append(float(np.max(np.linalg.norm(fd-expected, axis=-1)/
                                   np.maximum(1., np.linalg.norm(expected, axis=-1)))))
    values = terrain.evaluate(points)
    deriv = terrain.evaluate(points, derivatives=True)
    gmask = geometry_mask(metric(deriv))
    curvature = curvature_check(terrain, points, deriv, values, spacing, gmask, lambda _: None)
    return {"samples": len(points), "hessian_scaled_error_max": max(errors),
            "regular_knot_tangents": int(gmask.sum()),
            "stable_knot_curvatures": int(np.isfinite(curvature).sum())}


def measure_patch(path, capture, foundation, sweep, patch, key, beat, *, refinement=False,
                  refined_stations=61):
    """Write Phase 8-shaped patch arrays at a finite spline stop."""
    start = monotonic()
    actor, banks, features = _saved(capture, foundation)
    chart = load_chart(sweep, key)
    terrain = Terrain(chart, features[0])
    with np.load(patch/"patch.npz") as f:
        grid, support, distance = (f[k] for k in ("grid", "support", "distance"))
    bounds = _bounds(grid)
    if not np.array_equal(bounds, chart.space.bounds):
        raise ValueError("Spline weights and source patch refer to different chart domains")
    if refinement:
        if refined_stations <= max(grid.shape[:2]):
            raise ValueError("The refined grid must be denser than the sealed grid")
        axes = [np.linspace(lo, hi, refined_stations) for lo, hi in bounds.T]
        grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
        with np.load(sweep/"coordinates.npz") as f:
            support, distance = hull_support(grid, f["coords"])
    spacing = np.array([grid[1, 0, 0]-grid[0, 0, 0], grid[0, 1, 1]-grid[0, 0, 1]])
    values, d = terrain.evaluate(grid), terrain.evaluate(grid, derivatives=True)
    mask = geometry_mask(metric(d))
    centers = (grid[:-1, :-1]+grid[1:, 1:])/2
    mid = metric(terrain.evaluate(centers, derivatives=True))
    cell_mask = _corners_all(mask) & geometry_mask(mid)
    if not cell_mask.any():
        raise ValueError(f"No regular cells for {key}")
    curvature = curvature_check(terrain, grid, d, values, spacing, mask, beat)
    lengths, quad = _lengths(terrain, grid, mask, beat)
    lengths["d"][~cell_mask] = lengths["other"][~cell_mask] = np.nan
    selected = centers[cell_mask][::max(1, cell_mask.sum()//64)]
    audit = _metric_audit(terrain, _logit_function(actor, banks[0][0])[0],
                          banks[0][1], selected, spacing)
    if audit["score_sum_error_max"] > 1e-8 or audit["prediction_difference_error_max"] > 1e-3:
        raise ValueError(f"Spline metric failed independent checks: {audit}")
    knots = _knot_audit(chart, terrain, spacing)
    if knots.get("hessian_scaled_error_max", 0.) > .01:
        raise ValueError(f"Spline derivatives did not pass the knot-neighborhood check: {knots}")
    diagnostic = Terrain(chart, features[1]).evaluate(selected, derivatives=True)
    exact = terrain.evaluate(selected, derivatives=True)
    ratio = np.linalg.norm(diagnostic, axis=-1)/np.linalg.norm(exact, axis=-1)
    ir, ic = np.nonzero(cell_mask)
    dec = max(1, len(ir)//150)
    ir, ic = ir[::dec], ic[::dec]
    triangles = np.stack([grid[ir, ic], grid[ir, ic+1], grid[ir+1, ic+1]], axis=1)
    bary = np.array([[.57, .31, .12], [.11, .32, .57]])
    q = np.einsum("pa,nad->npd", bary, triangles)
    interior = terrain.edge_length(q[:, 0], q[:, 1], order=5)
    midpoint_error = np.linalg.norm(terrain.evaluate(centers) -
                                    (values[:-1, :-1]+values[1:, 1:])/2, axis=-1)
    _write_arrays(path/"patch.npz", features=values, mask=mask, cell_mask=cell_mask,
                  support=support, distance=distance, grid=grid, curvature=curvature,
                  midpoint_g=mid, interior_rows=ir, interior_cols=ic,
                  interior_weights=bary, interior_length=interior,
                  **{f"length_{k}": v for k, v in lengths.items()})
    supported_cells = _corners_all(support)
    _atomic_write_json(path/"patch.json", {**audit, "knot_audit": knots, "key": key,
        "regular_cell_fraction": float(cell_mask.mean()), "hull_fraction": float(support.mean()),
        "hull_cells": int(supported_cells.sum()), "eligible_hull_cells": int((cell_mask & supported_cells).sum()),
        "nearest_observed_p90_inside_hull": float(np.quantile(distance[support], .9)),
        "curvature_fraction": float(np.isfinite(curvature).mean()), "edge_quadrature": quad,
        "full_feature_refinement_midpoint_p95": float(np.quantile(midpoint_error[cell_mask], .95)),
        "diagnostic_to_film_bank_tangent_norm_p10_p90": np.quantile(ratio, [.1, .9]).tolist(),
        "seconds": monotonic()-start})


def _corners_all(mask):
    return mask[:-1, :-1] & mask[1:, :-1] & mask[:-1, 1:] & mask[1:, 1:]


def _distortion(error, eligible, *, possible=None):
    finite = eligible & np.isfinite(error)
    values = abs(error[finite])
    return {"count": int(finite.sum()), "eligible": int(eligible.sum()),
            "possible": int(eligible.sum()) if possible is None else int(possible),
            "median": float(np.median(values)) if len(values) else None,
            "p95": float(np.quantile(values, .95)) if len(values) else None,
            "rms": float(np.sqrt(np.mean(values**2))) if len(values) else None}


def _diagonal_errors(data, positions, cells):
    length = data["length_other"]
    chord = np.linalg.norm(positions[1:, :-1]-positions[:-1, 1:], axis=-1)
    valid = cells & np.isfinite(length) & (length > 0)
    return np.divide(chord, length, where=valid, out=np.full_like(chord, np.nan))-1


def _fidelity(data, errors):
    supported = _corners_all(data["support"])
    regular = data["cell_mask"]
    common = np.logical_and.reduce([np.isfinite(v) for v in errors.values()])
    return {method: {"supported": _distortion(values, supported & regular, possible=supported.sum()),
                     "whole_grid": _distortion(values, regular, possible=regular.size),
                     "common_valid": _distortion(values, supported & regular & common,
                                                 possible=supported.sum())}
            for method, values in errors.items()}


def sealed_display_quality(patch, display, key):
    """Use precisely the same hull/length readout for the Phase 8 endpoints."""
    with np.load(patch/"patch.npz") as data, np.load(display/f"{key}.npz") as vertices:
        errors = {m: _diagonal_errors(data, vertices[m], vertices[m+"_cells"]) for m in ("projection", "metric")}
        return _fidelity(data, errors)


def _rigid_align(positions, target, support):
    shared = support & np.isfinite(positions).all(-1) & np.isfinite(target).all(-1)
    x, y = positions[shared], target[shared]
    if len(x) < 3 or np.linalg.matrix_rank(x-x.mean(0)) < 2:
        return positions, {"vertices": len(x), "rms": None}
    mu, vu = x.mean(0), y.mean(0)
    u, _, vt = np.linalg.svd((x-mu).T @ (y-vu))
    sign = np.ones(3)
    sign[-1] = np.linalg.det(u @ vt)
    aligned = (positions-mu) @ ((u*sign) @ vt)+vu
    return aligned, {"vertices": len(x), "rms": float(np.sqrt(np.mean(np.sum((aligned[shared]-y)**2, axis=-1))))}


def _refinement_audit(coarse, fine):
    def coincident(a, b):
        index = np.argmin(abs(a[:, None]-b), axis=1)
        keep = np.flatnonzero(np.isclose(a, b[index], atol=1e-12, rtol=1e-9))
        return keep, index[keep]

    i, fi = coincident(coarse.grid[:, 0, 0], fine.grid[:, 0, 0])
    j, fj = coincident(coarse.grid[0, :, 1], fine.grid[0, :, 1])
    old, new = np.ix_(i, j), np.ix_(fi, fj)
    both_regular = coarse.mask[old] & fine.mask[new]
    a, b = coarse.curvature[old], fine.curvature[new]
    stable = both_regular & np.isfinite(a) & np.isfinite(b)
    close = stable & (abs(a-b) <= .05+.15*abs(b))
    prediction_delta = np.linalg.norm(coarse.features[old]-fine.features[new], axis=-1)
    return {"coincident_vertices": int(len(i)*len(j)), "both_regular": int(both_regular.sum()),
            "curvature_finite_in_both": int(stable.sum()), "curvature_agree": int(close.sum()),
            "curvature_abs_difference_p95": float(np.quantile(abs(a-b)[stable], .95)) if stable.any() else None,
            "prediction_difference_max": float(prediction_delta.max())}


def display_stop(path, phase8_display, patch, key, beat, *, bending_weights=(.05, .5),
                 refined_patch=None, prior_metric=None, max_iterations=14):
    """Use the exact sealed projection frame and audit a metric alternative.

    ``prior_metric`` can be a preceding stop's display NPZ (or a vertex array).
    It changes only rigid pose, not the solve, ranking, or length diagnostics.
    """
    start = monotonic()
    with np.load(phase8_display/"quadratic.npz") as saved:
        frame = ProjectionFrame(saved["origin"], saved["basis"], {}, {})
    mesh = TerrainMesh.from_npz(patch/"patch.npz")
    refined = None if refined_patch is None else TerrainMesh.from_npz(refined_patch/"patch.npz")
    result = fit_terrain(mesh, frame, refined=refined, heartbeat=beat,
                         bending_weights=bending_weights, max_iterations=max_iterations, coarse_stride=4)
    chosen, projection = result.selected, result.projection
    metric_positions = np.full_like(projection.positions, np.nan) if chosen is None else chosen.positions
    projection_cells = projection.face_mask.all(-1)
    metric_cells = np.zeros_like(projection_cells) if chosen is None else chosen.face_mask.all(-1)
    align = None
    with np.load(patch/"patch.npz") as data:
        errors = {"projection": projection.relative_errors["other"], "metric": (
            np.full(metric_cells.shape, np.nan) if chosen is None else chosen.relative_errors["other"])}
        fidelity = _fidelity(data, errors)
        if chosen is not None and prior_metric is not None:
            if not isinstance(prior_metric, np.ndarray):
                with np.load(prior_metric) as f:
                    prior_metric = f["metric"]
            metric_positions, align = _rigid_align(metric_positions, prior_metric, data["support"])
    reasons = []
    if chosen is None:
        reasons.append("no metric fit")
    else:
        fold = chosen.metrics["fold_screen"]
        if not fold["complete"] or fold["nonadjacent_intersections"]:
            reasons.append("unresolved or intersecting mesh")
        if fold["degenerate_faces"] or chosen.metrics["creases_over_90_degrees"]:
            reasons.append("degenerate face or crease over 90 degrees")
        inside = fidelity["metric"]["supported"]
        if not inside["eligible"] or inside["count"] < .98*inside["eligible"]:
            reasons.append("insufficient supported-cell coverage")
        if inside["median"] is None or inside["median"] >= .05 or inside["p95"] >= .15:
            reasons.append("supported length distortion exceeds reference marks")
    refined_fidelity = None
    if result.refined is not None:
        fine = result.refined
        fine_errors = {"projection": fine.projection.relative_errors["other"], "metric": (
            fine.selected.relative_errors["other"] if fine.selected is not None else
            np.full(refined.cell_mask.shape, np.nan))}
        with np.load(refined_patch/"patch.npz") as data:
            refined_fidelity = _fidelity(data, fine_errors)
        if chosen is not None:
            fm = fine.selected
            inside = refined_fidelity["metric"]["supported"]
            if (fm is None or not fm.metrics["fold_screen"]["complete"]
                    or fm.metrics["fold_screen"]["nonadjacent_intersections"]
                    or fm.metrics["fold_screen"]["degenerate_faces"]
                    or fm.metrics["creases_over_90_degrees"]
                    or not inside["eligible"] or inside["count"] < .98*inside["eligible"]
                    or inside["median"] is None or inside["median"] >= .05 or inside["p95"] >= .15):
                reasons.append("finer metric grid did not qualify")
    _write_arrays(path/f"{key}.npz", projection=projection.positions, metric=metric_positions,
                  projection_cells=projection_cells, metric_cells=metric_cells,
                  origin=frame.origin, basis=frame.basis)
    _write_arrays(path/f"{key}-diagnostics.npz", **result.arrays())
    _atomic_write_json(path/f"{key}.json", {**result.metrics, "fidelity": fidelity,
        "metric_qualified": not reasons, "metric_notes": reasons, "rigid_alignment": align,
        "refined_fidelity": refined_fidelity,
        "geometry_refinement": None if refined is None else _refinement_audit(mesh, refined),
        "seconds": monotonic()-start})
