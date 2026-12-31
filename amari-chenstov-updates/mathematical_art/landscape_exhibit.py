"""Phase 7 measurement, fidelity checks and display packets."""

import time

import numpy as np
import torch

from src.artifacts import _atomic_write_json
from .campaign_state import file_hash, read
from .crosswind import Rollout, Trainer
from .fisher_geometry.landscape import Strip, _points, curvature_grid, metric, smoothing, transverse
from .learn import _feature_function, _logit_function, _write_arrays, inset_from
from .scenes import track, scene, validate


def _bank(path, name):
    with np.load(path/f"{name}.npz") as saved:
        return saved["states"], saved["weights"]


def _model(foundation, recorded, cfg):
    actor = Trainer.load(recorded/f"gold-{cfg['updates']:05d}.pt").actor
    banks = [_bank(foundation, n) for n in ("probes", "diagnostic-probes")]
    features = [_feature_function(actor, *p)[0] for p in banks]
    return actor, banks, features


def _trace(path, cfg, who="gold"):
    with np.load(path/f"{who}-{cfg['updates']:05d}.npz") as saved:
        return saved["weights"].astype(float), saved["predictions"].astype(float)


def _coordinates(q, width, stations):
    return np.stack(np.meshgrid(np.arange(len(q), dtype=float), np.linspace(-width, width, stations),
                                indexing="ij"), axis=-1)


def _regular(g):
    prod = g[..., 0, 0]*g[..., 1, 1]
    return (g[..., 0, 0] > 1e-12) & (g[..., 1, 1] > 1e-8) & (np.linalg.det(g) > 1e-5*prod)


def _edges(grid):
    return {
        "h": (grid[:, :-1], grid[:, 1:]),
        "v": (grid[:-1], grid[1:]),
        "d": (grid[:-1, :-1], grid[1:, 1:]),
        "other": (grid[:-1, 1:], grid[1:, :-1]),
    }


def _lengths(strip, grid, mask, beat, *, audit=True):
    lengths, check = {}, {}
    for k, (start, finish) in _edges(grid).items():
        good = {"h": mask[:, :-1] & mask[:, 1:], "v": mask[:-1] & mask[1:],
                "d": mask[:-1, :-1] & mask[1:, 1:],
                "other": mask[:-1, 1:] & mask[1:, :-1]}[k]
        flat_s = start.reshape(-1, 2)
        flat_f = finish.reshape(-1, 2)
        m = good.reshape(-1)
        lengths[k] = np.full(len(m), np.nan)
        indices = np.flatnonzero(m)
        for ids in np.array_split(indices, max(1, (len(indices)+2047)//2048)):
            if len(ids):
                lengths[k][ids] = strip.edge_length(flat_s[ids], flat_f[ids])
                beat(f"Fisher edge lengths ({k}): {ids[-1]+1:,}/{len(m):,}")
        if audit and len(indices):
            test = indices[::max(1, len(indices)//128)]
            refined = strip.edge_length(flat_s[test], flat_f[test], order=5)
            error = np.abs(lengths[k][test]-refined)/np.maximum(refined, 1e-12)
            check[k] = {"p95": float(np.quantile(error, .95)), "max": float(error.max())}
            if check[k]["p95"] > .01:
                for ids in np.array_split(indices, max(1, (len(indices)+2047)//2048)):
                    lengths[k][ids] = strip.edge_length(flat_s[ids], flat_f[ids], order=5)
                    beat(f"Refining Fisher edge lengths ({k})")
        lengths[k] = lengths[k].reshape(good.shape)
    return lengths, check


def _solve(lengths, initial, beat, *, iterations=22, bending=0.):
    from .fisher_geometry.reconstruction import reconstruct

    return reconstruct(lengths["h"], lengths["v"], lengths["d"],
                       initial=initial, max_iterations=iterations, heartbeat=beat,
                       bending_weight=bending)


def pilot(path, foundation, recorded, cfg, named, beat):
    _, banks, features = _model(foundation, recorded, cfg)
    feature = features[0]
    q, z = _trace(recorded, cfg)
    cut = len(banks[0][0])*3
    start_time = time.monotonic()
    short = min(8, len(q)-1)
    starts = (0, (len(q)-short-1)//2, len(q)-short-1)
    findings, widths = [], cfg["widths"]
    for start in starts:
        part = slice(start, start+short+1)
        x = q[part]
        b, mask, info = transverse(feature, x, z[part, :cut], smooth=False, stride=4,
                                   rank=cfg["rank"], seed=named["pilot-frame"], heartbeat=beat)
        strip = Strip(feature, x, b, False)
        for w in widths:
            grid = _coordinates(x, w, 5)
            d = strip.evaluate(grid, derivatives=True)
            good = mask[:, None] & _regular(metric(d))
            features_at = strip.evaluate(grid)
            chords = np.linalg.norm(features_at[:, -1]-features_at[:, 0], axis=-1)/(2*w)
            findings.append({"start": start, "width": w, "regular": float(good.mean()),
                             "width_ratio_p10": float(np.quantile(chords, .1))})
        w = widths[min(1, len(widths)-1)]
        grid = _coordinates(x, w, 5)
        f = strip.evaluate(grid)
        d, _ = _lengths(strip, grid, np.broadcast_to(mask[:, None], grid.shape[:2]), beat, audit=False)
        try:
            _solve(d, _project_small(f), beat, iterations=12)
        except (ValueError, FloatingPointError) as exc:
            findings[-1]["solver_warning"] = str(exc)
    eligible = [w for w in widths if all(x["regular"] >= .95 and x["width_ratio_p10"] >= .90
                                         for x in findings if x["width"] == w)]
    width = min(.07, max(eligible or widths[:1]))
    elapsed = time.monotonic()-start_time
    _atomic_write_json(path/"pilot.json", {"width": width, "pilots": findings, "seconds": elapsed,
        "forecast_note": f"Three short measurement and solver pilots took {elapsed:.1f} s. "
                         "The full run includes two dense strips, independent checks and four exports."})


def prepare(path, foundation, recorded, pilot_dir, cfg, mode, named, beat):
    _, banks, features = _model(foundation, recorded, cfg)
    q, trajectory = _trace(recorded, cfg)
    z = trajectory[:, :3*len(banks[0][0])]
    smooth = mode == "smoothed"
    info = {}
    if smooth:
        q, z, info = smoothing(features[0], q, z, cfg["smoothing"])
    b, valid, details = transverse(features[0], q, z, smooth=smooth, stride=cfg["anchor_stride"],
                                   rank=cfg["rank"], seed=named[f"{mode}-frame"], heartbeat=beat)
    _write_arrays(path/"frame.npz", center=q, transverse=b, valid=valid)
    _atomic_write_json(path/"frame.json", {"transverse": details, "smoothing": info,
                                         "width": read(pilot_dir/"pilot.json")["width"]})


def _audit(strip, logit_fn, weights, grid, mask):
    points = grid[mask].copy()
    take = points[np.linspace(0, len(points)-1, min(len(points), 24), dtype=int)]
    # Off-grid, regular interiors (avoid observed knots).
    take[:, 0] = np.minimum(take[:, 0]+.31, len(grid)-1.31)
    take[:, 1] *= .77
    d = strip.evaluate(take, derivatives=True)
    x, dt, du = strip.weight_map(*take.T)
    raw = _points(logit_fn, x)
    da, db = _points(logit_fn, x, directions=(dt, du))
    probability = torch.from_numpy(raw).softmax(dim=-1).numpy()
    scores = np.stack((da, db), axis=-1)
    scores -= (probability[..., None]*scores).sum(axis=2, keepdims=True)
    scores_gram = np.einsum("s,nsa,nsai,nsaj->nij", weights, probability, scores, scores)
    g = metric(d)
    finite_error = []
    for axis in range(2):
        offset = np.eye(2)[axis]*1e-5
        fd = (strip.evaluate(take+offset)-strip.evaluate(take-offset))/2e-5
        finite_error.append(float(np.max(np.linalg.norm(fd-d[:, axis], axis=-1) /
                                        np.maximum(1e-9, np.linalg.norm(d[:, axis], axis=-1)))))
    return {"score_sum_error_max": float(np.max(np.linalg.norm(g-scores_gram, axis=(1, 2)) /
            np.maximum(np.linalg.norm(g, axis=(1, 2)), 1e-12))),
            "prediction_difference_error_max": max(finite_error)}


def _project_small(features):
    center = features - features.mean(axis=(0, 1))
    sample = center[::max(1, len(center)//95), ::max(1, center.shape[1]//5)]
    flat = sample.reshape(-1, center.shape[-1])
    basis = np.linalg.svd(flat, full_matrices=False)[2][:3].T
    return center @ basis


def measure(path, foundation, recorded, prep, cfg, mode, beat):
    actor, banks, features = _model(foundation, recorded, cfg)
    with np.load(prep/"frame.npz") as f:
        strip = Strip(features[0], f["center"], f["transverse"], mode == "smoothed")
        rows = f["valid"]
    frame_info = read(prep/"frame.json")
    grid = _coordinates(strip.q, frame_info["width"], cfg["stations"])
    static, metadata = path/"measured.npz", path/"geometry.json"
    if not (static.exists() and metadata.exists()):
        values, derivatives = [], []
        for i in range(0, len(grid), 40):
            sub = grid[i:i+40]
            values.append(strip.evaluate(sub))
            derivatives.append(strip.evaluate(sub, derivatives=True))
            beat(f"Evaluating {mode} surface through update {min(len(grid)-1, i+39):,}")
        values, derivatives = np.concatenate(values), np.concatenate(derivatives)
        g = metric(derivatives)
        mask = rows[:, None] & _regular(g)
        middle = (grid[1:, :-1]+grid[:-1, 1:])/2
        midpoint_g = []
        for chunk in np.array_split(middle, max(1, (len(middle)+59)//60)):
            midpoint_g.append(metric(strip.evaluate(chunk, derivatives=True)))
            beat(f"Checking {mode} strip interiors")
        midpoint_g = np.concatenate(midpoint_g)
        cell_mask = (_regular(midpoint_g) & mask[:-1, :-1] & mask[:-1, 1:]
                     & mask[1:, :-1] & mask[1:, 1:])
        if not cell_mask.any():
            raise ValueError(f"No regular cells on {mode} strip")
        k = curvature_grid(strip, grid, derivatives, values, mask, beat)
        lengths, quadrature = _lengths(strip, grid, mask, beat)
        # Hold the opposite diagonal out. Lengths through singular cells
        # are not supplied as constraints or validation observations.
        for key in ("d", "other"):
            lengths[key] = np.where(cell_mask, lengths[key], np.nan)
        sample = grid[::max(1, len(grid)//60), [0, grid.shape[1]//2, -1]]
        primary_d = strip.evaluate(sample, derivatives=True)
        second_d = Strip(features[1], strip.q, strip.b, strip.smooth).evaluate(sample, derivatives=True)
        ratio = np.linalg.norm(second_d[..., 1, :], axis=-1)/np.maximum(
            1e-12, np.linalg.norm(primary_d[..., 1, :], axis=-1))
        row_distance = lengths["v"][:, cfg["stations"]//2]
        audit = _audit(strip, _logit_function(actor, banks[0][0])[0], banks[0][1], grid, mask)
        if max(audit.values()) > 1e-5:
            raise ValueError(f"Failed {mode} Fisher geometry derivative checks: {audit}")
        _write_arrays(static, features=values, mask=mask, cell_mask=cell_mask, curvature=k, grid=grid,
                      clock=np.cumsum(np.r_[0, np.nan_to_num(row_distance)]), midpoint_g=midpoint_g,
                      **{f"length_{key}": v for key, v in lengths.items()})
        _atomic_write_json(metadata, {**frame_info, **audit, "quadrature": quadrature,
            "held_out_transverse_ratio_middle80": np.quantile(ratio[ratio > 0], [.1, .9]).tolist()
            if (ratio > 0).any() else None, "regular_cell_fraction": float(cell_mask.mean()),
            "curvature_coverage": float(np.isfinite(k).mean())})
    solve_path = path/"reconstruction.npz"
    result_path = path/"solver.json"
    if not (solve_path.exists() and result_path.exists()):
        with np.load(static) as f:
            lengths = {key: f[f"length_{key}"] for key in ("h", "v", "d", "other")}
            values = f["features"]
        result = _solve(lengths, _project_small(values), beat)
        _write_arrays(solve_path, vertices=result.positions, components=result.component_labels)
        _atomic_write_json(result_path, result.metrics)


def _stats(x):
    values = np.abs(x[np.isfinite(x)])
    if not len(values):
        return {"count": 0, "median": None, "p95": None}
    return {"count": len(values), "median": float(np.median(values)),
            "p95": float(np.quantile(values, .95))}


def _frame_view(f, observed, smoothed):
    origin = f.mean(axis=0)
    path = f-origin
    _, _, vt = np.linalg.svd(path, full_matrices=False)
    basis = vt[:3].T
    across = np.concatenate([s[::5, -1]-s[::5, 0] for s in (observed, smoothed)])

    def fraction(x, c):
        return float(np.sum((x @ c)**2)/max(1e-30, np.sum(x*x)))

    choice = "Path PCA"
    if fraction(across, basis) < .42:
        stack = np.vstack([path/np.linalg.norm(path), .65*across/np.linalg.norm(across)])
        basis = np.linalg.svd(stack, full_matrices=False)[2][:3].T
        choice = "Fixed joint frame from path and transverse measurements"
    change = (f[-1]-f[0]) @ basis
    # Keep the long axis in the screen's vertical composition without rescaling.
    if abs(change[0]) > abs(change[1]):
        basis = basis[:, [1, 0, 2]]
    if (f[-1]-f[0]) @ basis[:, 1] < 0:
        basis[:, 1] *= -1
    return origin, basis, {"frame": choice, "step_fraction": fraction(np.diff(f, axis=0), basis),
                           "offset_fraction": fraction(f-f[-1], basis),
                           "transverse_fraction": fraction(across, basis)}


def _distortion(vertices, data):
    delta = vertices[1:, :-1] - vertices[:-1, 1:]
    chord = np.linalg.norm(delta, axis=-1)
    target = data["length_other"]
    length_error = np.divide(chord, target, out=np.full_like(chord, np.nan), where=target > 1e-10)-1
    across = .5*((vertices[:-1, 1:]-vertices[:-1, :-1])+(vertices[1:, 1:]-vertices[1:, :-1]))
    along = .5*((vertices[1:, :-1]-vertices[:-1, :-1])+(vertices[1:, 1:]-vertices[:-1, 1:]))
    mid = data["midpoint_g"]
    def cosine(a, b):
        return np.clip(a/np.maximum(b, 1e-15), -1, 1)
    target_cos = cosine(mid[..., 0, 1], np.sqrt(mid[..., 0, 0]*mid[..., 1, 1]))
    cosine3d = cosine(np.einsum("...k,...k->...", across, along),
                      np.linalg.norm(across, axis=-1)*np.linalg.norm(along, axis=-1))
    angle_error = np.where(data["cell_mask"], np.rad2deg(np.arccos(cosine3d)-np.arccos(target_cos)), np.nan)
    # Creases between the two triangles of each cell. Flag only strong
    # angles; this is a rendering warning, not intrinsic curvature.
    diagonal = vertices[1:, 1:]-vertices[:-1, :-1]
    first = np.cross(vertices[:-1, 1:]-vertices[:-1, :-1], diagonal)
    second = np.cross(diagonal, vertices[1:, :-1]-vertices[:-1, :-1])
    cos = cosine(np.einsum("...k,...k->...", first, second),
                 np.linalg.norm(first, axis=-1)*np.linalg.norm(second, axis=-1))
    c = cos[data["cell_mask"] & np.isfinite(cos)]
    return {"independent_length": _stats(length_error), "axis_angle_degrees": _stats(angle_error),
            "creases_over_90_degrees": int((c < 0).sum())}, length_error


def _checked_metric(m):
    d = m["independent_length"]
    return d["count"] and d["median"] < .05 and d["p95"] < .15


def _crosses_edge(a, b):
    """Transverse edge/triangle intersections. Excludes coplanar contacts."""
    origin = a
    vector = np.roll(a, -1, axis=1)-origin
    e, f = b[:, 1:2]-b[:, :1], b[:, 2:3]-b[:, :1]
    p = np.cross(vector, f)
    denominator = np.sum(e*p, axis=-1)
    transverse = np.abs(denominator) > 1e-10*np.linalg.norm(e, axis=-1)*np.linalg.norm(p, axis=-1)
    denominator = np.where(transverse, denominator, 1.)
    delta = origin-b[:, :1]
    u = np.sum(delta*p, axis=-1)/denominator
    q = np.cross(delta, e)
    v = np.sum(vector*q, axis=-1)/denominator
    t = np.sum(f*q, axis=-1)/denominator
    eps = 1e-8
    return (transverse & (u >= -eps) & (v >= -eps) & (u+v <= 1+eps) &
            (t >= -eps) & (t <= 1+eps)).any(axis=1)


def _intersection_audit(points, cells):
    from scipy.spatial import cKDTree

    # Decimate along the path for a bounded fold screen. Preserve gaps;
    # its absence of intersections is not a certification of the full mesh.
    stride = max(1, int(np.ceil(len(points)/251)))
    row = np.unique(np.r_[np.arange(0, len(points), stride), len(points)-1])
    retained = np.logical_and.reduceat(cells, row[:-1], axis=0)
    p = points[row].reshape(-1, 3)
    ids = np.arange(len(p)).reshape(len(row), -1)
    a, b, c, d = ids[:-1, :-1], ids[:-1, 1:], ids[1:, :-1], ids[1:, 1:]
    face = np.concatenate([np.stack([a,b,d], -1)[retained],
                           np.stack([a,d,c], -1)[retained]])
    face = face[np.isfinite(p[face]).all(axis=(1, 2))]
    if not len(face):
        return {"faces": 0, "transverse_intersections": 0, "longitudinal_stride": stride}
    tri = p[face]
    lo, hi = tri.min(axis=1), tri.max(axis=1)
    center = (hi+lo)/2
    r = np.linalg.norm((hi-lo)/2, axis=-1)
    tree = cKDTree(center)
    count = 0
    for start in range(0, len(tri), 128):
        i = np.arange(start, min(start+128, len(tri)))
        within = tree.query_ball_point(center[i], r[i]+max(r), return_sorted=False)
        left = np.repeat(i, [len(v) for v in within])
        right = np.concatenate(within).astype(int)
        keep = ((left < right) & (hi[left] >= lo[right]).all(1) & (hi[right] >= lo[left]).all(1))
        left, right = left[keep], right[keep]
        keep = ~(face[left, :, None] == face[right, None, :]).any(axis=(1, 2))
        fa, fb = tri[left[keep]], tri[right[keep]]
        count += int((_crosses_edge(fa, fb) | _crosses_edge(fb, fa)).sum())
    return {"faces": len(face), "transverse_intersections": count, "longitudinal_stride": stride}


def display_audit(path, surfaces, audit, beat):
    with np.load(audit/"view.npz") as f:
        origin, axes = f["origin"], f["basis"]
    checks = {}
    for mode, folder in surfaces.items():
        with np.load(folder/"measured.npz") as f:
            cells, projected = f["cell_mask"], (f["features"]-origin) @ axes
            measured = {key: f[f"length_{key}"] for key in ("h", "v", "d", "other")}
            data = {"cell_mask": cells, "length_other": measured["other"], "midpoint_g": f["midpoint_g"]}
        with np.load(folder/"reconstruction.npz") as f:
            points = f["vertices"]
        beat(f"Checking displayed folds in the {mode} ribbon")
        weak_bend = _solve(measured, projected, beat, bending=.005)
        stats, _ = _distortion(weak_bend.positions, data)
        checks[mode] = {"projection": _intersection_audit(projected, cells),
                        "metric": _intersection_audit(points, cells),
                        "weak_bending_sensitivity": {"weight": .005, "fitted": weak_bend.metrics,
                                                    "independent": stats}}
    _atomic_write_json(path/"folds.json", checks)


def refine_reconstruction(path, surfaces, audit, beat):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with np.load(audit/"view.npz") as f:
        origin, axes = f["origin"], f["basis"]
    report = {}
    for mode, folder in surfaces.items():
        file = path/f"{mode}.npz"
        metrics_file = path/f"{mode}.json"
        if not (file.exists() and metrics_file.exists()):
            with np.load(folder/"measured.npz") as f:
                cells, projected = f["cell_mask"], (f["features"]-origin) @ axes
                lengths = {k: f[f"length_{k}"] for k in ("h", "v", "d", "other")}
                data = {"cell_mask": cells, "length_other": lengths["other"], "midpoint_g": f["midpoint_g"]}
            weak = _solve(lengths, projected, beat, bending=.005)
            independent, errors = _distortion(weak.positions, data)
            # The fit never consumes these checks. Retain the original
            # immutable view when the bounded repair does not qualify.
            chosen = _checked_metric(independent)
            record = {"chosen": bool(chosen), "bending_weight": .005, **independent, "fit": weak.metrics,
                      "fold_screen": _intersection_audit(weak.positions, cells)}
            _write_arrays(file, vertices=weak.positions, components=weak.component_labels, errors=errors)
            _atomic_write_json(metrics_file, record)
        report[mode] = read(metrics_file)
    fig, axs = plt.subplots(len(surfaces), 1, figsize=(7.6, 3.6), sharex=True, layout="constrained")
    for mode, ax in zip(surfaces, np.atleast_1d(axs)):
        with np.load(path/f"{mode}.npz") as f:
            err = np.abs(f["errors"]).T
        img = ax.imshow(err, vmin=0, vmax=.15, aspect="auto", origin="lower", cmap="magma",
                        extent=(0, err.shape[-1], -1, 1))
        ax.set(title=mode.title(), ylabel="Across strip")
    axs[-1].set_xlabel("Accepted update")
    fig.colorbar(img, ax=axs, label="Absolute relative length error", extend="max", shrink=.85)
    fig.savefig(path/"refined-checks.png", dpi=125)
    plt.close(fig)
    _atomic_write_json(path/"refinement.json", report)


def summarize(path, recorded, surfaces, cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _, f = _trace(recorded, cfg)
    with np.load(surfaces["observed"]/"measured.npz") as o, np.load(
            surfaces["smoothed"]/"measured.npz") as s:
        observed, smoothed = o["features"], s["features"]
    f = f[:, :observed.shape[-1]]
    origin, axes, frame = _frame_view(f, observed, smoothed)
    _write_arrays(path/"view.npz", origin=origin, basis=axes)
    report, preferred = {}, "landscape-smoothed-projection"
    fig, axs = plt.subplots(2, 2, figsize=(7.6, 4.8), sharex=True, sharey=True,
                            layout="constrained")
    img = None
    for row, (mode, folder) in enumerate(surfaces.items()):
        with np.load(folder/"measured.npz") as f:
            data = {k: f[k] for k in ("length_other", "midpoint_g", "cell_mask")}
        with np.load(folder/"reconstruction.npz") as f:
            reconstruction = f["vertices"]
        report[mode] = {"numerics": read(folder/"geometry.json"), "solver": read(folder/"solver.json")}
        current = observed if mode == "observed" else smoothed
        for col, (kind, vertices) in enumerate((
                ("projection", (current-origin) @ axes), ("metric", reconstruction))):
            stats, lengths = _distortion(vertices, data)
            report[mode][kind] = stats
            ax = axs[row, col]
            img = ax.imshow(np.abs(lengths).T, aspect="auto", origin="lower", cmap="magma",
                            vmin=0, vmax=.30, extent=(0, len(reconstruction)-1, -1, 1))
            ax.set_title(f"{mode.title()} / {'Reconstruction' if col else 'Projection'}", fontsize=10)
            if col == 0:
                ax.set_ylabel("Across strip")
            if row == 1:
                ax.set_xlabel("Accepted update")
        if mode == "smoothed" and _checked_metric(report[mode]["metric"]):
            preferred = "landscape-smoothed-metric"
    fig.colorbar(img, ax=axs, label="Absolute relative length error", extend="max", shrink=.85)
    fig.savefig(path/"landscape-checks.png", dpi=125)
    plt.close(fig)
    qualified = [mode.title() for mode in surfaces if _checked_metric(report[mode]["metric"])]
    interpretation = ("The reconstruction met both local length targets for "
                      + " and ".join(qualified) + ". " if qualified else
                      "Neither reconstruction met both local length targets. ")
    interpretation += ("Local agreement does not fix a unique overall shape or guarantee that distant "
                       "parts stay apart. The measured Fisher surface, rather than either 3D view, "
                       "is the geometric reference.")
    _atomic_write_json(path/"summary.json", {"modes": report, "fixed_view": frame,
        "preferred": preferred, "interpretation": interpretation})


def render_packet(key, run_id, environment, foundation, recorded, surfaces, audit, cfg, refined=None):
    mode, strategy = key.split("-")[1:]
    folder = surfaces[mode]
    stats = read(audit/"summary.json")["modes"][mode][strategy]["independent_length"]
    refined_fit = read(refined/f"{mode}.json") if refined and strategy == "metric" else None
    use_refined = refined_fit is not None and refined_fit["chosen"]
    if use_refined:
        stats = refined_fit["independent_length"]
    with np.load(folder/"measured.npz") as f:
        values, mask, cells, k = (f[n] for n in ("features", "mask", "cell_mask", "curvature"))
    center = values[:, values.shape[1]//2]
    meta = {"sceneKey": key, "phase": "7", "source": environment["commit"], "campaign": run_id,
            "probe_hash": file_hash(foundation/"probes.npz"), "clock": f"{len(values)-1} updates",
            "method": "episodic actor-critic; all policy layers"}
    trend = "Smoothed reference"
    if strategy == "projection":
        with np.load(audit/"view.npz") as f:
            origin, axes = f["origin"], f["basis"]
        def project(x):
            return (x-origin) @ axes
        _, gold = _trace(recorded, cfg)
        _, cyan = _trace(recorded, cfg, "cyan")
        length = len(origin)
        points = project(values)
        tracks = [track(project(gold[:, :length]), "Recorded learner"),
                  track(project(cyan[:, :length]), "Independent learner", "replica", opacity=.36)]
        if mode == "smoothed":
            tracks.append(track(project(center), trend, "teacher", opacity=.55))
        strategy_label = "Prediction projection"
    else:
        with np.load(refined/f"{mode}.npz" if use_refined else folder/"reconstruction.npz") as f:
            points, components = f["vertices"], f["components"]
        # Orient the overall strip without changing any lengths. Keep its
        # orthogonal coordinates independent of the prediction projection.
        supported = np.isfinite(points).all(axis=-1)
        mask &= supported
        cells &= (supported[:-1, :-1] & supported[:-1, 1:] &
                  supported[1:, :-1] & supported[1:, 1:])
        if supported.any():
            p = points[supported]
            mean = p.mean(axis=0)
            _, _, v = np.linalg.svd(p-mean, full_matrices=False)
            orient = v[[1, 0, 2]].T
            points = (points-mean) @ orient
        mid = points.shape[1]//2
        mids = points[:, mid].copy()
        okay = np.isfinite(mids).all(axis=-1)
        if okay.sum() < 2:
            raise ValueError(f"Too few supported center positions for {key}")
        if mids[okay][-1, 1] < mids[okay][0, 1]:
            points[..., 1] *= -1
            mids[:, 1] *= -1
        ids = np.flatnonzero(okay)
        tr = track(mids[okay], trend if mode == "smoothed" else "Recorded learner",
                   "teacher" if mode == "smoothed" else "learner", times=ids/(len(mids)-1))
        tr["breaks"] = (np.flatnonzero((np.diff(ids) > 1) |
                        (np.diff(components[ids, mid]) != 0))+1).tolist()
        tracks = [tr]
        strategy_label = "Metric reconstruction"
    flight = Rollout.load(recorded/f"flight-gold-{cfg['updates']:05d}.npz")
    replay = inset_from(flight, 0, label=f"Gold policy · update {cfg['updates']:,}")
    claim = (f"The median and 95th-percentile held-out length errors are {stats['median']:.1%} "
             f"and {stats['p95']:.1%} before camera projection." if stats["median"] is not None
             else "The independent length check is unavailable.")
    description = ("Gold records the glider learning to fly. The ribbon asks how nearby "
                   "policies would have behaved.")
    sections = [
        {"heading": "What you are seeing", "text": description + (
            " The observed ribbon starts at each policy the learner actually used." if mode == "observed"
            else " The smoothed ribbon follows a quieter reference through this same run. "
                 "It does not replace the recorded learning trail.")},
        {"heading": strategy_label, "text": (
            "This view puts the surface and both learning runs in the same three prediction coordinates. "
            "Distances can shrink, and apparent crossings may hide differences." if strategy == "projection" else
            "This view reshapes the ribbon to honor measured local distances. It is not a unique "
            "three-dimensional shape. Switch to Projection to see recorded policies that are not on the ribbon."
        ) + " " + claim},
        {"heading": "The geometry", "text": "The ribbon evaluates the policy at actual nearby weight "
            "vectors. Each cross-section starts with a transverse direction scaled by the fixed-probe Fisher. "
            "For probe s with weight ρₛ and action a, the prediction coordinate is Zₛₐ = 2√(ρₛ p(a|s)). "
            "We measure the lengths and angle of the two surface tangents by taking their dot products "
            "in these coordinates. This is the induced Fisher metric, including the effect of "
            "cross-sections turning along the path. " +
            ("Warm and cool colors represent stable positive and negative Gaussian curvature; uncolored "
             "regions have no qualified estimate." if np.isfinite(k).any() else
             "Corners of the observed route do not have a single smooth curvature, so this view uses neutral shading.")}
    ]
    if strategy == "metric" and not _checked_metric({"independent_length": stats}):
        sections[1]["text"] += " This reconstruction misses the planned local fidelity target."
    if use_refined:
        sections[1]["text"] += (" A weak preference for smooth bends improves the local fit. "
                                "Distant parts of the ribbon can still cross.")
    packet = scene("Free Flight: The Landscape", mode.title(), description, np.nan_to_num(points), tracks,
                   cfg["duration"], meta, inset=replay, projection=strategy_label)
    packet["descriptionSections"] = sections
    packet["surfaceMask"] = mask.tolist()
    packet["surfaceCellMask"] = cells.tolist()
    packet["surfaceReveal"] = list(range(len(values)))
    packet["clockTimes"] = np.linspace(0., 1., len(values)).tolist()
    if np.isfinite(k).any():
        packet["surfaceCurvature"] = np.where(np.isfinite(k), k, None).tolist()
        meta["surfaceCurvatureRange"] = max(.001, float(np.nanquantile(np.abs(k), .85)))
    packet["captions"] = [{"start": .12, "end": .44, "text": "Small policy changes shape the landscape"},
                          {"start": .58, "end": .89, "text": strategy_label}]
    validate(packet)
    return packet
