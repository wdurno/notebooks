"""Read sealed policies, measure Terrain charts, and build offline scenes."""

import numpy as np
import torch

from src.artifacts import _atomic_write_json
from .campaign_state import file_hash, read
from .fisher_geometry.landscape import _points, metric
from .fisher_geometry.terrain import (Terrain, WeightChart, curvature_check, fit_weights,
                                      geometry_mask, hull_support, prediction_basis,
                                      sample_grid, validation_terms)
from .landscape_exhibit import _bank, _lengths, _model, _trace
from .learn import _logit_function, _write_arrays
from .scenes import scene, track, validate


PERIODS = {"acquisition": 200, "complete": 1000}
DEGREES = ("affine", "quadratic")
METHODS = ("projection", "metric")
VIEWS = tuple(f"terrain-{p}-{d}-{m}" for p in PERIODS for d in DEGREES for m in METHODS)
DEFAULT_VIEW = "terrain-acquisition-quadratic-projection"


def _saved(capture, foundation):
    return _model(foundation, capture, {"updates": PERIODS["complete"]})


def verify_capture(path, capture, foundation):
    meta = read(capture/"capture.json")
    if meta["updates"] != PERIODS["complete"]:
        raise ValueError("Terrain requires the original 1,000-update capture")
    for name in ("probes", "diagnostic-probes"):
        if meta["probe_hashes"][name] != file_hash(foundation/f"{name}.npz"):
            raise ValueError(f"Recorded policy bank differs from {name}")
    actor, banks, features = _saved(capture, foundation)
    errors = {}
    for who in ("gold", "cyan"):
        weights, saved = _trace(capture, {"updates": 1000}, who)
        if len(weights) != 1001 or not np.isfinite(weights).all() or not np.isfinite(saved).all():
            raise ValueError(f"Wrong or invalid {who} capture length")
        cut = len(banks[0][0])*3
        for j, (z, feature) in enumerate(zip((saved[:, :cut], saved[:, cut:]), features)):
            mass = banks[j][1]
            if (z.shape != (1001, 3*len(mass)) or np.any(mass <= 0)
                    or not np.isclose(mass.sum(), 1., atol=1e-12, rtol=0.)
                    or not np.allclose((z.reshape(1001, -1, 3)**2).sum(-1), 4*mass,
                                       rtol=2e-6, atol=1e-10)):
                raise ValueError("Saved predictions use unknown probe coordinates")
            ids = [0, 200, 1000]
            err = np.abs(_points(feature, weights[ids])-z[ids]).max()
            if err > 2e-6:
                raise ValueError(f"Actor definition or weight ordering drifted for {who}")
            errors[f"{who}-bank-{j}"] = float(err)
    _atomic_write_json(path/"verified.json", {"pure_policy_prediction_max_error": errors,
        "bank_hashes": meta["probe_hashes"], "capture_manifest": file_hash(capture/"manifest.json"),
        "weight_order": [{"name": n, "shape": list(p.shape)} for n, p in actor.named_parameters()]})


def fit_period(path, capture, foundation, period, beat):
    _, banks, features = _saved(capture, foundation)
    weights, z = _trace(capture, {"updates": 1000})
    _, cyan = _trace(capture, {"updates": 1000}, "cyan")
    stop = PERIODS[period]
    split = len(banks[0][0])*3
    w, gold = weights[:stop+1], z[:stop+1, :split]
    diag = z[:stop+1, split:]
    mean, axes, singular = prediction_basis(gold)
    coords = (gold-mean) @ axes
    _write_arrays(path/"predictions.npz", gold=gold, cyan=cyan[:stop+1, :split],
                  coords=coords, mean=mean, axes=axes, singular=singular)
    rows = []
    for lo in range(10, stop-19, 20):
        held, retained = np.arange(lo, lo+20), np.r_[0:lo, lo+20:stop+1]
        mu, basis, _ = prediction_basis(gold[retained])
        x = (gold-mu) @ basis
        for degree in DEGREES:
            chart = fit_weights(x[retained], w[retained], degree == "quadratic")
            for j, (target, base, feature) in enumerate(zip(
                    (gold, diag), (mu, diag[retained].mean(0)), features)):
                err, center = validation_terms(Terrain(chart, feature), x[held], target[held], base)
                rows.extend({"update": int(k), "block_start": lo, "degree": degree, "bank": j,
                             "error_squared": float(e), "mean_error_squared": float(v)}
                            for k, e, v in zip(held, err, center))
        beat(f"{period.title()} blocked fits through update {lo+19:,}")
    result = {}
    for degree in DEGREES:
        chart = fit_weights(coords, w, degree == "quadratic")
        _write_arrays(path/f"{degree}.npz", center=chart.center, scale=chart.scale,
                      coeff=chart.coeff, singular=chart.singular)
        result[degree] = {}
        for j, name in enumerate(("film", "diagnostic")):
            sub = [row for row in rows if row["degree"] == degree and row["bank"] == j]
            e = np.asarray([row["error_squared"] for row in sub])
            v = np.asarray([row["mean_error_squared"] for row in sub])
            result[degree][name] = {"relative_to_training_mean": float(1-e.sum()/v.sum()),
                                    "rms_error": float(np.sqrt(e.mean()))}
        result[degree]["design_condition"] = float(chart.singular[0]/chart.singular[-1])
    _atomic_write_json(path/"blocked.json", {"period": period, "summary": result, "rows": rows})


def _load_chart(fit, degree):
    with np.load(fit/f"{degree}.npz") as f:
        return WeightChart(*(f[k] for k in ("center", "scale", "coeff", "singular")))


def _metric_audit(terrain, logits, mass, pts, spacing):
    w = terrain.chart.decode(pts)
    dx, dy = terrain.chart.jacobian(pts)
    da, db = _points(logits, w, directions=(dx, dy))
    raw = _points(logits, w)
    prob = torch.from_numpy(raw).softmax(dim=-1).numpy()
    s = np.stack((da, db), axis=-1)
    s -= (prob[..., None]*s).sum(2, keepdims=True)
    exact = np.einsum("s,nsa,nsai,nsaj->nij", mass, prob, s, s)
    d = terrain.evaluate(pts, derivatives=True)
    g = metric(d)
    score = np.linalg.norm(exact-g, axis=(1, 2))/np.linalg.norm(g, axis=(1, 2))
    numerical = []
    for i, step in enumerate(spacing*1e-3):
        u = np.eye(2)[i]*step
        fd = (terrain.evaluate(pts+u)-terrain.evaluate(pts-u))/(2*step)
        numerical.append(np.linalg.norm(fd-d[:, i], axis=-1)/np.maximum(
            1e-10, np.linalg.norm(d[:, i], axis=-1)))
    return {"score_sum_error_max": float(np.max(score)),
            "prediction_difference_error_max": float(np.max(numerical))}


def measure_patch(path, capture, foundation, fit, degree, cfg, beat, *, refinement=False):
    actor, banks, features = _saved(capture, foundation)
    terrain = Terrain(_load_chart(fit, degree), features[0])
    with np.load(fit/"predictions.npz") as f:
        coords = f["coords"]
    # The widest pilot is reported rather than automatically accepted.
    trial = {}
    for margin in (() if refinement else (0.0, cfg["margin"], .22)):
        pilot = sample_grid(coords, margin, 17)
        ok = geometry_mask(metric(terrain.evaluate(pilot, derivatives=True)))
        trial[str(margin)] = float(ok.mean())
        beat(f"Measuring {degree} margin {margin:.0%}")
    grid = sample_grid(coords, cfg["margin"], cfg["stations"])
    spacing = np.array([grid[1, 0, 0]-grid[0, 0, 0], grid[0, 1, 1]-grid[0, 0, 1]])
    support, distance = hull_support(grid, coords)
    values, d = terrain.evaluate(grid), terrain.evaluate(grid, derivatives=True)
    g = metric(d)
    mask = geometry_mask(g)
    centers = (grid[:-1, :-1]+grid[1:, 1:])/2
    mid = metric(terrain.evaluate(centers, derivatives=True))
    cell_mask = (geometry_mask(mid) & mask[:-1, :-1] & mask[:-1, 1:]
                 & mask[1:, :-1] & mask[1:, 1:])
    if not cell_mask.any():
        raise ValueError("No regular Terrain cells")
    curvature = (np.full(mask.shape, np.nan) if refinement else
                 curvature_check(terrain, grid, d, values, spacing, mask, beat))
    lengths, quad = _lengths(terrain, grid, mask, beat)
    lengths["d"][~cell_mask] = np.nan
    lengths["other"][~cell_mask] = np.nan
    selected = centers[cell_mask][::max(1, cell_mask.sum()//64)]
    audit = _metric_audit(terrain, _logit_function(actor, banks[0][0])[0],
                          banks[0][1], selected, spacing)
    if max(audit.values()) > 1e-5:
        raise ValueError(f"Terrain metric failed independent checks: {audit}")
    diagnostic = Terrain(terrain.chart, features[1]).evaluate(selected, derivatives=True)
    exact = terrain.evaluate(selected, derivatives=True)
    ratios = np.linalg.norm(diagnostic, axis=-1)/np.linalg.norm(exact, axis=-1)
    # Independent, within-triangle segments after reconstruction selection.
    ir, ic = np.nonzero(cell_mask)
    dec = max(1, len(ir)//150)
    ir, ic = ir[::dec], ic[::dec]
    triangles = np.stack([grid[ir, ic], grid[ir, ic+1], grid[ir+1, ic+1]], axis=1)
    weights = np.array([[.57, .31, .12], [.11, .32, .57]])
    q = np.einsum("pa,nad->npd", weights, triangles)
    interior = terrain.edge_length(q[:, 0], q[:, 1], order=5)
    # Twice the resolution has the exact feature at every old edge midpoint
    # and cell center. Compare the chosen triangulation at centers.
    center_feature = terrain.evaluate(centers)
    midpoint_error = np.linalg.norm(
        center_feature-(values[:-1, :-1]+values[1:, 1:])/2, axis=-1)
    _write_arrays(path/"patch.npz", features=values, mask=mask, cell_mask=cell_mask,
                  support=support, distance=distance, grid=grid, curvature=curvature,
                  midpoint_g=mid, interior_rows=ir, interior_cols=ic,
                  interior_weights=weights, interior_length=interior,
                  **{f"length_{k}": v for k, v in lengths.items()})
    _atomic_write_json(path/"patch.json", {**audit, "margin_trial_regular_fraction": trial,
        "regular_cell_fraction": float(cell_mask.mean()), "hull_fraction": float(support.mean()),
        "nearest_observed_p90_inside_hull": float(np.quantile(distance[support], .9)),
        "curvature_fraction": float(np.isfinite(curvature).mean()), "edge_quadrature": quad,
        "full_feature_refinement_midpoint_p95": float(np.quantile(midpoint_error[cell_mask], .95)),
        "diagnostic_to_film_bank_tangent_norm_p10_p90": np.quantile(ratios, [.1, .9]).tolist()})


def _candidate_contact(path, result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    views = [("Projection", result.projection)] + [
        (f"Bend {v.bending_weight:g}" + (" (chosen)" if i == result.selected_index else ""), v)
        for i, v in enumerate(result.candidates)]
    fig = plt.figure(figsize=(10.6, 2.6), layout="constrained", facecolor="#0b171d")
    finite = np.concatenate([v.positions[np.isfinite(v.positions).all(-1)] for _, v in views])
    extent = np.ptp(finite, axis=0).max()/2
    for i, (label, view) in enumerate(views):
        ax = fig.add_subplot(1, len(views), i+1, projection="3d", facecolor="#0b171d")
        axes = view.positions.transpose(2, 0, 1)
        ax.plot_surface(*axes, rstride=3, cstride=3, color="#49adaf",
                        edgecolor="#124c53", linewidth=.18)
        for axis, setter in zip(axes, (ax.set_xlim, ax.set_ylim, ax.set_zlim)):
            mid = (np.nanmax(axis)+np.nanmin(axis))/2
            setter(mid-extent, mid+extent)
        ax.set_box_aspect([1, 1, 1])
        ax.view_init(elev=38, azim=-56)
        ax.set_title(label, color="#efead9", fontsize=9)
        ax.set_axis_off()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def display_period(path, fit, patches, beat, *, bending_weights, refined_patch=None):
    from .fisher_geometry.terrain_render import TerrainMesh, fit_projection_frame, fit_terrain

    with np.load(fit/"predictions.npz") as f:
        recorded, origin, axes = f["gold"], f["mean"], f["axes"]
    data = {degree: TerrainMesh.from_npz(p/"patch.npz") for degree, p in patches.items()}
    frame = fit_projection_frame(recorded, origin, axes, surfaces=tuple(data.values()), method="pc3")
    report = {"frame": frame.metrics, "degrees": {}}
    for degree, mesh in data.items():
        table, packet_data = path/f"{degree}.json", path/f"{degree}.npz"
        if not (table.exists() and packet_data.exists()):
            finer = (TerrainMesh.from_npz(refined_patch/"patch.npz") if
                     refined_patch is not None and degree == "quadratic" else None)
            result = fit_terrain(mesh, frame, refined=finer, heartbeat=beat, bending_weights=bending_weights,
                                 max_iterations=14, coarse_stride=4)
            chosen = result.selected
            if chosen is None:
                raise ValueError(f"No supported reconstruction for {degree}")
            _write_arrays(path/f"{degree}-diagnostics.npz", **result.arrays())
            _write_arrays(packet_data, projection=result.projection.positions, metric=chosen.positions,
                          projection_cells=result.projection.face_mask.all(-1),
                          metric_cells=chosen.face_mask.all(-1), origin=frame.origin, basis=frame.basis)
            _candidate_contact(path/f"{degree}-candidates.png", result)
            _atomic_write_json(table, result.metrics)
        report["degrees"][degree] = read(table)
    _atomic_write_json(path/"display.json", report)


def presentation_audit(path, fits, patches, displays):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows, k = [], []
    figures, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.5, 3.9), layout="constrained")
    for (period, ax) in zip(PERIODS, (ax1, ax2)):
        report = read(displays[period]/"display.json")
        blocked = read(fits[period]/"blocked.json")["rows"]
        for degree, color in zip(DEGREES, ("#bd6d25", "#226f73")):
            summary = report["degrees"][degree]
            selected = summary["candidates"][summary["selected_index"]]
            patch = patches[period, degree]
            settings = read(patch/"patch.json")
            with np.load(patch/"patch.npz") as f:
                curv = f["curvature"]
                k.append(np.abs(curv[np.isfinite(curv)]))
            rows.append({"key": period+"-"+degree, "label": f"{period.title()} / {degree}",
                "projection": summary["projection"]["held_out_length"],
                "metric": selected["held_out_length"], "bending": summary["bending_weights"][summary["selected_index"]],
                "geometry": settings, "frame": report["frame"], "rendering_detail": summary,
                "candidate_contact": f"../display-{period}/{degree}-candidates.png"})
            for bank, linestyle in ((0, "-"), (1, "--")):
                data = [r for r in blocked if r["degree"] == degree and r["bank"] == bank]
                times = np.array([r["update"] for r in data]).reshape(-1, 20).mean(1)
                e = np.array([r["error_squared"] for r in data]).reshape(-1, 20).mean(1)
                ax.plot(times, np.sqrt(e), c=color, ls=linestyle, label=degree.title() if not bank else None)
        ax.set(title=period.title(), ylabel="RMS prediction\nerror", xlabel="Accepted update")
        ax.spines[["right", "top"]].set_visible(False)
    ax1.legend(title="Solid: film · dashed: diagnostic", frameon=False)
    figures.savefig(path/"blocked-errors.png", dpi=125)
    plt.close(figures)
    finite = np.concatenate(k)
    cap = float(np.quantile(finite, .85)) if len(finite) else 1.
    _atomic_write_json(path/"report.json", {"rows": rows, "curvature_range": max(1e-3, cap)})


def _metric_route(vertices, grid, cell_mask, coords):
    a, b = grid[:, 0, 0], grid[0, :, 1]
    row = np.clip(np.searchsorted(a, coords[:, 0], side="right")-1, 0, len(a)-2)
    col = np.clip(np.searchsorted(b, coords[:, 1], side="right")-1, 0, len(b)-2)
    fr = (coords[:, 0]-a[row])/(a[row+1]-a[row])
    fc = (coords[:, 1]-b[col])/(b[col+1]-b[col])
    valid = cell_mask[row, col] & (fr >= 0) & (fr <= 1) & (fc >= 0) & (fc <= 1)
    a0, d = vertices[row, col], vertices[row+1, col+1]
    b0 = np.where((fc >= fr)[:, None], vertices[row, col+1], vertices[row+1, col])
    points = ((1-np.maximum(fr, fc))[:, None]*a0+abs(fr-fc)[:, None]*b0
              +np.minimum(fr, fc)[:, None]*d)
    valid &= np.isfinite(points).all(-1)
    ids = np.flatnonzero(valid)
    return ids, points[ids]


def packet(key, run_id, environment, identity, fit, patch, display, audit, cfg):
    _, period, degree, method = key.split("-")
    with np.load(patch/"patch.npz") as f:
        grid, mask, cells, support, curvature = (f[k] for k in
            ("grid", "mask", "cell_mask", "support", "curvature"))
    with np.load(fit/"predictions.npz") as f:
        gold, cyan, coords = f["gold"], f["cyan"], f["coords"]
    with np.load(display/f"{degree}.npz") as f:
        vertices = f[method]
        origin, basis = f["origin"], f["basis"]
        cells &= f[method+"_cells"]
    lookup = read(audit/"report.json")
    numbers = next(row for row in lookup["rows"] if row["key"] == f"{period}-{degree}")
    stop = PERIODS[period]
    if method == "projection":
        tracks = [track((gold-origin)@basis, "Recorded learner"),
                  track((cyan-origin)@basis, "Independent learner", "replica", opacity=.38)]
        heading = "Prediction projection"
        explanation = ("The trail is the original sequence of policies represented in the same "
            "three prediction coordinates as the terrain. Gold can leave the fitted surface. "
            "Cyan, when enabled, is a different learner. The view can hide variation in other directions.")
    else:
        mask &= np.isfinite(vertices).all(-1)
        cells &= mask[:-1, :-1] & mask[1:, 1:] & mask[:-1, 1:] & mask[1:, :-1]
        ids, positions = _metric_route(vertices, grid, cells, coords)
        if len(ids) < 2:
            raise ValueError(f"{key} has no supported route")
        fitted = track(positions, "Fitted route", "teacher", times=ids/stop)
        fitted.update(role="trend", color="#d6e3db", breaks=(np.flatnonzero(np.diff(ids) > 1)+1).tolist())
        tracks = [fitted]
        heading = "Metric reconstruction"
        penalty = " with a preference for gentle bends" if numbers["bending"] else ""
        explanation = (f"The drawing fits local distances on the measured surface{penalty}. "
            "The pale line traces a route through the fit. Switch to Projection "
            "to see the actual gold learner. There is no unique 3D shape implied by these distances.")
    e = numbers[method]["p95"]
    if e is not None:
        explanation += f" The 95th-percentile error on unused short diagonals is {e:.1%}."
    text = ("Imagine a landscape of possible ways to fly. We fitted one broad sheet through "
            "a cloud of policies instead of laying a ribbon along the learner's route.")
    span = "First 200 updates" if period == "acquisition" else "All 1,000 updates"
    surface = scene("Free Flight: The Terrain", f"{span} · {degree.title()}", text,
                    np.where(mask[..., None], np.nan_to_num(vertices), 0.), tracks, cfg["duration"],
                    {"sceneKey": key, "phase": "8", "campaign": run_id, "period": period,
                     "source": environment["commit"], "clock": f"{stop:,} updates",
                     "probe_hash": read(identity/"verified.json")["bank_hashes"]["probes"],
                     "surfaceCurvatureRange": lookup["curvature_range"]},
                    projection=heading)
    surface["clockTimes"] = np.linspace(0., 1., stop+1).tolist()
    surface["surfaceMask"] = mask.tolist()
    surface["surfaceCellMask"] = cells.tolist()
    surface["surfaceSupport"] = support.tolist()
    surface["surfaceCurvature"] = np.where(np.isfinite(curvature), curvature, None).tolist()
    if period == "acquisition":
        _, _, direction = np.linalg.svd(vertices[mask] - vertices[mask].mean(0), full_matrices=False)
        # Use the broad patch's normal as view-up. This changes only the camera.
        up = direction[-1]
        surface["up"] = (up*np.sign(up[np.argmax(abs(up))])).tolist()
    surface["descriptionSections"] = [
        {"heading": "What you are seeing", "text": text + " The entire surface is visible even with "
            "the trail off. Faded areas lie outside the outline of recorded policy coordinates. "
            "Inside that outline, the learner did not necessarily visit every location."},
        {"heading": heading, "text": explanation},
        {"heading": "The geometry", "text": f"Two coordinates summarize the {span.lower()}. A "
            f"{degree} map turns them into weights, and the original network produces the predictions. "
            "The Fisher metric measures local lengths from square-root action probabilities on a fixed "
            "set of probe states. Warm and cool colors mark reliable signs of intrinsic Gaussian curvature, "
            "not the bends introduced by drawing the surface in three dimensions."},
    ]
    surface["captions"] = [{"start": .20, "end": .48, "text": "A terrain of possible policies"},
                           {"start": .58, "end": .87, "text": heading}]
    validate(surface)
    return surface
