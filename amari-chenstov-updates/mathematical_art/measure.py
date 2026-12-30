"""Numerical chapters of the exact-surface film."""

from __future__ import annotations

from dataclasses import fields

import numpy as np

from src.artifacts import _atomic_write_json
from .campaign_state import file_hash
from .fisher_geometry.diffusion import brownian_increments, coarsen_brownian, simulate_sde
from .fisher_geometry.exact import FixedBankGeometry
from .fisher_geometry.tracking import spiral, track_teacher
from .scenes import chart_mesh, scene, track


def geometry_from(path):
    with np.load(path / "probes.npz") as data:
        return FixedBankGeometry(data["logits"], data["groups"], data["weights"],
                                 contrast=data["contrast"], kappa=float(data["kappa"]))


def write_findings(path, body, metrics=None, images=()):
    _atomic_write_json(path / "findings.json", {
        "text": body, "metrics": metrics or {}, "images": list(images),
    })


def bounds_for(geometry, *arrays):
    points = [np.asarray(x).reshape(-1, 2) for x in arrays]
    points = np.concatenate(points) if points else np.zeros((1, 2))
    points = points[np.isfinite(points).all(axis=-1)]
    lower = np.minimum(-1.6, points.min(axis=0) - 0.08)
    upper = np.maximum(1.6, points.max(axis=0) + 0.08)
    corners = np.array([[x, y] for x in (lower[0], upper[0]) for y in (lower[1], upper[1])])
    offsets = geometry.offsets(corners)
    return lower, upper, np.stack([offsets.min(axis=0), offsets.max(axis=0)], axis=1)


def _relative(reference, estimate):
    return np.linalg.norm(reference-estimate, axis=(-2, -1)) / np.linalg.norm(reference, axis=(-2, -1))


def audit(geometry, lower, upper, table, rng, extra=None):
    points = np.r_[rng.uniform(lower, upper, (32, 2)), [lower, upper, [0., 0.]]]
    if extra is not None:
        points = np.r_[points, extra]
    truth = geometry.score_fisher(points)
    eigenvalues = np.linalg.eigvalsh(truth)
    j = table.jacobian(points)
    dx = 1e-5*np.eye(2)
    dz = np.stack([(geometry.feature(points + d) - geometry.feature(points - d)) / 2e-5
                   for d in dx], axis=-1)
    packed = {
        "minimum_fisher_eigenvalue": float(eigenvalues.min()),
        "max_lift_relative_error": float(_relative(truth, j.swapaxes(-2, -1) @ j).max()),
        "max_square_root_relative_error": float(_relative(truth, dz.swapaxes(-2, -1) @ dz).max()),
        "minimum_action_probability": float(geometry.probabilities(points).min()),
        "origin_curvature": float(geometry.origin_curvature()),
    }
    if max(packed["max_lift_relative_error"], packed["max_square_root_relative_error"]) >= 1e-5:
        raise ValueError(f"Exact-surface metric gate failed: {packed}")
    if packed["minimum_fisher_eigenvalue"] <= 0:
        raise ValueError("The patch is not regular")
    return packed


def audit_phase(path, foundation, seed):
    g = geometry_from(foundation)
    lo, hi, domain = bounds_for(g)
    table = g.tabulate(domain)
    metrics = audit(g, lo, hi, table, np.random.default_rng(seed))
    np.savez_compressed(path / "surface.npz", lower=lo, upper=hi, domain=domain,
                        mesh=chart_mesh(table, lo, hi))
    write_findings(path,
        "**The saddle is intrinsic to this designed policy family.** "
        f"At the origin its Gaussian curvature is {metrics['origin_curvature']:.3g}. "
        f"The maximum relative disagreement was {metrics['max_lift_relative_error']:.2g} "
        "for the interpolated lift and "
        f"{metrics['max_square_root_relative_error']:.2g} for finite differences of "
        "the square-root predictions (relative Frobenius norm). "
        "Distances along the surface have this interpretation; straight chords and screen "
        "distances do not.", metrics)


def _save_sde(path, result):
    np.savez_compressed(path, **{f.name: getattr(result, f.name) for f in fields(result)})


def sde_phase(path, foundation, settings, seeds, heartbeat):
    g = geometry_from(foundation)
    n = settings["sde_steps"]
    fine = np.linspace(0., 1.25, 2*n+1)
    dw = brownian_increments(fine, replicas=settings["replicas"], seed=seeds["sde-art"])
    art = simulate_sde(g, time=fine[::2], increments=coarsen_brownian(dw))
    _save_sde(path / "paths.npz", art)
    heartbeat("Comparing coupled, finer integration")
    refined = simulate_sde(g, time=fine, increments=dw)
    _save_sde(path / "refined.npz", refined)
    delta = art.paths - refined.paths[::2]
    heartbeat("Estimating spread on independent simulation seeds")
    # Save only selected time slices of the independent check. Full displayed
    # paths (including the Brownian sequence) live in paths.npz and refined.npz.
    diagnostics = simulate_sde(g, time=fine[::2], replicas=settings["sde_ensemble"],
                               seed=seeds["sde-check"])
    idx = np.linspace(0, n, 17, dtype=int)
    np.savez_compressed(path / "ensemble.npz", time=diagnostics.time[idx],
                        paths=diagnostics.paths[idx], stop=diagnostics.stop_step,
                        stop_reason=diagnostics.stop_reason)
    spread = np.sqrt(np.nanmean(np.sum((diagnostics.paths[-1]-art.fluid[-1])**2, axis=-1), axis=1))
    path_rms = float(np.sqrt(np.nanmean(np.sum(delta**2, axis=-1))))
    stopped = int(np.count_nonzero(art.stop_step >= 0))
    stopped_check = int(np.count_nonzero(diagnostics.stop_step >= 0))
    # Direct increment draws at fixed model states check the specified
    # conditional moment, not the distribution of an actual learning step.
    rng = np.random.default_rng(seeds["sde-moments"])
    moment_errors = []
    for x in art.fluid[[0, n//2, n]]:
        L = np.linalg.cholesky(g.fisher(x))
        standard = rng.standard_normal((2, 20000))
        for m in art.sizes:
            noise = (.8 / np.sqrt(m)) * np.linalg.solve(L.T, standard)
            expected = (.8**2 / m) * np.linalg.solve(g.fisher(x), np.eye(2))
            moment_errors.append(float(_relative(expected, np.cov(noise))))
    write_findings(path,
        "**More fresh observations, a narrower wake.** Here the white curve is a prescribed "
        "fluid flow; gold and cyan are samples of a stipulated SDE, not a trained policy. "
        "For m = 64, 1,024 and 16,384 respectively, endpoint RMS distance from white "
        f"was {' / '.join(f'{s:.3f}' for s in spread)} in adapter coordinates. The "
        f"coupled fine-grid path RMS difference was {path_rms:.3g}; "
        f"{stopped} displayed and {stopped_check} independent paths stopped. "
        "The local noise coefficient halves with each 16-fold increase in m; the endpoint "
        "spread is measured rather than assumed.",
        {"endpoint_rms": spread.tolist(), "refinement_path_rms": path_rms,
         "stopped": stopped, "ensemble_stopped": stopped_check,
         "max_increment_covariance_error": max(moment_errors)})


def teacher_phase(path, foundation, settings, seed, heartbeat):
    g = geometry_from(foundation)
    teacher = spiral(np.linspace(0., 1., settings["teacher_ticks"]+1))
    stats = {}
    for method in ("exact", "lfu", "population"):
        heartbeat(f"Tracking teacher: {method} archive")
        target = path / (method + ".npz")
        # A completed micro-unit doesn't have to be repeated after a pause.
        if not target.exists():
            result = track_teacher(g, teacher=teacher, method=method, seed=seed,
                                   replicas=settings["replicas"], draws=settings["teacher_batch"])
            temporary = target.with_suffix(".tmp.npz")
            np.savez_compressed(temporary, paths=result.paths, teacher=result.teacher,
                                kl=result.teacher_kl, chart_lag=result.chart_lag,
                                adaptation=result.adaptation,
                                **{"archive_" + f.name: getattr(result.archives, f.name)
                                   for f in fields(result.archives)},
                                **{"fit_" + f.name: getattr(result.fits, f.name)
                                   for f in fields(result.fits)})
            temporary.replace(target)
        with np.load(target) as data:
            stats[method] = {"mean_teacher_kl": float(data["kl"][1:].mean()),
                             "mean_chart_lag": float(data["chart_lag"][1:].mean()),
                             "max_archive_error": float(data["archive_relative_error"].max()),
                             "max_gradient_norm": float(data["fit_gradient_norm"].max())}
    count = settings["teacher_ticks"] * settings["teacher_batch"]
    write_findings(path, (
        "**This time the learner is fitted to observations.** White is a fixed external "
        "teacher. Gold follows independent batches with an exact-Fisher EWC penalty; "
        "lavender is the expected-loss fit, not the mean gold path. "
        f"Each learner received {count:,} independent probe state-action examples. "
        f"Mean teacher-to-learner KL was {stats['exact']['mean_teacher_kl']:.4f} nats "
        f"with the exact archive and {stats['lfu']['mean_teacher_kl']:.4f} with the paired "
        "lagged full LFU. These are descriptive art-run results, not a method comparison. "
        "The inset shows a separate, replayable game evaluation."
    ), stats)


def exact_panel(foundation, inputs, settings, key, *, mesh_paths=(), inset=None):
    g = geometry_from(foundation)
    lower, upper, domain = bounds_for(g, *mesh_paths)
    table = g.tabulate(domain)
    audit(g, lower, upper, table, np.random.default_rng(settings["seed"]))
    mesh = chart_mesh(table, lower, upper)
    caption = None
    duration = settings["duration"]
    meta = {"probe_hash": file_hash(foundation / "probes.npz")}
    if key.startswith("sde"):
        choice = {"sde": 1, "sde-small": 0, "sde-large": 2}[key]
        with np.load(inputs / "paths.npz") as data:
            paths = data["paths"][:, choice]
            time = data["time"]/data["time"][-1]
            featured = paths[:, 0]
            m = int(data["sizes"][choice])
            tracks = [track(data["fluid"], "Fluid flow", "fluid", lift=table.lift, times=time)]
            for i, x in enumerate(paths.transpose(1, 0, 2)):
                valid = np.isfinite(x).all(-1)
                if valid.sum() >= 2:
                    role = "learner" if i == 0 else "replica"
                    label = ("Simulated path" if i == 0 else f"SDE replica {i}")
                    tracks.append(track(x[valid], label, role, lift=table.lift, times=time[valid],
                                        opacity=None if i == 0 else .27))
        title, subtitle = "The Chase", f"Simulated noise · m = {m:,}"
        caption = "Stipulated stochastic dynamics. No learning updates."
        meta.update(phase="3A", method="controlled Ito SDE", clock="0–1.25 SDE time", sample_size=m)
    elif key == "tracking":
        with np.load(inputs / "exact.npz") as data, np.load(inputs / "population.npz") as pop:
            paths = data["paths"]
            featured = paths[:, 0]
            time = np.linspace(0., 1., len(featured))
            tracks = [track(data["teacher"], "External teacher", "teacher", lift=table.lift),
                      track(pop["paths"][:, 0], "Population update", "population", lift=table.lift,
                            opacity=.72)]
            tracks.extend(track(x, "Accepted learner" if i == 0 else f"Learner {i+1}",
                                "learner" if i == 0 else "replica", lift=table.lift,
                                opacity=None if i == 0 else .31)
                          for i, x in enumerate(paths.transpose(1, 0, 2)))
        title, subtitle = "The Chase", "A learner and its teacher"
        caption = "Same teacher, different observations."
        meta.update(phase="3B", method="sampled NLL + exact-Fisher EWC", clock=f"{len(time)-1} fits")
    else:
        with np.load(inputs / "adapter.npz") as data:
            featured = data["path"]
        time = np.linspace(0., 1., len(featured))
        tracks = [track(featured, "Reward-trained adapter", lift=table.lift)]
        title, subtitle = "The Chase", "Learning from rewards"
        caption = "Same exact surface. No external teacher."
        meta.update(phase="3C", method="episodic actor-critic; adapter only",
                    clock=f"{len(time)-1} updates")
    valid = np.flatnonzero(np.isfinite(featured).all(axis=-1))
    idx = np.unique(valid[np.linspace(0, len(valid)-1, min(len(valid), 110), dtype=int)])
    contour = {"times": time[idx].tolist(),
               "points": table.contour(featured[idx], 0.052, points=41).tolist()}
    packet = scene(title, subtitle, caption, mesh, tracks, duration, meta, inset=inset, contour=contour)
    packet["captions"] = [{"start": .13, "end": .92, "text": caption}]
    return packet
