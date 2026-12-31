"""Phase 6 report-only publisher for atomically committed gain-study artifacts.

Optional inputs: pilot ``post_warm_metrics`` (same shape as ``metrics``),
``learn_seconds`` (replica by arm) in fresh/budget blocks, ``game_returns``
and ``game_crossings`` (replica by arm, with optional evaluation axes),
``validation.motion[regime].path`` (points by two chart coordinates),
``progress.timings`` (named totals in seconds), and ``exhibit.path`` (a
bundle relative to the run directory) or ``exhibit.url``. ``timing.json``
can provide isolated per-replica timings by regime, batch and arm. Missing
measurements are not inferred. The runner owns artifact sealing and locking.
"""

from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
from urllib.parse import quote, urlsplit

import nbformat
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from src.artifacts import _atomic_write_bytes, _atomic_write_json
from .campaign_state import digest
from .fisher_geometry.tracking import spiral


ARMS = "ABCDEFG"
REGIMES = {"stationary": "Stationary", "line": "Reversing line", "spiral": "Spiral"}
PAIRS = ("D-B", "D-A", "D-C", "D-E", "F-G")
GRID = (8, 16, 24, 32, 48, 64)
DRAWS = 2048
INITIAL = 512
SUMMARY = "gain_summary.json"
PREFIX = "gain6-"
COLORS = dict(zip(ARMS, ("#454b57", "#296994", "#86529c", "#b04925",
                        "#6d7847", "#738ea0", "#514861")))


def _regime(label):
    if isinstance(label, bytes):
        label = label.decode()
    key = "_".join(str(label).lower().replace("-", " ").replace("_", " ").split())
    key = {"reversing_line": "line", "reversing": "line", "static": "stationary"}.get(key, key)
    if key not in REGIMES:
        raise ValueError(f"unknown Phase 6 regime: {label!r}")
    return key


def _json(path, default=None):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default
    if not isinstance(data, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return data


def _boot(n, seed):
    return np.random.default_rng(seed).integers(n, size=(DRAWS, n))


def _ci(values, draw, *, nominal):
    n = len(values)
    return {"n": n, "mean": float(values.mean()) if n else None,
            "ci95": np.quantile(values[draw].mean(axis=1), [.025, .975]).tolist() if n > 1 else None,
            "nominal": nominal}


def _paired(values, draw, names, *, primary=None):
    return {name: _ci(values[:, ARMS.index(name[0])] - values[:, ARMS.index(name[2])],
                      draw, nominal=name != primary) for name in names}


def _pilot(path):
    if not path.is_file():
        return {}
    with np.load(path, allow_pickle=False) as data:
        groups = np.array([_regime(v) for v in data["regimes"]])
        fields = {"whole_path": np.asarray(data["metrics"], dtype=float)}
        post_key = next((k for k in ("post_warm_metrics", "metrics_post_warmup") if k in data), None)
        if post_key:
            fields["post_warmup"] = np.asarray(data[post_key], dtype=float)
        coverage = data["coverage"] if "coverage" in data else None
        if coverage is not None and (coverage.shape != fields["whole_path"].shape
                                     or not np.isfinite(coverage).all()):
            raise ValueError(f"{path}: invalid pilot coverage array")
    out = {}
    for window, array in fields.items():
        if array.shape != (len(groups), 7, 4) or not np.isfinite(array[:, :, :2]).all():
            raise ValueError(f"{path}: expected finite pilot risks with shape (replicas, 7, 4)")
        out[window] = {}
        for i, regime in enumerate(REGIMES):
            rows = array[groups == regime]
            n = len(rows)
            if not n:
                continue
            draw = _boot(n, 452 + i)
            names = ("F-G", "B-D", "E-D", "A-D", "C-D")
            stats = {"exact": _paired(rows[:, :, 0], draw, names),
                     "empirical": _paired(rows[:, :, 1], draw, names), "alignment": {}}
            for j, name in enumerate(("discrepancy", "velocity"), 2):
                per_arm = {}
                for a, arm in enumerate(ARMS):
                    column = rows[:, a, j]
                    valid = column[np.isfinite(column)]
                    if ((valid < -1e-12) | (valid > 1 + 1e-12)).any():
                        raise ValueError(f"{path}: expected squared cosines in [0, 1]")
                    tick_coverage = (float(coverage[groups == regime, a, j].mean())
                                     if window == "whole_path" and coverage is not None else None)
                    per_arm[arm] = {"mean": float(valid.mean()) if len(valid) else None,
                                    "defined": len(valid), "total": n, "coverage": len(valid) / n,
                                    "tick_coverage": tick_coverage}
                stats["alignment"][name] = per_arm
            out[window][regime] = stats
    return out


def _block(path, *, fresh):
    with np.load(path, allow_pickle=False) as data:
        regime = _regime(data["regime"].item())
        m = data["m"].item() if "m" in data else 32 if fresh else None
        if not isinstance(m, (int, np.integer)) or m <= 0 or (fresh and m != 32):
            raise ValueError(f"{path}: expected positive integer m (32 for fresh)")
        ids = data["replica"]
        if ids.ndim != 1 or not len(ids) or ids.dtype.kind not in "iuSU":
            raise ValueError(f"{path}: expected nonempty integer or text replica IDs")
        ids = [v.decode() if isinstance(v, bytes) else str(v) for v in ids.tolist()]
        k = 7 if fresh else 4
        kl = np.asarray(data["kl"], dtype=float)
        if kl.ndim != 3 or kl.shape[:2] != (len(ids), k) or not kl.shape[2] or not np.isfinite(kl).all():
            raise ValueError(f"{path}: expected finite kl with shape (replicas, {k}, ticks)")
        out = {"kl": kl}
        if fresh:
            for key, shape in (("fisher_error", kl.shape), ("bank_kl", kl.shape),
                               ("gain_eigs", (*kl.shape, 2))):
                vec = np.asarray(data[key], dtype=float)
                if vec.shape != shape or not np.isfinite(vec).all():
                    raise ValueError(f"{path}: expected finite {key} with shape {shape}")
                out[key] = vec
        for key in ("learn_seconds", "game", "game_returns", "game_crossings", "holds"):
            if key not in data:
                continue
            vec = np.asarray(data[key], dtype=float)
            if (vec.shape[:2] != kl.shape[:2] or not np.isfinite(vec).all()
                    or not vec.size or (key == "learn_seconds" and (vec.ndim != 2 or (vec < 0).any()))):
                raise ValueError(f"{path}: invalid optional {key} array")
            out[key] = vec
        if "game_ticks" in data:
            ticks = data["game_ticks"]
            if ("game" not in out or ticks.ndim != 1 or ticks.dtype.kind not in "iu"
                    or out["game"].shape != (len(ids), k, len(ticks), 2)):
                raise ValueError(f"{path}: expected game return and crossings by game tick")
            out["game_returns"] = out["game"][..., 0]
            out["game_crossings"] = out.pop("game")[..., 1]
            out["game_ticks"] = np.broadcast_to(ticks, (len(ids), len(ticks)))
        timing = {key: float(data[key].item()) for key in ("seconds", "game_seconds") if key in data}
        if any(not np.isfinite(v) or v < 0 for v in timing.values()):
            raise ValueError(f"{path}: invalid block timing")
    return (regime, int(m)), ids, out, timing


def _panel(root, *, fresh):
    output, timing = {}, {}
    for path in sorted(root.glob("*.npz")):
        key, ids, arrays, elapsed = _block(path, fresh=fresh)
        for name, value in elapsed.items():
            timing[name] = timing.get(name, 0.) + value
        rows = output.setdefault(key, {})
        for i, replica in enumerate(ids):
            if replica in rows:
                raise ValueError(f"{path}: duplicate Phase 6 replica {replica} at {key}")
            rows[replica] = {name: array[i] for name, array in arrays.items()}
    return output, timing


def _profile_times(timing, regime, grid):
    by_regime = (timing or {}).get("per_replica_seconds", {})
    by_batch = by_regime.get(regime, {})
    values = np.array([[by_batch.get(str(m), {}).get(arm, np.nan) for arm in ARMS[:4]]
                       for m in grid], dtype=float)
    if np.any(np.isinf(values) | (values < 0)):
        raise ValueError(f"invalid isolated CPU timing for {regime}")
    return values


def _fresh(panel, timing=None):
    out = {}
    for i, regime in enumerate(REGIMES):
        rows = panel.get((regime, 32))
        if not rows:
            continue
        rows = [rows[k] for k in sorted(rows)]
        n = len(rows)
        draw = _boot(n, 963 + i)
        stats = {"n": n, "batch": 32, "initial_labels": INITIAL}
        for name in ("kl", "fisher_error", "bank_kl"):
            curves = np.stack([row[name] for row in rows])
            scores = curves.mean(axis=-1)
            stats["ticks"] = curves.shape[-1]
            primary = "D-B" if name == "kl" and regime == "line" else None
            stats[name] = {"arms": {arm: _ci(scores[:, j], draw, nominal=True)
                                     for j, arm in enumerate(ARMS)},
                           "paired": _paired(scores, draw, PAIRS, primary=primary)}
            if name == "kl":
                stats[name]["mean_curves"] = curves.mean(axis=0).tolist()
        eigs = np.sort(np.stack([row["gain_eigs"] for row in rows]), axis=-1)
        stats["gain_eigs"] = np.median(eigs, axis=(0, 2)).tolist()
        holds = [row["holds"] for row in rows if "holds" in row]
        if holds:
            stats["hold_fraction_by_arm"] = np.stack(holds).mean(axis=(0, 2)).tolist()
        for name in ("game", "game_returns", "game_crossings", "learn_seconds"):
            valid = [row[name] for row in rows if name in row]
            if not valid:
                continue
            values = np.stack(valid)
            reduced = values.reshape(len(valid), 7, -1).mean(axis=2)
            extra_draw = draw if len(valid) == n else _boot(len(valid), 432 + i)
            stats[name] = {"n": len(valid), "means": reduced.mean(axis=0).tolist(),
                           "paired": _paired(reduced, extra_draw, PAIRS),
                           "means_by_evaluation": values.mean(axis=0).tolist()}
            if name in {"game_returns", "game_crossings"} and all(
                    "game_ticks" in row for row in rows if name in row):
                ticks = [row["game_ticks"] for row in rows if name in row]
                if not all(np.array_equal(t, ticks[0]) for t in ticks):
                    raise ValueError(f"inconsistent game evaluation ticks in {regime}")
                stats[name]["paired_by_tick"] = {str(tick): _paired(values[..., j], extra_draw, PAIRS)
                                                  for j, tick in enumerate(ticks[0])}
        observed = stats.get("learn_seconds", {})
        measured = observed.get("means", []) if observed.get("n") == n else []
        profile = _profile_times(timing, regime, [32])[0]
        stats["timing_at_32"] = {}
        for j, arm in enumerate(ARMS[:4]):
            seconds, reference = (measured[j], measured[0]) if measured else (profile[j], profile[0])
            if np.isfinite(seconds):
                stats["timing_at_32"][arm] = {"seconds_per_replica": float(seconds),
                    "ratio_to_A": float(seconds / reference) if np.isfinite(reference) and reference > 0 else None,
                    "source": "paired run" if measured else "isolated profile"}
        out[regime] = stats
    return out


def _crossing(budgets, risks, target):
    """Classify the tested curve; only interpolate a clear monotone crossing."""
    diff = risks - target
    tol = max(abs(target), float(np.max(np.abs(risks))), np.finfo(float).tiny) * 1e-12
    diff[np.abs(diff) <= tol] = 0
    hits = np.flatnonzero(diff <= 0)
    if not len(hits):
        return {"status": "not_reached", "first_tested_m": None, "bracket": None, "m_eq": None}
    first = hits[0]
    bracket = [int(budgets[first - 1]), int(budgets[first])] if first else None
    result = {"status": "ambiguous", "first_tested_m": int(budgets[first]),
              "bracket": bracket, "m_eq": None}
    if np.any(diff[first:] > 0):
        return result
    if diff[0] < 0:
        return {**result, "status": "below_grid"}
    if diff[first] == 0 and np.count_nonzero(diff == 0) == 1:
        return {**result, "status": "exact", "m_eq": float(budgets[first])}
    if first and diff[first] < 0 and np.all(np.diff(diff) <= tol):
        lo, hi = bracket
        return {**result, "status": "interpolated",
                "m_eq": float(lo + (hi - lo) * diff[first - 1] / (diff[first - 1] - diff[first]))}
    return result


def _envelope(samples, *, max_savings):
    # Unresolved draws may fall anywhere in the physically possible range.
    # Rank endpoints retain those draws without interpolating infinities.
    samples = np.asarray(samples, dtype=float)
    low = np.sort(np.where(np.isnan(samples), -np.inf, samples))
    high = np.sort(np.where(np.isnan(samples), max_savings, samples))
    endpoints = (low[int(np.floor(.025 * (len(low) - 1)))],
                 high[int(np.ceil(.975 * (len(high) - 1)))])
    return [float(v) if np.isfinite(v) else None for v in endpoints]


def _equivalence(fresh, budgets, timing=None):
    out = {}
    for i, regime in enumerate(("line", "spiral")):
        groups = {m: rows for (r, m), rows in budgets.items() if r == regime}
        baseline = fresh.get((regime, 32), {})
        repeat = groups.pop(32, {})
        for rep, row in repeat.items():
            if rep not in baseline or not np.array_equal(row["kl"], baseline[rep]["kl"][:4]):
                raise ValueError(f"budget {regime} m=32 replica {rep} must reuse the fresh A-D outcomes")
        if not groups or not baseline:
            continue
        groups[32] = baseline
        grid = np.array(sorted(groups))
        common = sorted(set.intersection(*(set(g) for g in groups.values())))
        stats = {"budgets": grid.tolist(), "available_replicas": {str(m): len(groups[m]) for m in grid},
                 "n": len(common), "arms": {}}
        out[regime] = stats
        if not common:
            continue
        arrays = np.stack([np.stack([groups[m][rep]["kl"][:4] for rep in common]) for m in grid], axis=1)
        ticks = arrays.shape[-1]
        scores = arrays.mean(axis=-1)
        means = scores.mean(axis=0)
        base_idx = int(np.flatnonzero(grid == 32)[0])
        target = means[base_idx, 0]
        times = np.stack([np.stack([groups[m][rep].get("learn_seconds", np.full(4, np.nan))[:4]
                                    for rep in common]) for m in grid]).mean(axis=1)
        profile = _profile_times(timing, regime, grid)
        a_time = times[base_idx, 0] if np.isfinite(times[base_idx, 0]) else profile[base_idx, 0]
        stats.update(ticks=ticks, online_labels=(grid * ticks).tolist(),
                     target=float(target), means=means.tolist(),
                     target_learning_seconds=float(a_time) if np.isfinite(a_time) else None)
        stats["safety_hold_fraction"] = {}
        for m in grid:
            held = [groups[m][rep]["holds"][:4] for rep in common if "holds" in groups[m][rep]]
            if held:
                stats["safety_hold_fraction"][str(m)] = np.stack(held).mean(axis=(0, 2)).tolist()
        draw = _boot(len(common), 1875 + i) if len(common) > 1 else None
        bootstrap = scores[draw].mean(axis=1) if draw is not None else None
        full_scale = ticks * 32 / (ticks * 32 + INITIAL)
        for j, arm in enumerate(ARMS[:4]):
            result = _crossing(grid, means[:, j], target)
            m_eq = result["m_eq"]
            time, reference, source = np.nan, np.nan, None
            if m_eq is not None:
                for mode, measured in (("paired run", times), ("isolated profile", profile)):
                    candidate = np.interp(m_eq, grid, measured[:, j])
                    baseline_time = measured[base_idx, 0]
                    if np.isfinite(candidate) and (not np.isfinite(time) or np.isfinite(baseline_time)):
                        time, reference, source = candidate, baseline_time, mode
                        if np.isfinite(reference):
                            break
            saved = 1 - m_eq / 32 if m_eq is not None else None
            result.update(online_savings=saved, total_savings=saved * full_scale if saved is not None else None,
                          matched_online_labels=m_eq * ticks if m_eq is not None else None,
                          matched_total_labels=m_eq * ticks + INITIAL if m_eq is not None else None,
                          matched_learning_seconds=float(time) if np.isfinite(time) else None,
                          timing_source=source,
                          matched_learning_time_ratio=float(time / reference)
                          if np.isfinite(time) and np.isfinite(reference) and reference > 0 else None)
            if bootstrap is not None:
                all_draws = [_crossing(grid, run[:, j], run[base_idx, 0]) for run in bootstrap]
                savings = [1 - row["m_eq"] / 32 if row["m_eq"] is not None else np.nan for row in all_draws]
                fractions = {key: sum(row["status"] == key for row in all_draws) / DRAWS for key in
                             ("exact", "interpolated", "below_grid", "not_reached", "ambiguous")}
                result.update(bootstrap_status_fractions=fractions,
                              unresolved_fraction=sum(fractions[key] for key in
                                                      ("below_grid", "not_reached", "ambiguous")),
                              online_savings_ci95=_envelope(savings, max_savings=1.),
                              total_savings_ci95=_envelope(np.asarray(savings) * full_scale, max_savings=full_scale))
            stats["arms"][arm] = result
    return out


def _figure(ncols, width=3.4, height=2.75):
    figure = Figure(figsize=(width * ncols, height), layout="constrained")
    axes = figure.subplots(1, ncols, squeeze=False)[0]
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.2, axis="y")
        ax.tick_params(labelsize=8)
    return figure, axes


def _plot_cell(key, body, figure):
    buffer = io.BytesIO()
    FigureCanvasAgg(figure).print_png(buffer)
    name = f"{PREFIX}{key}.png"
    attachment = {name: {"image/png": base64.b64encode(buffer.getvalue()).decode("ascii")}}
    return _cell(key, f"{body}\n\n![{key.replace('-', ' ')}](attachment:{name})", attachment)


def _motion(validation, schedules):
    recorded = (validation or {}).get("motion", {})
    clock = np.linspace(0, 1, 421)
    paths = (np.zeros((421, 2)), np.column_stack((1.35 * np.sin(4 * np.pi * clock), clock * 0)),
             spiral(clock))
    fig, axes = _figure(3, height=2.1)
    for (regime, label), ax, schematic in zip(REGIMES.items(), axes, paths):
        entry = recorded.get(regime, recorded.get("reversing_line", {}) if regime == "line" else {})
        has_path = isinstance(entry, dict) and "path" in entry
        points = np.asarray(entry["path"], dtype=float) if has_path else schematic
        if (points.ndim != 2 or points.shape[1] != 2 or not len(points)
                or not np.isfinite(points).all()):
            raise ValueError(f"invalid motion path for {regime}")
        ax.plot(*points.T, color="#296994", lw=1.6, ls="-" if has_path else "--")
        ax.scatter(*points[0], color="#b04925", zorder=3, s=18)
        limit = max(1.5, np.max(np.abs(points)) * 1.05)
        ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal", title=label)
        ax.set_xlabel("Adapter coordinate 1", fontsize=9)
    axes[0].set_ylabel("Adapter coordinate 2", fontsize=9)
    body = ("### The Three Teachers\n\nEach starts at the dot. The line reverses along the same axis; "
            "the spiral keeps turning. Dashed paths illustrate the design, not saved replica trajectories.")
    if schedules:
        body += ("\n\nMedian teacher displacement in nominal one-batch noise units:\n\n"
                 "| Teacher | 1 update | 8 updates | 16 updates | 32 updates |\n|---|---:|---:|---:|---:|")
        for regime, label in REGIMES.items():
            if regime in schedules:
                medians = [f"{schedules[regime][str(h)][1]:.3g}" if str(h) in schedules[regime] else "n/a"
                           for h in (1, 8, 16, 32)]
                body += f"\n| {label} | {' | '.join(medians)} |"
    return _plot_cell("motion", body, fig)


def _effect(ax, y, stat, color):
    mean = stat["mean"]
    if mean is None:
        return
    if stat["ci95"] is not None:
        low, high = stat["ci95"]
        ax.hlines(y, low, high, color=color, lw=1.6)
        ax.vlines([low, high], y - .075, y + .075, color=color, lw=1)
    ax.scatter(mean, y, color=color, s=25, zorder=3)


def _pilot_plot(summary):
    window = "post_warmup" if summary.get("post_warmup") else "whole_path"
    panel = summary[window]
    if not panel:
        return None
    names = ("F-G", "B-D", "E-D")
    fig, axes = _figure(len(panel), height=2.25)
    for ax, (regime, stats) in zip(axes, panel.items()):
        ax.axvline(0, lw=1, ls="--", color="#7a7a7a")
        for y, (contrast, color) in enumerate(zip(names, (COLORS["F"], COLORS["D"], COLORS["E"]))):
            _effect(ax, y, stats["exact"][contrast], color)
        ax.set(yticks=list(range(len(names))), yticklabels=names, ylim=(2.5, -.5),
               title=REGIMES[regime], xlabel="Reduction in conditional Fisher risk")
        ax.ticklabel_format(axis="x", style="sci", scilimits=(-2, 2))
    where = "after warm-up" if window == "post_warmup" else "over the full paths"
    body = ("### Opportunity At A Common Anchor\n\nOnly A advanced these reference histories. "
            f"The plot uses exact conditional risks {where}. Positive F-G is oracle headroom; "
            "B-D and E-D are absolute risk differences, not percentage savings. B and D share a "
            "moment estimate, but nonlinear shrinkage can give them different gain traces. E matches "
            "D's gain eigenvalues at the same anchor and randomizes only the axis. Positive E-D "
            "therefore isolates orientation here; positive B-D compares the full rules. Bars are "
            "nominal paired 95% intervals.")
    align = ["| D's squared alignment | Discrepancy | Teacher motion |", "|---|---:|---:|"]
    for regime, row in panel.items():
        values = []
        for kind in ("discrepancy", "velocity"):
            a = row["alignment"][kind]["D"]
            values.append(f"{_num(a['mean'], '.2f')} ({a['defined']}/{a['total']} paths defined)")
        align.append(f"| {REGIMES[regime]} | {' | '.join(values)} |")
    return _plot_cell("common-anchor-effects", body + "\n\n" + "\n".join(align), fig)


def _fresh_plots(panel, diagnostics):
    fig, axes = _figure(len(panel), height=3.15)
    for ax, (regime, stats) in zip(axes, panel.items()):
        for j, values in enumerate(stats["kl"]["mean_curves"]):
            arm = ARMS[j]
            ax.plot(np.arange(1, len(values) + 1), values, label=arm, color=COLORS[arm],
                    lw=1.55 if arm in "AD" else 1., ls="--" if arm in "FG" else "-")
        ax.set(title=f"{REGIMES[regime]} ({stats['n']} pairs)", xlabel="Completed updates")
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
    axes[0].set_ylabel("Predictive KL (nats)")
    axes[-1].legend(loc="best", ncols=2, fontsize=8, framealpha=.9)
    trajectory = _plot_cell("fresh-tracking", "### Fresh Tracking\n\nMean post-update "
                            "teacher-to-learner KL on the fixed state law. These are population "
                            "scores, not a rescore of training labels. Lower is better. Each learner "
                            "now follows its own history; F and G are still oracle diagnostics.", fig)
    fig, axes = _figure(len(panel))
    for ax, (regime, stats) in zip(axes, panel.items()):
        ax.axvline(0, lw=1, ls="--", color="#7a7a7a")
        for y, pair in enumerate(PAIRS):
            _effect(ax, y, stats["kl"]["paired"][pair], COLORS["D"] if y < 4 else COLORS["F"])
        labels = [name + (" *" if j == 0 and regime == "line" else "") for j, name in enumerate(PAIRS)]
        ax.set(yticks=list(range(len(labels))), yticklabels=labels, ylim=(4.5, -.5),
               title=REGIMES[regime], xlabel="Difference in budget-averaged KL")
        ax.ticklabel_format(axis="x", style="sci", scilimits=(-2, 2))
    effects = _plot_cell("paired-effects", "### Paired Effects\n\nNegative D-minus-control favors D. "
                         "For F-G, positive favors G, but the learners no longer share anchors. "
                         "D and E can now have different spectra because their histories diverge. "
                         "Intervals resample whole paired trajectories. * D-B on the line is primary; "
                         "all other intervals are nominal. " + diagnostics, fig)
    return trajectory, effects


def _num(value, spec=".3g"):
    return "not available" if value is None else format(value, spec)


def _interval(bounds, spec=".3g"):
    if bounds is None:
        return "not available"
    return "[" + ", ".join("unbounded" if v is None else format(v, spec) for v in bounds) + "]"


def _budget_plot(panel):
    matched = {key: stats for key, stats in panel.items() if stats["arms"]}
    if not matched:
        return _cell("budget", "### Sample Equivalence\n\nNo common fresh replicas across the "
                     "saved budget blocks yet. Fixed-budget effects remain available.")
    fig, axes = _figure(len(matched), height=2.65)
    rows = ["| Teacher / rule | First tested batch at target | Matched batch [bracket] | Online savings (95% envelope) | Including init. | Learning time vs A | Unresolved draws |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    offscale = []
    for ax, (regime, stats) in zip(axes, matched.items()):
        x = stats["online_labels"]
        cap = 5*stats["target"]
        for j, arm in enumerate(ARMS[:4]):
            values = np.asarray(stats["means"])[:, j]
            high = values > cap
            ax.plot(x, np.where(high, np.nan, values), label=arm, marker="o", ms=3, color=COLORS[arm])
            if high.any():
                ax.scatter(np.asarray(x)[high], np.full(high.sum(), cap), marker="^", s=22,
                           color=COLORS[arm], zorder=4)
                for m, v in zip(np.asarray(stats["budgets"])[high], values[high]):
                    held = stats["safety_hold_fraction"].get(str(m), [0]*4)[j]
                    note = f", {held:.1%} holds" if held else ""
                    offscale.append(f"{REGIMES[regime]} {arm} at $m={m}$: {v:.3g} KL{note}")
            result = stats["arms"][arm]
            eq = result["m_eq"]
            bracket = (" [" + ", ".join(map(str, result["bracket"])) + "]") if result["bracket"] else ""
            match = (_num(eq, ".3g") if eq is not None else result["status"].replace("_", " ")) + bracket
            savings = _num(result["online_savings"], ".1%")
            if "online_savings_ci95" in result:
                savings += " " + _interval(result["online_savings_ci95"], ".1%")
            rows.append(f"| {REGIMES[regime]} / {arm} | {_num(result['first_tested_m'], 'd')} | "
                        f"{match} | {savings} | {_num(result['total_savings'], '.1%')} | "
                         f"{_num(result['matched_learning_time_ratio'], '.2f')}"
                         f"{' (profile)' if result['timing_source'] == 'isolated profile' else ''} | "
                        f"{_num(result.get('unresolved_fraction'), '.1%')} |")
        ax.axhline(stats["target"], lw=1.1, ls="--", color="#17212d", label="A at batch 32")
        ax.set(title=f"{REGIMES[regime]} ({stats['n']} common pairs)", xlabel="New labels (shared clock)")
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
    axes[0].set_ylabel("Budget-averaged KL")
    axes[-1].legend(loc="best", ncols=2, fontsize=8, framealpha=.9)
    body = ("### Sample Equivalence\n\nHow many new labels buy the same predictive quality as A at "
            "32 labels per update? We reuse A's fresh reference on the IDs shared across the tested "
            "budgets, so A's point at 32 is on the target by definition. "
            "Positive savings mean fewer labels; counting the 512 initial labels reduces "
            "the magnitude. Learning time is a ratio at matched quality (1 means equal time). "
            "Profile ratios use isolated per-replica timings at both budgets. "
            "The paired bootstrap recomputes the target and crossing together. Unresolved draws "
            "remain in the 95% envelope, which can be uninformative. We do not extrapolate.")
    if offscale:
        body += ("\n\n**Triangles mark means above the plotting range.** "
                 + "; ".join(offscale) + ". All outcomes stay in the inference.")
    coverage = "; ".join(f"{REGIMES[r]}: {s['n']} shared, " + ", ".join(f"m={m}: {n} available"
                         for m, n in s["available_replicas"].items()) for r, s in panel.items())
    return _plot_cell("sample-equivalence", body + "\n\n" + "\n".join(rows) + "\n\n" + coverage + ".", fig)


def _cell(key, source, attachments=None):
    cell = nbformat.v4.new_markdown_cell(source, id=PREFIX + key)
    if attachments:
        cell["attachments"] = attachments
    cell.metadata["gain_signature"] = digest([source, attachments or {}])
    return cell


def _link(path, parent):
    return quote(os.path.relpath(path, parent))


def _progress(progress, links, run_name):
    elapsed = float(progress.get("elapsed_seconds", 0))
    stage = progress.get("stage", "Waiting for artifacts")
    state = progress.get("state")
    detail = f"\n\n{progress['detail']}" if progress.get("detail") else ""
    completed, planned = progress.get("completed"), progress.get("planned")
    counts = ""
    if isinstance(completed, int) and isinstance(planned, int):
        counts = f" **{completed}/{planned} units** recorded."
    elif isinstance(planned, dict) and isinstance(completed, dict):
        entries = [f"{k}: {completed.get(k, 0)}/{v}" for k, v in planned.items()
                   if isinstance(v, int) and isinstance(completed.get(k, 0), int)]
        if entries:
            counts = " " + "; ".join(entries) + "."
    warning = progress.get("warning")
    warnings = ("\n\n**Warning:** " + "; ".join(map(str, warning if isinstance(warning, list) else [warning]))
                if warning else "")
    return _cell("progress", "## 6. Directional Adaptation\n\n"
                 "Can a learner adapt along the axis where its teacher changes without chasing "
                 "noise elsewhere? This is supervised tracking of a moving policy, not a reward-learning trial.\n\n"
                 f"**{stage}{' (' + state + ')' if state else ''}** | `{run_name}` | "
                 f"**{elapsed / 3600:.2f} / 10 active hours**.{counts}{detail}{warnings}\n\n"
                 "The original film-release note about the unrun matrix-gain pilot predates this study.\n\n"
                 "| ID | Adaptation rule |\n|---|---|\n"
                 "| A | Development-tuned fixed scalar |\n| B | Adaptive scalar from past proposals |\n"
                 "| C | Velocity Kalman scalar |\n| D | Directional gain, same estimator as B |\n"
                 "| E | Directional gain, randomized axis |\n| F | Scalar oracle |\n| G | Matrix oracle |\n\n"
                 + " | ".join(links))


def _answer(stat, positive, negative, uncertain):
    if stat is None:
        return "Not yet measured."
    point = f"Mean {stat['mean']:+.3g}; paired 95% interval {_interval(stat['ci95'], '+.3g')}."
    interval = stat["ci95"]
    if interval is None:
        return "Only one pair is available. " + point
    verdict = positive if interval[0] > 0 else negative if interval[1] < 0 else uncertain
    return verdict + " " + point


def _conclusion(summary):
    pilot = summary["pilot"].get("post_warmup") or summary["pilot"].get("whole_path", {})
    line = pilot.get("line", {}).get("exact", {})
    learn = summary["fresh"].get("line", {}).get("kl", {}).get("paired", {})
    have_sample_result = any(stats["arms"] for stats in summary["equivalence"].values())
    sample = []
    for regime, stats in summary["equivalence"].items():
        result = stats["arms"].get("D")
        if result is None:
            continue
        bounds = result.get("online_savings_ci95")
        if result["online_savings"] is None:
            detail = "no resolved matched budget (" + result["status"].replace("_", " ") + ")"
        else:
            detail = f"{result['online_savings']:+.1%} estimated online savings"
        if bounds is not None:
            detail += f", 95% envelope {_interval(bounds, '+.1%')}, {result['unresolved_fraction']:.1%} unresolved draws"
        sample.append(f"{REGIMES[regime]}: {detail}.")
    scalar_results = []
    for regime, arm, label in (("line", "B", "Adaptive scalar on the reversing line"),
                               ("spiral", "C", "Velocity Kalman on the spiral")):
        result = summary["equivalence"].get(regime, {}).get("arms", {}).get(arm, {})
        interval = result.get("online_savings_ci95")
        if result.get("online_savings") is not None and interval and interval[0] is not None and interval[0] > 0:
            scalar_results.append(f"{label}: {result['online_savings']:.1%} "
                                  f"{_interval(interval, '.1%')} estimated new labels saved.")
    progress = summary["progress"]
    timings = progress.get("timings", {})
    cost = f"**Cost:** {float(progress.get('elapsed_seconds', 0)) / 3600:.2f} active hours recorded."
    if isinstance(timings, dict):
        parts = [f"{k.replace('_', ' ')}: {v / 60:.1f} min" for k, v in timings.items()
                 if isinstance(v, (int, float))][:8]
        if parts:
            cost += " Recorded components: " + "; ".join(parts) + "."
    if not any(stats["timing_at_32"] for stats in summary["fresh"].values()):
        cost += " Per-rule learning time was not available in the current artifacts."
    for panel, label in (("fresh", "Fresh"), ("budget", "Budget")):
        logged = summary["block_seconds"][panel]
        if "seconds" in logged:
            cost += f" {label} numerical blocks: {logged['seconds'] / 60:.1f} min."
        if "game_seconds" in logged:
            cost += f" {label} game checks: {logged['game_seconds'] / 60:.1f} min."
    closed = str(progress.get("state", progress.get("stage", ""))).lower() in {"complete", "completed"}
    label = "Phase 6 Conclusions" if closed else "Phase 6 Readout So Far"
    return _cell("conclusion", f"### {label}\n\n"
                 "1. **Could a perfect direction help?** On the reversing line, " +
                 _answer(line.get("F-G"), "the matrix oracle lowered common-anchor risk.",
                         "the estimated risk gap favored the scalar oracle; check the validation diagnostics.",
                         "the interval does not establish oracle headroom.").replace("Not yet measured.", "not yet measured.") +
                 "\n2. **Could we recover the advantage from history?** On the line's reference histories, " +
                 _answer(line.get("B-D"), "D lowered risk versus B.", "D raised risk versus B.",
                         "D's advantage over B was not established.").replace("Not yet measured.", "not yet measured.") +
                 "\n3. **Did acting on it save data?** " + (" ".join(sample) if have_sample_result else
                 "Not yet measured at matched quality.") + " At 32 labels per update on the reversing line: " +
                 _answer(learn.get("D-B"), "D had higher KL than B.", "D had lower KL than B.",
                         "the primary D-B interval included zero.") +
                 ("\n\n**What worked instead.** " + " ".join(scalar_results) +
                  " Both compare against the fixed scalar at 32 labels per update. These are "
                  "regime-specific interpolations between tested budgets, not a single "
                  "online rule for choosing a different method in each regime." if scalar_results else "") +
                 "\n\n" + cost)


def _timing_cell(fresh, timing):
    rows = ["| Teacher | A | B | C | D |", "|---|---:|---:|---:|---:|"]
    for regime, stats in fresh.items():
        results = stats["timing_at_32"]
        if not results:
            continue
        values = []
        for arm in ARMS[:4]:
            if arm not in results:
                values.append("n/a")
                continue
            item = results[arm]
            ratio = item["ratio_to_A"]
            values.append(f"{item['seconds_per_replica']:.3g} s" + (f" ({ratio:.2f}x)" if ratio is not None else ""))
        source = " (profile)" if any(row["source"] == "isolated profile" for row in results.values()) else ""
        rows.append(f"| {REGIMES[regime]}{source} | {' | '.join(values)} |")
    if len(rows) == 2:
        return None
    model = (timing or {}).get("model")
    extra = f" Profile definition: {model}." if model else ""
    return _cell("compute", "### Learning Cost At Batch 32\n\nSeconds per trajectory, with each arm's "
                 "ratio to A in parentheses." + extra + "\n\n" + "\n".join(rows))


def _source_snapshot(path):
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


def _edited(cell, signature):
    return cell.metadata.get(signature) != digest([cell.source, cell.get("attachments", {})])


def _append_notebook(notebook, rows):
    snapshot = _source_snapshot(notebook)
    book = nbformat.reads(snapshot.decode("utf-8"), as_version=4) if snapshot else nbformat.v4.new_notebook()
    existing = [cell for cell in book.cells if cell.get("id", "").startswith(PREFIX)]
    manual = any(_edited(cell, "gain_signature") for cell in existing)
    originals = [cell for cell in book.cells if not cell.get("id", "").startswith(PREFIX)]
    for cell in originals:
        old = "The optional matrix-gain pilot was not run."
        if cell.get("id") == "p25-conclusion" and old in cell.source and not _edited(cell, "plan25_signature"):
            cell.source = cell.source.replace(old, "At the original film release (`production-v1`), "
                                              "the optional matrix-gain pilot had not yet run.")
            cell.metadata["plan25_signature"] = digest([cell.source, cell.get("attachments", {})])
    book.cells = originals + rows
    nbformat.validate(book)
    dest = notebook
    if manual or _source_snapshot(notebook) != snapshot:
        # Do not overwrite an owner-edited report, including a previous live copy.
        index = 0
        while True:
            suffix = "_phase6_live" + (f"_{index}" if index else "")
            dest = notebook.with_stem(notebook.stem + suffix)
            alternate = _source_snapshot(dest)
            if alternate is None:
                break
            prior = nbformat.reads(alternate.decode("utf-8"), as_version=4)
            expected = prior.metadata.pop("gain_live_base", None)
            managed = [cell for cell in prior.cells if cell.get("id", "").startswith(PREFIX)]
            rest = [cell for cell in prior.cells if not cell.get("id", "").startswith(PREFIX)]
            if (expected == digest([rest, prior.metadata]) and managed
                    and not any(_edited(cell, "gain_signature") for cell in managed)
                    and _source_snapshot(dest) == alternate):
                break
            index += 1
        book.metadata["gain_live_base"] = digest([originals, book.metadata])
    payload = nbformat.writes(book).encode("utf-8")
    if _source_snapshot(dest) != payload:
        _atomic_write_bytes(dest, payload)
    return dest


def publish(run_dir, notebook):
    """Analyze current Phase 6 artifacts, atomically publish, and return the notebook path.

    The report can be rebuilt before any scientific artifacts exist. Run the
    first final publication before sealing the run's ``COMPLETED`` marker;
    on sealed runs this publisher never changes the persisted machine summary.
    """
    run_dir, notebook = Path(run_dir), Path(notebook)
    progress = _json(run_dir / "progress.json", {})
    schedules = _json(run_dir / "schedules.json")
    validation = _json(run_dir / "validation.json")
    selection = _json(run_dir / "selection.json")
    exhibit = _json(run_dir / "exhibit.json")
    timing = _json(run_dir / "timing.json")
    pilot = _pilot(run_dir / "pilot.npz")
    fresh, fresh_timing = _panel(run_dir / "fresh", fresh=True)
    budgets, budget_timing = _panel(run_dir / "budget", fresh=False)
    summary = {"schema_version": 1, "arm_order": ARMS, "bootstrap_draws": DRAWS,
               "expected_budget_grid": GRID, "progress": progress, "validation": validation,
               "schedules": schedules, "block_seconds": {"fresh": fresh_timing, "budget": budget_timing},
               "selection": selection, "exhibit": exhibit, "timing": timing, "pilot": pilot,
               "fresh": _fresh(fresh, timing), "equivalence": _equivalence(fresh, budgets, timing)}
    machine = run_dir / SUMMARY
    encoded = (json.dumps(summary, allow_nan=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    prior = _source_snapshot(machine)
    if prior != encoded and not (run_dir / "COMPLETED").exists():
        _atomic_write_json(machine, summary)
        prior = encoded
    diagnostics = ""
    if prior == encoded:
        diagnostics = f"[Machine summary]({_link(machine, notebook.parent)})"
    links = [diagnostics] if diagnostics else []
    for name, title, value in (("progress", "Progress ledger", progress),
                               ("validation", "Numerical validation", validation),
                               ("selection", "Locked development settings", selection),
                               ("timing", "Compute profile", timing)):
        if value is not None and (run_dir / (name + ".json")).is_file():
            links.append(f"[{title}]({_link(run_dir / (name + '.json'), notebook.parent)})")
    if pilot:
        links.append(f"[Pilot arrays]({_link(run_dir / 'pilot.npz', notebook.parent)})")
    rows = [_progress(progress, links, run_dir.name), _motion(validation, schedules)]
    locked = (selection or {}).keys() & {"fixed_pi", "ema_half_life", "kalman_eta"}
    if locked:
        names = {"fixed_pi": "fixed scalar", "ema_half_life": "EMA half-life (ticks)", "kalman_eta": "Kalman process scale"}
        rows.append(_cell("selection", "**Locked on development data:** " + "; ".join(
            f"{names[k]} = `{selection[k]:g}`" for k in names if k in locked) + "."))
    if pilot:
        plot = _pilot_plot(pilot)
        if plot:
            rows.append(plot)
    if summary["fresh"]:
        detail = ("Fisher error, independent-bank KL, gain spectra and any saved game endpoints: "
                  + diagnostics + ".") if diagnostics else ""
        rows.extend(_fresh_plots(summary["fresh"], detail))
    if budgets:
        rows.append(_budget_plot(summary["equivalence"]))
    cost = _timing_cell(summary["fresh"], timing)
    if cost is not None:
        rows.append(cost)
    if exhibit:
        url = exhibit.get("url", "")
        asset = exhibit.get("path")
        if asset is None and isinstance(exhibit.get("bundle"), str):
            asset = Path("6g-viewer") / exhibit["bundle"]
        if isinstance(url, str) and urlsplit(url).scheme.lower() in {"http", "https"}:
            href = quote(url, safe=":/?&=#%")
        elif isinstance(asset, (str, Path)) and (run_dir / asset).is_file():
            href = _link(run_dir / asset, notebook.parent)
        else:
            href = None
        detail = (f"[Open or download the exhibit]({href})." if href else
                  f"[Exhibit status and checks]({_link(run_dir / 'exhibit.json', notebook.parent)}).")
        rows.append(_cell("exhibit", "### The Adaptation Ellipse\n\nThe ellipse shows the gain's local "
                          "response to the same Fisher-unit perturbations. It is not a confidence region. " + detail))
    if pilot or summary["fresh"]:
        rows.append(_conclusion(summary))
    return _append_notebook(notebook, rows)
