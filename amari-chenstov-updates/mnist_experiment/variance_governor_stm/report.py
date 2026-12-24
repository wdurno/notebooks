"""Artifact-only Plan 20 Fix1 sidecar, independent of campaign execution.

``publish(snapshot, notebook, store=None)`` consumes committed scalar records
and optional precomputed comparisons. It never trains, repairs artifacts, or
bootstraps inference. Missing comparisons remain unavailable. Records may use
the original runner's metadata/summary wrappers and ``n`` or ``novel_count``.
Only this module's Fix1 cells are replaced; historical cells are preserved.
"""

from __future__ import annotations

import base64
from collections import defaultdict
from collections.abc import Mapping
from contextlib import nullcontext
from datetime import datetime, timezone
import html
import io
import math
from numbers import Real
import os
from pathlib import Path
import tempfile
from urllib.parse import quote

import nbformat
import numpy as np

from mnist_experiment.variance_governor.analysis import crossing
from . import PROTOCOL

TAG = "plan20_fix1_stm_spectral"
PREFIX = "plan20-fix1-stm-spectral-"
LABELS = {"R": "Replay/EWC reference", "F": "STM FD incumbent",
          "F-ridge": "STM FD + ridge alternative", "G": "STM FD + STM governor",
          "G-ridge": "STM FD + governor + ridge alternative"}
COLORS = {"R": "#525252", "F": "#16749c", "F-ridge": "#23836b",
          "G": "#a52f65", "G-ridge": "#b57214"}
STYLES = {"R": ":", "F": "--", "F-ridge": "-.", "G": "-", "G-ridge": "--"}
GOVERNOR_PAIRS = (("F", "G"), ("F-ridge", "G-ridge"))
REFERENCE_PAIRS = tuple(("R", p) for p in ("F", "F-ridge", "G", "G-ridge"))
RIDGE_PAIRS = (("F", "F-ridge"), ("G", "G-ridge"), ("F-ridge", "G"))


def _mapping(value, name):
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return value


def _rows(value, name):
    if value is None:
        return []
    if not isinstance(value, (list, tuple)) or any(not isinstance(r, Mapping) for r in value):
        raise ValueError(f"{name} must be a list of mappings")
    return value


def _finite(value):
    return isinstance(value, Real) and not isinstance(value, (bool, np.bool_)) and math.isfinite(value)


def _number(value):
    return f"{value:.4g}" if _finite(value) else "unavailable"


def _text(value):
    if value is None:
        return "unavailable"
    if isinstance(value, (Mapping, list, tuple)):
        return "see linked artifacts"
    return html.escape(str(value), quote=False).replace("-&gt;", "->").replace("|", "/").replace("\n", " ")


def _table(headers, rows):
    return "\n".join("| " + " | ".join(_text(v) for v in row) + " |"
                     for row in (headers, ["---"] * len(headers), *rows))


def _details(title, source):
    return f"<details>\n<summary>{_text(title)}</summary>\n\n{source}\n\n</details>"


def owned(cell):
    """Never claim the original Plan 20 reporter's tags or IDs."""
    return cell.get("metadata", {}).get(TAG) is True or cell.get("id", "").startswith(PREFIX)


def _cell(name, source):
    return nbformat.v4.new_markdown_cell(source, id=PREFIX + name,
                                       metadata={TAG: True, "tags": ["Fix1"]})


def _figure_cell(name, title, draw):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10, 3.5), layout="constrained")
    FigureCanvasAgg(figure)
    try:
        draw(figure)
        stream = io.BytesIO()
        figure.savefig(stream, format="png", dpi=120)
        cell = _cell(name, f"{title}\n\n![{title}](attachment:{name}.png)")
        cell["attachments"] = {name + ".png": {
            "image/png": base64.b64encode(stream.getvalue()).decode("ascii")}}
        return cell
    finally:
        figure.clear()


def _finish(axis, title, xlabel, ylabel):
    axis.set(title=title, xlabel=xlabel, ylabel=ylabel)
    axis.grid(alpha=.2)
    if axis.lines or axis.collections or axis.patches:
        handles, labels = axis.get_legend_handles_labels()
        if handles:
            distinct = dict(zip(labels, handles))
            axis.legend(distinct.values(), distinct.keys(), fontsize=6)
    else:
        axis.text(.5, .5, "Not recorded", transform=axis.transAxes, ha="center")


def _records(raw):
    result = []
    for r in _rows(raw, "records"):
        row = {**_mapping(r.get("metadata"), "record metadata"),
               **_mapping(r.get("summary"), "record summary"), **r}
        row["metrics"] = _rows(row.get("metrics"), "metrics")
        row["fits"] = _rows(row.get("fits"), "fits")
        result.append(row)
    return result


def _clock(metric):
    return metric.get("novel_count", metric.get("n"))


def _points(row, field):
    return {_clock(m): m[field] for m in row["metrics"]
            if _finite(_clock(m)) and _finite(m.get(field)) and m[field] >= 0}


def _complete(row):
    if row.get("status", "completed") not in ("completed", "complete") or row.get("valid") is False:
        return False
    risk, old = _points(row, "novel_mse"), _points(row, "base_mse")
    if len(risk) < 2 or set(risk) != set(old) or min(risk) != 0:
        return False
    target = row.get("N", row.get("target", max(risk)))
    return _finite(target) and max(risk) == target


def _fresh(records):
    return [r for r in records if r.get("partition") in ("confirmation", "fresh")]


def _mean_curve(rows, field):
    points = [_points(r, field) for r in rows]
    points = [p for p in points if p]
    x = sorted(set.intersection(*(set(p) for p in points))) if points else []
    return x, [float(np.mean([p[n] for p in points])) for n in x]


def _paired(records, parent, treatment):
    groups = {}
    for policy in (parent, treatment):
        by_replica = defaultdict(list)
        for r in _fresh(records):
            if r.get("policy") == policy and r.get("replica") is not None and _complete(r):
                by_replica[r["replica"]].append(r)
        groups[policy] = {key: rows[0] for key, rows in by_replica.items() if len(rows) == 1}
    pairs = []
    for replica in sorted(groups[parent].keys() & groups[treatment].keys(), key=str):
        a, b = groups[parent][replica], groups[treatment][replica]
        if set(_points(a, "novel_mse")) != set(_points(b, "novel_mse")):
            continue
        if a.get("plan_hash") is not None and b.get("plan_hash") is not None and a["plan_hash"] != b["plan_hash"]:
            continue
        pairs.append((a, b))
    return pairs


def _comparison(analysis, parent, treatment):
    comparisons = _mapping(analysis.get("comparisons", analysis.get("contrasts")), "comparisons")
    for key in (f"{parent}->{treatment}", f"{treatment}/{parent}", f"{treatment}_vs_{parent}"):
        if key in comparisons:
            return _mapping(comparisons[key], "comparison")
    return next((v for v in comparisons.values() if isinstance(v, Mapping)
                 and v.get("parent") == parent and v.get("treatment") == treatment), {})


def _curves(comparison):
    curves = _mapping(comparison.get("paired_curves"), "paired_curves")
    x = curves.get("n", curves.get("novel_count", []))
    return curves, x if isinstance(x, (list, tuple)) else []


def _plot_curve(axis, x, y, label, color, style):
    if not isinstance(y, (list, tuple)) or len(y) != len(x):
        return
    points = [(n, v if _finite(v) and v >= 0 else np.nan) for n, v in zip(x, y) if _finite(n)]
    if points and any(_finite(v) for _, v in points):
        axis.plot(*zip(*points), label=label, color=color, linestyle=style)


def _effect(value, count=None, bootstrap=False):
    if _finite(value):
        return _number(value)
    value = _mapping(value, "effect")
    text = _number(value.get("mean"))
    ci = value.get("bootstrap_ci" if bootstrap else "ci")
    n = count if count is not None else value.get("n_pairs")
    if _finite(n) and n >= 3 and isinstance(ci, (list, tuple)) and len(ci) == 2 and all(map(_finite, ci)):
        text += " [" + ", ".join(map(_number, ci)) + "]"
    return text


def _progress(progress, generated):
    replicas = progress.get("replicas")
    fallback = replicas if isinstance(replicas, Mapping) else {}
    blocks = (_number(progress.get("complete_fresh_blocks", fallback.get("complete", fallback.get("completed"))))
              + "/" + _number(progress.get("planned_fresh_blocks", fallback.get("planned"))))
    warnings = progress.get("warnings") or []
    if isinstance(warnings, str):
        warnings = [warnings]
    elif not isinstance(warnings, (list, tuple)):
        raise ValueError("progress warnings must be a list or text")
    current = progress.get("current") or "Not active"
    completed = progress.get("status") == "completed"
    forecast = ("No computational work remains." if completed else
                f"Remaining fresh-path forecast: {_number(progress.get('forecast_hours'))} h; "
                "pending development and initialization overhead may add time.")
    reason = progress.get("reason") or ("Normal completion" if completed else "None")
    if isinstance(current, str):
        parts = current.split("/")
        if len(parts) == 4 and parts[0] in ("development", "confirmation"):
            policy = parts[2].split("-cs", 1)[0]
            if policy in LABELS:
                current = f"{LABELS[policy]} ({policy}) / {parts[0]} / replica {parts[1]} / target {parts[3]}"
    return _cell("progress", "# Plan 20 Fix1: STM Spectral Governance\n\n"
        f"**{_text(progress.get('status', 'pending'))}** | {_text(progress.get('stage', 'Not started'))} | "
        f"Current: {_text(current)}\n\n"
        f"Fresh paths: **{_number(progress.get('complete_paths'))}/{_number(progress.get('planned_paths'))}**. "
        f"Complete/planned paired blocks: **{blocks}**. "
        f"All completed paths (including development): {_number(progress.get('completed_paths'))}. "
        f"{_text(progress.get('development_detail', ''))} "
        f"Charged: {_number(progress.get('charged_hours'))} h; remaining: {_number(progress.get('remaining_hours'))} h. "
        f"{forecast}\n\n"
        f"Reason: {_text(reason)}. Last artifact: {_text(progress.get('heartbeat'))}. "
        f"Generated: {generated}.\n\n"
        + ("Warnings: " + "; ".join(_text(w) for w in warnings) if warnings else "No warnings recorded.")
        + "\n\nArtifact-only view: no training, downloads, execution of cells, or run repair. "
        "The original study below is unchanged. Missing observations are not zeros; incomplete live evidence is partial.")


def _development_plot(records, selection=None):
    selection = selection or {}
    rows = [r for r in records if r.get("partition") == "development" and r.get("policy") in LABELS]
    if not rows:
        return None

    def horizon(row):
        return max(_points(row, "novel_mse"), default=0)

    def candidate(row):
        return row["policy"], row.get("c_s"), row.get("ceiling"), horizon(row)

    complete = {}
    for row in rows:
        n = horizon(row)
        if _complete(row) and n == int(n) and set(_points(row, "novel_mse")) == set(range(int(n) + 1)):
            complete.setdefault((*candidate(row), row.get("replica")), row)
    paths = list(complete.values())

    def risk(row, n):
        values = _points(row, "novel_mse")
        return float(np.mean([values[i] for i in range(1, int(n) + 1)]))

    paired = []
    for row in paths:
        policy, c_s, bound, n = candidate(row)
        if policy not in ("G", "G-ridge") or not _finite(bound) or bound <= 0 or row.get("replica") is None:
            continue
        parent_policy = "F" if policy == "G" else "F-ridge"
        parents = [p for p in paths if p["policy"] == parent_policy and p.get("c_s") == c_s
                   and p.get("replica") == row["replica"] and horizon(p) >= n
                   and (not p.get("plan_hash") or not row.get("plan_hash") or p["plan_hash"] == row["plan_hash"])]
        if not parents:
            continue
        # Truncate the matching ridge parent before computing either risk or retention.
        parent = min(parents, key=horizon)
        old, baseline = _points(row, "base_mse"), _points(parent, "base_mse")
        gap = np.array([math.sqrt(old[i]) - math.sqrt(baseline[i]) for i in range(1, int(n) + 1)])
        deterioration = np.array([math.sqrt(old[i]) - math.sqrt(old[0]) for i in range(1, int(n) + 1)])
        matched = (abs(gap.mean()) <= .10 and abs(gap[-1]) <= .10
                   and max(abs(deterioration.mean()), abs(deterioration[-1])) < .50)
        paired.append((row, risk(parent, n) - risk(row, n), bool(matched)))

    # Prefixes remain in the gain panel, but cannot double-count occupancy or cost.
    latest = {}
    for row in paths:
        key = (*candidate(row)[:3], row.get("replica"))
        if key not in latest or horizon(row) > horizon(latest[key]):
            latest[key] = row
    groups = defaultdict(list)
    for row in latest.values():
        groups[candidate(row)].append(row)
    order = {p: i for i, p in enumerate(LABELS)}
    keys = sorted(groups, key=lambda k: (order[k[0]], k[1] if _finite(k[1]) else -1,
                                        k[2] if _finite(k[2]) else -1, k[3]))

    def label(key, count):
        policy, c_s, bound, n = key
        cap = f", v={bound:.2g}" if _finite(bound) and policy.startswith("G") else ""
        return f"{policy} cS={_number(c_s)}{cap}\nn={_number(n)}, r={count}"

    def retained(key):
        policy, c_s, bound, _ = key
        return (policy.startswith("G") and _finite(selection.get("ceiling")) and bound == selection["ceiling"]
                and c_s in (1., selection.get("alternative")))

    def draw(figure):
        figure.set_size_inches(12, 8.5)
        axes = figure.subplots(2, 2, gridspec_kw={"height_ratios": [1, 1.4]}).ravel()
        survey = defaultdict(dict)
        for row in paths:
            if row["policy"] in ("F", "F-ridge") and horizon(row) == 100 and row.get("c_s") in (.1, 1., 10.):
                survey[row["c_s"]].setdefault(row.get("replica"), risk(row, 100))
        x = sorted(survey)
        for index, c_s in enumerate(x):
            axes[0].scatter([c_s] * len(survey[c_s]), list(survey[c_s].values()), s=22, alpha=.65,
                            color=COLORS["F"], label="Replica" if index == 0 else None)
        means = [float(np.mean(list(survey[c_s].values()))) for c_s in x]
        if x:
            axes[0].plot(x, means, "D-", color="#333333", markersize=5, label="Mean")
        alternative = selection.get("alternative")
        if alternative in survey:
            axes[0].scatter([alternative], [means[x.index(alternative)]], marker="*", s=110,
                            color=COLORS["G-ridge"], edgecolors="#333333", zorder=4, label="Retained alternative")
        axes[0].set(xscale="log", xlim=(.07, 15), xticks=[.1, 1., 10.], xticklabels=["0.1", "1", "10"])
        _finish(axes[0], "Ridge survey: 100 novel grids only", "STM ridge cS", "Novel budget risk (px squared)")

        gains = defaultdict(list)
        for row, gain, matched in paired:
            gains[candidate(row)].append((gain, matched))
        curves = defaultdict(list)
        for key, values in gains.items():
            policy, c_s, bound, n = key
            curves[policy, c_s, n].append((bound, float(np.mean([g for g, _ in values])), all(m for _, m in values)))
        for (policy, c_s, n), values in sorted(curves.items(), key=lambda item: str(item[0])):
            values.sort()
            marker = "o" if n == 30 else "s" if n == 100 else "D"
            phase = "screen" if n == 30 else "full" if n == 100 else "path"
            line, = axes[1].plot([v[0] for v in values], [v[1] for v in values], color=COLORS[policy],
                                 linestyle=STYLES[policy], marker=marker, markerfacecolor="none", markersize=6,
                                 label=f"{policy}: {n:g}-grid {phase}")
            line.set_gid(f"{policy}:cS={_number(c_s)}:n={n:g}")
            for bound, gain, matched in values:
                axes[1].scatter([bound], [gain], marker=marker, s=36, edgecolors=COLORS[policy],
                                facecolors=COLORS[policy] if matched else "none", zorder=3)
        axes[1].axhline(0, color="#777777", linewidth=.8)
        if _finite(selection.get("ceiling")) and selection["ceiling"] > 0:
            axes[1].axvline(selection["ceiling"], color="#525252", linestyle=":", label="Retained bound")
        if not curves:
            axes[1].text(.5, .5, "Matched-parent gains pending", ha="center", transform=axes[1].transAxes)
        axes[1].set_xscale("log")
        _finish(axes[1], "Governor gain at the same novel budget", "Absolute variance bound", "Parent minus policy risk (positive better)")
        if axes[1].get_legend() is not None:
            axes[1].legend(fontsize=7, ncol=2)

        occupancy = []
        costs = []
        for key in keys:
            fractions, rates = [], []
            for row in groups[key]:
                dimensions = [f["governor_stm_selected"] for f in row["fits"]
                              if _finite(f.get("governor_stm_selected")) and 0 <= f["governor_stm_selected"] <= 108]
                if dimensions:
                    k = np.asarray(dimensions)
                    fractions.append([np.mean(k == 108), np.mean((k > 0) & (k < 108)), np.mean(k == 0)])
                end, start = row["metrics"][-1], row["metrics"][0]
                seconds = row.get("learning_seconds", end.get("learning_seconds"))
                arrivals = end.get("observations")
                if _finite(seconds) and seconds >= 0 and _finite(arrivals) and arrivals > 0 and start.get("observations") == 0:
                    rates.append(seconds / arrivals)
            if key[0].startswith("G") and fractions:
                occupancy.append((key, np.mean(fractions, axis=0), len(fractions)))
            if rates:
                costs.append((key, float(np.mean(rates)), len(rates)))
        for index, (key, fractions, _) in enumerate(occupancy):
            left = 0.
            for value, color, name in zip(fractions, ("#bdbdbd", "#16749c", "#a52f65"), ("Open", "Partial", "Frozen")):
                axes[2].barh(index, value, left=left, color=color, edgecolor="#333333" if retained(key) else "none",
                             linewidth=1.2, label=name if index == 0 else None)
                left += value
        axes[2].set(yticks=range(len(occupancy)), yticklabels=[label(k, n) for k, _, n in occupancy], xlim=(0, 1))
        axes[2].invert_yaxis()
        _finish(axes[2], "Governed STM occupancy", "Fraction of recorded fits (path-weighted)", "")
        if occupancy:
            axes[2].legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(.5, -.10), frameon=False)
        for index, (key, rate, _) in enumerate(costs):
            axes[3].barh(index, rate, color=COLORS[key[0]], edgecolor="#333333" if retained(key) else "none", linewidth=1.2)
        axes[3].set(yticks=range(len(costs)), yticklabels=[label(k, n) for k, _, n in costs])
        axes[3].invert_yaxis()
        _finish(axes[3], "Inclusive online cost (descriptive)", "Mean seconds / total incoming grid", "")
        for axis in axes[2:]:
            axis.tick_params(axis="y", labelsize=7)

    cell = _figure_cell("development-figure", "Fix1 development: ridge survey, matched gains, occupancy and cost", draw)
    counts = defaultdict(lambda: [0, 0])
    for row, _, matched in paired:
        counts[horizon(row)][0] += int(matched)
        counts[horizon(row)][1] += 1
    checks = "; ".join(f"n={n:g}: {ok}/{total}" for n, (ok, total) in sorted(counts.items())) or "no matched paths"
    cell.source += ("\n\nRidge survey uses only complete 100-grid paths; points are replicas and diamonds are means. "
                    "Governor gains truncate each same-replica, same-ridge parent to the policy's own horizon before averaging; "
                    "30-grid circles and 100-grid squares are separate comparisons, not pooled risks. "
                    "Filled governor markers require every contributing path's signed average/endpoint old RMS gaps within .10 px "
                    "and absolute old deterioration below .50 px; hollow markers do not establish matching. "
                    f"Retention checks (paths passing / paired paths): {checks}. This heuristic is not equivalence.\n\n"
                    "Occupancy omits ungoverned parents. Occupancy and timing replace a prefix only when a completed longer path "
                    "exists for the same policy, cS, bound and replica, then group identical settings and horizons with equal path weight. "
                    "Labels show novel horizon n and contributing replicas r; outlined bars mark the retained bound when recorded. "
                    "Timing averages each path's inclusive online seconds divided by its total incoming grids, not novel grids; "
                    "it is descriptive, not a matched compute effect. Missing scalars are omitted, never zero-filled. "
                    "Development is not fresh confirmation; detailed spectra remain in artifacts.")
    return cell


def _risk_plot(records, analysis):
    if not _fresh(records) and not any(_comparison(analysis, *p).get("paired_curves") for p in GOVERNOR_PAIRS):
        return None

    def draw(figure):
        figure.set_size_inches(10, 6)
        axes = figure.subplots(2, 2, squeeze=False)
        for i, (parent, treatment) in enumerate(GOVERNOR_PAIRS):
            comparison = _comparison(analysis, parent, treatment)
            curves, n = _curves(comparison)
            pairs = _paired(records, parent, treatment)
            count = comparison.get("n_pairs") if curves else len(pairs)
            for j, field in enumerate(("novel_mse", "base_mse")):
                axis = axes[i, j]
                for role, policy in (("parent", parent), ("treatment", treatment)):
                    if curves:
                        y = _mapping(curves.get(role), "paired curve").get(field)
                        x = n
                        label = policy
                    else:
                        group = [pair[0 if role == "parent" else 1] for pair in pairs]
                        if not pairs:
                            group = [r for r in _fresh(records) if r.get("policy") == policy]
                            completed = [r for r in group if _complete(r)]
                            group = completed or group
                        x, y = _mean_curve(group, field)
                        label = f"{policy} (paths={len(group)}" + (", partial)" if any(not _complete(r) for r in group) else ")")
                    _plot_curve(axis, x, y, label, COLORS[policy], STYLES[policy])
                reference = [r for r in _fresh(records) if r.get("policy") == "R" and _complete(r)
                             and (not pairs or r.get("replica") in {a["replica"] for a, _ in pairs})]
                x, y = _mean_curve(reference, field)
                _plot_curve(axis, x, y, f"R (paths={len(reference)})", COLORS["R"], STYLES["R"])
                _finish(axis, f"{parent} / {treatment}: {'novel' if j == 0 else 'old'}; pairs={_number(count)}",
                        "Designated novel grids", "Held-out squared pixels / landmark")
    cell = _figure_cell("risk-figure", "Fix1 fresh unsmoothed held-out curves", draw)
    cell.source += ("\n\nEach governor contrast uses its complete pair intersection when available. "
                    "Without pairs, available paths remain visible and are descriptive only. R is a labeled reference; "
                    "its contributors can differ. Means use common observed checkpoints, not zero-filled tails. "
                    "Checkpoints and landmarks are not independent replicas.")
    return cell


def _fit_mean(rows, field, transform=lambda v: v):
    paths = []
    for r in rows:
        values = [transform(f[field]) for f in r["fits"] if field in f and
                  (isinstance(f[field], bool) or _finite(f[field]))]
        if values:
            paths.append(float(np.mean(values)))
    return float(np.mean(paths)) if paths else None


def _fit_series(rows, field):
    groups = defaultdict(list)
    for r in rows:
        for index, fit in enumerate(r["fits"], 1):
            value = fit.get(field)
            if field in ("guarded_variance", "guarded_all_open"):
                raw = fit.get("governor_variance" if field == "guarded_variance" else "governor_all_open_variance")
                safety = fit.get("governor_safety")
                value = raw * safety if _finite(raw) and _finite(safety) else None
            if _finite(value):
                groups[index].append(value)
    x = sorted(groups)
    return x, [float(np.mean(groups[n])) for n in x]


def _health_plot(records):
    rows = [r for r in _fresh(records) if _complete(r) and r.get("policy") in ("G", "G-ridge")]
    if not any(r["fits"] for r in rows):
        return None

    def draw(figure):
        axes = figure.subplots(1, 3)
        for policy in ("G", "G-ridge"):
            group = [r for r in rows if r.get("policy") == policy]
            for axis, fields in ((axes[0], (("governor_stm_selected", "selected", STYLES[policy]),)),
                    (axes[1], (("guarded_variance", "joint guarded V", STYLES[policy]),
                               ("guarded_all_open", "all-open guarded V", ":"))),
                    (axes[2], (("governor_stm_motion", "STM", "-"), ("governor_ltm_motion", "LTM", "--")))):
                for field, label, style in fields:
                    x, y = _fit_series(group, field)
                    _plot_curve(axis, x, y, f"{policy}: {label}", COLORS[policy], style)
        ceilings = sorted({f["governor_ceiling"] for r in rows for f in r["fits"] if _finite(f.get("governor_ceiling"))})
        for value in ceilings:
            axes[1].axhline(value, color="#525252", linestyle="-.", label=f"Bound v={_number(value)}")
        axes[0].set_ylim(-2, 110)
        for axis, title, ylabel in zip(axes, ("Mean STM dimension", "Guarded variance and ceiling", "Mean block motion"),
                                      ("Mean selected dimension / 108", "Mean conditional predictive variance", "Mean motion (recorded units)")):
            _finish(axis, title, "Recorded fit index (not a shared budget)", ylabel)
    cell = _figure_cell("health-figure", "Fresh Fix1 dimension, variance and motion", draw)
    cell.source += ("\n\nJoint variance includes LTM/STM coupling and is multiplied by the recorded safety factor once. "
                    "Missing safety is not assumed to be one. Motion is distinct from centered variance. "
                    "Traces are descriptive means of available scalar logs, not extra replicas; no temporal smoothing. "
                    "Means align by fit index, not data budget; contributors can change at the tail. "
                    "Mean dimensions need not be tested choices; occupancy rates classify individual decisions. "
                    "A frozen STM still permits LTM learning; an infeasible ceiling is not compliance. "
                    "This is not a bound on accumulated error or true estimator bias.")
    return cell


def _efficiency(analysis, parent, treatment):
    comparison = _comparison(analysis, parent, treatment)
    if "efficiency" in comparison:
        return _mapping(comparison["efficiency"], "efficiency")
    if "point" in comparison:
        return comparison
    values = _mapping(analysis.get("efficiency"), "efficiency")
    return _mapping(values.get(f"{parent}->{treatment}"), "efficiency")


def _inverse(analysis, parent, treatment):
    value = _efficiency(analysis, parent, treatment)
    point = _mapping(value.get("point"), "inverse point")
    boot = _mapping(value.get("bootstrap"), "inverse bootstrap")
    count = value.get("n_pairs", _comparison(analysis, parent, treatment).get("n_pairs"))
    supported = (point.get("status") == "valid" and _finite(count) and count >= 3
                 and boot.get("invalid") == 0 and _finite(boot.get("draws")) and boot["draws"] > 0)
    return value, point, boot, count, supported


def _qualified(value, point, supported):
    return (supported and value.get("qualified_saving") is True and point.get("useful_target") is True
            and value.get("retention_within_working_tolerance") is True and point.get("n_reference") == 100
            and _finite(point.get("f")) and point["f"] > 0)


def _self_crossing(analysis, parent, treatment, point):
    saved = point.get("reference_self_crossing")
    if isinstance(saved, Mapping):
        return saved.get("matching_budget") if saved.get("status") == "valid" else None
    curves, n = _curves(_comparison(analysis, parent, treatment))
    reference = _mapping(curves.get("parent"), "reference curve").get("novel_mse")
    target = point.get("target_mse")
    if not isinstance(reference, (list, tuple)) or len(reference) < 2 or n != list(range(len(reference))) or not _finite(target):
        return None
    if not all(_finite(v) and v >= 0 for v in reference):
        return None
    return crossing(reference, target).get("matching_budget")


def _crossing_budgets(analysis, parent, treatment, point):
    own, match = _self_crossing(analysis, parent, treatment, point), point.get("matching_budget")
    if "incremental_grids_saved" in point:
        delta = point["incremental_grids_saved"]
    else:
        delta = own - match if point.get("status") == "valid" and _finite(own) and _finite(match) else None
        if delta is not None and math.isclose(own, match, rel_tol=1e-12, abs_tol=1e-12):
            delta = 0.
    return own, match, delta


def _efficiency_table(analysis, pairs):
    rows, qualifications = [], []
    for parent, treatment in pairs:
        name = f"{parent} -> {treatment}"
        value, point, boot, count, supported = _inverse(analysis, parent, treatment)
        ci = _mapping(boot.get("ci"), "inverse intervals") if supported else {}
        def display(field):
            result = _number(point.get(field))
            bounds = ci.get(field)
            if isinstance(bounds, (list, tuple)) and len(bounds) == 2 and all(map(_finite, bounds)):
                result += " [" + ", ".join(map(_number, bounds)) + "]"
            return result
        own, match, delta = _crossing_budgets(analysis, parent, treatment, point)
        status = point.get("status", "no_complete_evidence")
        labels = {"valid": "Point match", "no_complete_evidence": "No complete evidence",
                  "target_already_met_at_initialization": "Already met initially; not a win",
                  "target_not_reached_at_observed_endpoint": "Not reached; no extrapolation",
                  "crossing_below_first_post_observation_checkpoint": "Below first checkpoint; unsupported",
                  "invalid_online_time_denominator": "Invalid online timing"}
        support = labels.get(status, _text(status).replace("_", " "))
        if status == "valid":
            support += "; intervals " + ("supported" if supported and ci else "withheld")
        target_ok = point.get("useful_target") is True
        qualified = _qualified(value, point, supported)
        rows.append([name, _number(count), f"{_number(own)} / {display('matching_budget')} ({_number(delta)})",
                     f"{_number(point.get('parent_observations'))} / {_number(point.get('treatment_observations'))}",
                     display("f"), display("q"), display("S"), support])
        draws, invalid = boot.get("draws"), boot.get("invalid")
        fraction = invalid/draws if _finite(invalid) and _finite(draws) and draws > 0 else None
        qualifications.append(f"{name}: unsupported draws {_number(invalid)}/{_number(draws)} "
            f"(fraction {_number(fraction)}); reference budget {_number(point.get('n_reference'))}; "
            f"multiple-crossing draws {_number(boot.get('multiple_crossing_draws'))}; "
            f"reference improvement {_number(point.get('parent_improvement_fraction'))} "
            f"({'at least 5%' if target_ok else 'small or unsupported target'}); "
            f"matched old RMS gap {_number(point.get('matched_old_rms_gap'))} px; "
            f"full-budget average/end gaps {_number(value.get('full_budget_old_average_rms_gap'))}/"
            f"{_number(value.get('full_budget_old_endpoint_rms_gap'))} px; "
            f"equal-budget online ratio {_number(value.get('equal_budget_online_time_ratio'))}; "
            f"saving qualified: {'yes, exploratory' if qualified else 'not established'}.")
    return _table(["Reference -> policy", "Pairs", "Grids: ref / policy (difference)", "Total arrivals: ref / policy",
                   "f", "q", "S", "Support"], rows), qualifications


def _efficiency_plot(analysis):
    available = [(p, t) for p, t in (*GOVERNOR_PAIRS, *REFERENCE_PAIRS)
                 if _comparison(analysis, p, t).get("paired_curves")]
    if not available:
        return None

    def draw(figure):
        figure.set_size_inches(10, 3 * math.ceil(len(available)/2))
        axes = figure.subplots(math.ceil(len(available)/2), 2, squeeze=False).ravel()
        for axis, (parent, treatment) in zip(axes, available):
            comparison = _comparison(analysis, parent, treatment)
            curves, x = _curves(comparison)
            for role, policy in (("parent", parent), ("treatment", treatment)):
                _plot_curve(axis, x, _mapping(curves.get(role), "paired curve").get("novel_mse"),
                            policy, COLORS[policy], STYLES[policy])
            _, point, _, _, _ = _inverse(analysis, parent, treatment)
            target = point.get("target_mse")
            if _finite(target):
                axis.axhline(target, color="#525252", linestyle=":", label="Reference endpoint target")
                own = _self_crossing(analysis, parent, treatment, point)
                for budget, policy in ((own, parent), (point.get("matching_budget"), treatment)):
                    if _finite(budget) and point.get("status") == "valid" and x and min(x) <= budget <= max(x):
                        axis.scatter([budget], [target], color=COLORS[policy], marker="x", zorder=4,
                                     label=f"{policy} crossing={_number(budget)}")
            group = "Governor" if (parent, treatment) in GOVERNOR_PAIRS else "R reference"
            _finish(axis, f"{group}: {parent} / {treatment}", "Novel grids", "Held-out novel risk (px squared)")
        for axis in axes[len(available):]:
            axis.set_visible(False)
    return _figure_cell("sample-equivalence-figure", "Fix1 sample equivalence: actual paired curves, targets and crossings", draw)


def _conclusion(analysis, records=()):
    sentences = []
    paragraphs = []
    for parent, treatment in GOVERNOR_PAIRS:
        start = len(sentences)
        comp = _comparison(analysis, parent, treatment)
        n = comp.get("n_pairs")
        gain = _mapping(comp.get("auc_gain"), "AUC gain")
        if not _finite(n) or n == 0 or not _finite(gain.get("mean")):
            sentences.append(f"{treatment} versus {parent}: no complete paired conclusion yet.")
            paragraphs.append(sentences[-1])
            continue
        direction = "lower" if gain["mean"] > 0 else "no lower"
        sentences.append(f"{treatment} has {direction} mean novel budget risk than {parent} ({_number(n)} pairs).")
        if n < 3:
            sentences.append("Two or fewer pairs give weak precision; no success declaration is supported.")
        else:
            ci = gain.get("ci")
            if isinstance(ci, (list, tuple)) and len(ci) == 2 and all(map(_finite, ci)) and ci[0] <= 0 <= ci[1]:
                sentences.append("The paired interval includes zero; the predictive effect is unresolved.")
            elif isinstance(ci, (list, tuple)) and len(ci) == 2 and all(map(_finite, ci)):
                sentences.append("The nominal paired 95% interval for the gain is "
                                 + ("above" if ci[0] > 0 else "below") + " zero.")
        gaps = [_mapping(comp.get(k), k).get("mean") for k in ("old_average_rms_gap", "old_endpoint_rms_gap")]
        if all(map(_finite, gaps)):
            sentences.append("Old-panel point gaps " + ("exceed" if max(map(abs, gaps)) > .1 else "are within")
                             + " the .10-pixel working tolerance; this is not retention equivalence.")
        else:
            sentences.append("Fresh retention matching is not established.")
        value, point, _, _, supported = _inverse(analysis, parent, treatment)
        if point:
            own, match, delta = _crossing_budgets(analysis, parent, treatment, point)
            sentences.append(f"Reference self-crossing: {_number(own)} grids; {treatment} crossing: "
                             f"{_number(match)} grids; descriptive incremental grids saved: {_number(delta)}.")
        if _qualified(value, point, supported):
            sentences.append(f"The supplied analysis qualifies an exploratory fixed-budget match: "
                             f"f={_number(point.get('f'))}, q={_number(point.get('q'))}, S={_number(point.get('S'))}; "
                             "check the reference's own crossing before calling it incremental savings.")
        else:
            sentences.append("No qualified full-budget sample saving is established.")
        if _finite(value.get("equal_budget_online_time_ratio")):
            sentences.append(f"Equal-budget online compute is {_number(value['equal_budget_online_time_ratio'])}x the parent.")
        paragraphs.append(" ".join(sentences[start:]))
    start = len(sentences)
    ridge = _comparison(analysis, "F-ridge", "G")
    gain = _mapping(ridge.get("auc_gain"), "ridge-only comparison")
    if _finite(ridge.get("n_pairs")) and ridge["n_pairs"] > 0 and _finite(gain.get("mean")):
        direction = "lower" if gain["mean"] > 0 else "no lower"
        sentences.append(f"Against ridge-only F-ridge, G has {direction} mean novel budget risk; "
                         "read that competing-policy result with its interval and retention gaps above.")
    else:
        sentences.append("Benefit beyond the competing ridge-only policy is not yet established.")
    health = []
    for policy in ("G", "G-ridge"):
        rows = [r for r in _fresh(records) if r.get("policy") == policy and _complete(r)]
        infeasible = _fit_mean(rows, "governor_infeasible", lambda v: 100 * bool(v))
        frozen = _fit_mean(rows, "governor_stm_selected", lambda k: 100 * (k == 0))
        if _finite(infeasible) and _finite(frozen):
            health.append(f"{policy}: {_number(frozen)}% STM-frozen, {_number(infeasible)}% infeasible")
    if health:
        sentences.append("Fresh governor use (equal path weighting): " + "; ".join(health) + ". "
                         "An infeasible fallback is not ceiling compliance: LTM remains free. "
                         "These runs do not isolate the policy's benefit from simply freezing STM.")
    reference_scores = []
    for policy in ("F", "G"):
        _, point, _, _, _ = _inverse(analysis, "R", policy)
        if _finite(point.get("S")) and point.get("status") == "valid":
            reference_scores.append(f"{policy}={_number(point['S'])}")
    if len(reference_scores) == 2:
        sentences.append("Against common R, S point estimates are " + ", ".join(reference_scores)
                         + "; this is not a paired test of their difference.")
    sentences.append("Sample/compute claims require supported crossings, retention and inclusive online cost, "
                     "not just a smaller STM dimension. This small multi-contrast study is exploratory; "
                     "true estimator bias and guaranteed sample savings are not identified.")
    paragraphs.append(" ".join(sentences[start:]))
    return _cell("conclusion", "## Fix1 Conclusion\n\n" + "\n\n".join(paragraphs))


def build_cells(snapshot):
    """Build only Fix1 markdown/PNG cells without mutating the snapshot."""
    snapshot = _mapping(snapshot, "snapshot")
    progress = _mapping(snapshot.get("progress"), "progress")
    analysis = _mapping(snapshot.get("analysis"), "analysis")
    if snapshot.get("protocol") is not None and analysis.get("protocol") is not None and snapshot["protocol"] != analysis["protocol"]:
        raise ValueError("snapshot and analysis protocols disagree")
    records = _records(snapshot.get("records"))
    if records:
        development=[r for r in records if r.get("partition")=="development"]
        horizon=max((r["N"] for r in development if _finite(r.get("N"))),default=100)
        parents=sum(r.get("policy") in ("F","F-ridge") and r.get("N")==horizon for r in development)
        screens=sum(r.get("policy") in ("G","G-ridge") and _finite(r.get("N")) and r["N"]<horizon for r in development)
        full=sum(r.get("policy") in ("G","G-ridge") and r.get("N")==horizon for r in development)
        progress={**progress,"development_detail":f"Development: {parents} parent paths, {screens} screens, {full} full governor paths."}
    settings = {r.get("policy"): r for r in _rows(snapshot.get("settings"), "settings")}
    selection = _mapping(analysis.get("selection", snapshot.get("selection")), "selection")
    readiness = _mapping(analysis.get("readiness", snapshot.get("readiness")), "readiness")
    generated = datetime.now(timezone.utc).isoformat(timespec="seconds")
    cells = [_progress(progress, generated)]
    rows = []
    for policy, label in LABELS.items():
        setting = settings.get(policy, {})
        governor = setting.get("governor")
        scope = "Leading STM modes" if governor is True else "All open" if governor is False else "unavailable"
        rows.append([policy, setting.get("label", label), _number(setting.get("c_l")),
                     _number(setting.get("c_s")), _number(setting.get("fd_strength")), scope])
    cells.append(_cell("settings", "# Fix1: STM Spectral Governance And Ridge Competition\n\n"
        "The original governor was usually all-open or excluded STM entirely. Fix1 tests whether leading "
        "STM eigendirections help beyond ridge shrinkage. Only the governor's scope is STM-only: LTM remains "
        "trainable, all conditions retain both STM factors, and excluded STM values are retained.\n\n"
        + _table(["ID", "Condition", "c_L", "c_S", "FD strength", "STM selection"], rows)
        + "\n\nPrimary: **G versus F**. Alternative ridge: **G-ridge versus F-ridge**. "
        "One common development-selected ceiling, safety and cadence govern both. "
        "All four FD policies are also compared with R; different LTM ridge and FD make these complete-policy "
        "comparisons, not the FD term alone. No new Fisher estimand, dense arm or coordinate-selector arm is introduced."))
    changes = _rows(snapshot.get("changes"), "changes")
    if changes:
        cells.append(_cell("corrections", "### Recorded Calibration Correction\n\n" + " ".join(
            _text(change.get("description")) for change in changes)))
    cells.append(_cell("development", "## Fix1 Development And Frozen Scales\n\n"
        f"Readiness: {_text(readiness.get('status', 'recorded; audit qualifications apply' if readiness else 'pending'))}. "
        f"Alternative c_S: {_number(selection.get('alternative', selection.get('c_alt')))}; "
        f"absolute ceiling: {_number(selection.get('ceiling'))}; "
        f"safety: {_number(selection.get('safety'))}; all-open reference scale: "
        f"{_number(selection.get('reference', selection.get('variance_reference', readiness.get('variance_reference'))))}; "
        f"basis refresh cadence: {_number(selection.get('cadence'))} fits; "
        f"variance method: {_text(selection.get('covariance_method', 'pending'))}.\n\n"
        "Development alone selects ridge and one common absolute bound; no per-arrival rescaling or fresh tuning. "
        "Exact Gaussian covariance refers to the local quadratic response; complete nonlinear fits remain audited. "
        "Readiness and frozen selection are pending unless recorded. " + _text(selection.get("warning", ""))
        + " " + _text(readiness.get("warning", ""))))
    development = _development_plot(records, selection)
    if development is not None:
        cells.append(development)
    fresh = [r for r in _fresh(records) if _complete(r)]
    if progress.get("status") == "completed" and fresh:
        fresh_intro = (f"Completed fresh assessment: {len(fresh)} paths across "
                       f"{len({r['replica'] for r in fresh})} replicas. "
                       "Each contrast reports its complete paired intersection.")
    elif _fresh(records):
        fresh_intro = "Live partial evidence: available fresh paths are shown; inference is supplied by the campaign analysis."
    else:
        fresh_intro = "No completed fresh trajectories in this snapshot. Missing evidence is not zero performance."
    cells.append(_cell("fresh", "## Fix1 Fresh Evidence\n\n" + fresh_intro))
    risk = _risk_plot(records, analysis)
    if risk is not None:
        cells.append(risk)
    rows = []
    for parent, treatment in (*GOVERNOR_PAIRS, *RIDGE_PAIRS):
        comp = _comparison(analysis, parent, treatment)
        count = comp.get("n_pairs")
        gain = _mapping(comp.get("auc_gain"), "AUC gain")
        rows.append([f"{parent} -> {treatment}", _number(count), _effect(gain, count),
                     _number(gain.get("favorable_replicas", gain.get("favorable"))), _effect(comp.get("old_average_rms_gap"), count),
                     _effect(comp.get("old_endpoint_rms_gap"), count)])
    cells.append(_cell("paired-effects", _table(
        ["Parent -> policy", "Pairs", "Novel AUC gain [95% CI]", "Favorable", "Old avg gap (px)", "Old end gap (px)"], rows)
        + "\n\nGain is parent minus treatment; positive is better. Signed old RMS gaps are treatment minus parent. "
        "Nominal paired Student intervals require at least three complete pairs; bootstrap sensitivity remains in linked analysis. "
        "Two or fewer require a strong precision warning. Checkpoints, synthetic draws and landmarks never increase replica count. "
        "The .10-pixel matching heuristic is not an equivalence test; nonsignificance does not establish retention equivalence."
        + ("\n\nSecondary interaction: " + _effect(analysis["interaction"])
           + ". Positive means a larger governor benefit at incumbent ridge; component effects remain above."
           if analysis.get("interaction") else "")))
    cells.append(_cell("health", "## Fix1 Governor Health\n\n"
        "Selected dimension is not sample savings or consolidation. A bound controls conditional joint predictive noise, "
        "not total error. Detailed spectra, factor diagnostics, solver residuals and operation timings stay in linked artifacts."))
    health = _health_plot(records)
    if health is not None:
        cells.append(health)
    rows = []
    fresh_governors=[r for r in _fresh(records) if r.get("policy") in ("G","G-ridge") and _complete(r)]
    health_records=fresh_governors or [r for r in records if r.get("partition")=="development"
                                     and r.get("policy") in ("G","G-ridge")]
    scope="Fresh" if fresh_governors else "Development candidates"
    for policy in ("G", "G-ridge"):
        group = [r for r in health_records if r.get("policy") == policy and _complete(r)]
        percent = lambda field, transform: _number(_fit_mean(group, field, lambda v: 100 * transform(v)))
        rows.append([policy, percent("governor_stm_selected", lambda k: 0 < k < 108),
                     percent("governor_stm_selected", lambda k: k == 0),
                     percent("governor_infeasible", bool),
                     _number(_fit_mean(group, "governor_basis_seconds")),
                     _number(_fit_mean(group, "governor_forecast_seconds"))])
    cells.append(_cell("health-summary", _table(
        [scope+" policy", "STM partially active %", "STM frozen %", "Infeasible %", "Basis s/fit", "Forecast s/fit"], rows)
        + "\n\nAvailable fields average within each complete path, then across paths. Missing flags are not false. "
        "Restriction and feasibility cannot be inferred when unavailable. Basis/forecast costs are components, not additional to online time. "
        "Infeasible means no tested STM dimension met the total-noise ceiling: the minimum-variance fallback still fits LTM. "
        + ("Development rows summarize surveyed candidates, not the frozen fresh policy." if not fresh_governors else "")))
    primary, notes = _efficiency_table(analysis, GOVERNOR_PAIRS)
    reference, reference_notes = _efficiency_table(analysis, REFERENCE_PAIRS)
    cells.append(_cell("sample-equivalence", "## Fix1 Sample Equivalence\n\n"
        "### Fixed-Ridge Governor Comparisons\n\n" + primary
        + "\n\n### Common Replay/EWC Reference\n\n" + reference
        + "\n\nf=1-n_policy/100, q=T_policy(n_policy)/T_reference(100), S=f/q. "
        "These original denominators are unchanged. Novel grids are the headline sample unit; each contains nine digit pairs. "
        "Reduced smoke/prefix horizons use their recorded reference budgets, not evidence for a full 100-grid claim. "
        "Total arrivals are separate; replay visits, coordinate labels, synthetic targets and optimizer iterations are not new samples. "
        "Reference/policy crossings and their difference expose that the fixed 100-grid budget need not be the reference's minimum. "
        "The inverse of a mean curve is not the mean of individual hitting times.\n\n"
        "Use the unsmoothed last downward crossing sustained through the observed endpoint, in-range interpolation only. "
        "Already-met initial targets are not zero-sample wins. A point match is not qualified saving. "
        "Keep the 5% reference-improvement diagnostic. Whole paired replicas are resampled, recomputing targets and curves "
        "(2,000 draws in the full protocol). Any unsupported draw withholds the ordinary inverse interval; "
        "do not discard failed draws. Multiple crossings and sparse precision are warnings. "
        "Online cost includes selection, forecasts, fitting, replay, input preparation and archive maintenance; "
        "initialization, evaluation, audits and reporting are excluded from q but charged separately. "
        "Equal-budget compute and matched/full-budget retention must also be checked."))
    efficiency = _efficiency_plot(analysis)
    if efficiency is not None:
        cells.append(efficiency)
    cells.append(_cell("sample-qualifications", _details("Sample, compute and retention qualifications", "\n\n".join(notes + reference_notes))))
    cells.append(_conclusion(analysis, records))
    return cells


def _artifact_cell(snapshot, notebook, store):
    root = getattr(store, "root", None) or snapshot.get("artifact_root")
    if root is None:
        return None
    root = Path(root)
    if not root.is_absolute():
        root = Path(__file__).resolve().parents[2] / root
    links = []
    for name in ("report_snapshot.json", "analysis.json", "selection.json", "readiness.json", "status.json", "progress.json"):
        if (root / name).is_file():
            relative = quote(os.path.relpath(root / name, notebook.parent), safe="/.")
            links.append(f"[{name}]({relative})")
    relative = quote(os.path.relpath(root, notebook.parent), safe="/.")
    return _cell("artifacts", "### Fix1 Detailed Artifacts\n\n" + ", ".join(links + [f"[Run artifacts and scalar diagnostics]({relative}/)"])
                 + ". Reporting reads artifacts only; it never creates or repairs run outputs.")


def publish(snapshot, notebook, store=None):
    """Atomically refresh Fix1 cells; preserve original cells, outputs and metadata."""
    cells = build_cells(snapshot)
    path = Path(notebook)
    artifacts = _artifact_cell(snapshot, path, store)
    if artifacts is not None:
        cells.insert(-1, artifacts)
    book = nbformat.read(path, as_version=4) if path.exists() else nbformat.v4.new_notebook()
    preserved = [c for c in book.cells if not owned(c)]
    book.cells = cells[:1] + preserved + cells[1:]
    nbformat.validate(book)
    data = nbformat.writes(book).encode("utf-8")
    reserve = getattr(store, "reserve", None)
    path.parent.mkdir(parents=True, exist_ok=True)
    with reserve(len(data)) if reserve else nullcontext():
        descriptor, name = tempfile.mkstemp(prefix="." + path.name + ".", suffix=".tmp", dir=path.parent)
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(name, path)
            directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            if os.path.exists(name):
                os.unlink(name)
    return {"notebook": str(path), "protocol": snapshot.get("protocol", PROTOCOL)}
