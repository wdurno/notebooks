"""Artifact-only Plan 20 notebook publication; no learner or dataset imports."""

from __future__ import annotations

import base64
from collections import defaultdict
from contextlib import nullcontext
from datetime import datetime, timezone
import html
import io
import json
import math
import os
from pathlib import Path
import re
import tempfile

import nbformat
import numpy as np

from . import PROTOCOL
from .analysis import analyze, crossing, validate_records

TAG = "plan20_variance_governor"
PREFIX = "plan20-variance-governor-"
LABELS = {"A": "Replay/EWC", "B": "STM FD", "C": "Replay + governor",
          "D": "STM + governor", "Dense": "STM dense budget control"}
COLORS = {"A": "#525252", "B": "#16749c", "C": "#b57214", "D": "#a52f65", "Dense": "#23836b"}
STYLES = {"A": "-", "B": "--", "C": "-.", "D": "-", "Dense": ":"}


def _text(value):
    return html.escape(str(value), quote=False).replace("|", "/").replace("\n", " ")


def _number(value):
    return f"{value:.4g}" if type(value) in (int, float) and math.isfinite(value) else "unavailable"


def _effect(value):
    result = _number(value.get("mean"))
    if value.get("ci") is not None:
        result += " [" + ", ".join(_number(v) for v in value["ci"]) + "]"
    return result


def _table(headers, rows):
    return "\n".join("| " + " | ".join(_text(v) for v in row) + " |"
                     for row in [headers, ["---"] * len(headers), *rows])


def _details(title, body):
    return f"<details>\n<summary>{_text(title)}</summary>\n\n{body}\n\n</details>"


def _current_work(progress):
    unit = progress.get("current")
    if not unit:
        return "Not active" if progress.get("status") == "completed" else "Awaiting next unit", ""
    match = re.fullmatch(r"(?P<policy>Dense|[ABCD])(?:-v[^-]+)?--head_r1-trajectory-"
                         r"(?P<partition>development|confirmation)--grid-(?P<replica>\d+)-.+", str(unit))
    if match:
        policy, partition, replica = match.group("policy", "partition", "replica")
        label = f"{LABELS[policy]} ({policy}) / {partition} / replica {int(replica)}"
    else:
        label = "Recorded work unit"
    return label, _details("Current unit provenance", f"<code>{_text(unit)}</code>")


def _operation_label(value):
    labels = {"initialization": "Initialization fitting", "pretrain": "Initialization fitting",
              "initial_fisher": "Initial Fisher integration", "reference": "Initial Fisher integration",
              "development--grid": "Development learning", "confirmation--grid": "Fresh confirmation learning"}
    if not value:
        return "Not active"
    return labels.get(value, str(value).replace("_", " ").replace("--", " ").capitalize())


def owned(cell):
    return cell.get("metadata", {}).get(TAG) is True or cell.get("id", "").startswith(PREFIX)


def _cell(name, source):
    return nbformat.v4.new_markdown_cell(source, id=PREFIX + name, metadata={TAG: True})


def _figure_cell(name, title, draw):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(9, 3.5), layout="constrained")
    FigureCanvasAgg(figure)
    draw(figure)
    stream = io.BytesIO()
    figure.savefig(stream, format="png", dpi=120)
    cell = _cell(name, f"{title}\n\n![{title}](attachment:{name}.png)")
    cell["attachments"] = {name + ".png": {"image/png": base64.b64encode(stream.getvalue()).decode("ascii")}}
    figure.clear()
    return cell


def _readiness_plot(readiness):
    histories = [r.get("history", []) for r in readiness.get("initialization", []) if isinstance(r, dict)]
    histories = [h for h in histories if h]
    audits = [a for a in readiness.get("audits", []) if isinstance(a, dict)
              and a.get("cheap_variance") is not None and a.get("actual_variance") is not None]
    if not histories and not audits:
        return None

    def draw(figure):
        axes = figure.subplots(1, 2)
        metric = "nll" if any("train_nll" in r for h in histories for r in h) else "mse"
        for i, history in enumerate(histories):
            for field, label, style in (("train_"+metric, "Train", "-"), ("validation_"+metric, "Validation", "--")):
                points = [(r["epoch"], r[field]) for r in history if field in r and "epoch" in r]
                if points:
                    axes[0].plot(*zip(*points), linestyle=style, color=("#16749c" if label == "Train" else "#a52f65"),
                                 alpha=.7, label=label if i == 0 else None)
        axes[0].set(title="Initialization", xlabel="Epoch", ylabel="Gaussian mean NLL / grid" if metric == "nll" else "Squared pixels / landmark")
        if axes[0].lines:
            axes[0].legend(fontsize=7)
        else:
            axes[0].text(.5, .5, "Initialization history pending", ha="center", transform=axes[0].transAxes)
        for a in audits:
            policy = a.get("policy", "D")
            axes[1].scatter(a["cheap_variance"], a["actual_variance"], color=COLORS.get(policy, "#525252"),
                            marker="s" if policy in ("C", "D") else "o", label=f"{policy}, n={a.get('n', '?')}")
        if audits:
            upper = max(max(a["cheap_variance"], a["actual_variance"]) for a in audits) * 1.05
            axes[1].plot([0, upper], [0, upper], linestyle="--", color="#525252", label="1:1")
            axes[1].legend(fontsize=6)
        else:
            axes[1].text(.5, .5, "Complete-fit audits pending", ha="center", transform=axes[1].transAxes)
        axes[1].set(title="Conditional complete-fit audit", xlabel="Surrogate centered variance", ylabel="Actual centered variance")
        for axis in axes:
            axis.grid(alpha=.2)
    cell = _figure_cell("readiness-figure", "Initialization and independent complete-fit audits", draw)
    cell.source += ("\n\nTrain NLL monitors a fixed first min(256, init_size) nominal-grid subset per epoch; "
                    "validation uses all 200 disjoint grids (4 in smoke runs). Initialization still fits all "
                    "3,000 nominal grids for 45 epochs in the full configuration. This is the readiness "
                    "initialization example; later replica histories remain in their asset artifacts.")
    return cell


def _schedule_plot(readiness):
    def draw(figure):
        axes = figure.subplots(1, 2)
        g = np.arange(1, 241)
        smooth = lambda z: 3*z*z-2*z*z*z
        p = .1*smooth(np.minimum((g-1)/39, 1.))
        sigma = 2.4*(.5+.5*smooth(np.minimum((g-1)/199, 1.)))
        axes[0].plot(g, p, color="#16749c")
        axes[0].set(xlabel="Original nominal group", ylabel="Novel-branch probability", title="Prespecified mixture law", ylim=(0, .11))
        axes[1].plot(g, sigma, color="#a52f65", linestyle="--")
        axes[1].set(xlabel="Original nominal group", ylabel="Query blur sigma (pixels)", title="Novel-branch severity")
        for axis in axes:
            axis.grid(alpha=.2)
    return _figure_cell("schedule-figure", "Specified data law, not an observed sample trajectory", draw)


def _example_plot(readiness):
    examples = readiness.get("examples", [])[:3]
    if not examples:
        return None
    for example in examples:
        for field in ("reference", "query"):
            values = np.asarray(example[field], dtype=float)
            if values.shape != (84, 84) or not np.isfinite(values).all():
                raise ValueError("example images must be finite 84-by-84 scalar artifacts")

    def draw(figure):
        figure.set_size_inches(8, 4)
        axes = figure.subplots(2, len(examples), squeeze=False)
        for i, example in enumerate(examples):
            for row, field in enumerate(("reference", "query")):
                axes[row, i].imshow(example[field], cmap="gray", vmin=0, vmax=1)
                axes[row, i].set_title(f"{field.title()}, grid {example.get('stream_index', '?')} "
                                       + ("(novel)" if example.get("novel") else "(nominal)"), fontsize=8)
                axes[row, i].axis("off")
    return _figure_cell("example-figure", "Recorded reference/query grid examples", draw)


def _development_plot(records):
    rows = [r for r in records if r["partition"] == "development"]
    governed = [r for r in rows if r["policy"] in ("C", "D") and r.get("ceiling") is not None]
    if not governed:
        return None

    def draw(figure):
        axes = figure.subplots(1, 2)
        for policy, parent in (("C", "A"), ("D", "B")):
            groups = defaultdict(list)
            for r in governed:
                if r["policy"] == policy:
                    groups[r["N"], r["ceiling"]].append(r)
            for N in sorted({k[0] for k in groups}):
                caps = sorted(c for n, c in groups if n == N)
                risks, avg_gaps, end_gaps = [], [], []
                for cap in caps:
                    group = groups[N, cap]
                    risks.append(float(np.mean([r["novel_auc"] for r in group])))
                    gaps = []
                    for r in group:
                        base = next((b for b in rows if b["policy"] == parent and b["replica"] == r["replica"] and b["N"] == N), None)
                        if base is not None:
                            delta = np.sqrt([m["base_mse"] for m in r["metrics"]])-np.sqrt([m["base_mse"] for m in base["metrics"]])
                            gaps.append((float(delta[1:].mean()), float(delta[-1])))
                    avg_gaps.append(float(np.mean([v[0] for v in gaps])) if gaps else np.nan)
                    end_gaps.append(float(np.mean([v[1] for v in gaps])) if gaps else np.nan)
                axes[0].plot(caps, risks, marker="o", color=COLORS[policy], linestyle=STYLES[policy], label=f"{policy}, N={N}")
                axes[1].plot(caps, avg_gaps, marker="o", color=COLORS[policy], label=f"{policy}-{parent}, average, N={N}")
                axes[1].plot(caps, end_gaps, marker="s", color=COLORS[policy], linestyle="--", label=f"{policy}-{parent}, end, N={N}")
        axes[0].set(title="Development prediction", ylabel="Novel budget-averaged risk")
        axes[1].axhspan(-.1, .1, color="#b5b5b5", alpha=.2, label="Working tolerance")
        axes[1].set(title="Signed retention differences", ylabel="Treatment minus parent RMS (pixels)")
        for axis in axes:
            axis.set_xlabel("Absolute variance ceiling")
            axis.set_xscale("symlog", linthresh=.001)
            axis.grid(alpha=.2)
            axis.legend(fontsize=6)
    return _figure_cell("development-figure", "Development budget survey (horizons kept separate)", draw)


def _fit_series(records, policy, field):
    groups = defaultdict(list)
    for r in records:
        if r["policy"] != policy:
            continue
        for fit in r.get("fits", []):
            x, y = fit.get("observations", fit.get("step")), fit.get(field)
            if field == "governor_guarded_variance" and fit.get("governor_variance") is not None:
                y = fit["governor_variance"] * fit.get("governor_safety", 1.)
            if field == "governor_guarded_fixed_variance" and fit.get("governor_fixed_variance") is not None:
                y = fit["governor_fixed_variance"] * fit.get("governor_safety", 1.)
            if type(x) in (int, float) and type(y) in (int, float) and math.isfinite(y):
                groups[x].append(y)
    x = sorted(groups)
    return x, [float(np.mean(groups[t])) for t in x]


def _governor_plot(records, selection):
    fresh = [r for r in records if r["partition"] == "confirmation"]
    rows = fresh or [r for r in records if r["policy"] in ("C", "D") and r.get("ceiling") ==
                     selection.get("selected", {}).get(r["policy"], {}).get("ceiling")]
    rows = [r for r in rows if r["policy"] in ("C", "D", "Dense")]
    if not any(r.get("fits") for r in rows):
        return None

    def draw(figure):
        figure.set_size_inches(9, 5.7)
        axes = figure.subplots(2, 2)
        panels = [(axes[0, 0], "governor_ltm_selected", "Selected LTM", "Coordinates"),
                  (axes[0, 1], "governor_stm_selected", "Selected STM", "Coordinates"),
                  (axes[1, 0], "governor_guarded_variance", "Guarded variance and ceiling", "Dimensionless V"),
                  (axes[1, 1], "governor_mean_motion", "Squared mean predictive motion", "Dimensionless motion")]
        for axis, field, title, ylabel in panels:
            for policy in ("C", "D", "Dense"):
                x, y = _fit_series(rows, policy, field)
                if x:
                    axis.plot(x, y, color=COLORS[policy], linestyle=STYLES[policy], label=policy)
            axis.set(title=title, xlabel="Total arriving grids", ylabel=ylabel)
            axis.grid(alpha=.2)
            if axis.lines:
                axis.legend(fontsize=7)
            else:
                axis.text(.5, .5, "Not recorded", transform=axis.transAxes, ha="center")
        ceilings = sorted({f["governor_ceiling"] for r in rows for f in r.get("fits", [])
                           if type(f.get("governor_ceiling")) in (int, float)})
        for ceiling in ceilings:
            axes[1, 0].axhline(ceiling, color="#525252", linestyle="--", alpha=.8,
                               label=f"Budget v={_number(ceiling)}")
        x, y = _fit_series(rows, "D", "governor_guarded_fixed_variance")
        if x:
            axes[1, 0].plot(x, y, color=COLORS["D"], linestyle="--", alpha=.7,
                           label="D fixed-mask (guarded)")
        if axes[1, 0].lines:
            axes[1, 0].legend(fontsize=6)
    partition = "Fresh" if fresh else "Selected development"
    cell = _figure_cell("governor-figure", partition + " governor traces (per-arrival scalar artifacts)", draw)
    cell.source += ("\n\nVariance curves include the safety factor. The dashed D fixed-mask curve omits "
                    "search variability, on that same scale. Discrete mask switches create the visible jumps; "
                    "no temporal smoothing is applied.")
    return cell


def _timing_plot(records, readiness):
    fresh = [r for r in records if r["partition"] == "confirmation"]
    rows = fresh or [r for r in records if r["partition"] == "development"]
    if not rows:
        return None

    def draw(figure):
        axes = figure.subplots(1, 2)
        policies = [p for p in LABELS if any(r["policy"] == p for r in rows)]
        bottom = np.zeros(len(policies))
        for field, label, color in (("governor_forecast_seconds", "Selection / forecast", "#b57214"),
                                    ("governor_optimize_seconds", "Optimization", "#16749c"),
                                    ("eviction_seconds", "Retirement excluding compression", "#a52f65"),
                                    ("compression_seconds", "Compression", "#23836b")):
            def cost(fit):
                value = fit.get(field, 0)
                if field == "governor_forecast_seconds" and fit.get("parent_measurement_accounted"):
                    return 0.
                if field == "eviction_seconds":
                    value = max(0., value-fit.get("compression_seconds", 0))
                return value
            values = [float(np.mean([sum(cost(f) for f in r.get("fits", []))
                                     for r in rows if r["policy"] == p])) for p in policies]
            axes[0].bar(policies, values, bottom=bottom, color=color, label=label)
            bottom += values
        axes[0].set(title="Fitting and retirement costs", ylabel="Seconds / completed path")
        axes[0].legend(fontsize=6)
        online = [float(np.mean([r["learning_seconds"] for r in rows if r["policy"] == p])) for p in policies]
        active = [float(np.mean([r["active_seconds"] for r in rows if r["policy"] == p])) for p in policies]
        x = np.arange(len(policies))
        axes[1].bar(x-.18, online, .36, color="#16749c", label="Inclusive online")
        axes[1].bar(x+.18, active, .36, color="#525252", label="Path active")
        axes[1].set(xticks=x, xticklabels=policies, title="Equal-budget accounting", ylabel="Seconds / completed path")
        axes[1].legend(fontsize=7)
        for axis in axes:
            axis.grid(axis="y", alpha=.2)
    return _figure_cell("timing-figure", ("Fresh" if fresh else "Development") + " timing (not additive across the two panels)", draw)


def _health_table(records):
    fresh = [r for r in records if r["partition"] == "confirmation"]
    rows = []
    for policy in LABELS:
        paths = [r.get("fits", []) for r in fresh if r["policy"] == policy]
        if not paths or any(not fits for fits in paths):
            continue

        def mean(field, transform=lambda x: x):
            if not all(field in fit for fits in paths for fit in fits):
                return None
            return float(np.mean([np.mean([transform(fit[field]) for fit in fits]) for fits in paths]))

        failures = (sum(bool(fit["solver_failed"]) for fits in paths for fit in fits)
                    if all("solver_failed" in fit for fits in paths for fit in fits) else None)
        rows.append([policy,
            _number(mean("governor_ltm_selected")) + " / " + _number(mean("governor_stm_selected")),
            _number(mean("governor_selected", lambda x: 100 * (x == 0))),
            _number(mean("final_ewc", lambda x: 100 * (x > 0))),
            _number(failures)])
    if not rows:
        return None
    return _cell("health-summary", _table(
        ["Condition", "Mean selected LTM / STM", "Empty masks (%)", "Fits with EWC > 0 (%)", "Failed fits"], rows)
        + "\n\nSelection and EWC percentages average within each complete fresh path, then across replicas. "
        "An empty mask deliberately makes no parameter update; it is not a failed solve. "
        "A positive EWC term establishes use, not adequacy of its strength. "
        "Coordinate counts permit movement; they do not measure actual block movement. "
        "Restricted fits need not be stationary outside their selected subspace.")


def _supplement_cell(readiness):
    values = readiness.get("supplementary_diagnostics", [])
    if not isinstance(values, list) or any(not isinstance(v, dict) for v in values):
        raise ValueError("supplementary diagnostics must be a list of scalar summaries")
    if not values:
        return None
    pair = lambda v, a, b: _number(v.get(a)) + " / " + _number(v.get(b))
    rows = [[f"{v.get('policy', '?')}, n={v.get('n', '?')}, k={v.get('cap', '?')}",
             pair(v, "Qa", "Qf"), _number(v.get("mean_gap")), _number(v.get("sampling_floor")),
             pair(v, "full_gradient", "projected_gradient"), pair(v, "ltm_rms", "stm_rms")]
            for v in values]
    body = _table(["State", "Actual / proxy draws", "Squared mean gap", "MC floor",
                   "Full / projected gradient", "LTM / STM step RMS"], rows)
    body += ("\n\nThe gap is the squared Fisher-metric norm of the vector difference between empirical "
             "mean optimizer and proxy updates, not the difference of their squared norms and not true bias. "
             "The estimated floor is V(actual)/Qa + V(proxy)/Qf for independent Monte Carlo streams. "
             "Gradient entries are median infinity norms at the accepted states; step RMS values average "
             "across those pseudo-target fits, not the learning trajectories. These are four fixed-input "
             "development audits, not per-update histories or accumulated-uncertainty estimates.")
    if readiness.get("supplementary_link"):
        body += f"\n\n[Immutable audit artifacts]({readiness['supplementary_link']})."
    return _cell("response-audit", _details("Conditional mean-response and restricted-solve audits", body))


def _risk_plot(analysis):
    curves, contrasts = analysis.get("curves", {}), analysis.get("contrasts", {})
    if not curves:
        return None

    def draw(figure):
        figure.set_size_inches(9, 6)
        axes = figure.subplots(2, 2, sharex=True, sharey=True, squeeze=False)
        for row, (parent, treatment) in enumerate((("B", "D"), ("A", "C"))):
            comparison = contrasts.get(f"{parent}->{treatment}", {})
            paired = comparison.get("paired_curves")
            if paired:
                count = comparison["n_pairs"]
                group = {p: dict(policy=p, n=paired["n"], n_replicas=count, **paired[role])
                         for p, role in ((parent, "parent"), (treatment, "treatment"))}
                qualifier = f"paired r={count}"
            else:
                group = {p: curves[p] for p in (parent, treatment) if p in curves}
                qualifier = "pairing pending"
            for axis, field, title in zip(axes[row], ("novel_mse", "base_mse"), ("Novel held-out", "Old held-out")):
                for policy, curve in group.items():
                    axis.plot(curve["n"], curve[field], color=COLORS[policy], linestyle=STYLES[policy],
                              label=f"{policy}: {LABELS[policy]} (r={curve['n_replicas']})")
                if group:
                    initial = next(iter(group.values()))[field][0]
                    axis.axhline(initial, color="#707070", linestyle=":", linewidth=1.3, label="Frozen initial model")
                    axis.legend(fontsize=6)
                else:
                    axis.text(.5, .5, "No completed paths", ha="center", transform=axis.transAxes)
                axis.set(title=f"{parent} -> {treatment}: {title} ({qualifier})", xlabel="Novel grids",
                         ylabel="Squared pixels / landmark")
                axis.grid(alpha=.2)
    paired = any(contrasts.get(name, {}).get("paired_curves") for name in ("B->D", "A->C"))
    title = ("Paired B/D held-out risk and A/C control (identical axes)" if paired else
             "Available B/D and A/C paths (identical axes; pairing pending)")
    return _figure_cell("risk-figure", title, draw)


def _efficiency_plot(analysis):
    matches = []
    for name in ("B->D", "A->C", "A->B", "A->D"):
        value = analysis.get("efficiency", {}).get(name)
        if not value or value["point"]["status"] != "valid" or value["bootstrap"]["invalid"]:
            continue
        point = value["point"]
        budget, horizon, ratio = (point.get(k) for k in ("matching_budget", "n_reference", "q"))
        if (all(type(v) in (int, float) and math.isfinite(v) for v in (budget, horizon, ratio))
                and 0 < budget <= horizon and ratio > 0):
            matches.append((name, value, budget, horizon, ratio))
    if not matches:
        return None

    def draw(figure):
        figure.set_size_inches(9, max(2.3, .65*len(matches)+1.2))
        axis = figure.subplots()
        maximum = max(horizon for _, _, _, horizon, _ in matches)
        for i, (name, value, budget, horizon, ratio) in enumerate(matches):
            axis.barh(i, horizon, height=.58, color="none", edgecolor="#707070", linestyle="--",
                      label="Parent endpoint" if i == 0 else None)
            axis.barh(i, budget, height=.36, color=COLORS[name.split("->")[1]],
                      label="Treatment matching budget" if i == 0 else None)
            axis.text(horizon+.025*maximum, i, f"{_number(budget)} / {_number(horizon)}; q={_number(ratio)}",
                      va="center", fontsize=8)
        axis.set(yticks=range(len(matches)),
                 yticklabels=[f"{name.replace('->', ' -> ')} (r={value['n_pairs']})" for name, value, *_ in matches],
                 xlabel="Novel grids to parent's endpoint quality", xlim=(0, 1.55*maximum))
        axis.invert_yaxis()
        axis.grid(axis="x", alpha=.2)
        axis.legend(fontsize=7, loc="lower left", bbox_to_anchor=(0, 1.02), ncol=2, frameon=False)
    cell = _figure_cell("efficiency-figure", "Supported sample-equivalence budgets", draw)
    cell.source += ("\n\nDashed outlines are the recorded parent endpoint (100 grids in full runs). "
                    "Only valid point inverses with no unsupported bootstrap draws are plotted; these bars are not "
                    "confidence intervals or qualified saving claims. Other inverse statuses remain in the table.")
    return cell


def _reference_self_crossing(analysis, name):
    paired = analysis.get("contrasts", {}).get(name, {}).get("paired_curves")
    if paired:
        curve = paired["parent"]["novel_mse"]
    else:
        parent, treatment = name.split("->", 1)
        curves = analysis.get("curves", {})
        a, b = curves.get(parent), curves.get(treatment)
        if not a or not b or a.get("replicas") != b.get("replicas"):
            return None
        curve = a["novel_mse"]
    return crossing(curve, curve[-1])


def _artifact_cell(records, root, notebook_path):
    if root is None:
        return None
    root = Path(root)
    base = Path(notebook_path).parent
    link = lambda path: Path(os.path.relpath(path, base)).as_posix()
    lines = [f"[Full scalar snapshot]({link(root/'report_snapshot.json')}) and [all run units]({link(root/'units')})."]
    for policy in LABELS:
        row = next((r for r in records if r.get("policy") == policy and r.get("physical_unit", r.get("unit_id"))), None)
        if row is not None:
            path = root/"units"/row.get("physical_unit", row.get("unit_id"))
            lines.append(f"{policy} example path: [metrics CSV]({link(path/'metrics.csv')}), "
                         f"[per-arrival diagnostics]({link(path/'fits.json')}), [retired cohorts]({link(path/'retirement.json')}).")
    return _cell("artifacts", "### Detailed Artifacts\n\n"+"\n\n".join(lines))


def build_cells(snapshot):
    """Render committed scalar evidence, including explicitly empty/live views."""
    if not isinstance(snapshot, dict) or snapshot.get("protocol") != PROTOCOL or snapshot.get("schema_version", 1) != 1:
        raise ValueError("incompatible Plan 20 snapshot protocol/schema")
    # Reject nonfinite or non-JSON state instead of displaying a corrupt run.
    try:
        json.dumps(snapshot, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError("snapshot must contain finite JSON artifacts") from error
    progress = snapshot.get("progress", {})
    records = snapshot.get("records", [])
    if not isinstance(progress, dict) or not isinstance(records, list):
        raise ValueError("progress must be a mapping and records a list")
    records = validate_records(records)
    analysis = snapshot.get("analysis")
    if analysis is None:
        analysis = analyze(records, partial=True)
    if not isinstance(analysis, dict) or analysis.get("protocol") != PROTOCOL or analysis.get("schema_version") != 1:
        raise ValueError("incompatible Plan 20 analysis protocol/schema")
    generated = datetime.now(timezone.utc).isoformat(timespec="seconds")
    status = progress.get("status", "pending")
    warnings = progress.get("warnings", [])
    if not isinstance(warnings, list):
        raise ValueError("progress warnings must be a list")
    current, provenance = _current_work(progress)
    active = bool(progress.get("current")) and status not in ("completed", "paused", "failed")
    operation = _operation_label(progress.get("active_operation")) if active else "Not active"
    show_n = active and progress.get("active_operation") in ("development--grid", "confirmation--grid")
    development_count=sum(r["partition"]=="development" for r in records)
    elapsed = (f"Elapsed since first logged computation: {_number(progress['elapsed_hours'])} h "
               "(earlier code authoring is not included).\n\n" if progress.get("elapsed_hours") is not None else "")
    cells = [_cell("progress", "# Plan 20: Predictive-Variance Governor\n\n"
        "## Progress\n\n"
        f"**{_text(status)}** | {_text(progress.get('stage', 'Not started'))} | "
        f"Current: {_text(current)}\n\n"
        f"Operation: **{_text(operation)}**. "
        + (f"Novel grids: {_text(progress['novel_count'])}." if show_n and progress.get("novel_count") is not None else "")
        + "\n\n"
        f"Completed development paths: **{development_count}**. "
        f"Fresh paths: **{_text(progress.get('completed_fresh_paths', 0))}/"
        f"{_text(progress.get('planned_fresh_paths', 'not planned'))}**. "
        f"Fresh paired blocks: **{_text(progress.get('complete_fresh_blocks', 0))}/"
        f"{_text(progress.get('planned_fresh_blocks', 'not planned'))}**. "
        f"Charged: {_number(progress.get('charged_hours'))} h; remaining: {_number(progress.get('remaining_hours'))} h.\n\n"
        f"Remaining fresh-path forecast: {_number(progress.get('forecast_hours'))} h. "
        "Fresh trajectories only; excludes unfinished initialization, calibration and audits. This is not a whole-study ETA.\n\n"
        f"Last artifact: {_text(progress.get('heartbeat', 'unavailable'))}. Generated: {generated}.\n\n"
        + elapsed
        + ("**Scientific warnings:** " + "; ".join(_text(v) for v in warnings) if warnings else "No scientific warnings recorded.")
        + "\n\nArtifact-only view: no training, dataset downloads, or run repair. "
        + ("Live partial evidence; only complete paths contribute." if status != "completed" else "Completed campaign snapshot.")
        + ("\n\n"+provenance if provenance else ""))]
    settings = snapshot.get("settings", [])
    if not isinstance(settings, list) or any(not isinstance(r, dict) for r in settings):
        raise ValueError("settings must be a list of mappings")
    by_policy = {r.get("policy"): r for r in settings}
    rows = [[p, label, _number(by_policy.get(p, {}).get("ridge_ratio")),
             _number(by_policy.get(p, {}).get("fd_strength")),
             "selected subspace" if p in ("C", "D") else "scalar-contracted full fit" if p == "Dense" else "full fit"]
            for p, label in LABELS.items()]
    cells.append(_cell("settings", "## Question And Settings\n\n"
        "Does selecting coordinates improve novel-grid prediction at comparable old-grid retention and worthwhile compute? "
        "The principal comparison is **STM + governor versus STM FD (B -> D)**.\n\n"
        + _table(["ID", "Condition", "Ridge ratio", "FD strength", "Fit"], rows)
        + "\n\nA/C share the Replay/EWC recipe; B/D share the STM FD recipe. B/A and D/C compare complete policies "
        "with different ridge, not the FD term alone. Dense is a bounded diagnostic. "
        "The ceiling limits a conditional local predictive-variance forecast, not accumulated variance or true estimator bias. "
        "Selected coordinates are those free during the complete-objective fit. One observation is one nine-digit grid. "
        + ("The active forecast retains correlated local curvature; the original diagonal pilot is preserved "
           "in [its archived notebook](plan20_diagonal_pilot_results.ipynb)."
           if progress.get("forecast_backend")=="correlated" else "")))
    readiness = snapshot.get("readiness", {})
    selection = snapshot.get("development_selection", {})
    if not isinstance(readiness, dict) or not isinstance(selection, dict):
        raise ValueError("readiness and development_selection must be mappings")
    cells.append(_schedule_plot(readiness))
    examples = _example_plot(readiness)
    if examples is not None:
        cells.append(examples)
    selected = selection.get("selected", {})
    calibration = [[p, _number(v.get("ceiling")), _number(v.get("safety")),
                    "working tolerance met" if v.get("retention_matched") is True else "matching not established"]
                   for p, v in selected.items() if isinstance(v, dict)]
    cells.append(_cell("calibration", "## Readiness And Calibration\n\n"
        f"Readiness: **{_text(readiness.get('status', 'pending'))}**. "
        f"All-open variance reference: {_number(readiness.get('variance_reference'))}; "
        f"audit/surrogate maximum ratio: {_number(readiness.get('audit_variance_max_ratio'))}.\n\n"
        + (_table(["Policy", "Absolute ceiling", "Safety", "Development retention"], calibration)
           if calibration else "No frozen development selection yet.")
        + "\n\nDevelopment evidence selects settings; it is not fresh confirmation. "
        + _text(selection.get("warning", "Fresh retention remains a separate question."))))
    for plot in (_readiness_plot(readiness), _supplement_cell(readiness), _development_plot(records)):
        if plot is not None:
            cells.append(plot)
    curves = analysis.get("curves", {})
    cells.append(_cell("predictive", "## Fresh Predictive Evidence\n\n"
        "Unsmoothed held-out risk versus designated novel grids. Old and novel panels are fixed and paired. "
        "Curve means can have different contributors; each contrast below uses its own complete pair intersection."
        if curves else "## Fresh Predictive Evidence\n\nNo completed fresh trajectories yet. Missing evidence is not zero performance."))
    risk = _risk_plot(analysis)
    if risk is not None:
        cells.append(risk)
    summaries = analysis.get("summaries", {})
    if summaries:
        endpoint_rows = []
        for p, value in summaries.items():
            group = [r["novel_auc"] for r in records if r["partition"] == "confirmation"
                     and r["policy"] == value["policy"] and r.get("ceiling") == value.get("ceiling")]
            spread = _number(float(np.std(group, ddof=1))) if len(group) > 1 else "unavailable"
            endpoint_rows.append([p, value.get("n_replicas", "unavailable"),
                _number(value.get("novel_auc")) + " +/- " + spread,
                _number(value.get("endpoint_novel_rms")), _number(value.get("novel_accuracy1")),
                _number(value.get("frozen_novel_mse"))])
        cells.append(_cell("endpoints", _table(["Condition", "Replicas", "Novel AUC mean +/- SD", "Endpoint RMS (px)",
                                                "Within 1 px", "Frozen risk"], endpoint_rows)
            + "\n\nSD is dispersion across complete replicas, not an interval for the mean."))
    contrasts = analysis.get("contrasts", {})
    rows = [[name, value["n_pairs"], _effect(value["auc_gain"]),
             f"{value['auc_gain']['favorable_replicas']}/{value['n_pairs']}",
             _effect(value["old_average_rms_gap"]), _effect(value["old_endpoint_rms_gap"])]
            for name, value in contrasts.items()]
    cells.append(_cell("retention", "## Paired Effects And Retention\n\n"
        + (_table(["Parent -> treatment", "Pairs", "AUC gain", "Favorable", "Old average RMS gap", "Old endpoint RMS gap"], rows)
           if rows else "No complete paired evidence yet.")
        + "\n\nAUC gain is parent minus treatment; positive is better. Signed old RMS gaps are treatment minus parent "
        "in pixels. Nominal 95% paired Student intervals require at least three complete pairs; fewer pairs show "
        "individual results only, with low precision. The .10-pixel working tolerance is not an equivalence test. "
        "Checkpoints, landmarks and pseudo-targets never increase the replica count."))
    individual = [f"{name}: " + ", ".join(f"r={r['replica']}: {_number(r['auc_gain'])}" for r in value.get("per_replica", [])[:8])
                  for name, value in contrasts.items() if value.get("per_replica")]
    if individual:
        cells.append(_cell("individual-effects", _details("Per-replica AUC gains", "First eight; all values remain in analysis artifacts.\n\n"
                                                         + "\n\n".join(individual))))
    cells.append(_cell("governor", "## Governor And Memory Health\n\n"
        "No completed governor diagnostics yet." if not records else
        "## Governor And Memory Health\n\nPer-arrival selection, forecast and objective diagnostics remain in the linked scalar artifacts. "
        "A smaller mask is not evidence of sample savings or consolidation. Full-space gradient and block-motion "
        "checks cover sparse conditional audits, not every learning update; complete age-stratified cohort NLL "
        "histories were not recorded."))
    governor = _governor_plot(records, selection)
    if governor is not None:
        cells.append(governor)
    health = _health_table(records)
    if health is not None:
        cells.append(health)
    retired = defaultdict(list)
    for r in records:
        if r["partition"] != "confirmation":
            continue
        values = [float(a["squared_error"]) for a in r.get("retired_audit", [])
                  if isinstance(a, dict) and type(a.get("squared_error")) in (int, float)]
        if values:
            retired[r["policy"]].append(float(np.mean(values)))
    if retired:
        cells.append(_cell("retired-cohort", "Retired training-cohort squared-error diagnostics (mean of per-path logged cohort means): "
                           + "; ".join(f"{p}: {_number(float(np.mean(v)))}" for p, v in retired.items())
                           + ". This is not held-out retention and these observations are not independent replicas."))
    rows = [[p, _number(v.get("learning_seconds")), _number(v.get("active_seconds"))] for p, v in summaries.items()]
    cells.append(_cell("timing", "## Timing\n\n"
        + (_table(["Fresh condition", "Online seconds", "Path active seconds"], rows) if rows else "No completed fresh timing yet.")
        + "\n\nOnline time includes selection, forecasts, fitting, replay, input preparation, eviction and compression. "
        "It excludes initialization, audits, held-out evaluation and reporting; these are charged separately. "
        "Online seconds include allocated shared preprocessing, so they need not be bounded by path active seconds."))
    timing = _timing_plot(records, readiness)
    if timing is not None:
        cells.append(timing)
    efficiency_rows = []
    inverse_labels = {"valid": "Matched",
        "target_already_met_at_initialization": "Already met at initialization",
        "target_not_reached_at_observed_endpoint": "Not reached within observed budget",
        "crossing_below_first_post_observation_checkpoint": "Below first checkpoint",
        "invalid_online_time_denominator": "Invalid online timing"}
    for name, value in analysis.get("efficiency", {}).items():
        if value is None:
            efficiency_rows.append([name, "No complete pairs", "unavailable", "unavailable", "unavailable", "unavailable", "No"])
            continue
        point = value["point"]
        ci = value["bootstrap"].get("ci") if (not value["bootstrap"]["invalid"]
            and value.get("n_pairs", 0) >= 3 and point["status"] == "valid") else None
        display = lambda k: _number(point.get(k)) + (" [" + ", ".join(_number(v) for v in ci[k]) + "]" if ci else "")
        efficiency_rows.append([name, inverse_labels.get(point["status"], point["status"].replace("_", " ")),
            display("f"), display("q"), display("S"),
            f"{value['bootstrap']['invalid']}/{value['bootstrap']['draws']}",
            "Yes (exploratory)" if value.get("qualified_saving") else "No"])
    cells.append(_cell("efficiency", "## Efficiency\n\n"
        + (_table(["Reference -> treatment", "Endpoint match", "f", "q", "S", "Unsupported draws", "Saving qualified"], efficiency_rows)
           if efficiency_rows else "No sample-equivalence evidence yet.")
        + "\n\nf is the fraction of the 100-grid reference budget saved to reach its endpoint quality; q is relative online compute "
        "to that point; S=f/q. B/D and A/C are governor comparisons; A/B and A/D use a common Replay/EWC reference. "
        "No extrapolation or smoothing is used. Any unsupported bootstrap inverse withholds an ordinary inverse interval. "
        "Matched means only that a point crossing exists. Saving qualification also requires at least three pairs, "
        "no unsupported inverse draws, at least 5% parent improvement and matched/full-budget retention checks; "
        "it is exploratory, not a retention equivalence test. These are fixed-budget comparisons, not estimates "
        "of the reference's minimum data requirement. Its own sustained crossing is shown in the detailed qualifications."))
    efficiency = _efficiency_plot(analysis)
    if efficiency is not None:
        cells.append(efficiency)
    qualifications = []
    for name, value in analysis.get("efficiency", {}).items():
        if value is None:
            continue
        point = value["point"]
        own = _reference_self_crossing(analysis, name)
        own_note = (f" Reference's own sustained crossing {_number(own.get('matching_budget'))} grids; "
                    f"treatment crossing {_number(point.get('matching_budget'))} grids."
                    if own is not None else "")
        qualifications.append(f"{name}: parent improvement {_number(point.get('parent_improvement_fraction'))}; "
            f"old RMS gap at matched budget {_number(point.get('matched_old_rms_gap'))} px, "
            f"full-budget average/end {_number(value.get('full_budget_old_average_rms_gap'))}/"
            f"{_number(value.get('full_budget_old_endpoint_rms_gap'))} px; equal-budget online ratio "
            f"{_number(value.get('equal_budget_online_time_ratio'))}. {value['bootstrap']['interval_status']}."
            + own_note)
    if qualifications:
        cells.append(_cell("efficiency-qualifications", _details("Compute and retention qualifications", "\n\n".join(qualifications))))
    primary = contrasts.get("B->D", {})
    count = primary.get("n_pairs", 0)
    outcome = (f"B -> D has {count} complete pairs; mean budget-averaged risk gain is "
               f"{_effect(primary['auc_gain'])}. " if count else "The principal B -> D comparison is not yet available. ")
    if count < 3:
        outcome += "Precision is insufficient for a persuasive interval or a success declaration. "
    elif primary["auc_gain"]["ci"][0] <= 0 <= primary["auc_gain"]["ci"][1]:
        outcome += "The paired interval includes zero; the direction of the predictive effect remains unresolved. "
    if count:
        outcome += ("Governed STM has lower mean novel budget risk in this snapshot. " if primary["auc_gain"]["mean"] > 0
                    else "Governed STM has not improved mean novel budget risk in this snapshot. ")
        gap = max(abs(primary[k]["mean"]) for k in ("old_average_rms_gap", "old_endpoint_rms_gap"))
        outcome += ("Old-panel point gaps exceed the .10-pixel working tolerance. " if gap > .10 else
                    "Old-panel point gaps are within the working tolerance, without establishing equivalence. ")
    outcome += "Interpret predictive gains alongside signed retention gaps, calibration and online cost. "
    outcome += "This is exploratory multi-comparison evidence; true neural-network estimator bias is not identified."
    saving = analysis.get("efficiency", {}).get("B->D")
    if status == "completed" and saving:
        outcome += f"\n\nEqual-budget online compute is {_number(saving.get('equal_budget_online_time_ratio'))}x the STM FD parent. "
        if saving.get("qualified_saving"):
            point = saving["point"]
            outcome += (f"The exploratory budget-relative match gives f={_number(point.get('f'))}, "
                        f"q={_number(point.get('q'))}, S={_number(point.get('S'))}. "
                        "This is not a comparison of minimum data requirements; check the reference's own crossing.")
        else:
            outcome += ("No qualified budget-relative sample-saving result over STM FD is established. "
                        "The present evidence does not justify adding this governor to STM FD.")
    else:
        outcome += (" Next: complete the prespecified paired blocks within the recorded allowance." if status != "completed" else
                    " Next: use calibration and retention diagnostics to decide whether a larger prespecified study is justified.")
    changes = snapshot.get("changes", [])
    if changes:
        cells.append(_cell("changes", "### Recorded Changes\n\n" + "\n\n".join(
            _text(v.get("reason", v.get("description", v.get("change", "See decision artifact"))))
            if isinstance(v, dict) else _text(v) for v in changes[-5:])))
    cells.append(_cell("conclusion", "## Conclusion\n\n" + outcome))
    return cells


def publish(snapshot, notebook_path, store=None):
    """Atomically publish a notebook without executing any cell or changing runs."""
    cells = build_cells(snapshot)
    path = Path(notebook_path)
    root = getattr(store, "root", None)
    if root is None and snapshot.get("artifact_root") is not None:
        root = Path(snapshot["artifact_root"])
        if not root.is_absolute():
            root = Path(__file__).resolve().parents[2] / root
    artifacts = _artifact_cell(snapshot.get("records", []), root, path)
    if artifacts is not None:
        cells.insert(-1, artifacts)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        book = nbformat.read(path, as_version=4)
        preserved = [c for c in book.cells if not owned(c)]
        book.cells = cells[:1] + preserved + cells[1:]
    else:
        book = nbformat.v4.new_notebook(cells=cells)
    nbformat.validate(book)
    data = nbformat.writes(book).encode("utf-8")
    reserve = getattr(store, "reserve", None)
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
    return dict(notebook=str(path), protocol=PROTOCOL)
