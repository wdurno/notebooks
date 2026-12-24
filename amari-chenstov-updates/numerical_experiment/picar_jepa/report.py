"""Publish a static Plan 23 notebook from progress and sealed scalar summaries.

Optional sections: coverage and timings mappings; history, curves, branches,
paired, and recordings lists of rows. Row condition and seed override unit
metadata. A completion marker describes publication, not scientific validity.
"""

import base64
from collections import defaultdict
from functools import lru_cache
from html import escape
from io import BytesIO
import json
import math
import os
from pathlib import Path
import tempfile
from urllib.parse import quote


INTRO = """# Plan 23: Predictive Representations for the PiCar

At the same probe-label budget, do executed controls improve geometry readouts
on unfamiliar layouts and distinguish different futures from a common start?

**A** untrained CNN; **B** action-masked prediction; **C** action-conditioned
prediction; **D1** frozen Qwen visual tokens; **D2** frozen pre-online student.
**Primary:** C-large vs B-large, paired. C-small and C-archive address experience
quantity and source, respectively. A/D1/D2 are references, not matched treatments.
"""

# Tie the editorial closeout to the reviewed pilot, not to future fits or smoke runs.
PILOT_AUDIT = "dce64dce832a4cfd64ad4ca9de82ba8677331524f02424cb5593709578935d21"
PILOT_FINDINGS = r"""**The model picked up a short-term action signal, but it did not reliably save labels.**

**What worked?** Starting from the same scene, we tried two different maneuvers.
Could the model match each maneuver to what the camera saw three seconds later?
With the controls, it got **58-63%** right across three training seeds. Without
them it scored **50%**. The signal was less consistent at one and five seconds.
Distinguishing two futures is useful, but it is not the same as knowing how to drive.

**Did it learn geometry more efficiently?** Only one of three fits matched the
action-blind model's 1,024-label result on blocked routes with just **128 labels**.
Another needed all 1,024, and the third never matched it. Averaged across label
budgets, frozen Qwen features and even the untrained CNN gave lower held-out
blocked-route log loss than every large JEPA fit. The seeds shared one training
corpus. These are labels for a geometry test, not driving demonstrations saved.

**What went wrong?** Very different images produced nearly identical features.
Mean feature variance was about $2 \times 10^{-9}$ in the large fits, against a
target of 1. The anti-collapse penalty (SIGReg) ended near the value for a
constant zero encoder. Effective rank looked healthy because it measures how
evenly the variation is spread, not how much variation remains. Before collecting
more data, check whether restoring that variation preserves the three-second
signal and beats the untrained CNN on geometry."""

HISTORY = {
    "train_prediction": "Train prediction loss",
    "train_sigreg": "Train SIGReg",
    "dev_prediction": "Development prediction loss",
    "dev_shuffled_prediction": "Development loss, shuffled actions",
    "effective_rank": "Effective rank",
}
UNUSABLE = {"failed", "invalid", "skipped", "unavailable", "incomplete", "nonfinite"}
PROBE_METRICS = {
    "blocked": ("log_loss", "accuracy"), "contact3": ("log_loss", "auroc"),
    "bearing": ("mae_deg",), "distance": ("mae_m",), "clearance": ("mae_m",),
    "recent_heading": ("mae_deg",),
}
COVERAGE_COUNTS = ("episodes", "transitions", "intervals", "windows", "simulated_minutes",
                   "contact_interval_seconds", "turns_8deg", "reverse_intervals")


def _read(path):
    try:
        with path.open(encoding="utf-8") as stream:
            result = json.load(stream)
        if not isinstance(result, dict):
            raise ValueError("expected a JSON object")
        return result
    except (OSError, ValueError) as exc:
        raise ValueError(f"Plan 23 report cannot read {path}: {exc}") from exc


def _mapping(value):
    return value if isinstance(value, dict) else {}


def _rows(value):
    return (row for row in value if isinstance(row, dict)) if isinstance(value, list) else ()


def _number(value):
    return type(value) in (float, int) and math.isfinite(value)


def _text(value):
    if value is None or isinstance(value, (list, dict)):
        return "-"
    if isinstance(value, float):
        return f"{value:.4g}" if _number(value) else "-"
    return str(value)


def _md(value):
    return escape(_text(value), quote=False).replace("\n", " ").translate(
        str.maketrans({ch: f"&#{ord(ch)};" for ch in "|`[]*_\\$"})
    )


def _table(headers, rows, maximum=18):
    rows = list(rows)
    if not rows:
        return "Not published yet."
    lines = [" | ".join(headers), " | ".join("---" for _ in headers)]
    lines.extend(" | ".join(map(_md, row)) for row in rows[:maximum])
    if len(rows) > maximum:
        lines.extend(("", f"Showing {maximum} of {len(rows)} rows; see the sealed summaries for the full table."))
    return "\n".join(lines)


def _items(values):
    return "; ".join(f"{key.replace('_', ' ')}: {_text(value)}" for key, value in values.items()
                     if value is not None and not isinstance(value, (list, dict))) or "-"


def _load(root):
    progress_path = root / "progress.json"
    progress = _read(progress_path) if progress_path.exists() else {}
    units, pending = [], 0
    for directory in sorted((root / "units").glob("*")):
        if directory.is_symlink() or not directory.is_dir():
            continue
        if not (directory / "COMPLETED").is_file():
            pending += 1
            continue
        summary = _read(directory / "summary.json")
        meta = {**summary, **_mapping(summary.get("metadata"))}
        meta.setdefault("key", directory.name)
        meta.setdefault("status", "sealed")
        units.append((directory, meta, summary))
    completed = progress.get("completed")
    order = {key: i for i, key in enumerate(completed) if isinstance(key, str)} if isinstance(completed, list) else {}
    units.sort(key=lambda unit: (order.get(_text(unit[1]["key"]), math.inf), _text(unit[1].get("completed_at", ""))))
    return progress, units, pending


def _series(units, section):
    for _, meta, summary in units:
        if _text(meta["status"]).lower() in UNUSABLE:
            continue
        for row in _rows(summary.get(section)):
            if _text(row.get("status")).lower() not in UNUSABLE:
                yield {**{key: meta.get(key) for key in ("kind", "key", "condition", "seed", "phase")}, **row}


def _label(row):
    condition, key = row.get("condition"), row.get("key")
    if condition in ("B", "C") and isinstance(key, str):
        for budget in ("large", "small", "archive"):
            if budget in key.lower().replace("_", "-").split("-"):
                condition = f"{condition}-{budget}"
                break
        if row.get("phase") == "1C" and key.startswith(("calibration-", "dev-probe-")):
            condition = f"{condition}, width {key.rsplit('-', 1)[-1]}"
    condition = _text(condition or key)
    return f"{condition} (seed {_text(row['seed'])})" if row.get("seed") is not None else condition


def _progress(progress, units, pending):
    fields = ("phase", "operation", "status", "elapsed_hours", "cap_hours", "forecast_hours", "completed")
    headers = ("Phase", "Operation", "Status", "Charged (h)", "Cap (h)", "Forecast (h)", "Reported complete")
    values = [progress.get(k) for k in fields]
    if isinstance(values[-1], (list, dict)):
        values[-1] = len(values[-1])
    parts = [_table(headers, (values,)) if progress else "Progress not published yet.",
             f"**{len(units)} sealed units; {pending} unsealed units omitted.**"]
    warnings = progress.get("warnings", [])
    if isinstance(warnings, str):
        warnings = [warnings]
    elif isinstance(warnings, dict):
        warnings = [f"{key}: {_text(value)}" for key, value in warnings.items()]
    if isinstance(warnings, list):
        parts.extend(f"**Warning:** {_md(_items(warning) if isinstance(warning, dict) else warning)}"
                     for warning in warnings[:8])
        if len(warnings) > 8:
            parts.append(f"See progress.json for {len(warnings) - 8} additional warnings.")
    timings = [(k, _items(v) if isinstance(v, dict) else v) for k, v in _mapping(progress.get("forecast")).items()]
    shard_seconds = defaultdict(float)
    for _, meta, summary in units:
        values = _mapping(summary.get("timings", summary.get("timing")))
        if _number(summary.get("seconds")):
            values = {**values, "measured seconds": summary["seconds"]}
        if _number(summary.get("active_seconds")):
            if meta.get("kind") == "data" and summary.get("panel"):
                shard_seconds[summary["panel"]] += summary["active_seconds"]
            else:
                values = {**values, "active seconds": summary["active_seconds"]}
        if values:
            timings.append((meta["key"], _items(values)))
    timings.extend((panel, f"active shard seconds: {seconds:.4g}") for panel, seconds in shard_seconds.items())
    if timings:
        parts.append("### Timing and Allocation\n\n" + _table(("Stage / unit", "Forecast or measured timing"), timings))
    parts.append("### Sealed Units\n\n" + _table(
        ("Unit", "Kind", "Condition", "Seed", "Status"),
        ([meta.get(key) for key in ("key", "kind", "condition", "seed", "status")] for _, meta, _ in units),
    ))
    return "\n\n".join(parts)


def _coverage(units):
    def describe(values):
        totals = _items(values)
        sources = _items(_mapping(values.get("source_counts")))
        items = [totals] if totals != "-" else []
        if sources != "-":
            items.append(f"source intervals ({sources})")
        return "; ".join(items) or "-"

    rows = []
    shards = defaultdict(lambda: defaultdict(float))
    for _, meta, summary in units:
        panel = summary.get("panel")
        if isinstance(panel, str) and meta.get("kind") == "data" and _number(summary.get("transitions")):
            counts = shards[panel]
            counts["shards"] += 1
            for key in COVERAGE_COUNTS:
                if _number(summary.get(key)):
                    counts[key] += summary[key]
            if _number(summary.get("layouts")):
                counts["layout counts across shards (not deduplicated)"] += summary["layouts"]
            continue
        coverage = summary.get("coverage", summary.get("data"))
        if isinstance(coverage, dict):
            overall = describe(coverage)
            if overall != "-":
                rows.append((meta["key"], "All", overall))
            rows.extend((meta["key"], key, describe(value)) for key, value in coverage.items()
                        if isinstance(value, dict) and key not in ("source_counts", "maneuvers"))
        else:
            rows.extend((meta["key"], row.get("split", row.get("source")),
                         describe({k: v for k, v in row.items() if k not in ("split", "source")})) for row in _rows(coverage))
        counts = {k: summary[k] for k in (*COVERAGE_COUNTS, "layouts", "steps", "batch_size", "probe_fit_points", "probe_test_points")
                  if _number(summary.get(k))}
        if counts:
            rows.append((meta["key"], "Other counters" if coverage else "All", _items(counts)))
    panels = [("Sealed data shards", panel, _items(counts)) for panel, counts in shards.items()]
    return _table(("Unit", "Split / source", "Coverage"), panels + rows)


@lru_cache(maxsize=16)
def _png(panels, log_x):
    """Reuse unchanged plots across progress-only publications in one process."""
    from matplotlib import rcParams
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    columns = min(len(panels), 2)
    rows = math.ceil(len(panels) / columns)
    figure = Figure(figsize=(4.5 * columns, 2.75 * rows), tight_layout=True)
    canvas = FigureCanvasAgg(figure)
    axes = list(figure.subplots(rows, columns, squeeze=False).flat)
    colors = rcParams["axes.prop_cycle"].by_key()["color"]
    keys = list(dict.fromkeys(key for *_, series in panels for key, _ in series))
    for axis, (title, xlabel, series) in zip(axes, panels):
        for (unit, label), points in series:
            baseline = label.endswith(" prevalence baseline")
            peer = (unit, label.removesuffix(" prevalence baseline"))
            color = colors[keys.index(peer if peer in keys else (unit, label)) % len(colors)]
            axis.plot(*zip(*points), label=label, color=color,
                      linestyle="--" if baseline else "-", marker=".", markersize=4)
        axis.set(title=title, xlabel=xlabel)
        axis.grid(alpha=0.25)
        if log_x:
            axis.set_xscale("log", base=2)
            ticks = sorted({x for _, points in series for x, _ in points})
            axis.set_xticks(ticks, labels=ticks)
        axis.legend(fontsize="x-small")
    for axis in axes[len(panels):]:
        axis.set_visible(False)
    with BytesIO() as buffer:
        canvas.print_png(buffer)
        return base64.b64encode(buffer.getvalue()).decode("ascii")


def _plot(nb, identifier, panels, *, log_x=False):
    data = tuple((title, xlabel, tuple((key, tuple(sorted(points))) for key, points in series.items()))
                 for title, xlabel, series in panels)
    filename = identifier + ".png"
    title = "; ".join(title for title, _, _ in panels)
    return nb.new_markdown_cell(f"![{_md(title)}](attachment:{filename})", id=identifier,
                                attachments={filename: {"image/png": _png(data, log_x)}})


def _training(units):
    history = list(_series(units, "history"))
    panels = []
    for x, label in (("step", "Optimizer updates"), ("distinct_experience", "Distinct experience (intervals)")):
        for metric, name in HISTORY.items():
            series = defaultdict(list)
            for row in history:
                if _number(row.get(x)) and _number(row.get(metric)):
                    series[(_text(row["key"]), _label(row))].append((row[x], row[metric]))
            if series:
                panels.append((name, label, series))
    return panels


def _health(units):
    rows = []
    for _, meta, summary in units:
        if _text(meta["status"]).lower() in UNUSABLE:
            continue
        history = [row for row in _rows(summary.get("history")) if _number(row.get("step"))]
        if not history:
            continue
        latest = max(history, key=lambda row: row["step"])
        spectrum = latest.get("eigenvalues")
        bounds = None
        if isinstance(spectrum, list) and spectrum and all(map(_number, spectrum)):
            bounds = f"{min(spectrum):.4g} to {max(spectrum):.4g}"
        rows.append((meta["key"], summary.get("width"), latest["step"], latest.get("effective_rank"),
                     latest.get("variance_min"), bounds, summary.get("peak_vram_bytes")))
    return _table(("Fit", "Width", "Update", "Effective rank", "Minimum feature variance", "Eigenvalue range", "Peak VRAM (B)"), rows)


def _probe_rows(units):
    yield from _series(units, "curves")
    for _, meta, summary in units:
        if _text(meta["status"]).lower() in UNUSABLE:
            continue
        probe = summary.get("probe", summary.get("development_probe", summary.get("probes", summary)))
        identity = {key: meta.get(key) for key in ("key", "condition", "seed", "phase")}
        for row in _rows(_mapping(probe).get("rows")):
            for target, metrics in PROBE_METRICS.items():
                data = _mapping(row.get(target))
                common = {**identity, "labels": row.get("budget"), "target": target}
                views = {"all": data, **_mapping(data.get("visibility")), **_mapping(data.get("strata"))}
                for view, values in views.items():
                    values = _mapping(values)
                    for metric in (*metrics, "prevalence_log_loss"):
                        if metric in values:
                            yield {**common, "metric": metric, "view": view, "value": values[metric],
                                   "n_layouts": values.get("layouts"), "n_examples": values.get("n"),
                                   "positives": values.get("positives")}


def _probes(units, *, development=False):
    groups = defaultdict(lambda: defaultdict(list))
    counts = {}
    for row in _probe_rows(units):
        if (row.get("phase") == "1C" or _text(row.get("key")).startswith("dev-probe-")) != development:
            continue
        budget, target, metric, value = (row.get(key) for key in ("labels", "target", "metric", "value"))
        if not (isinstance(target, str) and isinstance(metric, str) and _number(budget) and budget > 0):
            continue
        view, label = row.get("view", "all"), _label(row)
        baseline = metric == "prevalence_log_loss"
        if view == "all" and _number(value):
            name = label + " prevalence baseline" if baseline else label
            groups[target, "log_loss" if baseline else metric][(_text(row["key"]), name)].append((budget, value))
        if not baseline and (view != "all" or row.get("n_layouts") is not None or not _number(value)):
            key = (label, target, metric, view)
            if key not in counts or budget >= counts[key][0]:
                counts[key] = (budget, value, row.get("n_layouts"), row.get("n_examples"), row.get("positives"),
                               row.get("status", "undefined" if not _number(value) else None))
    keys = sorted(groups, key=lambda key: (key != ("blocked", "log_loss"), key))
    panels = [(f"{target.replace('_', ' ')}: {metric.replace('_', ' ')}", "Labeled examples", groups[target, metric])
              for target, metric in keys]
    return panels, counts


def _branches(units):
    def ratio(estimate, *, signed=False):
        estimate = _mapping(estimate)
        value = estimate.get("mean")
        if not _number(value):
            return None
        interval = estimate.get("ci95")
        text = f"{value:+.1%}" if signed else f"{value:.1%}"
        if isinstance(interval, list) and len(interval) == 2 and all(map(_number, interval)):
            text += f" [{interval[0]:.1%}, {interval[1]:.1%}]"
        return text

    def coverage(row, name):
        return f"{_text(row.get(f'eligible_{name}'))} / {_text(row.get(f'total_{name}'))}"

    native, outcomes = [], {}
    for _, meta, summary in units:
        if _text(meta["status"]).lower() in UNUSABLE:
            continue
        result = _mapping(summary.get("branches"))
        for key, row in _mapping(result.get("horizons")).items():
            if not isinstance(row, dict) or not key.isdecimal():
                continue
            label = _label(meta)
            panel = summary.get("panel") or _text(meta["key"]).partition("-")[2].partition("-")[0]
            native.append((int(key), panel, label, *(ratio(row.get(k)) for k in ("match", "permuted_match", "no_motion_match")),
                           ratio(row.get("match_minus_permuted"), signed=True), coverage(row, "pairs"), coverage(row, "layouts")))
            outcome = (int(key), panel, row.get("physically_distinct_pairs"), _items(_mapping(row.get("early_end_counts"))),
                       _items(_mapping(row.get("first_contact_counts"))))
            outcomes.setdefault(outcome, None)
    if native:
        return (_table(("Horizon (s)", "Panel", "Fit", "Match", "Permuted", "No motion", "Match - permuted",
                        "Eligible / total pairs", "Eligible / total layouts"), sorted(native, key=lambda row: (row[1], row[0])))
                + "\n\n" + _table(("Horizon (s)", "Panel", "Physically distinct pairs", "Early ends", "First contacts"),
                                    sorted(outcomes, key=lambda row: (row[1], row[0]))))

    rows = []
    for row in _series(units, "branches"):
        fraction = row.get("match_fraction")
        rate = f"{fraction:.1%}" if _number(fraction) else None
        rows.append((row.get("horizon_seconds"), _label(row), row.get("variant"), rate,
                     f"{_text(row.get('eligible_pairs'))} / {_text(row.get('total_pairs'))}",
                     _items(_mapping(row.get("early_ends"))), _items(_mapping(row.get("contacts")))))
    rows.sort(key=lambda row: row[0] if _number(row[0]) else math.inf)
    return _table(("Horizon (s)", "Condition", "Variant", "Match", "Eligible / total pairs", "Early ends", "First contacts"), rows)


def _paired(units):
    def describe(row):
        ci = (row.get("ci_low"), row.get("ci_high"))
        return (_label(row), row.get("comparison"), row.get("metric"), row.get("difference"),
                f"[{_text(ci[0])}, {_text(ci[1])}]" if all(map(_number, ci)) else None,
                row.get("n_layouts"), row.get("note"))

    rows = list(_series(units, "paired"))
    for _, meta, summary in units:
        if _text(meta["status"]).lower() in UNUSABLE:
            continue
        pairs = _mapping(summary.get("comparisons", summary.get("paired", summary)))
        if "mean_blocked_log_loss_difference" in pairs:
            pairs = {summary.get("comparison", "Candidate - reference"): pairs}
        for name, pair in pairs.items():
            if not isinstance(pair, dict) or "mean_blocked_log_loss_difference" not in pair:
                continue
            result = _mapping(pair["mean_blocked_log_loss_difference"])
            interval = result.get("ci95")
            low, high = interval if isinstance(interval, list) and len(interval) == 2 else (None, None)
            crossing = _mapping(pair.get("crossing"))
            parts = []
            for role in ("candidate", "reference"):
                entry = _mapping(crossing.get(role))
                if entry:
                    amount = f"{entry['budget']} labels" if _number(entry.get("budget")) else _text(entry.get("status"))
                    parts.append(f"{role}: {amount}")
            goal = _text(crossing.get("reference_budget"))
            note = f"Measured crossings vs reference at {goal} labels: {'; '.join(parts)}" if parts else None
            rows.append({**meta, "comparison": name, "metric": "Mean blocked log loss", "difference": result.get("mean"),
                         "ci_low": low, "ci_high": high, "n_layouts": result.get("layouts"), "note": note})
    return _table(("Unit / fit", "Comparison", "Measure", "Difference", "95% interval", "Layouts", "Interpretation"),
                  map(describe, rows))


def _conclusions(units):
    for _, meta, summary in units:
        if meta["key"] != "final-audit" or _text(meta["status"]).lower() in UNUSABLE:
            continue
        conclusions = summary.get("conclusions")
        if isinstance(conclusions, list):
            return "\n".join(f"- {_md(note)}" for note in conclusions if isinstance(note, str) and note.strip())
    return ""


def _recordings(root, notebook, units):
    links = []
    for directory, _, summary in units:
        for row in _rows(summary.get("recordings")):
            value = row.get("path")
            if not isinstance(value, str) or Path(value).is_absolute():
                continue
            for parent in (directory, root):
                path = (parent / value).resolve()
                if path.is_relative_to(root) and path.is_file():
                    relative = quote(os.path.relpath(path, notebook.parent))
                    label = _md(row.get("label", path.name))
                    links.append(f'<li><a href="{relative}">{label}</a></li>')
                    break
    if not links:
        return ""
    return "<details><summary>Saved simulator recordings</summary><ul>" + "".join(links[:8]) + "</ul></details>"


def render(root, notebook):
    """Atomically replace the generated notebook without mutating run artifacts."""
    import nbformat

    root, output = Path(root).resolve(), Path(notebook)
    target = output.resolve()
    if (output.suffix != ".ipynb" or output.is_symlink() or target.is_relative_to(root / "units")
            or any((parent / "COMPLETED").exists() for parent in target.parents)):
        raise ValueError(f"Plan 23 report cannot publish to {output}")
    progress, units, pending = _load(root)
    new = nbformat.v4
    cells = []

    def section(key, title, body):
        cells.append(new.new_markdown_cell(f"## {title}\n\n{body}", id=f"plan23-{key}"))

    cells.append(new.new_markdown_cell(INTRO, id="plan23-intro"))
    section("progress", "Progress", _progress(progress, units, pending))
    section("coverage", "Data Coverage", _coverage(units))
    training = _training(units)
    section("training", "Representation Training", "Traces shown separately by fit; lower prediction loss is not evidence of useful geometry.\n\n"
            + _health(units)
            if training else "No sealed training traces yet.")
    if training:
        cells.append(_plot(new, "plan23-training-curves", training))
    development, _ = _probes(units, development=True)
    if development:
        section("development", "Development Calibration", "Width selection uses development layouts only. These curves do not enter the final probe comparison.")
        cells.append(_plot(new, "plan23-development-probe", development[:1], log_x=True))
    probes, counts = _probes(units)
    section("probes", "Frozen Geometry Probes", "Primary: held-out blocked-route log loss (lower is better)."
            if probes else "No sealed probe learning curves yet.")
    for i in range(0, len(probes), 4):
        cells.append(_plot(new, f"plan23-probe-curves-{i // 4}", probes[i:i + 4], log_x=True))
    if counts:
        section("probe-counts", "Probe Coverage", "Largest reported budget per readout and panel.\n\n" + _table(
            ("Condition", "Target", "Metric", "Panel", "Labels", "Value", "Test layouts", "Test examples", "Positives", "Status"),
            ((*key, *values) for key, values in counts.items()), maximum=18))
    section("branches", "Branch Futures", _branches(units) + "\n\nChance / action-blind reference: **50%**. "
            "Match rates use eligible pairs only, averaged by layout; brackets show 95% intervals conditional on the fits. "
            "Contacts include early ends when reported. Branches use simulator snapshots, not extra training experience.")
    section("paired", "Paired Interpretation", _paired(units) + "\n\nUse matched layouts and report seeds separately. "
            "Perception, action sensitivity and label efficiency are distinct findings. Label crossings, when reported, are measured and sustained; "
            "they do not establish demonstrations saved or autonomous navigation.")
    conclusions = _conclusions(units)
    if conclusions:
        section("conclusions", "Final Audit Conclusions", conclusions)
    recordings = _recordings(root, target, units)
    if recordings:
        cells.append(new.new_markdown_cell(recordings, id="plan23-recordings"))
    for directory, meta, _ in units:
        if directory.name == "final-audit" and meta["status"] == "passed":
            receipt = directory / "COMPLETED"
            if receipt.stat().st_size and _read(receipt).get("manifest_sha256") == PILOT_AUDIT:
                section("findings", "What We Learned", PILOT_FINDINGS)

    book = new.new_notebook(cells=cells)
    nbformat.validate(book)
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".plan23-report-", suffix=".ipynb", dir=output.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            nbformat.write(book, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, output)
    finally:
        Path(name).unlink(missing_ok=True)
    return output
