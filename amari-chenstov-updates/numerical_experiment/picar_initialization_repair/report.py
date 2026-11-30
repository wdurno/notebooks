"""Bounded, artifact-only Plan 19 Fix 7 reporting.

Only COMPLETED unit summaries supply scientific results. Progress is an
operational preview, never a substitute for sealed evidence. No checkpoints,
models, numerical experiment modules, or video payloads are opened here.
"""

from __future__ import annotations

from collections import defaultdict
import base64
import copy
import hashlib
import html
import io
import json
import math
import os
from pathlib import Path
import tempfile
from urllib.parse import quote


VERSION = "plan19-incumbent-fix7-v1"
_TAG = "plan19_phase3_fix7"
DEFAULT_NOTEBOOK = Path(__file__).resolve().parents[1] / "picar/plan19_results.ipynb"
OPERATIONS = {"software", "original_dataset", "restoration", "parity_rollouts", "teacher_audit", "teacher_rollout", "collection",
              "distillation_features", "distillation", "development", "selection",
              "fresh", "features", "initial_fit", "initial_archive", "final_audit"}
CONDITIONS = ("I", "U", "G")
ENVIRONMENTS = ("initial_A", "moderate_A")
COLORS = {"I": "#60666c", "U": "#147d83", "G": "#b44464"}
PROTOCOL_LABELS = {"adam001-12": "Initial fit", "retention-repair-adam0003-24": "Retention repair",
                   "direction-repair-adam0003-60": "Directional repair",
                   "stable-batch64-adam0001-120": "Larger-batch fit",
                   "incumbent": "Untouched"}
MAX_JSON_BYTES = 8 * 1024 * 1024
MAX_PROGRESS_BYTES = 2 * 1024 * 1024
MAX_TOTAL_BYTES = 64 * 1024 * 1024
MAX_HISTORY_BYTES = 64 * 1024 * 1024
MAX_UNITS = 256
MAX_SCAN_DIRS = 1024
MAX_ROWS = 20_000


class ArtifactError(ValueError):
    """An incompatible, unsafe, or out-of-bounds reporting artifact."""


def _require(condition, message):
    if not condition:
        raise ArtifactError("Fix 7: " + message)


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _mapping(value):
    return value if isinstance(value, dict) else {}


def _safe(path):
    return not any(p.is_symlink() for p in (path, *path.parents))


def _read(path, limit):
    _require(_safe(path) and path.is_file(), f"missing/nonregular artifact: {path}")
    _require(path.stat().st_size <= limit, f"artifact exceeds size bound: {path}")
    with path.open("rb") as handle:
        data = handle.read(limit + 1)
    _require(len(data) <= limit, f"artifact exceeds size bound: {path}")
    return data


def _json(data, context):
    def invalid(value):
        raise ArtifactError(f"Fix 7: nonfinite JSON in {context}: {value}")

    try:
        value = json.loads(data, parse_constant=invalid)
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise ArtifactError(f"Fix 7: invalid JSON: {context}: {exc}") from exc
    _require(isinstance(value, dict), f"JSON object required: {context}")
    return value


def _bounded(value):
    remaining = 300_000

    def visit(item, depth=0):
        nonlocal remaining
        remaining -= 1
        _require(remaining >= 0 and depth <= 24, "summary complexity bound exceeded")
        if isinstance(item, dict):
            for child in item.values():
                visit(child, depth + 1)
        elif isinstance(item, list):
            _require(len(item) <= MAX_ROWS, "summary array bound exceeded")
            for child in item:
                visit(child, depth + 1)
        else:
            _require(item is None or type(item) is bool or isinstance(item, str) or _number(item),
                     "nonfinite or nonscalar summary value")

    visit(value)


def _rows(value, context):
    _require(isinstance(value, list) and len(value) <= MAX_ROWS
             and all(isinstance(row, dict) for row in value), f"{context} must be a bounded object list")
    return value


def _version(value):
    if "schema_version" in value:
        _require(type(value["schema_version"]) is int and value["schema_version"] == 1,
                 "schema_version must be 1")
    if "version" in value:
        _require(value["version"] == VERSION, "version mismatch")


def _metric(row, split, group="all", metric="kl"):
    """Accept flat scalar curves and split/group dictionaries, without inference."""
    split_row = _mapping(row.get(split))
    if group == "all":
        values = (row.get(f"{split}_{metric}"), split_row.get(metric))
    else:
        values = (row.get(f"{split}_{group}_{metric}"), row.get(f"{group}_{split}_{metric}"),
                  split_row.get(f"{group}_{metric}"),
                  _mapping(split_row.get(group)).get(metric),
                  _mapping(_mapping(row.get(group)).get(split)).get(metric))
    return next((v for v in values if _number(v)), None)


def _episodes(summary):
    """Panels are authoritative when the campaign also saves a flat copy."""
    if "evaluations" not in summary:
        return _rows(summary.get("episodes", []), "episodes")
    return [{**episode, "environment": episode.get("environment", panel.get("environment"))}
            for panel in _rows(summary["evaluations"], "evaluations")
            for episode in _rows(panel.get("episodes", []), "evaluation.episodes")]


def _validate(summary):
    _version(summary)
    _require(summary.get("operation") in OPERATIONS, "unsupported operation")
    settings = summary.get("settings")
    _require(isinstance(settings, dict), "settings must be an object")
    _require(settings.get("condition") in (None, *CONDITIONS), "unknown condition")
    _require(settings.get("phase") in (None, "development", "fresh"), "unknown phase")
    _require(isinstance(summary.get("protocol", {}), dict), "protocol must be an object")
    if "active_seconds" in summary:
        _require(_number(summary["active_seconds"]) and summary["active_seconds"] >= 0,
                 "active_seconds must be finite and nonnegative")
    if summary["operation"] == "distillation":
        curves = _rows(summary.get("curves"), "distillation.curves")
        _require(bool(curves), "sealed distillation requires curves")
        for row in curves:
            _require(_number(row.get("epoch")) and row["epoch"] >= 0,
                     "distillation curves require a finite epoch")
            _require(all(_metric(row, split) is not None for split in ("train", "validation")),
                     "distillation curves require train/validation KL")
    episodes = _episodes(summary)
    if summary["operation"] in {"parity_rollouts", "development", "fresh"}:
        _require(settings.get("condition") in CONDITIONS, "rollout condition required")
        for episode in episodes:
            _require(episode.get("environment", summary.get("environment")) in ENVIRONMENTS,
                     "rollout environment must be initial_A or moderate_A")
            _require(_number(episode.get("raw_return")), "rollout raw_return must be finite")
            _require(type(episode.get("success")) is bool, "rollout success must be Boolean")


def load_report(root):
    """Read root progress and sealed units only; absent roots remain absent."""
    root = Path(root)
    _require(_safe(root) and (not root.exists() or root.is_dir()), "invalid campaign root")
    total = 0

    def read(path, limit=MAX_JSON_BYTES):
        nonlocal total
        data = _read(path, limit)
        total += len(data)
        _require(total <= MAX_TOTAL_BYTES, "total scalar JSON bound exceeded")
        value = _json(data, path)
        _bounded(value)
        return value

    progress = read(root / "progress.json", MAX_PROGRESS_BYTES) if (root / "progress.json").exists() else {}
    _version(progress)
    _require(isinstance(progress.get("protocol", {}), dict), "progress protocol must be an object")
    forecast_path = root / "agent_forecast.json"
    if forecast_path.exists() and progress.get("status") != "completed":
        estimate = read(forecast_path, 16_384)
        at, bounds = estimate.get("charged_seconds_at_estimate"), estimate.get("remaining_hours")
        _require(_number(at) and at >= 0 and isinstance(bounds, list) and len(bounds) == 2
                 and all(_number(v) and v >= 0 for v in bounds) and bounds[0] <= bounds[1],
                 "invalid operational forecast")
        charged = progress.get("charged_seconds")
        if _number(charged) and charged >= at:
            spent = (charged - at) / 3600
            progress["forecast"] = {"remaining_hours": [max(0., v-spent) for v in bounds],
                                    "basis": estimate.get("basis"), "charged_seconds_at_estimate": at}
    units, pending = [], []
    directory = root / "units"
    if directory.exists():
        _require(_safe(directory) and directory.is_dir(), "invalid units directory")
        children = []
        for child in directory.iterdir():
            children.append(child)
            _require(len(children) <= MAX_SCAN_DIRS, "unit scan bound exceeded")
        for child in sorted(children):
            _require(not child.is_symlink(), "symlinked unit")
            if not child.is_dir():
                continue
            _require(len(units) + len(pending) < MAX_UNITS, "unit limit exceeded")
            marker = child / "COMPLETED"
            if not marker.exists():
                pending.append(child.name)
                continue
            _require(_safe(marker) and marker.is_file(), "invalid completion marker")
            summary = read(child / "summary.json")
            _validate(summary)
            units.append({"name": child.name, "path": str(child.resolve()), "summary": summary})
    reuse_path = root / "reused_units.json"
    if reuse_path.exists():
        reuse = read(reuse_path)
        for row in _rows(reuse.get("units"), "reused units"):
            _require(len(units) < MAX_UNITS, "unit limit exceeded")
            path = Path(row["path"])
            data = _read(path / "summary.json", MAX_JSON_BYTES)
            _require(hashlib.sha256(data).hexdigest() == row["receipt"]["summary_sha256"]
                     and hashlib.sha256(_read(path / "COMPLETED", 16_384)).hexdigest()
                     == row["receipt"]["completion_sha256"], "reused unit seal changed")
            total += len(data)
            _require(total <= MAX_TOTAL_BYTES, "total scalar JSON bound exceeded")
            summary = _json(data, path)
            _bounded(summary)
            _validate(summary)
            units.append({"name": path.name, "path": str(path.resolve()), "summary": summary})
    complete = (progress.get("status") == "completed" and bool(units) and not pending
                and progress.get("completed_units") == progress.get("planned_units") == len(units))
    probe = None
    probe_root = root / "diagnostics/language-probe-v1"
    probe_receipt = _mapping(_mapping(progress.get("handoff_review")).get("language_probe"))
    if not (probe_root / "COMPLETED").exists() and probe_receipt:
        probe_root = Path(probe_receipt["unit"])
    if (probe_root / "COMPLETED").is_file():
        _require(_safe(probe_root / "COMPLETED"), "invalid language-probe marker")
        if probe_receipt:
            _require(hashlib.sha256(_read(probe_root / "COMPLETED", 16_384)).hexdigest()
                     == probe_receipt["completion_sha256"]
                     and hashlib.sha256(_read(probe_root / "summary.json", MAX_JSON_BYTES)).hexdigest()
                     == probe_receipt["summary_sha256"], "reviewed probe seal changed")
        probe = read(probe_root / "summary.json")
        _require(probe.get("version") == "fix7-fixed-image-language-probe-v1"
                 and probe.get("probe_metric_schema_version") == 1 and probe.get("status") == "completed"
                 and probe.get("new_training_observations") == 0, "incompatible language probe")
        probe_rows = _rows(probe.get("rows"), "language probe rows")
        _require(bool(probe_rows) and probe.get("row_count") == len(probe_rows), "incomplete language probe")
        groups = defaultdict(list)
        for row in probe_rows:
            _require(row.get("condition") in CONDITIONS and row.get("cue") in {"none", "left", "right", "straighten"}
                     and _number(row.get("steer_degrees")) and row.get("validation") is True
                     and row.get("origin") == "original" and row.get("representation_unchanged") is True,
                     "invalid fixed-image language response")
            groups[(row.get("candidate"), row.get("history_id"))].append(row)
        for rows in groups.values():
            _require(len(rows) == 4 and {r["cue"] for r in rows} == {"none", "left", "right", "straighten"}
                     and len({r.get("covariates_sha256") for r in rows}) == 1,
                     "language probe changes covariates or omits a cue")
    return {"root": str(root.resolve()), "progress": progress, "units": units,
            "pending": pending, "complete": complete, "language_probe": probe,
            "language_probe_root": str(probe_root.resolve()) if probe else None}


def _shown(value):
    if value is None:
        return "Unavailable"
    if type(value) is float:
        return f"{value:.4g}"
    if isinstance(value, (dict, list)):
        return f"{len(value)} fields; see artifact" if isinstance(value, dict) else f"{len(value)} entries; see artifact"
    value = str(value)
    return value if len(value) <= 220 else value[:217] + "..."


def _html(markup, plain):
    return {"output_type": "display_data", "metadata": {},
            "data": {"text/html": markup, "text/plain": plain}}


def _table(rows, title, note=""):
    columns = list(dict.fromkeys(k for row in rows for k in row))
    esc = lambda v: html.escape(_shown(v), quote=True)
    markup = f"<h4>{html.escape(title)}</h4><p>{html.escape(note)}</p><div style='overflow-x:auto'><table>"
    markup += "<thead><tr>" + "".join(f"<th>{esc(c)}</th>" for c in columns) + "</tr></thead><tbody>"
    markup += "".join("<tr>" + "".join(f"<td>{esc(row.get(c))}</td>" for c in columns) + "</tr>" for row in rows)
    markup += "</tbody></table></div>"
    plain = title + "\n" + note + "\n" + "\n".join(
        "; ".join(f"{key}: {_shown(value)}" for key, value in row.items()) for row in rows)
    return _html(markup, plain)


def _collapsed(outputs, title):
    return _html("<details><summary>" + html.escape(title) + "</summary>"
                 + "".join(o["data"].get("text/html", "") for o in outputs) + "</details>",
                 title + "\n" + "\n".join(o["data"].get("text/plain", "") for o in outputs))


def _figure(figure, caption):
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=110)
    return {"output_type": "display_data", "metadata": {},
            "data": {"image/png": base64.b64encode(buffer.getvalue()).decode("ascii"), "text/plain": caption}}


def progress_outputs(snapshot):
    progress = snapshot["progress"]
    active = _mapping(progress.get("active_progress"))
    settings = _mapping(active.get("settings"))
    forecast = progress.get("forecast")
    if isinstance(forecast, dict):
        hours = forecast.get("remaining_hours")
        forecast = ("--".join(_shown(v) for v in hours) + " h" if isinstance(hours, list) and len(hours) == 2
                    else forecast.get("reason", forecast.get("remaining_hours")))
    seconds = progress.get("charged_seconds", progress.get("active_seconds"))
    row = {"Status": progress.get("status", "Not started / incomplete"),
           "Stage": progress.get("stage", "Not started"),
           "Units": f"{progress.get('completed_units', len(snapshot['units']))} / {progress.get('planned_units', '?')}",
           "Active hours": seconds / 3600 if _number(seconds) else None,
           "Remaining forecast": forecast}
    detail = {"Condition": active.get("condition", settings.get("condition")),
              "Usable histories": active.get("records", active.get("histories"))}
    if active.get("stage") == "evaluate":
        preview = active.get("evaluation_preview", [])
        detail["Scored episodes"] = sum(p.get("episodes", 0) for p in preview)
    elif "epoch" in active:
        detail["Fitting epoch / allowance"] = f"{_shown(active['epoch'])} / {_shown(active.get('total'))}"
        detail["Fitting exposures"] = active.get("exposures")
    elif "total" in active:
        detail["Active step / target"] = f"{_shown(active.get('n'))} / {_shown(active.get('total'))}"
    reason = progress.get("pause_status", progress.get("pause_reason"))
    if reason:
        detail["Pause"] = reason
    outputs = [_table([{k: v for k, v in row.items() if v is not None}], "Fix 7 Progress",
                   "Operational preview; unsealed values are excluded from results. "
                   f"{len(snapshot['units'])} sealed units; {len(snapshot['pending'])} incomplete units.")]
    if any(v is not None for v in detail.values()):
        outputs.append(_table([{k: v for k, v in detail.items() if v is not None}], "Active unit"))
    return outputs


def settings_rows(snapshot=None):
    return [{"Condition": "I: Incumbent", "Starting state": "Untouched saved pre-online initialization",
             "Offline fitting": "None", "New collection guidance": "None"},
            {"Condition": "U: Uncoached continuation", "Starting state": "Verified copy of I",
             "Offline fitting": "Original + new uncoached histories", "New collection guidance": "0"},
            {"Condition": "G: Coached continuation", "Starting state": "Same verified copy of I",
             "Offline fitting": "Original + new coached histories", "New collection guidance": "0.5 availability"}]


def readiness_rows(snapshot):
    """Observed parity and admission receipts, not inferred acceptance gates."""
    rows = []
    for unit in snapshot["units"]:
        summary, settings = unit["summary"], unit["summary"]["settings"]
        operation = summary["operation"]
        if operation == "restoration":
            errors = []
            for name in ("feature", "actor", "probability", "control", "no_cue"):
                values = [r.get(name + "_max_error") for r in summary.get("rows", []) if isinstance(r, dict)]
                values += [summary.get(name + "_max_error")]
                values = [v for v in values if _number(v)]
                if values:
                    errors.append(f"{name} max={max(values):.4g}")
            status = "Passed" if summary.get("passed") is True else "Failed" if summary.get("passed") is False else "Not recorded"
            rows.append({"Check": "Saved-output / no-cue parity", "Condition": "I", "Status": status,
                         "Evidence": "; ".join(errors) or "See sealed receipt", "Unit": unit["name"]})
        elif operation == "parity_rollouts":
            interface = settings.get("interface", summary.get("interface", "unrecorded"))
            for environment in ENVIRONMENTS:
                episodes = [e for e in _episodes(summary) if e.get("environment", summary.get("environment")) == environment]
                if episodes:
                    rows.append({"Check": f"Real-time parity / {interface}", "Condition": "I", "Status": "Observed, not numerical parity",
                                 "Evidence": f"{environment}: return={sum(e['raw_return'] for e in episodes)/len(episodes):.4g}; "
                                             f"successes={sum(e['success'] for e in episodes)}/{len(episodes)}",
                                 "Unit": unit["name"]})
        elif operation == "teacher_audit":
            prompt = settings.get("prompt", summary.get("prompt"))
            audits = _rows(summary.get("rows", []), "teacher audit rows")
            for condition in CONDITIONS[1:]:
                selected = [r for r in audits if r.get("condition", settings.get("condition")) == condition]
                assessed = [r for r in selected if type(r.get("correct_direction")) is bool]
                if selected:
                    seconds = [r["seconds"] for r in selected if _number(r.get("seconds"))]
                    evidence = f"direction correct={sum(r['correct_direction'] for r in assessed)}/{len(assessed)} assessed"
                    if seconds:
                        evidence += f"; mean inference={sum(seconds)/len(seconds):.3g} s"
                    rows.append({"Check": f"Teacher audit / prompt {_shown(prompt)}", "Condition": condition,
                                 "Status": "Diagnostic only", "Evidence": evidence, "Unit": unit["name"]})
        elif operation == "selection":
            qualified = summary.get("qualified", [])
            _require(isinstance(qualified, list) and all(c in CONDITIONS[1:] for c in qualified), "invalid selection.qualified")
            rows.append({"Check": "Development admission", "Condition": ", ".join(qualified) or "None qualified",
                         "Status": "Development selection, not fresh confirmation",
                         "Evidence": summary.get("qualification", "Baseline and observed panels in sealed selection receipt"),
                         "Unit": unit["name"]})
            review = _mapping(summary.get("handoff_review"))
            approved = review.get("approved_conditions", qualified)
            if review:
                rows.append({"Check": "Frozen handoff review", "Condition": ", ".join(approved) or "None",
                             "Status": "G withheld" if "G" not in approved else "Development-reviewed",
                             "Evidence": "Retaining the initial-A floor is not sufficient evidence of useful coached steering.",
                             "Unit": unit["name"]})
            panels = {"I": _mapping(summary.get("baseline")), **_mapping(summary.get("observed"))}
            for condition, environments in panels.items():
                evidence = []
                for environment, panel in _mapping(environments).items():
                    if environment in ENVIRONMENTS and isinstance(panel, dict):
                        evidence.append(f"{environment}: return={_shown(panel.get('mean_return'))}; "
                                        f"successes={_shown(panel.get('successes'))}/{_shown(panel.get('episodes'))}")
                if evidence:
                    rows.append({"Check": "Recorded selection evidence", "Condition": condition,
                                 "Status": "Incumbent baseline" if condition == "I" else
                                 "Retention screen only; handoff withheld" if condition in qualified and condition not in approved else
                                 "Qualified" if condition in qualified else "Not qualified",
                                 "Evidence": "; ".join(evidence), "Unit": unit["name"]})
        elif operation == "final_audit":
            exports = _rows(summary.get("exports", []), "final_audit.exports")
            ready = [e.get("condition") for e in exports if e.get("ready_for_online") is True]
            rows.append({"Check": "Initialization handoff audit", "Condition": ", ".join(str(c) for c in ready) or "No ready exports",
                         "Status": "Passed" if summary.get("passed") is True else "Not passed",
                         "Evidence": f"{len(exports)} recorded exports; readiness is not approval to start online learning",
                         "Unit": unit["name"]})
    return rows


def _label(unit):
    settings = unit["summary"]["settings"]
    protocol = settings.get("protocol")
    protocol = PROTOCOL_LABELS.get(protocol, protocol)
    return str(settings.get("condition") or "Shared") + (f" / {_shown(protocol)}" if protocol is not None else "")


def _coverage(summary):
    coverage = _mapping(summary.get("coverage"))
    for source in (summary.get("action_coverage"), summary.get("action_counts"), summary.get("teacher_action_counts"), coverage.get("action_counts"),
                   coverage.get("actions"), coverage):
        if not isinstance(source, dict):
            continue
        # Fixed Plan19 eight-action order, matching src.robotics.actions.
        if any(str(i) in source for i in range(8)):
            source = {name: source.get(str(i)) for name, i in (("left", 0), ("right", 1), ("straight", 2), ("stop", 7))}
        elif any(name in source for name in ("drive-left", "drive-right", "drive-forward", "look-forward")):
            source = {name: source.get(action) for name, action in
                      (("left", "drive-left"), ("right", "drive-right"), ("straight", "drive-forward"), ("stop", "look-forward"))}
        result = {name: source.get(name, source.get("forward") if name == "straight" else None)
                  for name in ("left", "right", "straight", "stop")}
        if any(_number(v) for v in result.values()):
            _require(all(v is None or (type(v) is int and v >= 0) for v in result.values()),
                     "action coverage must contain nonnegative counts")
            return result
    return {}


def _coverage_outputs(snapshot):
    units = [u for u in snapshot["units"] if u["summary"]["operation"] == "collection" and _coverage(u["summary"])]
    if not units:
        return []
    from matplotlib.figure import Figure

    figure = Figure(figsize=(8, 2.8), layout="constrained")
    axis = figure.subplots()
    for index, unit in enumerate(units):
        counts = _coverage(unit["summary"])
        offset = (index - (len(units) - 1) / 2) * .7 / len(units)
        axis.bar([i + offset for i in range(4)],
                 [counts.get(name) if counts.get(name) is not None else math.nan
                  for name in ("left", "right", "straight", "stop")],
                 width=.7 / len(units), label=_label(unit),
                 color=COLORS.get(unit["summary"]["settings"].get("condition")))
    axis.set(xticks=range(4), xticklabels=["Left", "Right", "Straight", "Stop"],
             ylabel="Recorded examples", title="Teacher action coverage: stationary initial A")
    axis.legend(fontsize=7)
    return [_figure(figure, "Teacher collection, not held-out student performance. Missing counts are not zero; "
                    "only left/right/straight/stop are plotted. Camera/reverse actions remain in the artifacts. "
                    "Directional coverage does not establish competent steering.")]


def _fit_outputs(snapshot):
    units = [u for u in snapshot["units"] if u["summary"]["operation"] == "distillation"]
    if not units:
        return []
    from matplotlib.figure import Figure

    figure = Figure(figsize=(9, max(2.6, 2.1 * len(units))), layout="constrained")
    axes = figure.subplots(len(units), 3, squeeze=False)
    for index, unit in enumerate(units):
        summary = unit["summary"]
        curves = sorted(summary["curves"], key=lambda r: r["epoch"])
        for column, (group, title) in enumerate((("all", "All histories"), ("original", "Original retention"),
                                                 ("new", "New histories / directional"))):
            axis = axes[index, column]
            found = False
            groups = ("new", "new_left", "new_right", "new_straight", "new_stop") if group == "new" else (group,)
            for subset in groups:
                for split, style in (("train", "-"), ("validation", "--")):
                    if subset not in {"all", "original", "new"} and split == "train":
                        continue
                    values = [_metric(row, split, subset) for row in curves]
                    if not any(v is not None for v in values):
                        continue
                    found = True
                    axis.plot([r["epoch"] for r in curves], [v if v is not None else math.nan for v in values],
                              linestyle=style, marker=".", markevery=max(1, len(curves) // 24), linewidth=1,
                              label=split + (" / " + subset if group == "new" else ""))
            selected = summary.get("selected_epoch")
            if _number(selected):
                axis.axvline(selected, linestyle=":", color="gray", linewidth=.8)
            axis.set_title(title, fontsize=10)
            axis.set(xlabel="Epoch (including zero)", ylabel=(_label(unit) + "\n" if column == 0 else "") + "KL(q || student)")
            if found:
                axis.legend(fontsize=6)
            else:
                axis.text(.5, .5, "Breakdown not recorded", transform=axis.transAxes, ha="center", fontsize=8)
            axis.grid(alpha=.2)
    return [_figure(figure, "Distillation fidelity, not task capability. Each protocol remains separate; compare "
                    "validation KL to its own epoch zero. New U/G teacher targets differ. "
                    "Original/new and directional breakdowns appear only when recorded; dotted lines mark selected epochs.")]


def selected_plot_snapshot(snapshot):
    """Presentation only: preserve all attempts in tables/audit and fit details."""
    selections = [u["summary"] for u in snapshot["units"] if u["summary"]["operation"] == "selection"]
    if len(selections) != 1 or not selections[0].get("candidate_units"):
        return snapshot, None
    paths = set(selections[0]["candidate_units"].values())
    protocols = {u["summary"]["settings"]["condition"]: u["summary"]["settings"].get("protocol")
                 for u in snapshot["units"] if u["path"] in paths}
    main, earlier = [], []
    for unit in snapshot["units"]:
        summary, settings = unit["summary"], unit["summary"]["settings"]
        selected = (unit["path"] in paths if summary["operation"] == "distillation" else
                    settings.get("protocol") == protocols.get(settings.get("condition"))
                    if summary["operation"] == "development" else True)
        (main if selected else earlier).append(unit)
    return {**snapshot, "units": main}, {**snapshot, "units": earlier}


def evaluation_rows(snapshot):
    """One row per sealed panel and environment; do not pool fitted revisions."""
    result = []
    for unit in snapshot["units"]:
        summary, settings = unit["summary"], unit["summary"]["settings"]
        # The verified no-cue incumbent rollout is the development baseline.
        incumbent = (summary["operation"] == "parity_rollouts" and settings.get("condition") == "I"
                     and settings.get("interface", summary.get("interface")) == "new")
        if summary["operation"] not in {"development", "fresh"} and not incumbent:
            continue
        phase = settings.get("phase", "development" if incumbent else summary["operation"])
        _require(phase == ("development" if incumbent else summary["operation"]), "rollout operation/phase mismatch")
        for environment in ENVIRONMENTS:
            episodes = [e for e in _episodes(summary)
                        if e.get("environment", summary.get("environment")) == environment]
            if episodes:
                result.append({"Unit": unit["name"], "Condition": settings["condition"], "Phase": phase,
                               "Environment": environment, "Protocol": settings.get("protocol"),
                               "Mean task return": sum(e["raw_return"] for e in episodes) / len(episodes),
                               "Successes": sum(e["success"] for e in episodes), "Episodes": len(episodes),
                               "episodes": episodes})
    return result


def _task_outputs(snapshot):
    rows = evaluation_rows(snapshot)
    phases = [p for p in ("development", "fresh") if any(r["Phase"] == p for r in rows)]
    if not phases:
        return []
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    figure = Figure(figsize=(9, 2.7 * len(phases)), layout="constrained")
    axes = figure.subplots(len(phases), 2, squeeze=False)
    for index, phase in enumerate(phases):
        for row in (r for r in rows if r["Phase"] == phase):
            x = CONDITIONS.index(row["Condition"]) + (-.14 if row["Environment"] == "initial_A" else .14)
            marker = "o" if row["Environment"] == "initial_A" else "s"
            environment = "Initial A" if row["Environment"] == "initial_A" else "Moderate A"
            protocol = row.get("Protocol")
            protocol = PROTOCOL_LABELS.get(protocol, protocol)
            label = f"{row['Condition']}: {environment}" + (f" / {protocol}" if protocol else "")
            color = COLORS[row["Condition"]]
            axes[index, 0].scatter([x] * row["Episodes"], [e["raw_return"] for e in row["episodes"]],
                                   color=color, marker=marker, s=9, alpha=.25)
            axes[index, 0].plot(x, row["Mean task return"], marker=marker, color=color, label=label)
            rate = row["Successes"] / row["Episodes"]
            axes[index, 1].plot(x, rate, marker=marker, color=color)
            axes[index, 1].annotate(f"{row['Successes']}/{row['Episodes']}", (x, rate),
                                   xytext=(0, 7), textcoords="offset points", ha="center", fontsize=7)
        for axis, metric in zip(axes[index], ("Task raw return", "Success fraction")):
            axis.set(xticks=range(3), xticklabels=CONDITIONS, xlim=(-.5, 2.5), ylabel=metric,
                     title=phase.title() + (" selection" if phase == "development" else " unassisted assessment"))
            axis.grid(alpha=.2)
        axes[index, 1].set_ylim(-.07, 1.18)
        protocols = {r["Protocol"] for r in rows if r["Phase"] == phase and r["Protocol"] is not None}
        if len(protocols) <= 1:
            axes[index, 0].legend(handles=[
                Line2D([], [], linestyle="none", marker="o", color="gray", label="Initial A"),
                Line2D([], [], linestyle="none", marker="s", color="gray", label="Moderate A")],
                loc="upper center", bbox_to_anchor=(.5, .85), ncol=2, fontsize=7)
        else:
            axes[index, 0].legend(fontsize=6)
    return [_figure(figure, "Unassisted task outcomes with untouched I as reference. Circles: initial A; squares: moderate A. "
                    "Faint points: layouts; solid points: panel means. Success labels are successes/episodes. "
                    "Development selects checkpoints; fresh assessment is separate. Missing I/U/G panels are not zero. "
                    "Initial/moderate panels use different layout seeds, so their rates need not follow difficulty order. "
                    "Layouts are not independent training replicas; unmatched panels are not paired effects.")]


def paired_fresh_rows(snapshot):
    panels = [r for r in evaluation_rows(snapshot) if r["Phase"] == "fresh"]
    output = []
    for condition in ("U", "G"):
        for environment in ENVIRONMENTS:
            reference = [r for r in panels if r["Condition"] == "I" and r["Environment"] == environment]
            candidate = [r for r in panels if r["Condition"] == condition and r["Environment"] == environment]
            if len(reference) != 1 or len(candidate) != 1:
                continue
            a, b = reference[0]["episodes"], candidate[0]["episodes"]
            if any(type(e.get("seed")) not in (int, str) for e in a + b):
                continue
            a, b = {e["seed"]: e for e in a}, {e["seed"]: e for e in b}
            if not a or set(a) != set(b) or len(a) != reference[0]["Episodes"] or len(b) != candidate[0]["Episodes"]:
                continue
            output.append({"Comparison": condition + " - I", "Environment": "Initial A" if environment == "initial_A" else "Moderate A",
                "Layouts": len(a), "New wins": sum(b[k]["success"] and not a[k]["success"] for k in a),
                "Lost wins": sum(a[k]["success"] and not b[k]["success"] for k in a),
                "Task return change": math.fsum(b[k]["raw_return"] - a[k]["raw_return"] for k in a) / len(a)})
    return output


def _critic_outputs(snapshot):
    units = [u for u in snapshot["units"] if u["summary"]["operation"] == "initial_fit"
             and u["summary"].get("curves")]
    if not units:
        return []
    from matplotlib.figure import Figure
    figure = Figure(figsize=(7, 2.6 * len(units)), layout="constrained")
    axes = figure.subplots(len(units), 1, squeeze=False)
    for axis, unit in zip(axes[:, 0], units):
        curves = unit["summary"]["curves"]
        for split, style in (("train", "-"), ("validation", "--")):
            axis.plot([r["epoch"] for r in curves], [r[split + "_mse"] for r in curves],
                      linestyle=style, label=split)
        axis.set(title=unit["summary"]["settings"]["condition"] + ": frozen-actor critic initialization",
                 xlabel="Offline fitting epoch", ylabel="Encoded-return MSE")
        axis.legend(fontsize=8)
        axis.grid(alpha=.2)
    return [_figure(figure, "Observed-return critic seed, not online TD learning or a common task-performance metric. "
                    "Training MSE precedes each optimizer step; validation MSE follows it. "
                    "The actor stays fixed; this fitting does not change the fresh-assessment policy.")]


def _fisher_outputs(snapshot):
    blocks = []
    for unit in snapshot["units"]:
        summary = unit["summary"]
        if summary["operation"] != "initial_archive":
            continue
        allocation = _mapping(summary.get("allocation", summary.get("block_diagnostics")))
        for block, row in allocation.items():
            if isinstance(row, dict) and _number(row.get("trace")) and row["trace"] >= 0:
                fraction = row.get("correlated_trace_fraction", row.get("low_rank_fraction"))
                if fraction is None and row["trace"] > 0 and _number(row.get("correlated_trace")):
                    fraction = row["correlated_trace"] / row["trace"]
                _require(fraction is None or (_number(fraction) and 0 <= fraction <= 1 + 1e-6),
                         "invalid Fisher low-rank trace fraction")
                blocks.append((unit, block, row["trace"], fraction))
    if not blocks:
        return []
    from matplotlib.figure import Figure

    figure = Figure(figsize=(8, max(2.7, .32 * len(blocks) + 1.3)), layout="constrained")
    axes = figure.subplots(1, 2, sharey=True)
    for index, (unit, block, trace, fraction) in enumerate(blocks):
        total = sum(t for u, _, t, _ in blocks if u["name"] == unit["name"])
        if total > 0:
            axes[0].barh(index, 100 * trace / total, color=COLORS.get(unit["summary"]["settings"].get("condition")))
        if fraction is not None:
            axes[1].barh(index, 100 * fraction, color="#147d83")
    axes[0].set_yticks(range(len(blocks)), [f"{_label(u)} / {b}" for u, b, _, _ in blocks])
    axes[0].invert_yaxis()
    for axis, title in zip(axes, ("Fisher trace allocation (%)", "Low-rank trace share (%)")):
        axis.set(title=title, xlim=(0, 100))
        axis.grid(axis="x", alpha=.2)
    return [_figure(figure, "Recorded joint-likelihood initial Fisher diagnostics; no factors/checkpoints loaded. "
                    "Left: block share of total trace. Right: low-rank share within each block. "
                    "Trace fractions are coordinate-dependent diagnostics, not navigation capability or eigenvalues.")]


def _seconds(summary):
    value = summary.get("active_seconds", _mapping(summary.get("timings")).get("active_seconds"))
    return value if _number(value) else None


def outcome_rows(snapshot):
    rows = []
    evaluations = evaluation_rows(snapshot)
    for unit in snapshot["units"]:
        summary, evidence = unit["summary"], []
        operation = summary["operation"]
        if operation in {"collection", "teacher_rollout"}:
            for key in ("captures", "count", "records", "captured_intervals", "usable_histories", "instruction_exposure"):
                if key in summary:
                    evidence.append(f"{key}={_shown(summary[key])}")
            episodes = _episodes(summary)
            measured = [e for e in episodes if type(e.get("success")) is bool]
            if measured:
                evidence.append(f"teacher successes={sum(e['success'] for e in measured)}/{len(measured)}")
        elif operation == "distillation":
            epoch = summary.get("selected_epoch")
            evidence.append(f"selected epoch={_shown(epoch)}")
            selected = next((r for r in summary["curves"] if r["epoch"] == epoch), None)
            if selected:
                evidence.append(f"validation KL={_shown(_metric(selected, 'validation'))}")
            for key in ("train_count", "validation_count", "exposures"):
                if key in summary:
                    evidence.append(f"{key}={_shown(summary[key])}")
        elif operation in {"development", "fresh"}:
            evidence = [f"{r['Environment']}: return={r['Mean task return']:.3g}, {r['Successes']}/{r['Episodes']} successes"
                        for r in evaluations if r["Unit"] == unit["name"]]
        elif operation in {"original_dataset", "distillation_features", "features"}:
            evidence = [f"{key}={_shown(summary[key])}" for key in
                        ("unique_histories", "original_histories", "new_histories", "train_count", "validation_count") if key in summary]
        else:
            evidence = [f"{key}={_shown(summary[key])}" for key in
                        ("passed", "verified", "ready", "accepted", "status", "reason", "selected_checkpoint", "trace")
                        if key in summary]
        seconds = _seconds(summary)
        rows.append({"Stage": operation, "Condition / protocol": _label(unit), "Unit": unit["name"],
                     "Observed evidence": "; ".join(evidence) or "Sealed; see linked summary",
                     "Active h": seconds / 3600 if seconds is not None else None})
    return rows


def _link(path, directory, label):
    if not path.is_file() or not _safe(path):
        return None
    href = quote(os.path.relpath(path, directory), safe="/.")
    return '<a href="' + html.escape(href, quote=True) + '">' + html.escape(label) + "</a>"


def condition_outcomes(snapshot):
    """Three reader-facing rows; keep per-unit accounting in audit details."""
    units, panels = snapshot["units"], evaluation_rows(snapshot)
    selections = [u["summary"] for u in units if u["summary"]["operation"] == "selection"]
    selected = selections[-1].get("candidate_units", {}) if selections else {}
    output = []
    for condition in CONDITIONS:
        own = [u for u in units if u["summary"]["settings"].get("condition") == condition]
        if not own:
            continue
        fits = [u for u in own if u["summary"]["operation"] == "distillation"]
        fitted = next((u for u in fits if u["path"] == selected.get(condition)), None)
        if fitted is None and len(fits) == 1:
            fitted = fits[0]
        protocol = fitted["summary"]["settings"].get("protocol") if fitted else None
        collected = [u["summary"] for u in own if u["summary"]["operation"] == "collection"]
        row = {"Condition": condition}
        if condition == "I":
            row.update({"New captures": 0, "Selected epoch": "Not refit", "Validation KL": "-"})
        if collected:
            row["New captures"] = sum(u.get("captures", 0) for u in collected)
        if fitted:
            fit = fitted["summary"]
            epoch = fit.get("selected_epoch")
            curve = next((c for c in fit["curves"] if c["epoch"] == epoch), {})
            row.update({"Selected epoch": epoch, "Validation KL": _metric(curve, "validation")})
        elif len(fits) > 1:
            row["Fit"] = "Selection in progress"
        for phase in ("development", "fresh"):
            observed = [p for p in panels if p["Condition"] == condition and p["Phase"] == phase
                        and (phase == "fresh" or protocol is None or p["Protocol"] == protocol)]
            if not observed:
                continue
            if len({p["Environment"] for p in observed}) != len(observed):
                row[phase.title() + " successes"] = "Multiple fits; see audit details"
            else:
                row[phase.title() + " successes"] = "; ".join(
                    ("Initial A" if p["Environment"] == "initial_A" else "Moderate A")
                    + f": {p['Successes']}/{p['Episodes']}" for p in observed)
        seconds = [u["summary"].get("active_seconds") for u in own]
        if any(_number(v) for v in seconds):
            row["Attributed active h"] = sum(v for v in seconds if _number(v)) / 3600
        output.append(row)
    return output


def language_probe_outputs(snapshot, selected_only=False):
    probe = snapshot.get("language_probe")
    if not probe:
        return []
    selections = [u["summary"] for u in snapshot["units"] if u["summary"]["operation"] == "selection"]
    selected = set(selections[-1].get("candidate_units", {}).values()) if selections else set()
    groups = defaultdict(list)
    for row in probe["rows"]:
        if selected_only and selected and row["condition"] != "I" and row["candidate"] not in selected:
            continue
        groups[(row["condition"], row["protocol"])].append(row)
    rows = []
    for (condition, protocol), observations in sorted(groups.items(), key=lambda x: (CONDITIONS.index(x[0][0]), x[0][1])):
        row = {"Condition": condition, "Fit": PROTOCOL_LABELS.get(protocol, protocol)}
        for cue in ("left", "none", "right", "straighten"):
            values = [r["steer_degrees"] for r in observations if r["cue"] == cue]
            row[cue.title() + " (degrees)"] = sum(values) / len(values) if values else None
        rows.append(row)
    return [_table(rows, "Fixed-image instruction response",
        "Mean commanded steering on three original validation histories: positive is right. "
        "Each cue is introduced only at the latest decision, with no earlier cue exposure. "
        "Pixels, action history and timing are fixed; only language changes. "
        "This is a one-decision sensitivity probe, not sustained instruction following or navigation; no observations were added to training.")]


def diagnostic_outputs(snapshot, directory):
    outputs, links, counts = _critic_outputs(snapshot), [], []
    for unit in snapshot["units"]:
        summary = unit["summary"]
        link = _link(Path(unit["path"]) / "summary.json", directory, unit["name"])
        if link:
            links.append("<li>" + link + "</li>")
        inventory = summary.get("inventory", [])
        if isinstance(inventory, list):
            banks = defaultdict(int)
            for row in inventory:
                if isinstance(row, dict) and type(row.get("count")) is int:
                    banks[str(row.get("bank", "parameters"))] += row["count"]
            counts.extend({"Unit": unit["name"], "Bank": bank, "Parameters": count} for bank, count in banks.items())
    if counts:
        outputs.append(_table(counts, "Recorded parameter counts"))
    if snapshot["units"]:
        readiness = readiness_rows(snapshot)
        if readiness:
            outputs.append(_table(readiness, "Full readiness receipts"))
        outputs.append(_table(outcome_rows(snapshot), "Per-unit outcomes and timing"))
        rows = [{k: v for k, v in row.items() if k != "episodes"} for row in evaluation_rows(snapshot)]
        if rows:
            outputs.append(_table(rows, "Unpooled panels", "Pair only identical saved layout/scoring/timing identities; "
                                  "do not treat layouts as independent fitted replicas."))
        outputs.append(_html("<ul>" + "".join(links) + "</ul>", "Full timing components, provenance, IDs, inventories, "
                             "selection checklists and pre-projection diagnostics remain in linked summaries."))
    if snapshot.get("language_probe"):
        outputs += language_probe_outputs(snapshot)
        path = Path(snapshot.get("language_probe_root") or Path(snapshot["root"]) / "diagnostics/language-probe-v1")
        links = [_link(path / name, directory, name) for name in ("summary.json", "probe_rows.csv", "producer.py")]
        outputs.append(_html("<p>Fixed-image probe: " + "; ".join(link for link in links if link) + "</p>",
                             "Fixed-image probe sources and scalar rows are linked."))
    audit = Path(snapshot["root"]) / "diagnostics/tokenizer-state-audit-v1"
    if (audit / "COMPLETED").is_file() and (link := _link(audit / "summary.json", directory, "Tokenizer cache-state audit")):
        outputs.append(_html("<p>" + link + "</p>", "Tokenizer cache-state audit is linked."))
    return [_collapsed(outputs, "Audit details and artifact links")] if outputs else []


def recording_outputs(snapshot, directory):
    """Link existing recordings in saved order, at most three episodes per group."""
    groups = defaultdict(list)
    for unit in snapshot["units"]:
        summary, settings = unit["summary"], unit["summary"]["settings"]
        operation = summary["operation"]
        if operation not in {"collection", "teacher_rollout", "parity_rollouts", "teacher_audit", "development", "fresh"}:
            continue
        for index, episode in enumerate(_episodes(summary)):
            success = episode.get("success")
            if type(success) is not bool:
                continue
            environment = episode.get("environment", summary.get("environment"))
            if environment is None and operation in {"collection", "teacher_rollout"}:
                environment = "initial_A (stationary collection)"
            provenance = "teacher collection" if operation == "collection" else operation
            if operation == "parity_rollouts":
                provenance += " / " + str(settings.get("interface", summary.get("interface", "unrecorded")))
            key = (_label(unit), str(environment or "environment unrecorded"), provenance)
            groups[key].append((unit, episode, index))
    if not groups:
        return []
    sections = []
    for key, clips in groups.items():
        parts = []
        for success in (True, False):
            available = [(u, e, i) for u, e, i in clips if e["success"] is success]
            label = "success" if success else "failure"
            parts.append(f"<p>{label}: {len(available)} observed; showing up to three in saved order.</p><ul>")
            for unit, episode, index in available[:3]:
                videos = []
                for name in ("camera_video", "topdown_video", "video"):
                    value = episode.get(name)
                    if isinstance(value, str):
                        videos.append((name, value))
                    elif isinstance(value, dict) and isinstance(value.get("path"), str):
                        videos.append((name, value["path"]))
                for video in episode.get("videos", []) if isinstance(episode.get("videos", []), list) else []:
                    if isinstance(video, str):
                        videos.append(("video", video))
                    elif isinstance(video, dict) and isinstance(video.get("path"), str):
                        videos.append((str(video.get("kind", "video")), video["path"]))
                links = []
                for name, value in videos:
                    path = Path(value)
                    candidates = [path] if path.is_absolute() else [Path(unit["path"]) / path, Path(snapshot["root"]) / path]
                    link = next((link for p in candidates if (link := _link(p, directory, name))), None)
                    if link and link not in links:
                        links.append(link)
                caption = (f"{unit['name']} / episode {_shown(episode.get('episode_id', index))}; "
                           f"return={_shown(episode.get('raw_return'))}; "
                           f"guidance={_shown(episode.get('guidance_status'))}; "
                           f"preselected={episode.get('preselected') is True}")
                parts.append("<li>" + html.escape(caption) + ": " + ("; ".join(links) or "Recording unavailable") + "</li>")
            parts.append("</ul>")
        sections.append("<h5>" + html.escape(" / ".join(key)) + "</h5>" + "".join(parts))
    note = ("Existing recordings only; teacher collection and unassisted tests are separate. "
            "Outcome-selected examples are not success-rate estimates. Exact guidance/status and executed controls "
            "remain in the saved recordings and action/event logs linked above. No medium-curriculum collection. "
            "For I recordings, legacy renderers use 'final' (old path) or the internal label U (new path). "
            "Both show the untouched pre-online incumbent I; the gallery condition identifies the scientific comparison.")
    return [_collapsed([_html("<p>" + html.escape(note) + "</p>" + "".join(sections), note)],
                       "Recordings: preselected flags and outcome gallery")]


def conclusion(snapshot):
    prefix = "Completed ledger." if snapshot["complete"] else "Provisional / incomplete."
    units = snapshot["units"]
    if not units:
        evidence = "No sealed results yet; no capability or handoff conclusion is available."
    else:
        audits = [u for u in units if u["summary"]["operation"] == "final_audit"]
        ready = [(u, e) for u in audits if u["summary"].get("passed") is True
                 for e in u["summary"].get("exports", []) if isinstance(e, dict) and e.get("ready_for_online") is True]
        failed = [u for u in units if u["summary"]["operation"] == "restoration"
                  and any(u["summary"].get(k) is False for k in ("passed", "verified"))]
        rows = evaluation_rows(snapshot)
        if failed:
            evidence = "A sealed restoration check failed; verified incumbent/interface restoration remains unresolved."
        elif ready:
            evidence = ("Sealed final audit records a ready initialization handoff for "
                        + ", ".join(str(e.get("condition", "unrecorded condition")) for _, e in ready)
                        + ". This recorded readiness does not establish a general performance floor.")
        elif audits:
            evidence = "No ready initialization export is established by the sealed final audit."
        elif (not any(r["Phase"] == "fresh" for r in rows)
              and any(u["summary"]["operation"] == "selection" and u["summary"].get("qualified") == [] for u in units)):
            evidence = "No candidate qualified in the sealed development selection; fresh assessment and a ready handoff are not established."
        elif rows:
            phase = "fresh" if any(r["Phase"] == "fresh" for r in rows) else "development"
            selected = [r for r in rows if r["Phase"] == phase]
            evidence = phase.title() + " observed successes/episodes: " + "; ".join(
                f"{r['Condition']} {r['Environment']} ({r['Unit']}): {r['Successes']}/{r['Episodes']}" for r in selected) + ". "
            evidence += ("Development selection is not independent confirmation. " if phase == "development" else "")
            evidence += "No ready-for-online handoff is established by these outcomes alone."
        elif any(u["summary"]["operation"] == "distillation" for u in units):
            evidence = "Sealed distillation measures imitation only; unassisted capability remains unestablished."
        else:
            evidence = "Only setup/teacher evidence is sealed; student retention and steering remain unestablished."
    review = _mapping(snapshot["progress"].get("handoff_review"))
    paired = paired_fresh_rows(snapshot)
    preserved = [r for r in paired if r["Comparison"] == "U - I"]
    coached = [r for r in paired if r["Comparison"] == "G - I"]
    if (snapshot["complete"] and review and units and len(preserved) == 2 and len(coached) == 2
            and all(r["New wins"] == r["Lost wins"] == 0 for r in preserved)
            and {e.get("condition") for _, e in ready} == {"U"}):
        gained, lost = sum(r["New wins"] for r in coached), sum(r["Lost wins"] for r in coached)
        tradeoff = ("G's gains and losses offset across the two panels." if gained == lost else
                    f"G rescued {gained} layouts and lost {lost} incumbent successes; see the paired table.")
        return ("#### Fix 7 Conclusion\n\n"
                "**Policy preservation worked on the fresh panels; coached navigation remains unresolved.** "
                "U matched I's success/failure sets. " + tradeoff + " Better teacher imitation did not establish "
                "useful immediate left/right cue control.\n\n"
                "**Handoff: U only, as a baseline control**, not a new steering capability. G's exclusion was frozen "
                "before fresh assessment. There is one fitted initialization per condition; layouts are not "
                "independent training replicas. No population performance floor or sample-saving claim is established. "
                "No online learning was started.")
    if review and "G" not in review.get("approved_conditions", []):
        evidence += (" Coached G was withheld before fresh assessment: its one-decision left/right responses "
                     "were nearly identical and moderate-A development retention weakened. "
                     "Any exported U is the preserved-baseline control, not a demonstrated steering improvement.")
    return ("#### Fix 7 Conclusion\n\n" + prefix + " " + evidence + " One fitted initialization per condition; "
            "layouts are not independent training replicas. No statistically established performance floor or sample-savings "
            "estimate is implied. No online learning or automatic next campaign is authorized by this report.")


def result_outputs(snapshot, notebook_directory=None):
    directory = Path(notebook_directory or Path.cwd())
    outputs = [_table(settings_rows(snapshot), "Initialization comparison",
                      "Common frozen encoder, prompt, equal-history objective and U/G fitting rules; "
                      "stationary initial A, 512 nominal new captures per condition plus natural episode completion. "
                      "These are planned settings; actual counts and protocol revisions come from sealed evidence.")]
    readiness = [{k: v for k, v in row.items() if k != "Unit"} for row in readiness_rows(snapshot)
                 if row["Check"] in {"Saved-output / no-cue parity", "Frozen handoff review", "Initialization handoff audit"}]
    if readiness:
        outputs.append(_table(readiness, "Parity and initialization readiness",
                              "Authoritative sealed receipts. Identical-input numerical parity is distinct from real-time rollout variation. "
                              "Teacher one-step direction checks alone do not establish navigation readiness."))
    main, earlier = selected_plot_snapshot(snapshot)
    outputs += _coverage_outputs(snapshot) + _fit_outputs(main) + language_probe_outputs(snapshot, selected_only=True)
    outputs += _task_outputs(main)
    paired = paired_fresh_rows(snapshot)
    if paired:
        outputs.append(_table(paired, "Fresh changes on matched layouts",
            "New win: I failed and this condition succeeded; lost win: I succeeded and this condition failed. "
            "Positive task-return change favors the row condition. Descriptive for these fixed initializations, not training-replica inference."))
    outputs += _fisher_outputs(snapshot)
    if earlier and earlier["units"]:
        outputs.append(_collapsed(_fit_outputs(earlier) + _task_outputs(earlier), "Earlier fitting attempts (development only)"))
    rows = condition_outcomes(snapshot)
    if rows:
        outputs.append(_table(rows, "Observed outcomes and cost", "Sealed results only. "
                              "Times include each condition's tried fits and checks; common setup, earlier attempts "
                              "and active work are included in the campaign ledger above. Full unit details are collapsed below."))
    outputs += diagnostic_outputs(snapshot, directory) + recording_outputs(snapshot, directory)
    return outputs


def display_progress(snapshot):
    from IPython.display import display

    for output in progress_outputs(snapshot):
        display(output["data"], raw=True)


def display_results(snapshot, notebook_directory=None):
    from IPython.display import display

    for output in result_outputs(snapshot, notebook_directory):
        display(output["data"], raw=True)


def build_notebook(root, output, base_notebook=None):
    """Append Fix 7, preserving every non-Fix7 cell exactly across refreshes."""
    import nbformat

    root, output = Path(root), Path(output)
    snapshot = load_report(root)
    _require(output.suffix == ".ipynb" and _safe(output), "output must be a nonsymlink notebook")
    resolved = output.resolve()
    _require(not resolved.is_relative_to(root.resolve()), "output must be outside campaign artifacts")
    _require(not any((p / "COMPLETED").exists() for p in resolved.parents), "output is inside a completed run")
    candidates = [output, Path(base_notebook) if base_notebook is not None else root / "history.ipynb",
                  root / "history.ipynb", DEFAULT_NOTEBOOK]
    base = next((p for p in candidates if p.exists()), None)
    book = _json(_read(base, MAX_HISTORY_BYTES), base) if base else dict(nbformat.v4.new_notebook())
    _require(book.get("nbformat") == 4 and isinstance(book.get("cells"), list), "base must be a v4 notebook")
    book = copy.deepcopy(book)
    history = [c for c in book["cells"] if _TAG not in c.get("metadata", {})]
    used = {c["id"] for c in history if "id" in c}
    _require(len(used) == sum("id" in c for c in history), "duplicate historical cell ids")

    def own(cell, name):
        prefix, index = "plan19-phase3-fix7-" + name, 0
        identifier = prefix
        while identifier in used:
            index += 1
            identifier = f"{prefix}-{index}"
        used.add(identifier)
        cell["id"], cell["metadata"][_TAG] = identifier, True
        return cell

    project = Path(__file__).resolve().parents[2]

    def expression(path):
        path = Path(path).resolve()
        return f"project_root / {str(path.relative_to(project))!r}" if path.is_relative_to(project) else repr(str(path))

    bootstrap = ("from pathlib import Path\nimport sys\n"
                 "for parent in (Path.cwd(), *Path.cwd().parents):\n"
                 "    if (parent / 'numerical_experiment/picar_initialization_repair/report.py').is_file():\n"
                 "        project_root = parent\n"
                 "        if str(parent) not in sys.path:\n            sys.path.insert(0, str(parent))\n"
                 "        break\n"
                 "else:\n    raise RuntimeError('Open from within the project checkout.')\n"
                 "from numerical_experiment.picar_initialization_repair import report as incumbent_report\n"
                 f"incumbent_snapshot = incumbent_report.load_report({expression(root)})\n")
    progress = own(nbformat.v4.new_code_cell(bootstrap + "incumbent_report.display_progress(incumbent_snapshot)",
                                           outputs=progress_outputs(snapshot)), "progress")
    intro = ("### Phase 3 Fix 7: Incumbent-Preserving Initialization\n\n"
             "Fix 6's uncoached teacher chose left on 609/655 usable histories and right on none, with 0/68 "
             "collection successes. About 92% validation action agreement imitated that unsuccessful policy; "
             "it did not establish navigation capability. This repair separates interface parity, teacher quality "
             "and warm-started distillation while keeping the incumbent untouched. Prior findings remain historical, "
             "not paired causal comparisons.\n\n"
             "```text\nVerified incumbent I\n    -> paired stationary collection (U/G)\n"
             "    -> warm-started LTM fitting (STM contribution fixed at zero)\n"
             "    -> unassisted capability checks (development selection)\n"
             "    -> optional locked fresh assessment\n"
             "    -> accepted initialization / rebuilt joint-likelihood Fisher handoff\n"
             "No online learning.\n```\n\n"
             "Only sealed summaries enter results. Low KL is imitation fidelity, not a common task outcome; "
             "fresh layouts cannot select prompts, fitting settings or checkpoints.")
    prior = snapshot["progress"].get("prior_attempt", {})
    if prior:
        intro += ("\n\n**Teacher repair:** the first three prompt audits ignored all four requested turn cases. "
                  "The revised teacher separates the permanent task from operator corrections and uses "
                  "balanced conditional action examples. Learner histories and the incumbent stay intact. "
                  "Earlier compute is included in the same ten-hour ceiling. ")
        path = Path(prior.get("report", ""))
        if path.is_file():
            relative = quote(os.path.relpath(path, output.parent), safe="/")
            intro += f"[Preserved earlier diagnostic notebook]({relative})."
    if (root / "reused_units.json").is_file():
        intro += ("\n\n**Fitting repair:** the first fit preserved initial-A capability but had only 14% "
                  "held-out turning agreement; fixed-image left/right requests produced almost identical steering. "
                  "A matched lower-rate fit receives up to 60 passes with the same validation patience. "
                  "All original and added histories, targets, episode splits and numerical objective are reused "
                  "unchanged through pinned completion receipts. No observations are recollected. "
                  "Both fitting versions remain visible; protocol selection precedes fresh assessment.")
        if Path(prior.get("root", "")).name in {"incumbent-fix7-v3", "incumbent-fix7-v4", "incumbent-fix7-v5"}:
            intro += (" The lower-rate fit also stopped early without improving validation KL. "
                      "The final focused optimizer check uses Adam .0001, batch 64, up to 120 passes "
                      "with minimum 40 and patience 20; data, objective and scope still do not change.")
    if snapshot["progress"].get("handoff_review"):
        intro += ("\n\n**Readiness review:** longer fitting improved G's directional label agreement but "
                  "did not establish useful left/right instruction response or preserve its moderate-A success. "
                  "The review was frozen before fresh assessment: retain I/U/G for the diagnostic comparison, "
                  "but only U may receive an initialization handoff. Fresh outcomes cannot promote G.")
    appended = [own(nbformat.v4.new_markdown_cell(intro), "intro"),
                own(nbformat.v4.new_code_cell(bootstrap + f"incumbent_report.display_results(incumbent_snapshot, {expression(output.parent)})",
                                             outputs=result_outputs(snapshot, output.parent.resolve())), "results"),
                own(nbformat.v4.new_markdown_cell(conclusion(snapshot)), "conclusion")]
    position = 1 if history and history[0].get("cell_type") == "markdown" else 0
    book["cells"] = history[:position] + [progress] + history[position:] + appended
    nbformat.validate(copy.deepcopy(book))
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, filename = tempfile.mkstemp(prefix=".incumbent-report-", suffix=".ipynb", dir=output.parent)
    temporary = Path(filename)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(book, handle, ensure_ascii=True, allow_nan=False, indent=1)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return output
