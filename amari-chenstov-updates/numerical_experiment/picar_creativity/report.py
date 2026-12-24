"""Plan22 report-only reader and notebook publisher.

The runner atomically replaces SNAPSHOT_NAME after committing the represented
work. No other run file is read. Schema v1 uses the field names below; counts
are cumulative at a checkpoint, n/fitted_prefix are physical interval indices,
and discounted_return is in raw task units. Optional fields may be omitted,
not filled with zero. Media/detail paths are relative to the run root. The
producer overlays synchronized camera/top-down clips; the report only links them.

``progress`` requires phase (0..4) and status (pending/running/paused/failed/
completed); condition and counters are optional. The forecast is total active
time in seconds, not simulated practice time. ``refreshed_at`` is a UTC or
offset ISO timestamp. ``common_layout_ids`` maps each difficulty to its sealed
longitudinal starts; complete baseline/endpoint panels use the same full set.
``design`` may override panel sizes and interval/checkpoint targets for smoke
runs only (``mode: "smoke"``). A shared checkpoint at zero requires
``shared_baseline_verified: true`` from the runner's initialization audit.
"""

from __future__ import annotations

import argparse
from base64 import b64encode
from collections import defaultdict
from datetime import datetime
import html
from io import BytesIO
from itertools import combinations
import json
import math
import os
from pathlib import Path
from statistics import mean
import tempfile
from urllib.parse import quote


SCHEMA_VERSION = 1
SNAPSHOT_NAME = "report_snapshot.json"
PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = PROJECT / "cache/numerical_experiment/picar/plan22"
DEFAULT_NOTEBOOK = PROJECT / "numerical_experiment/picar/plan22_results.ipynb"
CONDITIONS = {
    "R": "Ordinary practice", "V": "Contrast precision", "C": "Decision relevance",
    "HR": "Ordinary + limited coaching", "HC": "Decision relevance + limited coaching",
}
DIFFICULTIES = ("Initial A", "Final A")
CHECKPOINTS = (0, 256, 512, 1024, 1536, 2048)
PHASES = ("Acceptance", "Resource pilot and calibration", "Development branches",
          "Fresh learning paths", "Audit and interpretation")
CONTRASTS = {
    "C - R": ({"C": 1, "R": -1}, "Creativity without coaching"),
    "HC - HR": ({"HC": 1, "HR": -1}, "Creativity with coaching"),
    "V - R": ({"V": 1, "R": -1}, "Contrast precision"),
    "C - V": ({"C": 1, "V": -1}, "Decision relevance beyond precision"),
    "HR - R": ({"HR": 1, "R": -1}, "Coaching with ordinary practice"),
    "HC - C": ({"HC": 1, "C": -1}, "Coaching with creativity"),
    "Coaching interaction": ({"HC": 1, "HR": -1, "C": -1, "R": 1}, "Change in the creativity advantage"),
    "C - HR": ({"C": 1, "HR": -1}, "Practical comparison at equal practice"),
}
COLORS = ("#555555", "#0072b2", "#009e73", "#d55e00", "#aa4499")
STYLES = ("--", ":", "-", "-.", "-")
MAX_SNAPSHOT_BYTES = 512 * 1024
MAX_NOTEBOOK_BYTES = 16 * 1024**2
MAX_TEXT = 400
_TAG = "plan22_live_report"

_COUNTERS = {"accepted_decisions": "Accepted", "eligible_transitions": "Eligible",
             "replay_visits": "Replay visits", "fitted_prefix": "Fitted prefix", "pending_rows": "Pending rows"}
_PRACTICE_COUNTS = {
    "clean_wins": "Clean wins", "recovered_wins": "Recovered wins", "resets": "Resets",
    "contact_onsets": "Unsafe onsets", "recoveries": "Recoveries", "gate_opportunities": "Coaching opportunities",
    "gate_openings": "Open gates", "hint_proposals": "Proposed hints", "hint_deliveries": "Delivered hints",
    "hint_exposures": "Seen hints", "hint_executions": "Executed corrections", "hint_responses": "Responses",
    "steering_bouts": "Steering bouts", "reversals": "Reversals", "fallbacks": "Fallbacks",
}
_PRACTICE_SCALARS = {
    "contact_seconds": "Contact (s)", "separation_seconds": "Mean time to separation (s)",
    "stalled_seconds": "Stalled (s)", "coaching_seconds": "Coaching window (s)",
    "following_seconds": "Following corrections (s)", "visual_reward": "Visual reward", "contact_reward": "Contact reward",
    "success_reward": "Success reward", "timeout_reward": "Timeout reward", "task_return": "Practice return",
    "actor_loss": "Actor loss", "critic_loss": "Critic loss", "td_residual": "TD residual", "clipping_rate": "Clipping",
    "critic_disagreement": "Critic disagreement", "archive_error": "Archive error", "replay_utilization": "Replay utilization",
    "difficulty": "Mean difficulty",
}
_TIMING = {"samples": "Samples", "p95_seconds": "Service p95 (s)", "p99_seconds": "Service p99 (s)",
           "fallback_rate": "Fallback rate", "active_seconds": "Active (s)", "forecast_seconds": "Forecast (s)",
           "free_bytes": "Free (GiB)", "projected_bytes": "Projected (GiB)", "reserve_bytes": "Reserve (GiB)"}
_BRANCH = {"predicted_variance_reduction": "Predicted variance reduction", "gap_error_reduction": "Squared gap error reduction",
           "predicted_knowledge_gain": "Predicted knowledge gain", "preferred_return_gain": "Preferred-action return gain",
           "actor_log_density_change": "Actor log-density change", "observed_return": "Observed branch return"}
_LAYOUT_BEHAVIOR = {"closest_approach": "Mean clean closest approach", "steering_bouts": "Steering bouts",
                    "reversals": "Reversals", "stalled_seconds": "Stalled (s)", "action_failures": "Action failures"}


class ArtifactError(ValueError):
    """Incompatible, unsafe or inconsistent report evidence."""


def _require(ok, message):
    if not ok:
        raise ArtifactError(f"Plan22 report: {message}")


def _read(path, maximum):
    _require(not path.is_symlink() and path.is_file(), f"not a regular artifact: {path}")
    try:
        with path.open("rb") as stream:
            data = stream.read(maximum + 1)
    except OSError as exc:
        raise ArtifactError(f"Plan22 report: could not read {path}") from exc
    _require(len(data) <= maximum, f"artifact exceeds {maximum} bytes: {path}")
    return data


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result, f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _object(value, label, optional, required=()):
    _require(isinstance(value, dict), f"{label} must be an object")
    keys = set(value)
    _require(set(required) <= keys, f"{label} missing {', '.join(sorted(set(required) - keys))}")
    extra = keys - set(optional) - set(required)
    _require(not extra, f"{label} unknown fields: {', '.join(sorted(extra)[:5])}")


def _list(value, bound, label):
    _require(isinstance(value, list) and len(value) <= bound, f"{label} must be a list of at most {bound} entries")
    return value


def _text(value, label):
    _require(type(value) is str and 0 < len(value) <= MAX_TEXT and value.isprintable(), f"invalid {label} text")
    return value


def _number(value, label, low=-1e15, high=1e15):
    _require(type(value) in (int, float) and low <= value <= high, f"invalid finite {label}")


def _count(value, label, maximum=10**15):
    _require(type(value) is int and 0 <= value <= maximum, f"invalid {label} count")


def _bool(value, label):
    _require(type(value) is bool, f"{label} must be Boolean")


def _enum(value, choices, label):
    _require(type(value) is str and value in choices, f"invalid {label}")


def _scalars(row, counts=(), numbers=(), texts=(), flags=()):
    for key in counts:
        if key in row:
            _count(row[key], key)
    for key in numbers:
        if key in row:
            _number(row[key], key)
    for key in texts:
        if key in row:
            _text(row[key], key)
    for key in flags:
        if key in row:
            _bool(row[key], key)


def _relative(value):
    _text(value, "artifact path")
    path = Path(value)
    _require(path.parts and not path.is_absolute() and ".." not in path.parts and "\\" not in value
             and ":" not in value, "artifact path must be relative and stay in the run root")
    return path


def _design(raw):
    design = raw.get("design", {})
    _object(design, "design", ("mode", "checkpoints", "endpoint_panel_size", "common_panel_size"))
    mode = design.get("mode", "plan22")
    _enum(mode, ("plan22", "smoke"), "mode")
    grid = _list(design["checkpoints"], len(CHECKPOINTS), "checkpoint grid") if "checkpoints" in design else CHECKPOINTS
    for n in grid:
        _count(n, "checkpoint", CHECKPOINTS[-1])
    _require(len(grid) >= 2 and grid[0] == 0 and list(grid) == sorted(set(grid)), "invalid checkpoint grid")
    common, endpoint = design.get("common_panel_size", 4), design.get("endpoint_panel_size", 8)
    _count(common, "common panel size", 4)
    _count(endpoint, "endpoint panel size", 8)
    _require(1 <= common <= endpoint, "invalid panel sizes")
    if mode != "smoke":
        _require(tuple(grid) == CHECKPOINTS and endpoint == 8 and common in (3, 4), "incompatible Plan22 design")
    return {"mode": mode, "checkpoints": tuple(grid), "common_panel_size": common, "endpoint_panel_size": endpoint}


def _validate_checkpoints(raw, design):
    grid, endpoint = design["checkpoints"], design["endpoint_panel_size"]
    common_ids = raw.get("common_layout_ids", {})
    _object(common_ids, "common_layout_ids", DIFFICULTIES)
    for ids in common_ids.values():
        for layout in _list(ids, design["common_panel_size"], "common layout IDs"):
            _text(layout, "layout ID")
        _require(len(set(ids)) == len(ids) == design["common_panel_size"], "invalid common layout IDs")
    rows = _list(raw.get("checkpoints", []), len(CONDITIONS) * len(grid) + 1, "checkpoints")
    by_key, endpoint_ids, blocked_by_id = {}, {}, {}
    for row in rows:
        _object(row, "checkpoint", (*_COUNTERS, "simulated_seconds", "practice", "panels"), ("condition", "n"))
        condition, n = row["condition"], row["n"]
        _enum(condition, (*CONDITIONS, "shared"), "checkpoint condition")
        _count(n, "physical checkpoint", grid[-1])
        _require(n in grid and (condition, n) not in by_key, "invalid or duplicate checkpoint")
        _require(condition != "shared" or (n == 0 and raw.get("shared_baseline_verified") is True),
                 "shared baseline requires verified initialization identity")
        by_key[condition, n] = row
        _scalars(row, counts=_COUNTERS)
        if "simulated_seconds" in row:
            _number(row["simulated_seconds"], "simulated seconds", low=0)
        _require(row.get("fitted_prefix", 0) <= n and row.get("accepted_decisions", 0) <= n,
                 "checkpoint cannot include later experience")
        practice = row.get("practice", {})
        _object(practice, "practice", (*_PRACTICE_COUNTS, *_PRACTICE_SCALARS))
        _scalars(practice, counts=_PRACTICE_COUNTS, numbers=_PRACTICE_SCALARS)
        seen_difficulties = set()
        for panel in _list(row.get("panels", []), len(DIFFICULTIES), "panels"):
            _object(panel, "panel", (), ("difficulty", "complete", "layouts"))
            difficulty, complete = panel["difficulty"], panel["complete"]
            _enum(difficulty, DIFFICULTIES, "panel difficulty")
            _bool(complete, "panel complete")
            _require(difficulty not in seen_difficulties and difficulty in common_ids, "duplicate panel or missing common layout IDs")
            seen_difficulties.add(difficulty)
            is_endpoint = n in (0, grid[-1])
            expected = endpoint if is_endpoint else design["common_panel_size"]
            seen = set()
            for layout in _list(panel["layouts"], expected, "panel layouts"):
                _object(layout, "layout", ("failure_mode", "first_contact", *_LAYOUT_BEHAVIOR),
                        ("layout_id", "blocked", "clean_success", "clean_passage", "discounted_return"))
                _scalars(layout, flags=("blocked", "clean_success"), texts=("layout_id", "failure_mode", "first_contact"),
                         counts=("steering_bouts", "reversals", "action_failures"),
                         numbers=("discounted_return", "closest_approach", "stalled_seconds"))
                layout_id = layout["layout_id"]
                _require(layout_id not in seen, "duplicate layout in panel")
                seen.add(layout_id)
                _require(type(layout["clean_passage"]) is bool if layout["blocked"] else layout["clean_passage"] is None,
                         "clean passage is Boolean on blocked starts and null on open starts")
                key = difficulty, layout_id
                _require(blocked_by_id.setdefault(key, layout["blocked"]) == layout["blocked"], "paired layout obstruction mismatch")
            common = set(common_ids[difficulty])
            if complete:
                _require(len(seen) == expected and common <= seen, "complete panel has incompatible layout IDs or count")
            if not is_endpoint:
                _require(seen <= common, "intermediate panel includes non-common layouts")
            elif complete:
                _require(endpoint_ids.setdefault(difficulty, seen) == seen, "unpaired endpoint layouts")
    if ("shared", 0) in by_key:
        _require(not any((condition, 0) in by_key for condition in CONDITIONS), "shared and separate baselines cannot be mixed")
    for (condition, n), row in by_key.items():
        for panel in row.get("panels", []):
            ids = endpoint_ids.get(panel["difficulty"])
            if n in (0, grid[-1]) and ids is not None:
                _require(all(layout["layout_id"] in ids for layout in panel["layouts"]), "unpaired partial endpoint layouts")


def _validate(raw):
    _object(raw, "snapshot", ("run_id", "design", "checkpoints", "common_layout_ids", "shared_baseline_verified",
            "timing", "diagnostics", "branches", "recordings", "details", "warnings", "repairs"),
            ("schema_version", "refreshed_at", "progress"))
    _require(type(raw["schema_version"]) is int and raw["schema_version"] == SCHEMA_VERSION, "incompatible schema_version")
    _scalars(raw, texts=("run_id", "refreshed_at"), flags=("shared_baseline_verified",))
    try:
        stamp = datetime.fromisoformat(raw["refreshed_at"].replace("Z", "+00:00"))
        _require(stamp.utcoffset() is not None, "refreshed_at must include an offset")
    except ValueError as exc:
        raise ArtifactError("Plan22 report: refreshed_at must be an ISO timestamp with offset") from exc
    design = _design(raw)
    progress = raw["progress"]
    _object(progress, "progress", ("condition", "n", "completed_intervals", *_COUNTERS,
            "charged_seconds", "remaining_seconds", "forecast_seconds"), ("phase", "status"))
    _enum(progress["status"], ("pending", "running", "paused", "failed", "completed"), "status")
    _count(progress["phase"], "phase", len(PHASES) - 1)
    if "condition" in progress:
        _enum(progress["condition"], CONDITIONS, "active condition")
    _scalars(progress, counts=("completed_intervals", "n", *_COUNTERS))
    n = progress.get("n")
    _require(n is None or (n <= design["checkpoints"][-1] and progress.get("fitted_prefix", 0) <= n
                          and progress.get("accepted_decisions", 0) <= n), "invalid live physical/fit counts")
    _require(progress.get("completed_intervals", 0) <= len(CONDITIONS) * design["checkpoints"][-1], "invalid total interval count")
    for key in ("charged_seconds", "remaining_seconds", "forecast_seconds"):
        if key in progress:
            _number(progress[key], key, low=0)
    _validate_checkpoints(raw, design)
    for key in ("warnings", "repairs"):
        for message in _list(raw.get(key, []), 12, key):
            _text(message, key)
    for row in _list(raw.get("timing", []), 12, "timing"):
        _object(row, "timing", (*_TIMING, "note"), ("stage",))
        _scalars(row, counts=("samples", "free_bytes", "projected_bytes", "reserve_bytes"), texts=("stage", "note"))
        for key in ("p95_seconds", "p99_seconds", "active_seconds", "forecast_seconds", "fallback_rate"):
            if key in row:
                _number(row[key], key, low=0, high=1 if key == "fallback_rate" else 1e15)
    for row in _list(raw.get("diagnostics", []), 24, "diagnostics"):
        _object(row, "diagnostic", ("unit", "note"), ("label", "value"))
        _scalars(row, texts=("label", "unit", "note"))
        if type(row["value"]) is str:
            _text(row["value"], "diagnostic value")
        elif type(row["value"]) is not bool:
            _number(row["value"], "diagnostic value")
    branch_keys = set()
    for row in _list(raw.get("branches", []), 180, "branches"):
        _object(row, "branch", (*_BRANCH, "critic_swap", "note", "path"), ("case_id", "candidate", "ordinary"))
        _scalars(row, texts=("case_id", "candidate", "note"), flags=("ordinary", "critic_swap"), numbers=_BRANCH)
        key = row["case_id"], row["candidate"]
        _require(key not in branch_keys, "duplicate branch candidate")
        branch_keys.add(key)
        if "path" in row:
            _relative(row["path"])
    for row in _list(raw.get("recordings", []), 160, "recordings"):
        _object(row, "recording", ("preselected", "stage", "note", "guidance"),
                ("kind", "condition", "difficulty", "outcome", "path", "label"))
        _scalars(row, texts=("label", "outcome", "note", "guidance"), flags=("preselected",))
        _enum(row["kind"], ("practice", "test"), "recording kind")
        _enum(row["condition"], (*CONDITIONS, "shared"), "recording condition")
        _enum(row["difficulty"], (*DIFFICULTIES, "Transition A"), "recording difficulty")
        if "stage" in row:
            _enum(row["stage"], ("early", "middle", "late"), "recording stage")
        _relative(row["path"])
    for row in _list(raw.get("details", []), 12, "details"):
        _object(row, "detail link", (), ("label", "path"))
        _text(row["label"], "detail label")
        _relative(row["path"])
    return design


def load_report(root=DEFAULT_ROOT):
    """Read one bounded, atomically published artifact; absence is pending, not evidence."""
    root = Path(root).resolve()
    path = root / SNAPSHOT_NAME
    if not path.exists() and not path.is_symlink():
        return {"root": root, "progress": {}, "design": _design({})}
    try:
        raw = json.loads(_read(path, MAX_SNAPSHOT_BYTES), object_pairs_hook=_unique_object)
    except (ValueError, RecursionError) as exc:
        raise ArtifactError(f"Plan22 report: invalid snapshot: {exc}") from exc
    design = _validate(raw)
    return {**raw, "root": root, "design": design}


def _output(**data):
    from nbformat.v4 import new_output

    return new_output("display_data", data={key.replace("_", "/"): value for key, value in data.items()})


def _e(value):
    return html.escape(str(value))


def _shown(value):
    if value is None:
        return "Not reported"
    if type(value) is bool:
        return "Yes" if value else "No"
    return f"{value:.4g}" if type(value) is float else str(value)


def _paragraph(note):
    return _output(text_html=f"<p>{_e(note)}</p>", text_plain=note)


def _table(title, columns, rows, note="", *, collapsed=False):
    if not rows:
        return []
    head = "".join(f"<th>{_e(col)}</th>" for col in columns)
    body = "".join("<tr>" + "".join(f"<td>{_e(_shown(value))}</td>" for value in row) + "</tr>" for row in rows)
    table = f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table><p>{_e(note)}</p>"
    heading = f"<h3>{_e(title)}</h3>"
    rich = f"<details><summary>{_e(title)}</summary>{table}</details>" if collapsed else heading + table
    plain = [title, " | ".join(columns), *(" | ".join(map(_shown, row)) for row in rows), note]
    return [_output(text_html=rich, text_plain="\n".join(plain))]


def _figure(figure, caption):
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    with BytesIO() as stream:
        FigureCanvasAgg(figure).print_png(stream)
        return _output(image_png=b64encode(stream.getvalue()).decode("ascii"), text_plain=caption)


def _figure_grid(rows=1, cols=1, height=2.7):
    from matplotlib.figure import Figure

    figure = Figure(figsize=(8.4, height), dpi=105, layout="constrained")
    return figure, figure.subplots(rows, cols, squeeze=False)


def _link(snapshot, directory, relative, label):
    root = snapshot["root"]
    path = root / _relative(relative)
    try:
        if not path.resolve().is_relative_to(root) or not path.is_file():
            return None
    except (OSError, RuntimeError):
        return None
    url = quote(Path(os.path.relpath(path, directory)).as_posix(), safe="/")
    return f'<a href="{url}">{_e(label)}</a>'


def _smooth(x):
    x = min(1.0, max(0.0, x))
    return x**3 * (10 + x * (-15 + x * 6))


def _curriculum():
    figure, axes = _figure_grid()
    axis = axes[0, 0]
    intervals = range(0, 2049, 8)
    difficulty = [_smooth((n - 512) / 1024) for n in intervals]
    advice = [.5 - .375 * _smooth((n - 256) / 256) - .125 * _smooth((n - 512) / 1024) for n in intervals]
    tilt = [1 - .75 * _smooth((n - 512) / 1024) - .25 * _smooth((n - 1536) / 512) for n in intervals]
    for series, color, style, label in zip((difficulty, advice, tilt), COLORS[1:4], STYLES[:3],
            ("Difficulty (all)", "Advice gate (HR, HC)", "Creativity tilt (V, C, HC)")):
        axis.plot(intervals, series, color=color, linestyle=style, label=label)
    for checkpoint in CHECKPOINTS:
        axis.axvline(checkpoint, color="0.8", linewidth=.65, zorder=0)
    axis.set(xticks=CHECKPOINTS, ylim=(-.02, 1.03), xlabel="Fresh physical intervals", ylabel="Fraction (0 to 1)")
    axis.legend(loc="center left", fontsize=8)
    return _figure(figure, "Planned curriculum. Vertical lines mark strict tests; tilt is a fraction of the log-odds cap, not a probability.")


def progress_outputs(snapshot):
    progress = snapshot["progress"]
    if not progress:
        return [_paragraph("Awaiting the first published Plan22 snapshot. No results available."), _curriculum()]
    goal = len(CONDITIONS) * snapshot["design"]["checkpoints"][-1]
    completed = progress.get("completed_intervals")
    work = f"{completed:,} / {goal:,}" if completed is not None else f"not reported / {goal:,}"
    phase = progress["phase"]
    def hours(key):
        return f"{progress[key] / 3600:.2f} h" if key in progress else "not reported"

    summary = (f"Last refresh: {snapshot['refreshed_at']} | Phase {phase}: {PHASES[phase]} | "
               f"{progress['status'].title()} | Condition: {progress.get('condition', 'none')} | Fresh intervals: {work}")
    if snapshot.get("run_id"):
        summary += f" | Run: {snapshot['run_id']}"
    counts = [("Physical n", progress["n"])] if "n" in progress else []
    counts.extend((label, progress[key]) for key, label in _COUNTERS.items() if key in progress)
    budget = (f"Active compute: {hours('charged_seconds')} charged, {hours('remaining_seconds')} remaining; "
              f"forecast: {hours('forecast_seconds')}. Plan22 hard ceiling: 28 h.")
    notes = [summary, " | ".join(f"{label}: {value:,}" for label, value in counts), budget]
    if snapshot["design"]["mode"] == "smoke":
        notes.append("Smoke run: reduced design; not evidence about the five-path pilot.")
    if progress["status"] != "completed":
        notes.append("Live partial data. Committed complete panels only enter comparisons.")
    elif not _block_complete(snapshot):
        notes.append("Runner marked complete, but the reported panels are incomplete; this is a partial comparison.")
    if progress.get("forecast_seconds", 0) > 28 * 3600:
        notes.append("Warning: revised forecast exceeds the active compute ceiling.")
    notes.extend("Warning: " + note for note in snapshot.get("warnings", []))
    return [_paragraph(note) for note in notes if note] + [_curriculum()]


def diagnostic_outputs(snapshot):
    outputs = []
    timings = snapshot.get("timing", [])
    for fields, title in ((tuple(_TIMING)[:4], "Service and Action Delivery"),
                          (tuple(_TIMING)[4:], "Compute Forecast and Storage")):
        fields = [key for key in fields if any(key in row for row in timings)]
        if fields:
            def convert(key, value):
                if value is not None and key.endswith("_bytes"):
                    return value / 1024**3
                if value is not None and key == "fallback_rate":
                    return f"{value:.1%}"
                return value

            note = ("Readiness: aim for p95 <= 0.8 s; allow <= 0.95 s with p99 < 1 s and non-startup fallback <= 1%."
                    if fields[0] in tuple(_TIMING)[:4] else "Forecasts are separate from charged elapsed time.")
            outputs += _table(title, ("Stage", *(_TIMING[key] for key in fields)),
                              [(row["stage"], *(convert(key, row.get(key)) for key in fields))
                               for row in timings if any(key in row for key in fields)], note)
    outputs.extend(_paragraph(row["stage"] + ": " + row["note"]) for row in timings if "note" in row)
    diagnostics = snapshot.get("diagnostics", [])
    outputs += _table("Calibration and Diagnostics", ("Measurement", "Value", "Context"),
                      [(row["label"], " ".join(filter(None, (_shown(row["value"]), row.get("unit")))), row.get("note", ""))
                       for row in diagnostics[:12]])
    outputs += _table("Additional Diagnostics", ("Measurement", "Value", "Context"),
                      [(row["label"], " ".join(filter(None, (_shown(row["value"]), row.get("unit")))), row.get("note", ""))
                       for row in diagnostics[12:]], collapsed=True)
    branches = snapshot.get("branches", [])
    if not branches:
        return outputs or [_paragraph("No resource or branch evidence has been published yet.")]
    outputs.append(_paragraph("Development branches are counterfactual diagnostics, not learner experience. A trial can improve a future choice even when its own return is worse."))
    pairings = (("predicted_variance_reduction", "gap_error_reduction"), ("predicted_knowledge_gain", "preferred_return_gain"))
    points = [(x, y, [row for row in branches if x in row and y in row]) for x, y in pairings]
    points = [(x, y, data) for x, y, data in points if data]
    if points:
        figure, axes = _figure_grid(cols=len(points), height=3.1)
        for axis, (x, y, data) in zip(axes[0], points):
            for ordinary, label, color in ((True, "Ordinary", COLORS[0]), (False, "Alternative", COLORS[1])):
                group = [row for row in data if row["ordinary"] == ordinary]
                axis.scatter([row[x] for row in group], [row[y] for row in group], s=19, alpha=.72, label=label, color=color)
            axis.axhline(0, color="0.75", linewidth=.8)
            axis.set(xlabel=_BRANCH[x], ylabel=_BRANCH[y], title=f"{len(data)} candidates, {len({r['case_id'] for r in data})} situations")
        axes[0, 0].legend(fontsize=8)
        outputs.append(_figure(figure, "Predicted evidence versus observed development change. Candidates within a situation are paired, not independent."))
    grouped = defaultdict(list)
    for row in branches:
        grouped[row["case_id"]].append(row)
    for x, y, _ in points:
        same, different, ties = 0, 0, 0
        for rows in grouped.values():
            for a, b in combinations((r for r in rows if x in r and y in r), 2):
                direction = (a[x] - b[x]) * (a[y] - b[y])
                same += direction > 0
                different += direction < 0
                ties += direction == 0
        if same + different + ties:
            outputs.append(_paragraph(f"{_BRANCH[x]}: {same}/{same + different} non-tied within-situation rankings agree "
                                      f"with observed change ({ties} tied pairs)." if same + different else
                                      f"{_BRANCH[x]}: all {ties} within-situation comparisons tied."))
    example = next((rows for rows in grouped.values()
                    if any(a["ordinary"] and "observed_return" in a and "preferred_return_gain" in a
                           and any(not b["ordinary"] and "observed_return" in b and "preferred_return_gain" in b
                                   and b["observed_return"] < a["observed_return"]
                                   and b["preferred_return_gain"] > a["preferred_return_gain"] for b in rows)
                           for a in rows)), None)
    if example is None:
        example = next((rows for rows in grouped.values() if len(rows) > 1 and any(r["ordinary"] for r in rows)), None)
        note = "A paired example; no published pair showed both lower observed return and higher preferred-action gain."
    else:
        note = "In this situation an alternative had lower observed return but greater gain on a later choice than the ordinary branch."
    if example:
        columns = [k for k in ("observed_return", "predicted_knowledge_gain", "preferred_return_gain", "actor_log_density_change")
                   if any(k in row for row in example)]
        outputs += _table("Example: " + example[0]["case_id"], ("Candidate", "Ordinary", *(_BRANCH[k] for k in columns)),
                          [(row["candidate"], row["ordinary"], *(row.get(k) for k in columns)) for row in example[:5]], note)
        outputs.extend(_paragraph(row["candidate"] + ": " + row["note"]) for row in example[:5] if row.get("note"))
    swaps = [row["critic_swap"] for row in branches if "critic_swap" in row]
    if swaps:
        outputs.append(_paragraph(f"Critic swaps: {sum(swaps)}/{len(swaps)} audited candidates."))
    return outputs


def _index(snapshot):
    return {(row["condition"], row["n"]): row for row in snapshot.get("checkpoints", [])}


def _panel(index, condition, n, difficulty, common=None):
    row = index.get((condition, n), index.get(("shared", 0), {}) if n == 0 else {})
    panel = next((p for p in row.get("panels", []) if p["difficulty"] == difficulty and p["complete"]), None)
    return {layout["layout_id"]: layout for layout in panel["layouts"]
            if common is None or layout["layout_id"] in common} if panel else {}


def _summary(panel):
    values = list(panel.values())
    if not values:
        return None
    blocked = [row for row in values if row["blocked"]]
    return {"starts": len(values), "wins": sum(r["clean_success"] for r in values), "blocked": len(blocked),
            "passages": sum(r["clean_passage"] for r in blocked), "return": mean(r["discounted_return"] for r in values)}


def _block_complete(snapshot):
    index = _index(snapshot)
    return all(_panel(index, condition, n, difficulty) for condition in CONDITIONS
               for n in snapshot["design"]["checkpoints"] for difficulty in DIFFICULTIES)


def _curves(snapshot, index, difficulty):
    common = snapshot.get("common_layout_ids", {}).get(difficulty, ())
    return {condition: {n: _summary(_panel(index, condition, n, difficulty, common))
                        for n in snapshot["design"]["checkpoints"]} for condition in CONDITIONS}


def _curve_outputs(snapshot, index):
    grid = snapshot["design"]["checkpoints"]
    figures = []
    for by_time in (False, True):
        if by_time and not any(row.get("simulated_seconds", 0) > 0 for row in index.values()):
            continue
        fig, axes = _figure_grid(rows=2, cols=2, height=5.3)
        handles = {}
        for j, difficulty in enumerate(DIFFICULTIES):
            curves = _curves(snapshot, index, difficulty)
            size = len(snapshot.get("common_layout_ids", {}).get(difficulty, ()))
            axes[0, j].set_title(f"{difficulty} ({size} common starts)" if size else difficulty)
            for (condition, points), color, style in zip(curves.items(), COLORS, STYLES):
                xvals = [index.get((condition, n), {}).get("simulated_seconds", 0 if n == 0 else None)
                         for n in grid] if by_time else grid
                xvals = [x / 60 if x is not None else math.nan for x in xvals] if by_time else xvals
                for axis, values in ((axes[0, j], [r["return"] if r else math.nan for r in points.values()]),
                                     (axes[1, j], [r["passages"] / r["blocked"] if r and r["blocked"] else math.nan
                                                   for r in points.values()])):
                    if not any(math.isfinite(x) and math.isfinite(y) for x, y in zip(xvals, values)):
                        continue
                    handle, = axis.plot(xvals, values, color=color, linestyle=style, marker="o", ms=3, label=condition)
                    handles[condition] = handle
            axes[1, j].set(ylim=(-.03, 1.03), xlabel="Simulated practice (min)" if by_time else "Fresh physical intervals")
            if not by_time:
                for axis in axes[:, j]:
                    axis.set_xticks(grid)
                    for n in grid[1:-1]:
                        axis.axvline(n, color="0.88", linewidth=.65, zorder=0)
            for i, axis in enumerate(axes[:, j]):
                if not any(line.get_label() in CONDITIONS for line in axis.lines):
                    axis.set_visible(False)
        axes[0, 0].set_ylabel("Mean raw discounted return")
        axes[1, 0].set_ylabel("Clean passage / blocked starts")
        if handles:
            fig.legend(handles.values(), handles.keys(), loc="outside upper center", ncol=len(handles), fontsize=8)
            figures.append(_figure(fig, "Same sealed starts at every check. Missing panels break the line; no passage estimate when none are blocked."))
    return figures


def _rates(s):
    return f"{s['wins']}/{s['starts']}", f"{s['passages']}/{s['blocked']}" if s["blocked"] else "0 blocked"


def _endpoint_outputs(snapshot, index):
    endpoint = snapshot["design"]["checkpoints"][-1]
    outputs = []
    for difficulty in DIFFICULTIES:
        rows, by_layout = [], {}
        for condition in CONDITIONS:
            start = _summary(_panel(index, condition, 0, difficulty))
            panel = _panel(index, condition, endpoint, difficulty)
            final = _summary(panel)
            if not final:
                continue
            by_layout[condition] = panel
            wins, passages = _rates(final)
            rows.append((condition, wins, passages, final["return"],
                         f"{final['wins'] - start['wins']:+d}/{final['starts']}" if start else None,
                         final["return"] - start["return"] if start else None))
        outputs += _table(f"{difficulty}: Endpoint Capability", ("Condition", "Clean wins", "Clean passage", "Return", "Win change", "Return change"), rows,
                          "Changes use the same full layout panel at initialization. Initial A measures retention.")
        if by_layout:
            ids = sorted(next(iter(by_layout.values())))
            rows = [(layout_id, *(f"{_shown(panel[layout_id]['discounted_return'])} / "
                                  f"{'won' if panel[layout_id]['clean_success'] else 'no win'} / "
                                  f"{_shown(panel[layout_id]['clean_passage']) if panel[layout_id]['blocked'] else 'open'}"
                                  for panel in by_layout.values())) for layout_id in ids]
            outputs += _table(f"{difficulty}: Paired Layouts", ("Layout", *by_layout), rows,
                              "Each cell: return / clean win / clean passage. Open starts are outside the passage denominator.", collapsed=True)
    return outputs


def _contrasts(snapshot, index):
    endpoint = snapshot["design"]["checkpoints"][-1]
    result = {}
    for label, (weights, _) in CONTRASTS.items():
        result[label] = {}
        for difficulty in DIFFICULTIES:
            panels = {c: _panel(index, c, endpoint, difficulty) for c in weights}
            if not all(panels.values()):
                continue
            first = next(iter(panels.values()))
            ids = list(first)
            blocked = [i for i in ids if first[i]["blocked"]]
            def difference(i, field):
                return sum(weight * panels[c][i][field] for c, weight in weights.items())

            result[label][difficulty] = (mean(difference(i, "discounted_return") for i in ids),
                                         sum(difference(i, "clean_success") for i in ids), len(ids),
                                         sum(difference(i, "clean_passage") for i in blocked), len(blocked))
    return result


def _area_and_crossings(snapshot, index):
    grid = snapshot["design"]["checkpoints"]
    area, crossings, checks = [], [], []
    for difficulty in DIFFICULTIES:
        curves = _curves(snapshot, index, difficulty)
        for condition, curve in curves.items():
            if 256 in curve and (point := curve[256]):
                checks.append((difficulty, condition, *_rates(point), point["return"]))
            if not all(curve.values()):
                continue
            area_return = sum((b - a) * (curve[a]["return"] + curve[b]["return"]) / 2 for a, b in zip(grid, grid[1:])) / grid[-1]
            area_passage = None
            if all(p["blocked"] for p in curve.values()):
                rate = {n: p["passages"] / p["blocked"] for n, p in curve.items()}
                area_passage = sum((b - a) * (rate[a] + rate[b]) / 2 for a, b in zip(grid, grid[1:])) / grid[-1]
            area.append((difficulty, condition, area_return, area_passage))
        for treatment, reference in (("C", "R"), ("V", "R"), ("HC", "HR")):
            ref, treat = curves[reference], curves[treatment]
            if not (ref[0] and ref[grid[-1]]):
                continue
            target = ref[grid[-1]]["return"]
            if target <= ref[0]["return"]:
                crossings.append((difficulty, treatment, reference, target, "Benchmark uninformative", "Benchmark uninformative"))
                continue
            def crossing(curve):
                if not all(curve.values()):
                    return "Pending complete curve"
                return next((n for i, n in enumerate(grid) if all(curve[k]["return"] >= target for k in grid[i:])), "Not reached")

            crossings.append((difficulty, treatment, reference, target, crossing(treat), crossing(ref)))
    return (_table("Early Check: 256 Fresh Intervals", ("Difficulty", "Condition", "Clean wins", "Clean passage", "Return"), checks)
            + _table("Learning per Observation", ("Difficulty", "Condition", "Mean return area", "Mean passage area"), area,
                     f"Trapezoidal areas divided by {grid[-1]:,}; complete common-panel curves only.")
            + _table("Observed Sustained Return Crossings", ("Difficulty", "Condition", "Reference", "Target return", "Condition n", "Reference n"), crossings,
                     "Return-only description; no interpolation or experience savings claim. Check clean performance and Initial-A retention separately."))


def _latest_outputs(snapshot, index):
    grid = snapshot["design"]["checkpoints"]
    rows, outcomes = [], []
    for difficulty in DIFFICULTIES:
        for condition in CONDITIONS:
            for n in reversed(grid):
                panel = _panel(index, condition, n, difficulty)
                if not panel:
                    continue
                label = "Shared" if n == 0 and ("shared", 0) in index else condition
                if not any(r[:3] == (difficulty, label, n) for r in rows):
                    summary = _summary(panel)
                    rows.append((difficulty, label, n, *_rates(summary), summary["return"]))
                    modes = defaultdict(int)
                    contacts = defaultdict(int)
                    for layout in panel.values():
                        if "failure_mode" in layout:
                            modes[layout["failure_mode"]] += 1
                        if "first_contact" in layout:
                            contacts[layout["first_contact"]] += 1
                    fields = [", ".join(f"{key}: {val}" for key, val in sorted(group.items())) for group in (modes, contacts)]
                    behavior = []
                    for key, name in _LAYOUT_BEHAVIOR.items():
                        values = [r[key] for r in panel.values() if key in r]
                        if values:
                            value = mean(values) if key == "closest_approach" else sum(values)
                            behavior.append(f"{name}: {_shown(value)} ({len(values)}/{len(panel)} starts)")
                    if any(fields) or behavior:
                        outcomes.append((difficulty, label, n, *fields, "; ".join(behavior)))
                break
    outputs = _table("Latest Complete Strict Tests", ("Difficulty", "Condition", "n", "Clean wins", "Clean passage", "Return"), rows,
                     "A clean win reaches the red ball before contact or deadline. Clean passage clears the blocker before unsafe contact.")
    outputs += _table("Strict Test Behavior", ("Difficulty", "Condition", "n", "Failure modes", "First contacts", "Other behavior"),
                      outcomes, collapsed=True)
    physical = {c: max((n for condition, n in index if c == condition and n), default=0) for c in CONDITIONS}
    latest = [index[c, n] for c, n in physical.items() if n]
    fields = list(_COUNTERS)
    if any(any(k in r for k in (*fields, "simulated_seconds")) for r in latest):
        outputs += _table("Practice and Fit Progress", ("Condition", "Physical n", "Simulated min", *(_COUNTERS[k] for k in fields)),
                          [(r["condition"], r["n"], r["simulated_seconds"] / 60 if "simulated_seconds" in r else None,
                            *(r.get(k) for k in fields)) for r in latest],
                          "Practice intervals include fallback and startup. Evaluations and replay visits do not advance physical n.")
    # Transpose optional counters: at most five condition columns, with detail collapsed.
    counts = {k: v for k, v in _PRACTICE_COUNTS.items() if any(k in r.get("practice", {}) for r in latest)}
    scalars = {k: v for k, v in _PRACTICE_SCALARS.items() if any(k in r.get("practice", {}) for r in latest)}
    for title, metrics in (("Recoveries, Actions and Coaching", counts), ("Practice Rewards and Learner Health", scalars)):
        outputs += _table(title, ("Measurement", *(f"{r['condition']} @ {r['n']}" for r in latest)),
                          [(label, *(r.get("practice", {}).get(k) for r in latest)) for k, label in metrics.items()],
                          "Practice permits recovery. These returns and own-target losses are not strict test scores or time spent by a human coach.",
                          collapsed=True)
    return outputs


def _contrast_text(value):
    if value is None:
        return "Pending"
    returns, wins, n, passages, blocked = value
    passage = f"{passages:+d}/{blocked} passages" if blocked else "no blocked starts"
    return f"{returns:+.3g} return; {wins:+d}/{n} wins; {passage}"


def result_outputs(snapshot):
    index = _index(snapshot)
    checkpoints = _latest_outputs(snapshot, index)
    if not any(_panel(index, c, n, d) for c in CONDITIONS for n in snapshot["design"]["checkpoints"] for d in DIFFICULTIES):
        return [_paragraph("Strict-test evidence pending: no complete reported test panels.")] + checkpoints
    contrasts = _contrasts(snapshot, index)
    paired = _table("Paired Endpoint Differences", ("Comparison", *DIFFICULTIES),
                    [(key, *(_contrast_text(row.get(d)) for d in DIFFICULTIES)) for key, row in contrasts.items() if row],
                    "First minus second, positive favors the first. Interaction is (HC - HR) - (C - R). One trained path per condition.")
    return (checkpoints + _curve_outputs(snapshot, index) + _endpoint_outputs(snapshot, index) + paired
            + _area_and_crossings(snapshot, index))


def recording_outputs(snapshot, notebook_directory=None):
    directory = Path(notebook_directory or snapshot["root"])
    outputs = []
    by_case = defaultdict(list)
    for row in snapshot.get("branches", []):
        if "path" in row:
            link = _link(snapshot, directory, row["path"], row["candidate"])
            if link:
                by_case[row["case_id"]].append((not row["ordinary"], link))
    if by_case:
        rows = []
        for case, candidates in list(by_case.items())[:6]:
            groups = (" | ".join(link for is_other, link in candidates[:5] if is_other == other) for other in (False, True))
            rows.append(f"<tr><th>{_e(case)}</th>" + "".join(f"<td>{links or 'Not saved'}</td>" for links in groups) + "</tr>")
        text = "Development branch recordings: ordinary and alternative clips from the same situation, up to six situations shown."
        outputs.append(_output(text_plain=text, text_html="<details><summary>Development Branch Recordings</summary>"
                               "<table><thead><tr><th>Situation</th><th>Ordinary</th><th>Alternatives</th></tr></thead><tbody>"
                               + "".join(rows) + "</tbody></table></details>"))
    leaves = defaultdict(list)
    for row in snapshot.get("recordings", []):
        link = _link(snapshot, directory, row["path"], row["label"])
        if link:
            key = tuple(row[k] for k in ("kind", "condition", "difficulty", "outcome"))
            leaves[key].append((row, link))
    tree = {}
    for key, candidates in sorted(leaves.items()):
        unique = {}
        for row, link in sorted(candidates, key=lambda pair: not pair[0].get("preselected", False)):
            unique.setdefault(row["path"], (row, link))
        clips = list(unique.values())
        priority = [next(((row, link) for row, link in clips if row.get("preselected") and row.get("stage") == stage), None)
                    for stage in ("early", "middle", "late")]
        chosen = [pair for pair in priority if pair is not None]
        chosen.extend(pair for pair in clips if pair not in chosen)
        node = tree
        for k in key[:-1]:
            node = node.setdefault(k, {})
        node[key[-1]] = chosen[:3]

    def render(node):
        if isinstance(node, dict):
            return "".join(f"<details><summary>{_e(k)}</summary>{render(value)}</details>" for k, value in node.items())
        lines = []
        for row, link in node:
            captions = [row.get("stage"), "Preselected" if row.get("preselected") else None,
                        "Guidance: " + row["guidance"] if "guidance" in row else None, row.get("note")]
            caption = "; ".join(part for part in captions if part)
            lines.append(f"<li>{link}{': ' + _e(caption) if caption else ''}</li>")
        return "<ul>" + "".join(lines) + "</ul>"

    if tree:
        text = ("Saved camera/top-down clips, up to three per practice/test, condition, difficulty and outcome. "
                "The clips are examples, not estimates of success rates. Startup and fallback are not guidance.")
        outputs.append(_output(text_plain=text, text_html="<details><summary>Practice and Test Recordings</summary>"
                               + f"<p>{_e(text)}</p>" + render(tree) + "</details>"))
    return outputs or [_paragraph("No saved recordings are available to link yet.")]


def conclusion_outputs(snapshot, notebook_directory=None):
    directory = Path(notebook_directory or snapshot["root"])
    contrasts = _contrasts(snapshot, _index(snapshot))
    def finding(value):
        if value is None:
            return "Pending"
        returns, wins, _, passages, _ = value
        if not wins and not passages:
            return "Higher return only" if returns > 0 else "Lower return only" if returns < 0 else "No net endpoint difference"
        if wins >= 0 and passages >= 0:
            return "Higher clean performance" + (", lower return" if returns < 0 else "")
        if wins <= 0 and passages <= 0:
            return "Lower clean performance" + (", higher return" if returns > 0 else "")
        return "Wins and passage moved in opposite directions"

    outputs = _table("What the Pilot Can Say", ("Comparison", "Question", *DIFFICULTIES),
                     [(label, question, *(finding(contrasts[label].get(d)) for d in DIFFICULTIES))
                      for label, (_, question) in CONTRASTS.items()],
                     "Each statement describes a paired difference, or a difference of differences for the interaction.")
    outputs.append(_paragraph("One fitted history per condition. Paired starts describe these policies, not uncertainty across learners. "
                              "Better return without clean navigation, or a tie at zero wins, does not establish mastery or coaching substitution. "
                              "Development branches can suggest a mechanism, not establish a fresh-path result."))
    outputs.extend(_paragraph("Material repair: " + note) for note in snapshot.get("repairs", []))
    links = [_link(snapshot, directory, row["path"], row["label"]) for row in snapshot.get("details", [])]
    if any(links):
        outputs.append(_output(text_html="<details><summary>Linked Diagnostics</summary>" + "<br>".join(filter(None, links))
                               + "</details>", text_plain="Larger saved diagnostics are linked separately."))
    return outputs


def display(outputs):
    from IPython.display import display as show

    for output in outputs:
        show(output["data"], raw=True)


_INTRO = """# Plan 22: Creativity in Simulated PiCar Practice

At equal practice and with the same access to advice, can choosing actions for what they teach improve later unassisted navigation?

**R** ordinary practice; **V** contrast precision; **C** decision relevance; **HR** ordinary with limited coaching; **HC** decision relevance with limited coaching.

**Primary comparisons:** C - R and HC - HR. Practice allows recovery after an unsafe contact. Strict tests end on the first unsafe contact and use the ordinary unassisted student: no hints, exploration tilt, or sampling noise.
"""


def build_notebook(root=DEFAULT_ROOT, notebook=DEFAULT_NOTEBOOK):
    """Atomically refresh tagged report cells without changing user cells or sealed runs."""
    import nbformat

    snapshot = load_report(root)
    root, output = snapshot["root"], Path(notebook)
    target = output.resolve()
    _require(output.suffix == ".ipynb" and not output.is_symlink(), "unsafe notebook output")
    _require(not target.is_relative_to(root / "units") and not any((p / "COMPLETED").exists() for p in target.parents),
             "cannot publish inside immutable artifacts")
    if output.exists():
        try:
            book = nbformat.reads(_read(output, MAX_NOTEBOOK_BYTES).decode("utf-8"), as_version=nbformat.NO_CONVERT)
            nbformat.validate(book)
            _require(book.nbformat == 4, "notebook must be v4")
        except (ValueError, AttributeError, KeyError, nbformat.ValidationError) as exc:
            raise ArtifactError(f"Plan22 report: invalid existing notebook: {exc}") from exc
    else:
        book = nbformat.v4.new_notebook()

    def expression(path):
        return (f"project / {str(path.relative_to(PROJECT))!r}" if path.is_relative_to(PROJECT)
                else f"Path({str(path)!r})")

    bootstrap = ("from pathlib import Path\nimport sys\n"
                 "for project in (Path.cwd(), *Path.cwd().parents):\n"
                 "    if (project / 'numerical_experiment/picar_creativity/report.py').is_file():\n"
                 "        if str(project) not in sys.path:\n            sys.path.insert(0, str(project))\n"
                 "        break\nelse:\n    raise RuntimeError('Open from within the project checkout.')\n"
                 "from numerical_experiment.picar_creativity import report\n"
                 f"snapshot = report.load_report({expression(root)})\n")
    sections = (("progress", "Progress and Curriculum", progress_outputs, False),
                ("pilots", "Resource Pilot and Development Branches", diagnostic_outputs, False),
                ("results", "Unassisted Outcomes", result_outputs, False),
                ("recordings", "Recordings", recording_outputs, True),
                ("conclusion", "Interpretation and Limits", conclusion_outputs, True))
    used = {cell.get("id") for cell in book.cells if not cell.metadata.get(_TAG)}

    def own(cell, name):
        identifier = "plan22-" + name
        while identifier in used:
            identifier += "-new"
        used.add(identifier)
        cell["id"], cell.metadata[_TAG] = identifier, True
        return cell

    cells = [own(nbformat.v4.new_markdown_cell(_INTRO), "intro")]
    for name, title, function, needs_directory in sections:
        arguments = f", {expression(target.parent)}" if needs_directory else ""
        outputs = function(snapshot, target.parent) if needs_directory else function(snapshot)
        cells.extend((own(nbformat.v4.new_markdown_cell("## " + title), name + "-title"),
                      own(nbformat.v4.new_code_cell(bootstrap + f"report.display(report.{function.__name__}(snapshot{arguments}))",
                                                    outputs=outputs), name)))
    # Replace at the original position, preserving the order of unrelated cells.
    generated = iter(cells)
    book.cells = [next(generated, None) if cell.metadata.get(_TAG) else cell for cell in book.cells]
    book.cells = [cell for cell in book.cells if cell is not None] + list(generated)
    nbformat.validate(book)
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".plan22-report-", suffix=".ipynb", dir=output.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            nbformat.write(book, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, output)
    finally:
        Path(name).unlink(missing_ok=True)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--notebook", type=Path, default=DEFAULT_NOTEBOOK)
    args = parser.parse_args(argv)
    try:
        print(build_notebook(args.root, args.notebook))
    except ArtifactError as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
