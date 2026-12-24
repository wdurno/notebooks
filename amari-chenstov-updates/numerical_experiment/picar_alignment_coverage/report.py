"""Concise Fix10 reporting from bounded scalar summaries, never runtime state.

Only COMPLETED unit summaries are evidence; progress is provisional. Producer
version labels are provenance, while schema_version=1 defines this reader's API.
"""

from __future__ import annotations

import copy
import html
import json
import math
import os
from pathlib import Path
import tempfile
from urllib.parse import quote

from numerical_experiment.picar_spatial_student import report as _fix9


VERSION = "plan19-phase3-fix10-report-v6"
_TAG = "plan19_phase3_fix10"
DEFAULT_NOTEBOOK = Path(__file__).resolve().parents[1] / "picar/plan19_results.ipynb"
ENVIRONMENTS = ("initial_A", "final_A")
OPERATIONS = {"software", "numerical", "resource", "collection", "reuse", "features_raw",
              "distillation", "development", "selection", "features", "initial_fit",
              "initial_archive", "trajectory", "final_audit"}
MAX_JSON_BYTES, MAX_PROGRESS_BYTES, MAX_TOTAL_BYTES = 8 * 1024**2, 2 * 1024**2, 64 * 1024**2
MAX_COLLECTION_BYTES, MAX_COLLECTION_NODES = 64 * 1024**2, 2_000_000
MAX_JSON_NODES = 500_000
MAX_HISTORY_BYTES, MAX_UNITS, MAX_SCAN_DIRS = 64 * 1024**2, 128, 512
_prior = _fix9._prior
_number, _shown, _html, _figure = _fix9._number, _fix9._shown, _fix9._html, _fix9._figure
_mean, _task, _layout_id = _fix9._mean, _fix9._task, _fix9._layout_id
_collapsed = _prior._collapsed


class ArtifactError(ValueError):
    """Malformed, incompatible, unsafe or oversized reporting artifact."""


def _require(ok, message):
    if not ok:
        raise ArtifactError("Fix10: " + message)


def _count(value):
    return type(value) is int and value >= 0


def _rows(value, context):
    _require(isinstance(value, list) and len(value) <= 20_000
             and all(isinstance(row, dict) for row in value), context + " must be a bounded object list")
    return value


def _schema(value, required=False):
    _require(type(value.get("schema_version", None if required else 1)) is int
             and value.get("schema_version", 1) == 1, "schema_version must be 1")
    if required or "version" in value:
        _require(isinstance(value.get("version"), str) and bool(value["version"]), "version label required")


def _read(path, limit):
    try:
        return _prior._read(path, limit)
    except _prior.ArtifactError as exc:
        raise ArtifactError("Fix10: " + str(exc)) from exc


def _json(data, context, *, max_nodes=None):
    def invalid(value):
        raise ArtifactError(f"Fix10: nonfinite JSON in {context}: {value}")

    try:
        value = json.loads(data, parse_constant=invalid)
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise ArtifactError(f"Fix10: invalid JSON in {context}: {exc}") from exc
    _require(isinstance(value, dict), f"JSON object required: {context}")
    remaining = MAX_JSON_NODES if max_nodes is None else max_nodes

    def visit(item, depth=0):
        nonlocal remaining
        remaining -= 1
        _require(remaining >= 0 and depth <= 24, "JSON complexity bound exceeded")
        if isinstance(item, dict):
            for child in item.values():
                visit(child, depth + 1)
        elif isinstance(item, list):
            _require(len(item) <= _prior.MAX_ROWS, "JSON array bound exceeded")
            for child in item:
                visit(child, depth + 1)
        else:
            _require(item is None or type(item) is bool or isinstance(item, str) or _number(item),
                     "nonfinite or nonscalar JSON value")

    visit(value)
    return value


def _selected_epoch(summary):
    if "selected_epoch" in summary:
        return summary["selected_epoch"]
    best = summary.get("best", {})
    if isinstance(best, dict):
        if "epoch" in best:
            return best["epoch"]
        if isinstance(best.get("kl"), dict):
            return best["kl"].get("epoch")
    return summary.get("candidates", {}).get("kl", {}).get("epoch")


def _selected_curve(summary):
    return next((r for r in summary["curves"] if r["epoch"] == _selected_epoch(summary)), None)


def _curves(value, sealed=False):
    rows = _rows(value, "curves")
    epochs = set()
    for row in rows:
        epoch = row.get("epoch")
        _require(_count(epoch) and epoch not in epochs, "invalid/duplicate curve epoch")
        epochs.add(epoch)
        if sealed:
            _require(all(_number(row.get(split + "_kl")) for split in ("train", "validation")),
                     "distillation requires train/validation KL")
        for key, item in row.items():
            if key.endswith("_count") or key in ("exposures", "steps"):
                _require(item is None or _count(item), "invalid curve count: " + key)
            elif key.startswith(("train_", "validation_")) or key in ("learning_rate", "clipping_fraction"):
                _require(item is None or _number(item), "invalid scalar metric: " + key)
    return rows


def _episode(value, heldout=False):
    _require(type(value.get("success")) is bool, "episode.success must be Boolean")
    for key in ("task_return", "raw_return", "difficulty", "difficulty_start", "difficulty_end"):
        _require(value.get(key) is None or _number(value[key]), "invalid episode." + key)
    for video in _rows(value.get("videos") or [], "videos"):
        _require(isinstance(video.get("path"), str) and bool(video["path"]), "video path required")
    if heldout:
        _require(_number(_task(value)) and not any(value.get(k, False) for k in
                 ("guidance_active", "exploration_active", "learning_active"))
                 and value.get("guidance_return", 0) in (None, 0), "evaluation must be finite and unassisted")


def _summary(value):
    _schema(value, required=True)
    _require(value.get("operation") in OPERATIONS and isinstance(value.get("settings"), dict)
             and isinstance(value.get("unit_path"), str), "invalid operation/settings/unit_path")
    operation, settings = value["operation"], value["settings"]
    for key in ("active_seconds", "seconds"):
        _require(value.get(key) is None or (_number(value[key]) and value[key] >= 0), "invalid " + key)
    for key in ("train_count", "validation_count", "exposures", "unique_histories", "raw_acquisitions", "captures"):
        _require(key not in value or _count(value[key]), "invalid " + key)
    for key in ("rows", "metrics", "coaching_metrics", "action_metrics", "archive_metrics"):
        if key in value:
            _rows(value[key], key)
    episodes = value.get("episodes", [])
    if operation in ("selection", "features_raw") and type(episodes) is int:
        _require(_count(episodes), "invalid " + operation + ".episodes")
    else:
        for episode in _rows(episodes, "episodes"):
            _episode(episode)
    if operation == "distillation":
        _require(type(settings.get("scale")) is int and settings["scale"] in (1, 2, 4), "invalid data scale")
        _require(all(_count(value.get(k)) and value[k] > 0 for k in ("train_count", "validation_count")),
                 "positive fitting denominators required")
        _require(bool(_curves(value.get("curves"), sealed=True)), "distillation curves required")
        candidates = value.get("candidates", {})
        _require(isinstance(candidates, dict) and all(isinstance(c, dict) and _count(c.get("epoch"))
                 for c in candidates.values()), "invalid candidates")
        _require(_count(_selected_epoch(value)) and _selected_curve(value) is not None,
                 "selected checkpoint must have a saved curve")
        for row in value["curves"]:
            for split in ("train", "validation"):
                _require(row.get(split + "_count", value[split + "_count"]) == value[split + "_count"],
                         "fitting curve denominator changed")
    if operation == "selection":
        scale = value.get("scale", settings.get("scale"))
        chosen = value.get("chosen")
        _require(scale in (None, 4, "4x") and chosen in (None, 4, "4x"), "only 4x may enter online learning")
    if operation == "trajectory":
        _require(settings.get("condition", value.get("condition")) == "G" and type(settings.get("index")) is int
                 and settings["index"] == 0 and _count(value.get("n")), "only one G trajectory, index 0, is supported")
        _require(_count(settings.get("total", 1024)) and settings.get("total", 1024) > 0, "invalid trajectory total")
    panels = set()
    for panel in _rows(value.get("evaluations", []), "evaluations"):
        key = panel.get("environment"), panel.get("n", 0)
        _require(key[0] in ENVIRONMENTS and _count(key[1]) and key not in panels, "invalid/duplicate panel")
        panels.add(key)
        _require(_count(panel.get("acquired_count", key[1])), "invalid actual acquisition count")
        episodes = _rows(panel.get("episodes"), "panel episodes")
        ids = [_layout_id(e) for e in episodes]
        _require(0 < len(ids) <= 8 and all(type(i) in (str, int) for i in ids)
                 and len(set(ids)) == len(ids), "invalid evaluation denominator/layout identities")
        for episode in episodes:
            _episode(episode, heldout=True)
    dataset = value.get("dataset", {})
    _require(isinstance(dataset, dict), "dataset must be an object")
    for source in (value, dataset):
        for key in ("teacher_action_counts", "action_counts"):
            if key in source:
                _require(isinstance(source[key], dict) and all(_count(v) for v in source[key].values()),
                         "invalid action counts")


def load_report(root):
    """Read only progress.json and COMPLETED summary.json files; never create root."""
    root, total = Path(root), 0
    _require(_prior._safe(root) and (not root.exists() or root.is_dir()), "invalid campaign root")

    def read(path, limit=MAX_JSON_BYTES, *, max_nodes=None):
        nonlocal total
        data = _read(path, limit)
        total += len(data)
        _require(total <= MAX_TOTAL_BYTES, "total scalar artifact bound exceeded")
        return _json(data, path, max_nodes=max_nodes)

    progress_path = root / "progress.json"
    progress = read(progress_path, MAX_PROGRESS_BYTES) if progress_path.exists() else {}
    _schema(progress)
    for key in ("charged_seconds", "max_hours"):
        _require(key not in progress or (_number(progress[key]) and progress[key] >= 0), "invalid progress." + key)
    for key in ("completed_units", "planned_units", "completed_trajectories"):
        _require(key not in progress or _count(progress[key]), "invalid progress." + key)
    _require(progress.get("completed_trajectories", 0) <= 1, "Fix10 has only one online trajectory")
    _require(isinstance(progress.get("active_progress", {}), dict), "active_progress must be an object")
    units, pending, previews, provisional_media = [], [], [], []
    directory = root / "units"
    if directory.exists():
        _require(_prior._safe(directory) and directory.is_dir(), "invalid units directory")
        children = []
        for child in directory.iterdir():
            children.append(child)
            _require(len(children) <= MAX_SCAN_DIRS, "unit scan bound exceeded")
        for child in sorted(children):
            _require(_prior._safe(child), "symlinked unit")
            if not child.is_dir():
                continue
            _require(len(units) + len(pending) < MAX_UNITS, "unit count bound exceeded")
            marker = child / "COMPLETED"
            if not marker.exists():
                pending.append(child.name)
                if (child / "progress.json").exists():
                    preview = read(child / "progress.json", MAX_PROGRESS_BYTES)
                    _schema(preview)
                    previews.append({"name": child.name, "progress": preview})
                operation = child.name.partition("-")[0]
                if operation in ("collection", "development", "trajectory"):
                    receipts = sorted((child / "coaching_media").glob("*.video.json"))
                    _require(len(receipts) <= 64, "provisional video receipt bound exceeded")
                    for path in receipts:
                        value = read(path, 64*1024)
                        _require(type(value.get("success")) is bool and isinstance(value.get("episode_id"), str)
                                 and isinstance(value.get("path"), str), "invalid provisional video receipt")
                        provisional_media.append({"name": child.name, "path": str(child.resolve()),
                                                  "operation": operation, "receipt": value})
                continue
            _require(_prior._safe(marker) and marker.is_file(), "invalid completion marker")
            # Stationary collection retains many more episodes than an online unit.
            collection = child.name.partition("-")[0] == "collection"
            value = read(child / "summary.json", MAX_COLLECTION_BYTES if collection else MAX_JSON_BYTES,
                         max_nodes=MAX_COLLECTION_NODES if collection else None)
            _summary(value)
            _require(not collection or value["operation"] == "collection", "collection unit operation mismatch")
            units.append({"name": child.name, "path": str(child.resolve()), "summary": value})
    snapshot = {"root": str(root.resolve()), "progress": progress, "units": units,
                "pending": pending, "previews": previews, "provisional_media": provisional_media, "complete": False}
    review_path = root / "reporting" / "forecast-review-v1.json"
    if review_path.exists():
        review = read(review_path, 64*1024)
        _schema(review, required=True)
        _require(isinstance(review.get("reviewed_on"), str) and _number(review.get("charged_hours")),
                 "invalid forecast review date/clock")
        for key in ("remaining_hours", "projected_total_hours"):
            values = review.get(key)
            _require(isinstance(values, list) and len(values) == 2
                     and all(_number(v) and v >= 0 for v in values) and values[0] <= values[1],
                     "invalid forecast range: " + key)
        stages = _rows(review.get("stages"), "forecast stages")
        _require(len(stages) <= 12 and all(isinstance(r.get("stage"), str)
                 and isinstance(r.get("additional_hours"), str) and isinstance(r.get("basis"), str)
                 for r in stages), "invalid forecast stage rows")
        _require(isinstance(review.get("qualification"), str) and isinstance(review.get("repair_scenario"), str),
                 "forecast qualifications required")
        snapshot["forecast_review"] = review
    for version in ("v1", "v2"):
        budget_path = root / f"reporting/budget-extension-{version}/protocol.json"
        if not budget_path.exists():
            continue
        budget = read(budget_path, 64*1024)
        _schema(budget, required=True)
        fields = ("absolute_ceiling_hours", "scientific_hard_stop_hours", "preparation_hard_stop_hours",
                  "protected_online_hours", "closeout_reserve_hours")
        _require(all(_number(budget.get(k)) and budget[k] >= 0 for k in fields)
                 and isinstance(budget.get("approved_on"), str), "invalid operational budget")
        _require(budget["preparation_hard_stop_hours"] + budget["protected_online_hours"]
                 == budget["scientific_hard_stop_hours"]
                 and budget["scientific_hard_stop_hours"] + budget["closeout_reserve_hours"]
                 == budget["absolute_ceiling_hours"], "operational budget reserves do not balance")
        previous = snapshot.get("operational_budget")
        _require(previous is None or budget["absolute_ceiling_hours"] >= previous["absolute_ceiling_hours"],
                 "superseding operational budget decreases the ceiling")
        snapshot["operational_budget"] = budget
    streams = [u for u in units if u["summary"]["operation"] == "trajectory"]
    _require(len(streams) <= 1, "duplicate online trajectory")
    fits = _fits(snapshot)
    _require(len({s["validation_count"] for s in fits}) <= 1, "nested fits require a common validation denominator")
    active = _active(snapshot)
    if "curves" in active:
        _curves(active["curves"])
    snapshot["completed_trajectories"] = sum(
        u["summary"]["n"] >= u["summary"]["settings"].get("total", 1024) for u in streams)
    snapshot["complete"] = (progress.get("status") == "completed" and not pending
        and snapshot["completed_trajectories"] == 1 and len(evaluation_rows(snapshot)) == 10
        and len(endpoint_rows(snapshot)) == 2
        and progress.get("completed_units", len(units)) == len(units)
        and any(u["summary"]["operation"] == "final_audit" for u in units))
    return snapshot


def _fits(snapshot):
    return sorted((u["summary"] for u in snapshot["units"] if u["summary"]["operation"] == "distillation"),
                  key=lambda s: (s["settings"]["scale"], s["train_count"]))


def _active(snapshot):
    progress = snapshot["progress"]
    active = progress.get("active_progress") or {}
    if progress.get("active_unit"):
        name = Path(progress["active_unit"]).name
        preview = next((p["progress"] for p in snapshot["previews"] if p["name"] == name), {})
        # The campaign heartbeat omits curves; only its own child's preview may fill them.
        return {**preview, **active}
    return active or next(
        (p["progress"] for p in reversed(snapshot["previews"])), {})


def _table(rows, title, note=""):
    _require(len(rows) <= 64 and all(all(not isinstance(v, (dict, list)) for v in r.values()) for r in rows),
             "report tables must be compact scalar rows")
    return _fix9._table(rows, title, note)


def _pick(value, *keys):
    return next((value[k] for k in keys if value.get(k) is not None), None)


def progress_outputs(snapshot):
    p, active = snapshot["progress"], _active(snapshot)
    budget = snapshot.get("operational_budget")
    forecast = p.get("forecast", {})
    forecast = forecast.get("remaining_hours", forecast.get("reason")) if isinstance(forecast, dict) else forecast
    forecast = "--".join(_shown(x) for x in forecast) + " h" if isinstance(forecast, list) else _shown(forecast)
    review = snapshot.get("forecast_review")
    if review and p.get("stage") == "collection":
        forecast = ("--".join(_shown(x) for x in review["remaining_hours"])
                    + " h, reviewed at " + _shown(review["charged_hours"]) + " charged h")
    outputs = [_table([{"Status": p.get("status", "Not started"), "Stage": p.get("stage", "Pending"),
        "Sealed / incomplete units": f"{len(snapshot['units'])} / {len(snapshot['pending'])}",
        "Online trajectories": f"{snapshot['completed_trajectories']} / 1",
        "Charged hours": p.get("charged_seconds", 0) / 3600,
        "Ceiling (h)": budget["absolute_ceiling_hours"] if budget else p.get("max_hours"),
        "Last stage forecast": forecast}], "Fix10 Progress",
        "Completed." if snapshot["complete"] else "Provisional / incomplete. Forecasts refresh at stage boundaries, not as a countdown. Operational progress is not sealed evidence.")]
    if budget:
        note = ("User-approved total ceiling: " + _shown(budget["absolute_ceiling_hours"])
                + " hours, including prior work. Preparation guard: "
                + _shown(budget["preparation_hard_stop_hours"]) + " hours; closeout reserve: "
                + _shown(budget["closeout_reserve_hours"]) + " hours. Scientific settings are unchanged; performance repair is deferred.")
        outputs.append(_html("<p>" + note + "</p>", note))
    message = ((p.get("error") or p.get("message")) if p.get("status") == "failed"
               else (p.get("message") or p.get("error")))
    if message and p.get("status") in ("failed", "paused", "allocation_limited"):
        outputs.append(_html("<p>" + html.escape(str(message)) + "</p>", str(message)))
    keys = ("stage", "n", "total", "cursor", "epoch", "unique_histories", "train_count", "validation_count",
            "episodes", "captures", "exposures", "seconds", "elapsed_seconds")
    row = {k: active[k] for k in keys if k in active and not isinstance(active[k], (dict, list))}
    if row:
        outputs.append(_table([row], "Active Work (Provisional)", str(p.get("pause_reason", ""))))
    if p.get("stage") == "collection":
        note = ("During collection, n counts physical intervals; total is the additional usable teacher-history target. "
                "They are different units, so n/total is not a completion fraction. The final episode is completed before stopping.")
        outputs.append(_html("<p>" + note + "</p>", note))
    preview = active.get("evaluation_preview", [])
    if preview:
        rows = [{"Environment": r.get("environment"), "Nominal n": r.get("n"),
                 "Episodes": r.get("episodes"), "Mean task return": r.get("raw_return"),
                 "Success fraction": r.get("success")} for r in preview[-4:]]
        outputs.append(_table(rows, "Latest Unassisted Assessments (Provisional)",
            "Checkpoint means from the unfinished stream. Baseline/end panels use eight layouts; intermediate panels use four. "
            "The final longitudinal plots use the common four throughout; these provisional means do not establish a paired gain."))
    curves = active.get("curves", [])
    if curves:
        from matplotlib.figure import Figure

        figure = Figure(figsize=(7, 2.2), layout="constrained")
        axis = figure.subplots()
        for split in ("train", "validation"):
            points = sorted((r for r in curves if _number(r.get(split + "_kl"))), key=lambda r: r["epoch"])
            if points:
                axis.plot([r["epoch"] for r in points], [r[split + "_kl"] for r in points], "--", label=split)
        axis.set(xlabel="Epoch", ylabel="Teacher KL", title="Provisional fitting; separate from sealed data-size comparison")
        if axis.lines:
            axis.legend(fontsize=8)
        outputs.append(_figure(figure, "Provisional fit only; unique training histories: "
                               + _shown(active.get("train_count")) + ". No connection to sealed fits is implied."))
    if review:
        rows = [{"Remaining stage": r["stage"], "Additional hours": r["additional_hours"],
                 "Basis": r["basis"]} for r in review["stages"]]
        outputs.append(_table(rows, "Forecast Review: " + review["reviewed_on"],
            "At " + _shown(review["charged_hours"]) + " charged hours; planning ranges, not confidence intervals or a countdown."))
        totals = ("Continuing unchanged: " + "--".join(_shown(x) for x in review["remaining_hours"])
                  + " more hours; projected total "
                  + "--".join(_shown(x) for x in review["projected_total_hours"]) + " hours. ")
        qualification = ("The original 18-hour ceiling and preparation guard in this historical review were superseded "
                         "by the user-approved " + _shown(budget["absolute_ceiling_hours"])
                         + "-hour total on " + budget["approved_on"]
                         + ". Performance repair remains deferred; throughput assumptions are not guarantees."
                         if budget else review["qualification"] + " " + review["repair_scenario"])
        note = totals + qualification
        outputs.append(_html("<p>" + html.escape(note) + "</p>", note))
    return outputs + _cost_outputs(snapshot)


def _cost_outputs(snapshot):
    outputs = []
    fields = ("model_load_seconds", "feature_median_s", "feature_p95_s", "teacher_seconds", "visual_tokens",
              "merged_tokens", "peak_vram_gb", "offline_fit_batch_seconds", "update_seconds",
              "camera_to_command_median_s", "camera_to_command_p95_s", "physical_intervals", "fallback_fraction",
              "device_used_gb")
    for unit in snapshot["units"]:
        s = unit["summary"]
        if s["operation"] not in ("resource", "collection", "development"):
            continue
        sources = [s, s.get("timings", {}), s.get("live_timings", {}), *s.get("rows", []), *s.get("head_profiles", [])]
        rows = [{k: r[k] for k in fields if k in r and not isinstance(r[k], (dict, list))}
                for r in sources if isinstance(r, dict)]
        rows = [r for r in rows if r]
        if rows:
            outputs.append(_table(rows[:12], "Early Resource Costs" if s["operation"] == "resource" else "Live Timing",
                "Seconds unless labeled otherwise. Cached fitting and feature timing are distinct from live camera-to-command latency."))
        inventory = {k: s[k] for k in ("fitted_parameters", "online_ltm", "online_stm", "ewc_rank",
                     "context_response_norm", "prompt_input_parity") if k in s}
        if inventory:
            outputs.append(_table([inventory], "Parameter Inventory / Input Checks",
                "Offline fitted parameters and online LTM/STM are distinct inventories; S128 is not the EWC rank."))
    return outputs


def _schedule_outputs():
    from matplotlib.figure import Figure

    figure = Figure(figsize=(8, 2.1), layout="constrained")
    left, right = figure.subplots(1, 2, gridspec_kw={"width_ratios": [1, 2]})
    left.plot([0, 1], [0, 0], label="Difficulty")
    left.plot([0, 1], [.5, .5], label="Guidance probability")
    left.set(title="Stationary Initial A", xlabel="Separate initialization clock", ylim=(-.05, 1.05), xticks=[])
    smooth = lambda x: (lambda z: 6*z**5 - 15*z**4 + 10*z**3)(min(1., max(0., x)))
    n = list(range(0, 1025, 8))
    right.plot(n, [smooth((x/1024-.125)/.75) for x in n], label="Difficulty")
    right.plot(n, [.5*(1-smooth((x/1024-.125)/.625)) for x in n], label="Guidance probability")
    right.axvline(768, color="gray", linestyle=":")
    right.set(title="One online G stream", xlabel="Unique online acquisitions (clock reset)", ylim=(-.05, 1.05))
    right.legend(fontsize=7)
    return [_figure(figure, "Unchanged declared curriculum, not measured outcomes. Initial A already supports later layouts; "
                    "only reset distributions contract. Initialization never consumes the online guidance taper.")]


def _data_outputs(snapshot):
    outputs, rows, actions = [], [], []
    for unit in snapshot["units"]:
        s = unit["summary"]
        if s["operation"] not in ("reuse", "collection", "features_raw"):
            continue
        d = {**s, **s.get("dataset", {})}
        rows.append({"Stage": s["operation"], "Usable unique histories": _pick(d, "unique_histories", "records"),
            "Train": d.get("train_count"), "Validation": d.get("validation_count"),
            "Episodes": len(d["episodes"]) if isinstance(d.get("episodes"), list) else d.get("episodes"),
            "Train episodes": d.get("train_episodes"), "Validation episodes": d.get("validation_episodes"),
            "Raw intervals": _pick(d, "raw_acquisitions", "captures", "acquisitions"),
            "Guided histories": d.get("guided_count"), "Schema recoveries": d.get("schema_recoveries")})
        counts = d.get("teacher_action_counts", d.get("action_counts", {}))
        if counts:
            actions = []
            total = sum(counts.values())
            names = ("left", "right", "straight", "reverse", "camera left", "camera right", "camera up", "camera forward")
            codes = ("drive-left", "drive-right", "drive-forward", "drive-backward", "look-left", "look-right", "look-up", "look-forward")
            for i, (name, code) in enumerate(zip(names, codes)):
                count = _pick(counts, str(i), code, name)
                actions.append({"Action": name, "Count": count, "Proportion": count/total if count is not None and total else None})
    if rows:
        outputs.append(_table(rows[:12], "Initialization Data", "Stage receipts are not additive. Raw intervals include invalid/fallback targets; "
                              "usable histories and whole episodes are different units. Repeated epochs are exposures, not new observations."))
    if actions:
        outputs.append(_table(actions, "Teacher Actions", "Latest sealed data receipt; proportions use retained targets, without imposed class balance."))
    if not rows:
        outputs.append(_html("<p>Initialization counts pending.</p>", "Initialization counts pending; no alignment evidence yet."))
    return outputs


def _fitting_outputs(snapshot):
    from matplotlib.figure import Figure

    fits = _fits(snapshot)
    if not fits:
        return [_html("<p>Nested fitting has not sealed yet.</p>", "Nested fitting has not sealed yet.")]
    rows, directions, guidance, diagnostics = [], [], [], []
    figure = Figure(figsize=(10, 7), layout="constrained")
    axes = figure.subplots(2, 3)
    selected = [_selected_curve(s) for s in fits]
    x = [s["train_count"] for s in fits]
    for split, style in (("train", "--"), ("validation", "-")):
        for axis, metric in ((axes[0, 0], "kl"), (axes[0, 2], "steering_rmse"), (axes[1, 0], "steering_error_mean")):
            axis.plot(x, [r.get(split + "_" + metric, math.nan) for r in selected], style + "o", label=split)
        for direction in ("left", "right", "straight"):
            axes[0, 1].plot(x, [r.get(split + "_" + direction + "_agreement", math.nan) for r in selected],
                            style + "o", label=direction + " " + split)
    for s, r in zip(fits, selected):
        scale, epoch = s["settings"]["scale"], r["epoch"]
        rows.append({"Data": f"{scale}x", "Unique train histories": s["train_count"], "Validation histories": s["validation_count"],
            "Train episodes": s.get("train_episodes"), "Validation episodes": s.get("validation_episodes"),
            "Selected epoch": epoch, "Fitting exposures": s.get("exposures"), "Fit seconds": s.get("seconds", s.get("active_seconds"))})
        curves = sorted(s["curves"], key=lambda row: row["epoch"])
        for split, style in (("train", "--"), ("validation", "-")):
            axes[1, 1].plot([c["epoch"] for c in curves], [c[split + "_kl"] for c in curves], style, label=f"{scale}x {split}")
            for group in ("left", "right", "straight", "guided", "unguided"):
                prefix = split + "_" + group + "_"
                row = {"Data": f"{scale}x", "Split": split, "Group": group, "Count": r.get(prefix + "count"),
                       "Agreement": r.get(prefix + "agreement"), "KL": r.get(prefix + "kl"),
                       "RMSE (rad)": r.get(prefix + "steering_rmse"), "Bias (rad)": r.get(prefix + "steering_error_mean")}
                (directions if group in ("left", "right", "straight") else guidance).append(row)
                if group in ("guided", "unguided"):
                    for direction in ("left", "right", "straight"):
                        p = prefix + direction + "_"
                        if any(k.startswith(p) for k in r):
                            guidance.append({**row, "Group": group + " " + direction,
                                **{label: r.get(p + key) for label, key in (("Count", "count"), ("Agreement", "agreement"),
                                   ("KL", "kl"), ("RMSE (rad)", "steering_rmse"), ("Bias (rad)", "steering_error_mean"))}})
        axes[1, 1].plot([epoch], [r["validation_kl"]], "o", color="black")
        if any(_number(c.get("learning_rate")) for c in curves):
            axes[1, 2].plot([c["epoch"] for c in curves], [c.get("learning_rate", math.nan) for c in curves], label=f"{scale}x")
        diagnostics.append({"Data": f"{scale}x", "Clipping fraction": s.get("clipping_fraction"),
            "Stop reason": s.get("stop_reason"), "Best steering epoch": s.get("candidates", {}).get("steering", {}).get("epoch"),
            "Balanced train RMSE": r.get("train_direction_balanced_rmse"),
            "Balanced validation RMSE": r.get("validation_direction_balanced_rmse")})
    titles = ("Teacher KL (selected)", "Directional agreement", "Probability-weighted steering RMSE",
              "Signed steering bias (student - teacher)", "Epoch KL; dots = selected", "Learning rate")
    for i, (axis, title) in enumerate(zip(axes.flat, titles)):
        axis.set(title=title, xlabel="Unique initialization training histories" if i < 4 else "Epoch")
        if axis.get_legend_handles_labels()[0]:
            axis.legend(fontsize=6)
    outputs = [_table(rows, "Nested 1x / 2x / 4x Fits"), _figure(figure,
        "Dots on data-size curves are selected checkpoints, not the final epoch. Validation is the same selection panel, not an untouched test. "
        "Only 4x enters online learning. Missing groups are unavailable, never zero."),
        _table(directions, "Selected Directional Alignment", "Agreement is argmax agreement conditional on the teacher command. "
            "Executed steering is 25 degrees times (p_right - p_left); RMSE and signed bias use that probability-weighted control. "
            "Balanced RMSE equally averages left/right/straight MSEs before the square root; absent groups are unavailable."),
        _collapsed([_table(guidance, "Guided / Unguided Alignment"), _table(diagnostics, "Convergence Diagnostics")],
                   "Guidance denominators / convergence")]
    selections = [u["summary"] for u in snapshot["units"] if u["summary"]["operation"] == "selection"]
    if selections:
        outputs.append(_table([{"Chosen data": "4x", "Epoch": _pick(s, "selected_epoch", "epoch"),
            "Criterion": s.get("criterion"), "Reason": s.get("reason")} for s in selections], "Online Initialization"))
    return outputs


def evaluation_rows(snapshot):
    """Use the original common four layout IDs, even when endpoints contain eight."""
    return [{**r, "Stream": "G"} for r in _fix9.evaluation_rows(snapshot)]


def endpoint_rows(snapshot):
    """Eight-layout paired pre/post effects conditional on one trained agent."""
    return [{**r, "Stream": "G"} for r in _fix9.endpoint_rows(snapshot)]


def _learning_outputs(snapshot):
    from matplotlib.figure import Figure

    rows, outputs = evaluation_rows(snapshot), []
    if rows:
        figure = Figure(figsize=(8, 4.5), layout="constrained")
        axes = figure.subplots(2, 2)
        for i, environment in enumerate(ENVIRONMENTS):
            points = sorted((r for r in rows if r["Environment"] == environment), key=lambda r: r["n"])
            for j, metric in enumerate(("task_return", "success")):
                axis = axes[i, j]
                if points:
                    axis.plot([r["acquired_count"] for r in points], [r[metric] for r in points], "o-", label="G; common four")
                axis.axvline(768, color="gray", linestyle=":")
                axis.set(title=environment.replace("_", " ") + " " + metric.replace("_", " "),
                         xlabel="Actual unique online acquisitions")
                axis.legend(fontsize=7)
        outputs.append(_figure(figure, "One G stream, common-four unassisted evaluation only; dotted line marks nominal guidance cutoff. "
            "Checkpoints occur at episode boundaries. Teacher KL, changing-target TD/NLL and task return are distinct quantities."))
    endpoints = endpoint_rows(snapshot)
    if endpoints:
        outputs.append(_table([{"Environment": r["Environment"], "Pairs": 8, "Pre return": r["Pre return"],
            "Post return": r["Post return"], "Paired change": r["Paired change"],
            "95% interval": f"{_shown(r['95% CI lower'])} to {_shown(r['95% CI upper'])}",
            "Pre / post wins (of 8)": f"{r['Pre wins / 8']} / {r['Post wins / 8']}"} for r in endpoints],
            "Eight-Layout Paired Endpoints", "Separate from common-four learning curves. t(7) intervals use layout-paired return differences. "
            "They condition on this one trained agent; independent layout effects are an assumption, not evidence across independent trained agents."))
    return outputs


def _numerical_outputs(snapshot):
    from matplotlib.figure import Figure

    rows, outputs = [], []
    keys = ("backend", "precision", "decomposition_precision", "fallback_count", "fallback_count_total",
            "compression_tail_trace", "discarded_mass", "diagonal_relative_error", "diagonal_max_abs_error", "minimum_residual", "residual_error",
            "raw_sum_count", "initial_pi_used", "offline_trainable_parameters", "online_trainable_parameters", "active_seconds")
    for unit in snapshot["units"]:
        s = unit["summary"]
        if s["operation"] not in ("software", "numerical", "initial_archive", "final_audit"):
            continue
        sources = [s, s.get("diagnostics", {}), s.get("archive", {})]
        row = {k: source[k] for source in sources if isinstance(source, dict) for k in keys
               if k in source and not isinstance(source[k], (dict, list))}
        if row:
            rows.append({"Operation": s["operation"], **row})
        eigenvalues = s.get("archive", {}).get("factor_eigenvalues", [])
        if eigenvalues:
            _require(isinstance(eigenvalues, list) and len(eigenvalues) <= 64
                     and all(_number(v) and v >= 0 for v in eigenvalues), "invalid factor spectrum")
            figure = Figure(figsize=(6, 2), layout="constrained")
            axis = figure.subplots()
            axis.plot(range(1, len(eigenvalues) + 1), eigenvalues, ".-")
            axis.set(xlabel="Factor eigenvalue index", ylabel="Eigenvalue of LL^T")
            outputs.append(_figure(figure, "Low-rank factor spectrum, not the full rank-plus-diagonal Fisher. "
                "The new archive uses unique training histories equally, excluding validation and repeated fitting exposures."))
    if rows:
        outputs.insert(0, _table(rows[:12], "Numerical Repair / Archive Checks",
            "Diagonal accounting checks representation bookkeeping, not oracle Fisher accuracy. No matrices or checkpoints are loaded."))
    decisions = snapshot["progress"].get("decisions", [])
    if isinstance(decisions, list) and decisions:
        text = "\n".join(_shown(d.get("reason", d.get("change", d.get("note")))) if isinstance(d, dict) else _shown(d)
                         for d in decisions[-3:])
        outputs.append(_html("<p>" + html.escape(text) + "</p>", "Material decisions: " + text))
    return outputs


def recording_outputs(snapshot, notebook_directory):
    """Bounded collapsed gallery; link media, never read frames or video payloads."""
    clips = []
    labels = {"collection": "teacher initialization", "reuse": "teacher initialization",
              "development": "student development", "trajectory": "online training"}
    for unit in snapshot["units"]:
        s = unit["summary"]
        if s["operation"] not in labels:
            continue
        for panel, episode in ([(None, e) for e in s.get("episodes", [])] +
                               [(p, e) for p in s.get("evaluations", []) for e in p["episodes"]]):
            provenance = "unassisted assessment" if panel is not None else labels[s["operation"]]
            difficulty = _prior._difficulty(episode, panel, provenance == "teacher initialization")
            clips.append({"unit": unit, "episode": episode, "panel": panel, "provenance": provenance,
                          "difficulty": difficulty})
    for item in snapshot.get("provisional_media", []):
        video = item["receipt"]
        episode = {**video, "n": video.get("checkpoint"), "videos": [video], "provisional": True,
                   "preselected": video.get("selection") == "preselected"}
        evaluation = video["episode_id"].startswith("eval:")
        panel = ({"environment": "initial_A" if video.get("difficulty_start") == 0 else "final_A",
                  "n": video.get("checkpoint")} if evaluation else None)
        provenance = "unassisted assessment" if evaluation else labels[item["operation"]]
        clips.append({"unit": item, "episode": episode, "panel": panel, "provenance": provenance,
            "difficulty": _prior._difficulty(episode, panel, item["operation"] == "collection")})
    clips.sort(key=lambda c: (c["episode"].get("n") or 0, c["unit"]["name"], str(c["episode"].get("episode_id", ""))))
    rendered, plain = {}, ["Guidance recordings; descriptive selections, not success-rate estimates."]

    def render(clip):
        e, unit = clip["episode"], clip["unit"]
        identity = (unit["path"], e.get("episode_id"), e.get("n"),
                    clip["panel"].get("n") if clip["panel"] else None, clip["difficulty"], clip["provenance"])
        if identity in rendered:
            return '<li><a href="#' + rendered[identity] + '">Same recording (shown above)</a></li>'
        anchor = "fix10-clip-" + str(len(rendered))
        rendered[identity] = anchor
        links = []
        for video in e.get("videos") or []:
            path = Path(video["path"])
            path = path if path.is_absolute() else Path(unit["path"]) / path
            if _prior._safe(path) and path.resolve().is_relative_to(Path(unit["path"])) and path.is_file():
                href = quote(os.path.relpath(path, notebook_directory), safe="/.")
                links.append('<a href="' + html.escape(href, quote=True) + '">camera + top-down / exact guidance</a>')
        fields = ("episode_id", "n", "cue_text", "guidance_status", "cue_age_s", "elapsed_seconds", "executed_steering_rad")
        caption = "; ".join(k + "=" + _shown(e[k]) for k in fields if k in e and not isinstance(e[k], (dict, list)))
        if e.get("provisional"):
            caption += "; provisional recording from incomplete unit"
        plain.append(caption)
        return '<li id="' + anchor + '">' + html.escape(caption) + ": " + ("; ".join(links) or "Recording unavailable.") + "</li>"

    markup = [
        '<h4>Recordings</h4><p>Camera, top-down view and exact delivered guidance. Expand source, '
        'difficulty and outcome; up to three saved episodes per leaf. Evaluation clips are separated '
        'into before/mid/after learning. Some leaves have fewer recordings.</p>'
        '<details id="fix10-guidance"><summary>Initialization and online-learning recordings</summary>']
    for provenance in (*dict.fromkeys(labels.values()), "unassisted assessment"):
        group = [c for c in clips if c["provenance"] == provenance]
        if not group:
            continue
        markup.append("<details><summary>" + provenance + "</summary>")
        difficulties = ("initial",) if provenance == "teacher initialization" else ("initial", "medium", "final")
        for difficulty in difficulties:
            observed = [c for c in group if c["difficulty"] == difficulty]
            if not observed:
                continue
            markup.append("<details><summary>" + difficulty + "</summary>")
            stages = ((0, "Before learning (n=0)"), (512, "Mid-learning (n=512)"),
                      (1024, "After learning (n=1024)")) if provenance == "unassisted assessment" else ((None, None),)
            for checkpoint, stage_label in stages:
                if stage_label:
                    markup.append("<details><summary>" + stage_label + "</summary>")
                for success, label in ((True, "success"), (False, "failure")):
                    candidates = [c for c in observed if c["episode"]["success"] is success
                                  and (checkpoint is None or c["panel"]["n"] == checkpoint)]
                    selected = [c for c in candidates if c["episode"].get("videos")][:3]
                    note = f"{label}: {len(selected)} clips / {len(candidates)} observed"
                    if any(c["episode"].get("provisional") for c in candidates):
                        note = f"{label}: {len(selected)} available provisional clips"
                    plain.append(provenance + " / " + difficulty + (" / " + stage_label if stage_label else "") + " / " + note)
                    markup.append("<details><summary>" + note + "</summary><ul>" + "".join(map(render, selected)) + "</ul></details>")
                if stage_label:
                    markup.append("</details>")
            markup.append("</details>")
        markup.append("</details>")
    for title, selected in (("Preselected regardless of outcome", [c for c in clips if c["episode"].get("preselected") is True][:3]),
                            ("Delivered left/right corrections", [c for c in clips if _prior._corrective(c)][:3])):
        markup.append("<details><summary>" + title + "</summary><ul>" + "".join(map(render, selected)) + "</ul></details>")
    markup.append("</details>")
    return [_html("".join(markup), "\n".join(plain))]


def result_outputs(snapshot, notebook_directory=None):
    return (recording_outputs(snapshot, notebook_directory or snapshot["root"])
            + _schedule_outputs() + _data_outputs(snapshot) + _fitting_outputs(snapshot) + _learning_outputs(snapshot)
            + [_collapsed(_numerical_outputs(snapshot), "Numerical repair / material changes")])


def conclusion(snapshot):
    fits = {s["settings"]["scale"]: s for s in _fits(snapshot)}
    alignment = "The nested data-size comparison is not yet sealed."
    if 1 in fits and 4 in fits:
        first, last = _selected_curve(fits[1]), _selected_curve(fits[4])
        alignment = (f"Selected validation KL: {_shown(first['validation_kl'])} at {fits[1]['train_count']} training histories "
            f"to {_shown(last['validation_kl'])} at {fits[4]['train_count']}. "
            "Balanced validation steering RMSE (rad): " + _shown(first.get("validation_direction_balanced_rmse"))
            + " to " + _shown(last.get("validation_direction_balanced_rmse")) + ".")
    effects = endpoint_rows(snapshot)
    online = ("Eight-layout paired return changes: " + "; ".join(r["Environment"] + " " + _shown(r["Paired change"]) for r in effects) + "."
              if effects else "No complete eight-layout paired online endpoints yet; missing outcomes are not extrapolated.")
    return ("#### Fix10 Conclusion\n\n" + ("Completed. " if snapshot["complete"] else "Provisional / incomplete. ")
        + alignment + " " + online + " Better teacher imitation and downstream unassisted learning are separate findings. "
        "A truncated or still-improving fit does not establish a data-size plateau. Fix8/9 are historical context, not matched controls. "
        "One G agent cannot establish FD superiority, MLE efficiency or sample savings; no S statistic is identified.")


def display_progress(snapshot):
    from IPython.display import display
    for output in progress_outputs(snapshot):
        display(output["data"], raw=True)


def display_results(snapshot, notebook_directory=None):
    from IPython.display import display
    for output in result_outputs(snapshot, notebook_directory):
        display(output["data"], raw=True)


def build_notebook(root, output, base_notebook=None):
    """Atomically append/refresh only tagged Fix10 cells, preserving raw history."""
    import nbformat

    root, output = Path(root), Path(output)
    snapshot = load_report(root)
    _require(output.suffix == ".ipynb" and _prior._safe(output), "unsafe notebook output")
    _require(not output.resolve().is_relative_to(root.resolve() / "units")
             and not any((p / "COMPLETED").exists() for p in output.resolve().parents), "output is inside immutable artifacts")
    history_path = Path(base_notebook) if base_notebook is not None else root / "history.ipynb"
    _require(output.resolve() not in (history_path.resolve(), (root / "history.ipynb").resolve()), "cannot overwrite history snapshot")
    base = next((p for p in (output, history_path, DEFAULT_NOTEBOOK) if p.exists()), None)
    book = _json(_read(base, MAX_HISTORY_BYTES), base) if base else dict(nbformat.v4.new_notebook())
    _require(book.get("nbformat") == 4 and isinstance(book.get("cells"), list), "base must be a v4 notebook")
    position = next((i for i, c in enumerate(book["cells"]) if c.get("metadata", {}).get(_TAG)), len(book["cells"]))
    history = [c for c in copy.deepcopy(book["cells"]) if not c.get("metadata", {}).get(_TAG)]
    used = {c["id"] for c in history if "id" in c}
    _require(len(used) == sum("id" in c for c in history), "duplicate historical cell ids")

    def own(cell, name):
        identifier = "plan19-phase3-fix10-" + name
        while identifier in used:
            identifier += "-new"
        used.add(identifier)
        cell["id"], cell["metadata"][_TAG] = identifier, True
        return cell

    project = Path(__file__).resolve().parents[2]

    def expression(path):
        path = path.resolve()
        return f"parent / {str(path.relative_to(project))!r}" if path.is_relative_to(project) else f"Path({str(path)!r})"

    bootstrap = ("from pathlib import Path\nimport sys\nfor parent in (Path.cwd(), *Path.cwd().parents):\n"
        "    if (parent / 'numerical_experiment/picar_alignment_coverage/report.py').is_file():\n"
        "        if str(parent) not in sys.path:\n            sys.path.insert(0, str(parent))\n        break\n"
        "else:\n    raise RuntimeError('Open from within the project checkout.')\n"
        "from numerical_experiment.picar_alignment_coverage import report as alignment_report\n"
        f"alignment_snapshot = alignment_report.load_report({expression(root)})\n")
    intro = ("### Phase 3 Fix 10: Student Alignment And Initialization Coverage\n\n"
        "Fix9 left weak held-out turns and an incomplete second stream after archive compression failed. Fix10 repairs numerical "
        "accounting and aligns the student with the teacher's canonical decision input, while adding a direct frozen visual path. "
        "Initial A already contains later layouts in its support; more stationary data samples the same distribution, not a new game. "
        "Nested 1x/2x/4x fits share validation episodes; only accepted 4x receives one G online stream.\n\n"
        "```text\nCurrent image -> frozen vision tokens -> visual map -----+\n"
        "Image + canonical context -> frozen prefill -> guidance map +-> S128 LSTM -> actor\n"
        "Executed controls + elapsed time + token positions --------+\n```\n\n"
        "No teacher answer tokens enter student inputs. S128 is recurrent width; Fisher rank stays 64. "
        "Offline maps/LSTM/actor are fitted, then the representation freezes for head-only FD+TD learning.\n\n"
        "#### Design In Brief\n\n"
        "- **Initialization comparison:** collect stationary Initial-A teacher data; fit the student on nested "
        "1x/2x/4x datasets, reusing each fixed dataset across epochs and a common episode-held-out validation set.\n"
        "- **Accepted start:** select the 4x checkpoint by validation teacher KL, initialize the critics, "
        "then average all initial training histories equally into rank-64-plus-diagonal EWC (no initial pi weighting).\n"
        "- **Continual learning:** run one FD+TD student for 1,024 new physical acquisition intervals as "
        "Initial A continuously deforms into the harder Final A. Only actor/critic heads train online. "
        "Per-action advice starts at 50% and tapers to zero by acquisition 768.\n"
        "- **Assessment:** evaluate separate held-out Initial-A and Final-A layouts before, during and after "
        "learning, without advice, exploration or parameter updates. One online agent does not establish FD superiority.\n\n"
        "**The following Fix 11 section is the STM-configuration comparison** (R/A1/A2/H1/H2, followed by "
        "fresh R/H2/F-off assessment); it reuses Fix 10's initialization. Each section's recordings appear "
        "immediately below its progress display.")
    section = [own(nbformat.v4.new_markdown_cell(intro), "intro"),
        own(nbformat.v4.new_code_cell(bootstrap + "alignment_report.display_progress(alignment_snapshot)",
            outputs=progress_outputs(snapshot)), "progress"),
        own(nbformat.v4.new_code_cell(bootstrap + f"alignment_report.display_results(alignment_snapshot, {expression(output.parent)})",
            outputs=result_outputs(snapshot, output.parent.resolve())), "results"),
        own(nbformat.v4.new_markdown_cell(conclusion(snapshot)), "conclusion")]
    book["cells"] = history[:position] + section + history[position:]
    nbformat.validate(copy.deepcopy(book))
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, filename = tempfile.mkstemp(prefix=".alignment-report-", suffix=".ipynb", dir=output.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(book, handle, ensure_ascii=True, allow_nan=False, indent=1)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(filename, output)
    finally:
        Path(filename).unlink(missing_ok=True)
    return output
