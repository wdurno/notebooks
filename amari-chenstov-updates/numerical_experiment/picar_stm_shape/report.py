"""Bounded, artifact-only Fix11 reporting.

Schema 1 uses operation/settings summaries and CoverageTrajectory evaluation
panels (n, acquired_count, environment, episodes). Initial panels may also be
stored in initial_evaluations. Only sealed summaries are scientific evidence.
Completion verification hashes the scalar manifest/summary, never journal or
checkpoint payloads. Producer version labels are provenance, not schema IDs.
"""

from __future__ import annotations

import copy
from datetime import datetime, timezone
import hashlib
import html
import json
import math
import os
from pathlib import Path
import statistics
import tempfile
from urllib.parse import quote

from numerical_experiment.picar_alignment_coverage import report as _previous


VERSION = "plan19-phase3-fix11-report-v1"
_TAG = "plan19_phase3_fix11"
PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = PROJECT / "cache/numerical_experiment/picar/phase3/stm-shape-fix11-v2"
DEFAULT_NOTEBOOK = PROJECT / "numerical_experiment/picar/plan19_results.ipynb"
OPERATIONS = {"reuse", "software", "resource", "calibration", "baseline", "trajectory", "selection", "final_audit"}
ENVIRONMENTS = ("initial_A", "final_A")
CHECKPOINTS = (0, 256, 512, 768, 1024)
LABELS = {"R": "Replay/EWC (no STM)", "A1": "Actor r1 FD", "A2": "Actor r2 FD",
          "H1": "All-heads r1 FD", "H2": "All-heads r2 FD", "F-off": "Selected STM, FD off"}
STM_PARAMETERS = {"R": 0, "A1": 135, "A2": 270, "H1": 455, "H2": 884}
COLORS = {"R": "#555555", "A1": "#0072b2", "A2": "#009e73", "H1": "#cc6677",
          "H2": "#aa4499", "F-off": "#dd9900"}
MAX_JSON_BYTES, MAX_LARGE_BYTES = 8 * 1024**2, 64 * 1024**2
MAX_JSON_NODES, MAX_LARGE_NODES = 500_000, 2_000_000
MAX_PROGRESS_BYTES, MAX_TOTAL_BYTES = 2 * 1024**2, 512 * 1024**2
MAX_HISTORY_BYTES, MAX_ROWS, MAX_UNITS, MAX_SCAN_DIRS = 64 * 1024**2, 100_000, 128, 512
_prior = _previous._prior
_number, _shown, _html, _figure = _previous._number, _previous._shown, _previous._html, _previous._figure
_table, _collapsed = _prior._table, _prior._collapsed
_safe, _task = _prior._safe, _previous._task


class ArtifactError(ValueError):
    """Malformed, unsafe, incompatible or oversized reporting artifact."""


def _require(ok, message):
    if not ok:
        raise ArtifactError("Fix11: " + message)


def _count(value):
    return type(value) is int and value >= 0


def _rows(value, context):
    _require(isinstance(value, list) and len(value) <= MAX_ROWS
             and all(isinstance(row, dict) for row in value), context + " must be a bounded object list")
    return value


def _read(path, limit):
    _require(_safe(path) and path.is_file(), f"missing/nonregular artifact: {path}")
    _require(path.stat().st_size <= limit, f"artifact size bound exceeded: {path}")
    with path.open("rb") as handle:
        data = handle.read(limit + 1)
    _require(len(data) <= limit, f"artifact size bound exceeded: {path}")
    return data


def _json(data, context, max_nodes=MAX_JSON_NODES):
    def invalid(value):
        raise ArtifactError(f"Fix11: nonfinite JSON in {context}: {value}")

    try:
        value = json.loads(data, parse_constant=invalid)
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise ArtifactError(f"Fix11: invalid JSON in {context}: {exc}") from exc
    _require(isinstance(value, dict), f"JSON object required: {context}")
    remaining = max_nodes

    def visit(item, depth=0):
        nonlocal remaining
        remaining -= 1
        _require(remaining >= 0 and depth <= 24, "JSON complexity bound exceeded")
        if isinstance(item, dict):
            for child in item.values():
                visit(child, depth + 1)
        elif isinstance(item, list):
            _require(len(item) <= MAX_ROWS, "JSON array bound exceeded")
            for child in item:
                visit(child, depth + 1)
        else:
            _require(item is None or type(item) is bool or isinstance(item, str) or _number(item),
                     "nonfinite/nonscalar JSON value")

    visit(value)
    return value


def _schema(value, required=False):
    version = value.get("schema_version", None if required else 1)
    _require(type(version) is int and version == 1, "schema_version must be 1")
    if required or "version" in value:
        _require(isinstance(value.get("version"), str) and bool(value["version"]), "version label required")


def _replica(settings):
    return settings.get("replica", settings.get("index"))


def _layout_id(episode):
    for field in ("seed", "layout_seed"):
        if episode.get(field) is not None:
            return episode[field]
    if "panel_index" in episode:
        return "panel:" + str(episode["panel_index"])
    return episode.get("episode_id")


def _common_ids(panel):
    episodes = panel["episodes"]
    if any("panel_index" in e for e in episodes):
        episodes = sorted(episodes, key=lambda e: e["panel_index"])
    return [_layout_id(e) for e in episodes[:4]]


def _panels(summary):
    panels = {}
    for field in ("initial_evaluations", "evaluations"):
        seen = set()
        for panel in _rows(summary.get(field, []), field):
            key = panel.get("environment"), panel.get("n")
            _require(type(key[0]) is str and type(key[1]) is int, "invalid panel identity")
            _require(key not in seen, "duplicate panel")
            seen.add(key)
            if key in panels:
                _require(field == "evaluations" and key[1] == 0 and panel == panels[key], "duplicate panel")
            panels[key] = panel
    return list(panels.values())


def _episode(episode, heldout=False):
    _require(type(episode.get("success")) is bool, "episode.success must be Boolean")
    for field in ("task_return", "raw_return", "difficulty", "difficulty_start", "difficulty_end"):
        _require(episode.get(field) is None or _number(episode[field]), "invalid episode." + field)
    for video in _rows(episode.get("videos") or [], "videos"):
        _require(isinstance(video.get("path"), str) and bool(video["path"]), "video path required")
    if heldout:
        _require(_number(_task(episode)) and not any(episode.get(k, False) for k in
                 ("guidance_active", "exploration_active", "learning_active"))
                 and episode.get("guidance_return", 0) in (None, 0), "evaluation must be finite and unassisted")


def _summary(value):
    _schema(value, required=True)
    operation, settings = value.get("operation"), value.get("settings")
    _require(isinstance(operation, str) and operation in OPERATIONS and isinstance(settings, dict)
             and isinstance(value.get("unit_path"), str), "invalid operation/settings/unit_path")
    for field in ("rows", "metrics", "archive_metrics", "action_metrics", "coaching_metrics"):
        if field in value:
            _rows(value[field], field)
    for fit in value.get("metrics", []):
        if "inner" in fit:
            _rows(fit["inner"], "inner fit metrics")
    for episode in _rows(value.get("episodes", []), "episodes"):
        _episode(episode)
    for field in ("active_seconds", "seconds"):
        _require(field not in value or (_number(value[field]) and value[field] >= 0), "invalid " + field)
    if operation in ("trajectory", "baseline"):
        _require(settings.get("phase") in ("development", "assessment")
                 and type(_replica(settings)) is int and _replica(settings) in (0, 1), "phase/replica 0 or 1 required")
        _require("seed" not in settings or _count(settings["seed"]), "invalid seed")
    if operation == "trajectory":
        condition, shape = settings.get("condition"), settings.get("shape")
        _require(isinstance(condition, str) and condition in LABELS
                 and isinstance(shape, str) and shape in STM_PARAMETERS
                 and (shape == condition or (condition == "F-off" and shape != "R")), "invalid condition/shape")
        _require(isinstance(settings.get("recipe"), dict), "trajectory recipe required")
        _require(_count(settings.get("seed")), "trajectory seed required")
        _require(_count(value.get("n")) and settings.get("total", 1024) == 1024, "invalid trajectory n/total")
        coefficient = settings["recipe"].get("fd_strength", settings["recipe"].get("fd_coefficient"))
        _require(condition not in ("R", "F-off") or coefficient in (None, 0), "R/F-off requires FD coefficient zero")
    if operation == "selection":
        _require(type(value.get("selected_shape")) is str and value["selected_shape"] in ("A1", "A2", "H1", "H2")
                 and isinstance(value.get("selected_recipe"), dict)
                 and type(value.get("assessment_replicas", 2)) is int
                 and value.get("assessment_replicas", 2) in (1, 2), "invalid selection")
        _rows(value.get("candidates", []), "selection candidates")
    if operation == "calibration":
        recipes = value.get("recipes", settings.get("recipes", {}))
        _require(isinstance(recipes, dict) and all(k in STM_PARAMETERS and isinstance(v, dict)
                 for k, v in recipes.items()), "invalid calibration recipes")
    if operation == "resource":
        for field in ("inference_seconds", "scoring_seconds"):
            if field in value:
                _require(isinstance(value[field], list) and len(value[field]) <= 64
                         and all(_number(v) and v >= 0 for v in value[field]), "invalid resource." + field)
        retirements = value.get("retirement_profile", {})
        _require(isinstance(retirements, dict), "invalid retirement profile")
        for shape, samples in retirements.items():
            _require(shape in STM_PARAMETERS, "invalid retirement shape")
            for sample in _rows(samples, "retirement samples"):
                _require(_number(sample.get("total_seconds")) and sample["total_seconds"] >= 0
                         and (sample.get("compression_seconds") is None or
                              (_number(sample["compression_seconds"]) and sample["compression_seconds"] >= 0)),
                         "invalid retirement timing")
        _require(value.get("head_profile", []) == {} or isinstance(value.get("head_profile", []), list),
                 "invalid head profile")
        if value.get("head_profile"):
            _rows(value["head_profile"], "head profile")
    panels = _panels(value)
    for panel in panels:
        environment, n = panel["environment"], panel["n"]
        _require(environment in ENVIRONMENTS and n in CHECKPOINTS
                 and _count(panel.get("acquired_count")) and panel["acquired_count"] >= n
                 and (n != 0 or panel["acquired_count"] == 0), "invalid panel/checkpoint/acquired_count")
        _require(operation != "baseline" or n == 0, "baseline may only contain n0")
        episodes = _rows(panel.get("episodes"), "panel episodes")
        _require(len(episodes) in ((4, 8) if n in (0, 1024) else (4,)), "invalid panel denominator")
        if any("panel_index" in e for e in episodes):
            indices = [e.get("panel_index") for e in episodes]
            _require(all(type(i) is int for i in indices) and set(indices) == set(range(len(episodes))),
                     "invalid/duplicate panel_index")
        identities = [_layout_id(e) for e in episodes]
        _require(all(type(i) in (str, int) for i in identities) and len(set(identities)) == len(identities),
                 "duplicate/missing layout identity")
        for episode in episodes:
            _episode(episode, heldout=True)
    for environment in ENVIRONMENTS:
        group = sorted((p for p in panels if p["environment"] == environment), key=lambda p: p["n"])
        _require(all(a["acquired_count"] <= b["acquired_count"] for a, b in zip(group, group[1:])),
                 "actual acquisition clock regressed")
        baseline = next((p for p in group if p["n"] == 0), None)
        if baseline:
            common = set(_common_ids(baseline))
            for panel in group:
                _require(common <= {_layout_id(e) for e in panel["episodes"]}, "common-four layout identities changed")


def _streams(snapshot):
    return [u for u in snapshot["units"] if u["summary"]["operation"] == "trajectory"]


def _selection(snapshot):
    return next((u["summary"] for u in snapshot["units"] if u["summary"]["operation"] == "selection"), {})


def load_report(root=DEFAULT_ROOT):
    """Read bounded scalar artifacts; missing roots remain absent and incomplete."""
    root, total = Path(root), 0
    _require(_safe(root) and (not root.exists() or root.is_dir()), "invalid campaign root")

    def read(path, limit=MAX_JSON_BYTES, nodes=None):
        nonlocal total
        data = _read(path, limit)
        total += len(data)
        _require(total <= MAX_TOTAL_BYTES, "total scalar artifact bound exceeded")
        return data, _json(data, path, MAX_JSON_NODES if nodes is None else nodes)

    progress_path = root / "progress.json"
    progress = read(progress_path, MAX_PROGRESS_BYTES)[1] if progress_path.exists() else {}
    _schema(progress)
    for field in ("charged_seconds", "max_hours"):
        _require(field not in progress or (_number(progress[field]) and progress[field] >= 0), "invalid progress." + field)
    for field in ("completed_units", "completed_trajectories", "planned_trajectories"):
        _require(field not in progress or _count(progress[field]), "invalid progress." + field)
    _require(isinstance(progress.get("active_progress", {}), dict), "active_progress must be an object")
    units, pending, previews = [], [], []
    directory = root / "units"
    if directory.exists():
        _require(_safe(directory) and directory.is_dir(), "invalid units directory")
        children = []
        for child in directory.iterdir():
            children.append(child)
            _require(len(children) <= MAX_SCAN_DIRS, "unit scan bound exceeded")
        for child in sorted(children):
            _require(_safe(child), "symlinked unit")
            if not child.is_dir():
                continue
            _require(len(units) + len(pending) < MAX_UNITS, "unit count bound exceeded")
            marker_path = child / "COMPLETED"
            if not marker_path.exists():
                pending.append(child.name)
                if (child / "progress.json").exists():
                    preview = read(child / "progress.json", MAX_PROGRESS_BYTES)[1]
                    _schema(preview)
                    config = read(child / "config.json")[1] if (child / "config.json").exists() else {}
                    settings = config.get("settings", {})
                    _require(isinstance(settings, dict), "pending settings must be an object")
                    previews.append({"name": child.name, "progress": preview, "settings": settings})
                continue
            marker = read(marker_path, 16 * 1024)[1]
            manifest_data, manifest = read(child / "manifest.json")
            _require(marker.get("manifest_sha256") == hashlib.sha256(manifest_data).hexdigest()
                     and manifest.get("status") == "completed", "completion manifest checksum/status mismatch")
            # Trajectory and cached calibration summaries retain per-fit scalars.
            prefix = child.name.partition("-")[0]
            large = prefix in ("trajectory", "calibration")
            data, summary = read(child / "summary.json", MAX_LARGE_BYTES if large else MAX_JSON_BYTES,
                                 MAX_LARGE_NODES if large else MAX_JSON_NODES)
            files = manifest.get("final_files", {})
            entry = files.get("summary.json", {}) if isinstance(files, dict) else {}
            _require(isinstance(entry, dict) and entry.get("bytes") == len(data)
                     and entry.get("sha256") == hashlib.sha256(data).hexdigest(), "sealed summary checksum mismatch")
            _summary(summary)
            _require(not large or summary["operation"] == prefix, "large unit operation mismatch")
            units.append({"name": child.name, "path": str(child.resolve()), "summary": summary})
    snapshot = {"root": str(root.resolve()), "progress": progress, "units": units,
                "pending": pending, "previews": previews, "complete": False}
    snapshot["progress_saved_at"] = (datetime.fromtimestamp(progress_path.stat().st_mtime, timezone.utc).isoformat(timespec="seconds")
                                     if progress_path.exists() else None)
    streams = _streams(snapshot)
    identities = [(s["settings"]["phase"], _replica(s["settings"]), s["settings"]["condition"],
                   json.dumps(s["settings"]["recipe"], sort_keys=True)) for s in (u["summary"] for u in streams)]
    _require(len(set(identities)) == len(identities), "duplicate trajectory identity/recipe")
    _require(sum(u["summary"]["operation"] == "selection" for u in units) <= 1, "multiple selections")
    selected = _selection(snapshot)
    replicas = selected.get("assessment_replicas", 2)
    planned = 5 + 3 * replicas
    snapshot["planned_trajectories"] = progress.get("planned_trajectories", planned)
    finished = {u["name"] for u in streams if _finished(u)}
    snapshot["completed_trajectories"] = len(finished)
    dev = [u["summary"]["settings"]["condition"] for u in streams
           if u["name"] in finished and u["summary"]["settings"]["phase"] == "development"]
    fresh = [(s["settings"]["condition"], _replica(s["settings"])) for s in
             (u["summary"] for u in streams if u["name"] in finished) if s["settings"]["phase"] == "assessment"]
    expected = {(c, r) for c in ("R", selected.get("selected_shape"), "F-off") for r in range(replicas)}
    snapshot["complete"] = (progress.get("status") == "completed" and not pending and bool(selected)
        and set(STM_PARAMETERS) <= set(dev) and set(fresh) == expected
        and len(finished) == len(streams) and len(finished) == snapshot["planned_trajectories"]
        and progress.get("completed_units", len(units)) == len(units)
        and progress.get("completed_trajectories", len(finished)) == len(finished)
        and any(u["summary"]["operation"] == "final_audit" and u["summary"].get("passed", True) is True for u in units))
    return snapshot


def _identity(unit):
    settings = unit["summary"]["settings"]
    return {"Unit": unit["name"], "Phase": settings["phase"], "Condition": settings["condition"],
            "Shape": settings["shape"], "Replica": _replica(settings), "Seed": settings["seed"]}


def _mean(values):
    return sum(values) / len(values)


def _environment_panels(summary, environment):
    return {p["n"]: p for p in _panels(summary) if p["environment"] == environment}


def evaluation_rows(snapshot):
    """Fixed common-four longitudinal panel, including at the eight-layout endpoint."""
    rows = []
    for unit in _streams(snapshot):
        for environment in ENVIRONMENTS:
            panels = _environment_panels(unit["summary"], environment)
            if 0 not in panels:
                continue
            common = _common_ids(panels[0])
            for n, panel in sorted(panels.items()):
                episodes = {_layout_id(e): e for e in panel["episodes"]}
                rows.append({**_identity(unit), "Environment": environment, "n": n,
                    "acquired_count": panel["acquired_count"], "episodes": 4,
                    "task_return": _mean([_task(episodes[i]) for i in common]),
                    "success": sum(episodes[i]["success"] for i in common) / 4})
    return rows


def _paired(before, after):
    a, b = ({_layout_id(e): e for e in episodes} for episodes in (before, after))
    if len(a) != 8 or len(b) != 8 or a.keys() != b.keys():
        return None
    differences = [_task(b[k]) - _task(a[k]) for k in a]
    mean = _mean(differences)
    se = math.sqrt(sum((v - mean)**2 for v in differences) / (8 * 7))
    return {"Pairs": 8, "Paired change": mean, "SE": se,
            "95% CI lower": mean - 2.364624251 * se, "95% CI upper": mean + 2.364624251 * se}


def endpoint_rows(snapshot):
    """Layout-paired t intervals conditional on each trained agent, never agent CIs."""
    rows = []
    for unit in _streams(snapshot):
        for environment in ENVIRONMENTS:
            panels = _environment_panels(unit["summary"], environment)
            pre, post = panels.get(0, {}).get("episodes", []), panels.get(1024, {}).get("episodes", [])
            paired = _paired(pre, post)
            if paired is not None:
                row = {**_identity(unit), "Environment": environment, **paired,
                    "Pre return": _mean([_task(e) for e in pre]), "Post return": _mean([_task(e) for e in post]),
                    "Pre wins / 8": sum(e["success"] for e in pre), "Post wins / 8": sum(e["success"] for e in post),
                    "Collisions / 8": sum(bool(e.get("collision", e.get("terminal_reason") == "collision")) for e in post),
                    "Deadlines / 8": sum(bool(e.get("deadline", e.get("terminal_reason") in ("deadline", "timeout"))) for e in post)}
                for field in ("heldout_actor_nll", "heldout_critic_nll", "heldout_critic_disagreement", "heldout_td_rmse"):
                    if all(_number(e.get(field)) for e in post):
                        row[field] = _mean([e[field] for e in post])
                rows.append(row)
    return rows


def _finished(unit):
    snapshot = {"units": [unit]}
    return (unit["summary"]["n"] >= 1024 and len(evaluation_rows(snapshot)) == 10
            and len(endpoint_rows(snapshot)) == 2)


def _control(snapshot, unit):
    s = unit["summary"]["settings"]
    matches = [u for u in _streams(snapshot) if u["summary"]["settings"]["condition"] == "R"
               and all(u["summary"]["settings"][k] == s[k] for k in ("phase", "seed"))
               and _replica(u["summary"]["settings"]) == _replica(s)]
    _require(len(matches) <= 1, "ambiguous R comparator")
    return matches[0] if matches else None


def _area(points):
    if [r["n"] for r in points] != list(CHECKPOINTS) or points[-1]["acquired_count"] < 1024:
        return None
    area = 0.
    for a, b in zip(points, points[1:]):
        x0, x1 = a["acquired_count"], b["acquired_count"]
        if x0 >= 1024:
            break
        if x0 == x1:
            _require(a["task_return"] == b["task_return"], "different returns at identical acquisition count")
            continue
        upper = min(1024, x1)
        y = a["task_return"] + (b["task_return"] - a["task_return"]) * (upper - x0) / (x1 - x0)
        area += (upper - x0) * (a["task_return"] + y) / 2
    return area / 1024


def area_rows(snapshot):
    """Trapezoids on actual n, interpolated at 1024, without extrapolation."""
    evaluations, rows = evaluation_rows(snapshot), []
    for unit in _streams(snapshot):
        control = _control(snapshot, unit)
        seconds = unit["summary"].get("active_seconds", unit["summary"].get("seconds"))
        rseconds = control["summary"].get("active_seconds", control["summary"].get("seconds")) if control else None
        for environment in ENVIRONMENTS:
            points = [r for r in evaluations if r["Unit"] == unit["name"] and r["Environment"] == environment]
            area = _area(points) if points else None
            if area is None:
                continue
            reference = [r for r in evaluations if control and r["Unit"] == control["name"] and r["Environment"] == environment]
            rarea = _area(reference) if reference else None
            comparable = bool(reference) and (
                set(_common_ids(_environment_panels(control["summary"], environment)[0]))
                == set(_common_ids(_environment_panels(unit["summary"], environment)[0])))
            rows.append({**_identity(unit), "Environment": environment, "Budget": 1024,
                "Budget-averaged return": area, "Baseline-relative gain": area - points[0]["task_return"],
                "Area difference vs R": area - rarea if rarea is not None and comparable else None,
                "LTM parameters": 4193, "STM parameters": STM_PARAMETERS[unit["summary"]["settings"]["shape"]],
                "Online seconds": seconds, "Compute ratio to R": seconds / rseconds
                    if _number(seconds) and _number(rseconds) and rseconds > 0 else None})
    return rows


def contrast_rows(snapshot):
    """Endpoint contrasts to R and F-off, paired by layout within phase/replica."""
    rows = []
    for unit in _streams(snapshot):
        identity = _identity(unit)
        comparators = [_control(snapshot, unit)]
        if identity["Condition"] not in ("R", "F-off"):
            comparators += [u for u in _streams(snapshot) if u["summary"]["settings"]["condition"] == "F-off"
                and all(_identity(u)[k] == identity[k] for k in ("Phase", "Replica", "Seed", "Shape"))
                and {k: v for k, v in u["summary"]["settings"]["recipe"].items() if k not in ("fd_strength", "fd_coefficient")}
                == {k: v for k, v in unit["summary"]["settings"]["recipe"].items() if k not in ("fd_strength", "fd_coefficient")}]
        for control in comparators:
            if control is None or control is unit:
                continue
            for environment in ENVIRONMENTS:
                pre = _environment_panels(control["summary"], environment).get(1024, {}).get("episodes", [])
                post = _environment_panels(unit["summary"], environment).get(1024, {}).get("episodes", [])
                paired = _paired(pre, post)
                if paired is not None:
                    rows.append({**identity, "Environment": environment,
                                 "Comparator": _identity(control)["Condition"], **paired})
    return rows


def retention_rows(snapshot):
    endpoints = {(r["Unit"], r["Environment"]): r for r in endpoint_rows(snapshot)}
    contrasts = {(r["Unit"], r["Environment"]): r for r in contrast_rows(snapshot) if r["Comparator"] == "R"}
    rows = []
    for area in area_rows(snapshot):
        if area["Environment"] != "final_A":
            continue
        old = endpoints.get((area["Unit"], "initial_A"))
        gap = contrasts.get((area["Unit"], "initial_A"))
        if old is not None:
            difference = gap["Paired change"] if gap else 0. if area["Condition"] == "R" else None
            rows.append({**{k: area[k] for k in ("Unit", "Phase", "Condition", "Shape", "Replica", "Seed")},
                "Initial-A endpoint": old["Post return"], "Initial-A change from start": old["Paired change"],
                "Retention gap vs R": difference, "Layout SE of gap": gap["SE"] if gap else None,
                "Within 1 raw unit": abs(difference) <= 1 if difference is not None else None,
                "Final-A budget-averaged return": area["Budget-averaged return"]})
    return rows


def progress_outputs(snapshot):
    progress = snapshot["progress"]
    active = progress.get("active_progress") or next((p["progress"] for p in snapshot["previews"]), {})
    forecast = progress.get("forecast")
    if isinstance(forecast, dict):
        forecast = forecast.get("remaining_hours", forecast.get("reason"))
    if isinstance(forecast, list):
        forecast = "--".join(_shown(v) for v in forecast[:2]) + " h"
    finished = [u for u in _streams(snapshot) if _finished(u)]
    counts = {p: sum(u["summary"]["settings"]["phase"] == p for u in finished) for p in ("development", "assessment")}
    selection = _selection(snapshot)
    settings = active.get("settings", {}) if isinstance(active.get("settings", {}), dict) else {}
    if not settings:
        current = Path(progress.get("active_unit") or "").name
        settings = next((p.get("settings", {}) for p in snapshot["previews"]
                         if p["name"] == current), {})
    row = {"Status": progress.get("status", "Not started"), "Stage": progress.get("stage", "Pending"),
           "Evidence": "Completed" if snapshot["complete"] else "Provisional / incomplete",
           "Completed units": len(snapshot["units"]), "Pending units": len(snapshot["pending"]),
           "Trajectories": f"{snapshot['completed_trajectories']} / {snapshot['planned_trajectories']}",
           "Development": f"{counts['development']} / 5 (+ at most one correction)",
           "Assessment": f"{counts['assessment']} / {3 * selection.get('assessment_replicas', 2)}",
           "Condition": ("Shared baseline" if progress.get("stage") == "baseline" else
                         settings.get("condition", active.get("condition"))),
           "Phase": settings.get("phase"), "Acquisitions": active.get("n"),
           "Charged hours": progress["charged_seconds"] / 3600 if "charged_seconds" in progress else None,
           "Ceiling (h)": progress.get("max_hours", 24), "Remaining forecast": forecast,
           "Latest refresh": progress.get("updated_at", progress.get("timestamp", progress.get("refreshed_at", snapshot.get("progress_saved_at"))))}
    if progress.get("stage") == "baseline":
        count = sum(p.get("episodes", 0) for p in active.get("evaluation_preview", []) if p.get("n") == 0)
        row["Baseline episodes"] = f"{count} / 16"
    outputs = [_table([row], "Fix11 Progress", "Only sealed summaries supply results; missing work is pending, not zero.")]
    decisions = progress.get("decisions", [])
    if isinstance(decisions, list):
        decisions = [r if isinstance(r, str) else r.get("reason", r.get("decision")) if isinstance(r, dict) else None for r in decisions[-3:]]
        decisions = "; ".join(str(r) for r in decisions if r is not None)
    if isinstance(decisions, str) and decisions:
        outputs.append(_html("<p>Latest decisions: " + html.escape(decisions[:2000]) + "</p>", "Latest decisions: " + decisions[:2000]))
    return outputs


def _settings_outputs(snapshot):
    calibration = next((u["summary"] for u in snapshot["units"] if u["summary"]["operation"] == "calibration"), {})
    recipes = calibration.get("recipes", calibration.get("settings", {}).get("recipes", {}))
    rows = [{"ID": shape, "Reader label": LABELS[shape], "LTM": 4193, "STM": parameters,
             "FD coefficient": 0 if shape == "R" else recipes.get(shape, {}).get("fd_strength",
                 recipes.get(shape, {}).get("fd_coefficient", "Pending calibration"))}
            for shape, parameters in STM_PARAMETERS.items()]
    return [_table(rows, "STM Shapes", "All learning conditions replay data. R has no STM; F-off has trainable selected-shape STM and FD coefficient zero.")]


def _cost_outputs(snapshot):
    rows, profiles = [], []
    calibration = next((u["summary"] for u in snapshot["units"] if u["summary"]["operation"] == "calibration"), {})
    recipes = calibration.get("recipes", calibration.get("settings", {}).get("recipes", {}))
    for operation in ("reuse", "resource", "baseline"):
        for unit in snapshot["units"]:
            s = unit["summary"]
            if s["operation"] != operation:
                continue
            row = {"Unit": unit["name"], "Operation": operation}
            for field in ("phase", "replica", "seed"):
                if field in s["settings"]:
                    row[field] = s["settings"][field]
            for field in ("active_seconds", "initialization_seconds", "source_charged_seconds", "initial_training_histories", "model_load_seconds", "seconds_per_acquisition",
                          "median_fit_seconds", "p90_fit_seconds", "peak_vram_bytes", "peak_ram_bytes"):
                if _number(s.get(field)):
                    row[field] = s[field]
            if operation == "resource":
                common = {"Scope": "common inference / scoring", "Model load (s)": s.get("model_load_seconds"),
                          "Peak VRAM (bytes)": s.get("peak_vram_bytes")}
                for field in ("inference_seconds", "scoring_seconds"):
                    samples = s.get(field, [])
                    if samples:
                        label = field.removesuffix("_seconds").title()
                        common.update({label + " " + k: v for k, v in _latency(samples).items()})
                profiles.append(common)
                for shape in STM_PARAMETERS:
                    samples = s.get("retirement_profile", {}).get(shape, [])
                    item = {"Scope": shape}
                    item.update({"Retire " + k: v for k, v in _latency([r["total_seconds"] for r in samples]).items()})
                    compression = [r["compression_seconds"] for r in samples if _number(r.get("compression_seconds"))]
                    if compression:
                        item.update({"Compression " + k: v for k, v in _latency(compression).items()})
                    head = [r for r in (s.get("head_profile") or []) if r.get("shape") == shape]
                    strength = recipes.get(shape, {}).get("fd_strength")
                    if strength is not None:
                        head = [r for r in head if r.get("fd_strength") == strength]
                    fits = [v for r in head for v in r.get("fit_samples_seconds", []) if _number(v)]
                    if fits:
                        item.update({"Fit " + k: v for k, v in _latency(fits).items()})
                    else:
                        medians = [r["fit_seconds"] for r in head if _number(r.get("fit_seconds"))]
                        p90 = [r["fit_p90_seconds"] for r in head if _number(r.get("fit_p90_seconds"))]
                        item.update({"Fit Median (s)": statistics.median(medians) if medians else None,
                                     "Fit p90 (s)": max(p90) if p90 else None})
                    profiles.append(item)
            else:
                rows.append(row)
    return [_table(profiles, "Measured Resource Timings", "Seconds: medians and nearest-rank p90 from saved measurements. Head fits use the calibrated recipe when available, otherwise pooled calibration fits. End-to-end throughput remains pending until a full path; fewer STM parameters do not imply proportional savings."),
        _table(rows[:12], "Separate Shared Costs", "Historical initialization and shared baseline evaluations are separate from incremental online seconds and excluded equally from trajectory compute ratios.")]


def _latency(samples):
    ordered = sorted(v for v in samples if _number(v))
    return {"Samples": len(ordered), "Median (s)": statistics.median(ordered) if ordered else None,
            "p90 (s)": ordered[math.ceil(.9 * len(ordered)) - 1] if ordered else None}


def _health_outputs(snapshot):
    rows = []
    fields = ("fd_data_ltm_ratio", "fd_data_stm_ratio", "data_gradient_ltm_norm", "fd_gradient_ltm_norm",
              "data_gradient_stm_norm", "fd_gradient_stm_norm", "ewc_proposal_difference", "age_mean")
    for unit in _streams(snapshot):
        metrics = unit["summary"].get("metrics", [])
        if not metrics:
            continue
        row = {k: v for k, v in _identity(unit).items() if k in ("Condition", "Phase", "Replica")}
        inner = [r for fit in metrics for r in (fit.get("inner") or [fit])]
        for field in fields:
            values = [r[field] for r in (metrics if field == "age_mean" else inner) if _number(r.get(field))]
            if values:
                row["Median " + field] = statistics.median(values)
        row["Near-zero STM data gradients"] = sum(r.get("data_gradient_stm_near_zero") is True for r in inner)
        rows.append(row)
    return [_collapsed([_table(rows, "Saved Numerical Health", "Loss gradients g=-s; FD norms include lambda. Missing ratios remain missing when data gradients are near zero. Actor-only FD may legitimately have zero direct LTM gradient; returns do not prove transfer. Held-out NLL/TD metrics use saved learner-version/current detached TD designs with RNG restored, not common fixed-target predictive risk.")], "Numerical health / reference qualification")]


def _learning_outputs(snapshot):
    evaluations = evaluation_rows(snapshot)
    key = ("Condition key: R = replay/EWC without STM. A1 = rank-1 STM on the actor only; "
           "H1 = rank-1 STM on the actor and both critics. A2/H2 use rank 2 "
           "(scalar critic outputs stay rank 1). All conditions use replay and rank-64-plus-diagonal EWC; "
           "A/H conditions also use the finite-difference KL (FD) penalty. These IDs are conditions, not replicas.")
    outputs = [_html("<p><strong>Condition key</strong><br>" + html.escape(key.removeprefix("Condition key: ")) + "</p>", key)]
    if evaluations:
        import matplotlib.pyplot as plt

        for phase in ("development", "assessment"):
            phase_rows = [r for r in evaluations if r["Phase"] == phase]
            if not phase_rows:
                continue
            fig, axes = plt.subplots(1, 2, figsize=(11, 3.3), squeeze=False)
            for axis, environment in zip(axes[0], ENVIRONMENTS):
                for name in dict.fromkeys(r["Unit"] for r in phase_rows):
                    points = [r for r in phase_rows if r["Unit"] == name and r["Environment"] == environment]
                    if not points:
                        continue
                    r = points[0]
                    settings = next(u["summary"]["settings"] for u in _streams(snapshot) if u["name"] == name)
                    variant = settings.get("variant", "default")
                    suffix = "" if variant == "default" else f" / {variant}"
                    axis.plot([p["acquired_count"] for p in points], [p["task_return"] for p in points],
                        marker=".", color=COLORS[r["Condition"]], linestyle="--" if r["Replica"] else "-",
                        label=f"{r['Condition']}: {LABELS[r['Condition']]} / seed {r['Seed']}{suffix}")
                axis.set(title=environment.replace("_", " "), xlabel="Unique acquisitions (actual n)", ylabel="Raw task return")
                axis.axvline(1024, color="#aaaaaa", linewidth=.7)
                axis.grid(alpha=.2)
            axes[0][1].legend(fontsize=6, loc="best")
            fig.tight_layout()
            outputs.append(_figure(fig, phase.title() + ": separate Initial A / Final A; fixed common-four layouts, never eight-layout endpoint means."))
            plt.close(fig)
    else:
        outputs.append(_html("<p>Learning curves pending sealed trajectories.</p>", "Learning curves pending sealed trajectories."))
    outputs.append(_table(area_rows(snapshot), "Budget-Averaged Return",
        "Average task performance while spending 1,024 new observations; higher is better. Actual-n trapezoids interpolate to 1024 without extrapolation. Shared baseline cost excluded equally. No percentage sample saving is inferred."))
    endpoints = endpoint_rows(snapshot)
    outputs.append(_table(endpoints, "Eight-Layout Pre/Post Endpoints",
        "Paired 95% t intervals describe layout variability conditional on one trained agent, not agent-level significance."))
    contrasts = contrast_rows(snapshot)
    outputs.append(_table(contrasts, "Paired Endpoint Contrasts", "Within phase and seed; F versus F-off isolates removal of FD at the selected recipe, not independently optimized FD-free learning."))
    if endpoints:
        import matplotlib.pyplot as plt

        plotted = contrasts or endpoints
        fig, axes = plt.subplots(1, 2, figsize=(11, max(3.3, .22 * len(plotted))), squeeze=False)
        for axis, environment in zip(axes[0], ENVIRONMENTS):
            group = [r for r in plotted if r["Environment"] == environment]
            for index, row in enumerate(group):
                axis.errorbar(row["Paired change"], index,
                    xerr=[[row["Paired change"] - row["95% CI lower"]],
                          [row["95% CI upper"] - row["Paired change"]]],
                    fmt="o", color=COLORS[row["Condition"]])
            axis.set_yticks(range(len(group)), [f"{r['Phase']} {r['Replica']} {r['Condition']}"
                + (" vs " + r["Comparator"] if "Comparator" in r else " post-pre") for r in group], fontsize=6)
            axis.axvline(0, color="#aaaaaa", linewidth=.7)
            axis.set(title=environment.replace("_", " "), xlabel="Paired raw-return change (95% layout CI)")
        fig.tight_layout()
        outputs.append(_figure(fig, "Eight-layout paired endpoint intervals, conditional on each trained agent; not agent-level significance."))
        plt.close(fig)
    # Averaging seed contrasts is descriptive; no SE is calculated across two agents.
    means = []
    for condition in LABELS:
        for environment in ENVIRONMENTS:
            group = [r for r in contrasts if r["Phase"] == "assessment" and r["Condition"] == condition
                     and r["Environment"] == environment and r["Comparator"] == "R"]
            if group:
                means.append({"Condition": condition, "Environment": environment, "Online seeds": len(group),
                              "Descriptive mean change vs R": _mean([r["Paired change"] for r in group])})
    if means:
        outputs.append(_table(means, "Fresh Seed Summary", "Two online seeds share one pretrained initialization; no agent-level significance claim."))
    return outputs


def _retention_outputs(snapshot):
    rows = retention_rows(snapshot)
    outputs = [_table(rows, "Retention And Learning", "The +/-1 raw-return-unit band relative to R is descriptive, not a CI or equivalence test. Fresh retention is not guaranteed by development matching.")]
    plotted = [r for r in rows if _number(r["Retention gap vs R"])]
    if plotted:
        import matplotlib.pyplot as plt

        fig, axis = plt.subplots(figsize=(7, 3.2))
        axis.axvspan(-1, 1, color="#eeeeee", label="Descriptive tolerance: +/-1")
        for row in plotted:
            axis.errorbar(row["Retention gap vs R"], row["Final-A budget-averaged return"],
                xerr=row["Layout SE of gap"], fmt="o" if row["Phase"] == "development" else "x",
                color=COLORS[row["Condition"]], label=f"{row['Condition']}: {LABELS[row['Condition']]} / {row['Phase']} {row['Replica']}")
        axis.set(xlabel="Initial-A endpoint gap vs R (raw return; bars: layout SE)", ylabel="Final-A budget-averaged return")
        axis.legend(fontsize=6, loc="best")
        fig.tight_layout()
        outputs.append(_figure(fig, "Retention versus learning; raw-unit tolerance, not an equivalence test."))
        plt.close(fig)
    return outputs


def recording_outputs(snapshot, notebook_directory):
    """Link saved original camera/top-down clips, at most three per leaf group."""
    groups, linked = {}, {}
    baselines = {(u["summary"]["settings"]["phase"], _replica(u["summary"]["settings"])): u
                 for u in snapshot["units"] if u["summary"]["operation"] == "baseline"}
    for unit in _streams(snapshot):
        s, identity = unit["summary"], _identity(unit)
        key = (identity["Condition"], identity["Phase"], identity["Replica"], identity["Seed"])
        group = groups.setdefault(key, [])
        for panel, episodes in [(None, s.get("episodes", []))] + [(p, p["episodes"]) for p in _panels(s)]:
            for episode in episodes:
                difficulty = _prior._difficulty(episode, panel)
                if difficulty:
                    group.append((unit, panel, episode, difficulty))
    markup, plain = [
        '<h4>Recordings</h4><p>Camera, top-down view and exact delivered guidance. Expand condition, '
        'replica, training/evaluation, difficulty and outcome; up to three saved episodes per leaf. '
        'Some leaves have fewer recordings. Selections do not estimate success rates.</p>'
        '<details><summary>Saved training and evaluation recordings</summary>'], []

    def links(clip):
        unit, panel, episode, _ = clip
        key = unit["name"], id(episode)
        if key in linked:
            return linked[key]
        origin = unit
        if panel is not None and panel["n"] == 0:
            settings = unit["summary"]["settings"]
            origin = baselines.get((settings["phase"], _replica(settings)), unit)
        result = []
        for video in (episode.get("videos") or [])[:4]:
            path = Path(video["path"])
            path = path if path.is_absolute() else Path(origin["path"]) / path
            if not _safe(path) or not path.resolve().is_relative_to(Path(origin["path"])) or not path.is_file():
                continue
            href = quote(os.path.relpath(path, notebook_directory), safe="/.")
            label = video.get("view", video.get("kind", "camera + top-down / exact guidance"))
            result.append('<a href="' + html.escape(href, quote=True) + '">' + html.escape(str(label)) + '</a>')
        linked[key] = result
        return result

    def render(clip):
        _, _, episode, _ = clip
        fields = ("episode_id", "n", "cue_text", "guidance_status", "cue_age_s", "elapsed_seconds", "executed_steering_rad")
        caption = "; ".join(k + "=" + _shown(episode[k]) for k in fields if k in episode and not isinstance(episode[k], (list, dict)))[:1000]
        plain.append(caption)
        return "<li>" + html.escape(caption) + ": " + "; ".join(links(clip)) + "</li>"

    for condition in LABELS:
        matching = [(k, clips) for k, clips in sorted(groups.items()) if k[0] == condition]
        if not matching:
            continue
        markup.append("<details><summary>" + html.escape(condition + ": " + LABELS[condition]) + "</summary>")
        for (_, phase, replica, seed), clips in matching:
            markup.append(f"<details><summary>{phase} / replica {replica} / seed {seed}</summary>")
            for evaluated, label in ((False, "training"), (True, "unassisted evaluation")):
                markup.append("<details><summary>" + label + "</summary>")
                for difficulty in ("initial", "medium", "final"):
                    markup.append("<details><summary>" + difficulty + "</summary>")
                    stages = ((0, "Before learning (n=0)"), (512, "Mid-learning (n=512)"),
                              (1024, "After learning (n=1024)")) if evaluated else ((None, None),)
                    for checkpoint, stage_label in stages:
                        if stage_label:
                            markup.append("<details><summary>" + stage_label + "</summary>")
                        for success, outcome in ((True, "success"), (False, "failure")):
                            candidates = [c for c in clips if (c[1] is not None) == evaluated
                                          and c[3] == difficulty and c[2]["success"] is success and links(c)
                                          and (checkpoint is None or c[1]["n"] == checkpoint)]
                            candidates.sort(key=lambda c: (not (c[2].get("preselected", False) or
                                any(v.get("selection") == "preselected" for v in (c[2].get("videos") or []))),
                                not _prior._corrective({"episode": c[2], "panel": c[1]}), c[2].get("n", 0)))
                            selected = candidates[:3]
                            note = f"{outcome}: {len(selected)} clips" if selected else outcome + ": no recorded examples"
                            stage = f" / {stage_label}" if stage_label else ""
                            plain.append(f"{condition} / {phase} {replica} / {label} / {difficulty}{stage} / {note}")
                            markup.append("<details><summary>" + note + "</summary><ul>" + "".join(map(render, selected)) + "</ul></details>")
                        if stage_label:
                            markup.append("</details>")
                    markup.append("</details>")
                markup.append("</details>")
            markup.append("</details>")
        markup.append("</details>")
    markup.append("</details>")
    return [_html("".join(markup), "Saved recordings (descriptive selections, not success-rate estimates).\n" + "\n".join(plain))]


def result_outputs(snapshot, notebook_directory=None):
    learning = _learning_outputs(snapshot) + _retention_outputs(snapshot)
    gallery = recording_outputs(snapshot, notebook_directory or snapshot["root"])
    return gallery + _settings_outputs(snapshot) + _cost_outputs(snapshot) + learning + _health_outputs(snapshot)


def conclusion(snapshot):
    selection = _selection(snapshot)
    selected = selection.get("selected_shape")
    return ("#### Fix11 Conclusion\n\n" + ("Completed. " if snapshot["complete"] else "Provisional / incomplete. ")
        + (f"Selected F: {selected} ({LABELS[selected]}). " if selected else "Selection pending sealed development evidence. ")
        + "Compare Final-A acquisition jointly with Initial-A retention and compute. R has no STM; F-off retains trainable STM with FD zero. "
        "F-off is not retention-retuned; a retention gap describes a joint trade-off. Layout-paired intervals condition on a trained agent. "
        "At most two fresh online seeds share one initialization and do not establish agent-level significance or actual sample savings. "
        "No sample-saving percentage is identified by budget-averaged return.")


def display_progress(snapshot):
    from IPython.display import display
    for output in progress_outputs(snapshot):
        display(output["data"], raw=True)


def display_results(snapshot, notebook_directory=None):
    from IPython.display import display
    for output in result_outputs(snapshot, notebook_directory):
        display(output["data"], raw=True)


def build_notebook(root, notebook, base_notebook=None):
    """Append/refresh only Fix11 cells; never execute history or modify its base."""
    import nbformat

    root, output = Path(root), Path(notebook)
    snapshot = load_report(root)
    _require(output.suffix == ".ipynb" and _safe(output), "unsafe notebook output")
    _require(not output.resolve().is_relative_to(root.resolve() / "units")
             and not any((p / "COMPLETED").exists() for p in output.resolve().parents), "output is inside immutable artifacts")
    history_path = Path(base_notebook) if base_notebook is not None else root / "history.ipynb"
    _require(output.resolve() not in (history_path.resolve(), (root / "history.ipynb").resolve()), "cannot overwrite history snapshot")
    base = next((p for p in (output, history_path) if p.exists()), None)
    book = _json(_read(base, MAX_HISTORY_BYTES), base, MAX_LARGE_NODES) if base else dict(nbformat.v4.new_notebook())
    _require(book.get("nbformat") == 4 and isinstance(book.get("cells"), list), "base must be a v4 notebook")
    _require(all(isinstance(c, dict) and isinstance(c.get("metadata", {}), dict) for c in book["cells"]), "invalid notebook cells")
    history = [c for c in copy.deepcopy(book["cells"]) if not c.get("metadata", {}).get(_TAG)]
    used = {c["id"] for c in history if "id" in c}
    _require(len(used) == sum("id" in c for c in history), "duplicate historical cell ids")

    def own(cell, name):
        identifier = "plan19-phase3-fix11-" + name
        while identifier in used:
            identifier += "-new"
        used.add(identifier)
        cell["id"], cell["metadata"][_TAG] = identifier, True
        return cell

    def expression(path):
        path = path.resolve()
        return f"parent / {str(path.relative_to(PROJECT))!r}" if path.is_relative_to(PROJECT) else f"Path({str(path)!r})"

    bootstrap = ("from pathlib import Path\nimport sys\nfor parent in (Path.cwd(), *Path.cwd().parents):\n"
        "    if (parent / 'numerical_experiment/picar_stm_shape/report.py').is_file():\n"
        "        if str(parent) not in sys.path:\n            sys.path.insert(0, str(parent))\n        break\n"
        "else:\n    raise RuntimeError('Open from within the project checkout.')\n"
        "from numerical_experiment.picar_stm_shape import report as shape_report\n"
        f"shape_snapshot = shape_report.load_report({expression(root)})\n")
    selected = _selection(snapshot)
    selected_shape = selected.get("selected_shape")
    selection_note = f" {selected_shape} was selected." if selected_shape else " Selection is pending."
    assessment_label = (f"selected F ({selected_shape}, FD coefficient "
                        f"{_shown(selected['selected_recipe']['fd_strength'])})"
                        if selected_shape else "selected FD condition F")
    intro = ("### Phase 3 Fix 11: STM Shape And Retention-Calibrated Learning\n\n"
        "Fix10 improved initialization without establishing efficient navigation learning. Fix11 reuses that sealed 4x initialization "
        "and rank-64 Fisher, varies temporary head capacity, and calibrates learning against Initial-A retention.\n\n"
        "```text\nFrozen Qwen + projections + S128 LSTM -> trainable dense LTM heads + selected STM -> controls\n"
        "Initial A -> continuous deformation on the acquisition clock -> Final A\n```\n\n"
        "All learning conditions replay data. Five development shapes select F; fresh assessment compares R/F/F-off on up to two online seeds. "
        "Initial A and Final A are different evaluation environments, not pre/post checkpoints.\n\n"
        "#### Design In Brief\n\n"
        "- **Shared start:** the same accepted 4x initialization, frozen Qwen/projections/S128 LSTM, "
        "4,193 trainable LTM head parameters, replay and rank-64-plus-diagonal EWC.\n"
        "- **Development:** compare R (no STM), A1/A2 (actor-only STM) and H1/H2 (actor plus both critics); "
        "1/2 denotes LoRA rank. FD strengths use cached training-only gradient-influence matching to H1, "
        "not task-return optimization: six fits per candidate, first three excluded as warm-up.\n"
        "- **Selection:** require Initial-A endpoint return within +/-1 of R, then favor Final-A "
        "budget-averaged return. This two-sided band can exclude improved retention too." + selection_note + "\n"
        "- **Fresh assessment:** up to two new online seeds each compare R, " + assessment_label + " and "
        "F-off (identical selected STM with coefficient zero). Each path receives 1,024 new physical acquisition intervals.\n"
        "- **Advice and tests:** advice is gated per action at 50% initially, tapering smoothly to zero by "
        "acquisition 768. Separate held-out Initial-A/Final-A evaluations run before, during and after learning, "
        "without advice, exploration or parameter updates.\n\n"
        "Recordings are immediately below the progress display. Their before/mid/after labels refer to "
        "learning checkpoints, not to environment difficulty.")
    book["cells"] = history + [own(nbformat.v4.new_markdown_cell(intro), "intro"),
        own(nbformat.v4.new_code_cell(bootstrap + "shape_report.display_progress(shape_snapshot)",
            outputs=progress_outputs(snapshot)), "progress"),
        own(nbformat.v4.new_code_cell(bootstrap + f"shape_report.display_results(shape_snapshot, {expression(output.parent)})",
            outputs=result_outputs(snapshot, output.parent.resolve())), "results"),
        own(nbformat.v4.new_markdown_cell(conclusion(snapshot)), "conclusion")]
    nbformat.validate(copy.deepcopy(book))
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, filename = tempfile.mkstemp(prefix=".stm-shape-report-", suffix=".ipynb", dir=output.parent)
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
